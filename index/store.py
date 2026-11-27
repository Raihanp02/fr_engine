"""Where embeddings are kept. The Syncer writes to a store; the StoreIndexManager reads from it.

  NpzStore       : in memory + one .npz file (dev, single process, no database)
  PostgresStore  : see pg_store.py (production, many readers)

Adding a backend (Redis, SQLite, ...) = one class implementing EmbeddingStore.
"""
from __future__ import annotations

from sqlalchemy import text
import logging
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ContextManager, Iterator, Protocol

import numpy as np

from domain import EmbeddingBatch, FaceModelInfo, PersonInfo

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, eq=False)
class NewFace:
    person: str            # person label, e.g. the folder name
    key: str               # source key, e.g. "alice/1.jpg"
    content_id: str        # content hash / etag: how the syncer detects changes
    vector: np.ndarray     # float32 [dim]


class EmbeddingStore(Protocol):
    def known(self, model_version: str) -> dict[str, tuple[int, str]]: ...      # key -> (row id, content_id)
    def apply(self, model_version: str, remove_ids: list[int], add: list[NewFace]) -> None: ...  # atomic
    def flush(self) -> None: ...                                  # make applied changes durable (may be a no-op)
    def version(self) -> int: ...                                 # changes after every apply
    def list_persons(self) -> list[PersonInfo]: ...
    def stream_embeddings(self, model: FaceModelInfo, batch: int = 10_000) -> Iterator[EmbeddingBatch]: ...
    def lock(self) -> ContextManager[bool]: ...                   # single writer: yields False if someone else syncs


class NpzStore:
    """In-memory store persisted to one .npz file. Single process only.
    Bound to ONE model: applying a different model_version drops the stored vectors (it is a cache)."""

    def __init__(self, path):
        self.path = Path(path)
        self._mutex = threading.RLock()
        self._sync_lock = threading.Lock()
        self._file_lock = threading.Lock()
        self._reset()
        self._load()

    # ---------- state ----------
    def _reset(self) -> None:
        self._model: str | None = None
        self._dim = 0
        self._rows: dict[int, tuple[str, int, str, np.ndarray]] = {}   # id -> (key, person_id, content_id, vec)
        self._by_key: dict[str, int] = {}
        self._persons: dict[str, int] = {}
        self._next_id = 1
        self._next_person = 1
        self._version = 0
        self._dirty = False

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with np.load(self.path, allow_pickle=False) as z:
                self._model = str(z["model"]) or None
                self._dim = int(z["dim"])
                for i, k, p, c, v in zip(z["row_ids"], z["row_keys"], z["row_person"],
                                         z["row_content"], z["row_vecs"]):
                    self._rows[int(i)] = (str(k), int(p), str(c), v.astype(np.float32))
                    self._by_key[str(k)] = int(i)
                self._persons = {str(n): int(i) for n, i in zip(z["person_names"], z["person_ids"])}
                self._next_id, self._next_person = int(z["next_id"]), int(z["next_person"])
                self._version = int(z["version"])
        except Exception:                                  # noqa: BLE001
            log.warning("store file %s unreadable, starting empty", self.path)
            self._reset()

    # ---------- EmbeddingStore ----------
    def known(self, model_version: str) -> dict[str, tuple[int, str]]:
        with self._mutex:
            if self._model != model_version:
                return {}
            return {key: (rid, cid) for rid, (key, _, cid, _) in self._rows.items()}

    def apply(self, model_version: str, remove_ids: list[int], add: list[NewFace]) -> None:
        with self._mutex:
            changed = False
            if self._model != model_version:               # new model: old vectors are meaningless
                changed = bool(self._rows)
                self._rows.clear()
                self._by_key.clear()
                self._model, self._dim = model_version, 0
            for rid in remove_ids:
                row = self._rows.pop(rid, None)
                if row is not None:
                    self._by_key.pop(row[0], None)
                    changed = True
            for f in add:
                vec = np.asarray(f.vector, dtype=np.float32).copy()
                if self._dim == 0:
                    self._dim = int(vec.shape[0])
                elif vec.shape[0] != self._dim:
                    raise ValueError(f"vector dim {vec.shape[0]} != store dim {self._dim}")
                old = self._by_key.pop(f.key, None)         # keys stay unique
                if old is not None:
                    self._rows.pop(old, None)
                pid = self._persons.get(f.person)
                if pid is None:
                    pid = self._persons[f.person] = self._next_person
                    self._next_person += 1
                self._rows[self._next_id] = (f.key, pid, f.content_id, vec)
                self._by_key[f.key] = self._next_id
                self._next_id += 1
                changed = True
            if changed:
                self._version += 1
                self._dirty = True

    def flush(self) -> None:
        with self._mutex:
            if not self._dirty:
                return
            rows = sorted(self._rows.items())
            data = dict(
                model=np.array(self._model or ""), dim=np.array(self._dim),
                row_ids=np.array([i for i, _ in rows], dtype=np.int64),
                row_keys=np.array([r[0] for _, r in rows], dtype=str),
                row_person=np.array([r[1] for _, r in rows], dtype=np.int64),
                row_content=np.array([r[2] for _, r in rows], dtype=str),
                row_vecs=(np.vstack([r[3] for _, r in rows]) if rows
                          else np.empty((0, self._dim), np.float32)),
                person_names=np.array(list(self._persons), dtype=str),
                person_ids=np.array(list(self._persons.values()), dtype=np.int64),
                next_id=np.array(self._next_id), next_person=np.array(self._next_person),
                version=np.array(self._version),
            )
            self._dirty = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            with self._file_lock:
                with open(tmp, "wb") as f:
                    np.savez(f, **data)
                os.replace(tmp, self.path)                  # atomic
        except Exception:
            with self._mutex:
                self._dirty = True
            raise

    def version(self) -> int:
        with self._mutex:
            return self._version

    def list_persons(self) -> list[PersonInfo]:
        with self._mutex:
            live = {r[1] for r in self._rows.values()}
            return [PersonInfo(id=i, name=n) for n, i in self._persons.items() if i in live]

    def stream_embeddings(self, model: FaceModelInfo, batch: int = 10_000) -> Iterator[EmbeddingBatch]:
        with self._mutex:
            if self._model != model.version or (self._dim and self._dim != model.dim):
                return
            items = sorted(self._rows.items())
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            yield EmbeddingBatch(ids=np.array([r for r, _ in chunk], dtype=np.int64),
                                 person_ids=[v[1] for _, v in chunk],
                                 vectors=np.vstack([v[3] for _, v in chunk]))

    @contextmanager
    def lock(self):
        got = self._sync_lock.acquire(blocking=False)
        try:
            yield got
        finally:
            if got:
                self._sync_lock.release()


"""Postgres EmbeddingStore. Needs: pip install sqlalchemy 'psycopg[binary]'
Only this file knows SQL. Changes bump face_index_state.version through a trigger."""

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS face_models (
        version text PRIMARY KEY, dim int NOT NULL, is_active boolean NOT NULL DEFAULT false,
        created_at timestamptz NOT NULL DEFAULT now())""",
    """CREATE TABLE IF NOT EXISTS persons (
        id bigserial PRIMARY KEY, external_ref text UNIQUE, name text NOT NULL,
        is_active boolean NOT NULL DEFAULT true,
        created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
        deleted_at timestamptz)""",
    """CREATE TABLE IF NOT EXISTS face_embeddings (
        id bigserial PRIMARY KEY,
        person_id bigint NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
        model_version text NOT NULL REFERENCES face_models(version),
        embedding bytea NOT NULL, dim int NOT NULL, quality_score real,
        source_image text, source_hash text,
        created_at timestamptz NOT NULL DEFAULT now(), deleted_at timestamptz,
        CONSTRAINT embedding_size_matches_dim CHECK (octet_length(embedding) = dim * 4))""",
    "ALTER TABLE face_embeddings ADD COLUMN IF NOT EXISTS source_hash text",
    """CREATE INDEX IF NOT EXISTS face_embeddings_active_idx
        ON face_embeddings (model_version) WHERE deleted_at IS NULL""",
    """CREATE UNIQUE INDEX IF NOT EXISTS face_embeddings_source_uq
        ON face_embeddings (model_version, source_image)
        WHERE deleted_at IS NULL AND source_image IS NOT NULL""",
    """CREATE TABLE IF NOT EXISTS face_index_state (
        id int PRIMARY KEY DEFAULT 1 CHECK (id = 1), version bigint NOT NULL DEFAULT 0)""",
    "INSERT INTO face_index_state (id, version) VALUES (1, 0) ON CONFLICT DO NOTHING",
    """CREATE OR REPLACE FUNCTION bump_face_index_version() RETURNS trigger AS $$
       BEGIN UPDATE face_index_state SET version = version + 1 WHERE id = 1; RETURN NULL; END
       $$ LANGUAGE plpgsql""",
    "DROP TRIGGER IF EXISTS face_embeddings_bump ON face_embeddings",
    """CREATE TRIGGER face_embeddings_bump AFTER INSERT OR UPDATE OR DELETE ON face_embeddings
       FOR EACH STATEMENT EXECUTE FUNCTION bump_face_index_version()""",
    "DROP TRIGGER IF EXISTS persons_bump ON persons",
    """CREATE TRIGGER persons_bump AFTER INSERT OR UPDATE OR DELETE ON persons
       FOR EACH STATEMENT EXECUTE FUNCTION bump_face_index_version()""",
]


class PostgresStore:
    def __init__(self, engine, *, person_ref_prefix: str = "folder:", lock_key: int = 0x46414345):
        self.engine = engine
        self.prefix = person_ref_prefix          # persons created by the syncer: external_ref = "folder:<name>"
        self.lock_key = lock_key                 # advisory lock id: one syncer at a time across all processes

    def create_schema(self) -> None:
        """Idempotent. Safe on a database that already has these tables (adds missing pieces)."""
        with self.engine.begin() as conn:
            for stmt in SCHEMA:
                conn.execute(text(stmt))

    def known(self, model_version: str) -> dict[str, tuple[int, str]]:
        with self.engine.connect() as c:
            rows = c.execute(text("""
                SELECT id, source_image, source_hash FROM face_embeddings
                WHERE model_version = :mv AND deleted_at IS NULL AND source_image IS NOT NULL"""),
                {"mv": model_version})
            return {r[1]: (r[0], r[2] or "") for r in rows}

    def apply(self, model_version: str, remove_ids: list[int], add: list[NewFace]) -> None:
        if not remove_ids and not add:
            return
        with self.engine.begin() as conn:                      # one transaction
            if add:
                conn.execute(text("INSERT INTO face_models (version, dim) VALUES (:v, :d) "
                                  "ON CONFLICT (version) DO NOTHING"),
                             {"v": model_version, "d": int(add[0].vector.shape[0])})
            if remove_ids:                                     # first: frees the unique (model, source) slot
                conn.execute(text("UPDATE face_embeddings SET deleted_at = now() WHERE id = ANY(:ids)"),
                             {"ids": list(remove_ids)})
            person_ids: dict[str, int] = {}
            for f in add:
                if f.person not in person_ids:
                    person_ids[f.person] = conn.execute(text("""
                        INSERT INTO persons (external_ref, name) VALUES (:r, :n)
                        ON CONFLICT (external_ref) DO UPDATE SET name = EXCLUDED.name, deleted_at = NULL
                        RETURNING id"""), {"r": self.prefix + f.person, "n": f.person}).scalar_one()
            if add:
                conn.execute(text("""
                    INSERT INTO face_embeddings
                        (person_id, model_version, dim, embedding, source_image, source_hash)
                    VALUES (:p, :mv, :dim, :emb, :src, :h)"""),
                    [{"p": person_ids[f.person], "mv": model_version, "dim": int(f.vector.shape[0]),
                      "emb": np.asarray(f.vector, dtype="<f4").tobytes(),
                      "src": f.key, "h": f.content_id} for f in add])

    def flush(self) -> None:
        pass                                                   # every apply() already committed

    def version(self) -> int:
        with self.engine.connect() as c:
            return c.execute(text("SELECT version FROM face_index_state WHERE id = 1")).scalar_one()

    def list_persons(self) -> list[PersonInfo]:
        with self.engine.connect() as c:
            rows = c.execute(text("SELECT id, name, external_ref FROM persons WHERE deleted_at IS NULL"))
            return [PersonInfo(r[0], r[1], r[2]) for r in rows]

    def stream_embeddings(self, model: FaceModelInfo, batch: int = 10_000) -> Iterator[EmbeddingBatch]:
        with self.engine.connect() as conn:
            res = conn.execution_options(stream_results=True).execute(text("""
                SELECT id, person_id, embedding FROM face_embeddings
                WHERE deleted_at IS NULL AND model_version = :mv AND dim = :dim"""),
                {"mv": model.version, "dim": model.dim})
            while rows := res.fetchmany(batch):
                yield EmbeddingBatch(
                    ids=np.array([r[0] for r in rows], dtype=np.int64),
                    person_ids=[r[1] for r in rows],
                    vectors=np.vstack([np.frombuffer(bytes(r[2]), dtype="<f4") for r in rows]))

    @contextmanager
    def lock(self):
        with self.engine.connect() as conn:                    # lock lives on THIS connection
            got = bool(conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": self.lock_key}).scalar())
            try:
                yield got
            finally:
                if got:
                    conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": self.lock_key})
                conn.commit()