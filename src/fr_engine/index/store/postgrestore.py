"""Postgres EmbeddingStore. Needs: pip install sqlalchemy 'psycopg[binary]'
Only this file knows SQL. Changes bump face_index_state.version through a trigger."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from sqlalchemy import text
import numpy as np

from src.fr_engine.domain import EmbeddingBatch, FaceModelInfo, PersonInfo
from src.fr_engine.index.store.schema import NewFace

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