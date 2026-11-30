"""Where embeddings are kept. The Syncer writes to a store; the StoreIndexManager reads from it.

  NpzStore       : in memory + one .npz file (dev, single process, no database)
  PostgresStore  : see pg_store.py (production, many readers)

Adding a backend (Redis, SQLite, ...) = one class implementing EmbeddingStore.
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from src.fr_engine.domain import EmbeddingBatch, FaceModelInfo, PersonInfo
from src.fr_engine.index.store.schema import NewFace

log = logging.getLogger(__name__)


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


