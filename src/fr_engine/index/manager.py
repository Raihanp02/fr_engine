from __future__ import annotations

import logging
import threading

from src.fr_engine.domain import FaceModelInfo
from src.fr_engine.index.snapshot import IndexSnapshot
from src.fr_engine.index.store.protocol import EmbeddingStore
from src.fr_engine.index.syncer import Syncer

log = logging.getLogger(__name__)


class StoreIndexManager:
    """Keeps an in-memory FAISS snapshot in step with ANY EmbeddingStore (NpzStore, PostgresStore, ...).
    Give it a Syncer and it also keeps the store in step with an ImageSource (folder, S3, ...).
    Without a syncer it is a read-only serving manager: no source, no detector, no embedder needed."""

    def __init__(self, store: EmbeddingStore, model: FaceModelInfo, *, syncer: Syncer | None = None,
                 poll_s: float = 2.0, sync_every_s: float | None = None, sync_retry_s: float = 30.0):
        if syncer is not None:
            if syncer.store is not store:
                raise ValueError("syncer writes to a different store than this manager reads from")
            items = syncer.items
            if items.model_version != model.version or items.dim != model.dim:
                raise ValueError(f"syncer writes {items.model_version}/{items.dim} but this manager loads "
                                 f"{model.version}/{model.dim}: build `model` from the same embedder")
        self.store, self.model, self.syncer = store, model, syncer
        self.poll_s, self.sync_retry_s = poll_s, sync_retry_s
        self.sync_every_s = sync_every_s if sync_every_s is not None else (
            syncer.source.default_poll_s if syncer else 0.0)
        self._snap = IndexSnapshot(model.dim)
        self._reload_lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def snapshot(self) -> IndexSnapshot:
        return self._snap

    def reload(self) -> None:
        with self._reload_lock:
            v = self.store.version()                     # read BEFORE building
            snap = IndexSnapshot(self.model.dim, version=v)
            snap.set_persons(self.store.list_persons())
            for batch in self.store.stream_embeddings(self.model):
                snap.add(batch)
            self._snap = snap                            # atomic swap
            log.info("loaded snapshot v%s: %d faces", v, snap.size)

    def refresh(self) -> None:
        """Sync once (if there is a syncer), then reload. Handy for scripts, CLIs and tests."""
        if self.syncer:
            self.syncer.sync()
        self.reload()

    def start(self, wait_for_sync: bool = False) -> None:
        """wait_for_sync=True: block until the first sync finished, so the snapshot is complete on return
        (use it for scripts/dev). Default: serve what the store already holds and sync in the background."""
        self._stop.clear()
        if self.syncer and wait_for_sync:
            self.syncer.sync()
        self.reload()
        self._spawn(self._reload_loop)
        if self.syncer:
            self._spawn(self._sync_loop)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)
        self._threads.clear()

    def _spawn(self, fn) -> None:
        t = threading.Thread(target=fn, daemon=True)
        t.start()
        self._threads.append(t)

    def _reload_loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            try:
                if self.store.version() != self._snap.version:
                    self.reload()
            except Exception:                            # noqa: BLE001
                log.exception("reload failed, keeping old snapshot")

    def _sync_loop(self) -> None:
        while True:
            wait = self.sync_every_s
            try:
                self.syncer.sync()
            except Exception:                            # noqa: BLE001
                log.exception("sync failed, retrying in %.0fs", self.sync_retry_s)
                wait = self.sync_retry_s
            if self._stop.wait(wait):
                return