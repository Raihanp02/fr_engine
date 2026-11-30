from __future__ import annotations

import logging
from dataclasses import dataclass

from src.fr_engine.index.item_embedder import ItemEmbedder
from src.fr_engine.index.image_source import ImageSource
from src.fr_engine.index.store.protocol import EmbeddingStore
from src.fr_engine.index.store.schema import NewFace

log = logging.getLogger(__name__)


@dataclass(slots=True)
class SyncStats:
    added: int = 0
    removed: int = 0
    unchanged: int = 0
    failed: int = 0           # images with no usable face (not added)
    skipped: bool = False     # another writer held the lock


class Syncer:
    """Makes `store` mirror `source`: embeds only new/changed images, removes deleted/changed ones.
    The same class works for any ImageSource and any EmbeddingStore."""

    def __init__(self, source: ImageSource, store: EmbeddingStore, items: ItemEmbedder, *,
                 delete_missing: bool = True, max_delete_frac: float = 0.2, chunk: int = 200):
        self.source, self.store, self.items = source, store, items
        self.delete_missing, self.max_delete_frac, self.chunk = delete_missing, max_delete_frac, chunk

    def sync(self) -> SyncStats:
        stats = SyncStats()
        with self.store.lock() as got:
            if not got:
                stats.skipped = True
                return stats
            self._run(stats)
        return stats

    def _run(self, stats: SyncStats) -> None:
        mv = self.items.model_version
        listed = self.source.list()
        content = {i.key: self.source.content_id(i) for i in listed}
        known = self.store.known(mv)

        todo = [i for i in listed if i.key not in known or known[i.key][1] != content[i.key]]
        remove_ids = [known[i.key][0] for i in todo if i.key in known]          # changed: replace old row
        gone = [rid for k, (rid, _) in known.items() if k not in content]
        if gone and self.delete_missing:
            if not listed or len(gone) > self.max_delete_frac * len(known):
                log.error("sync: refusing to delete %d of %d stored faces (source empty or unmounted?)",
                          len(gone), len(known))
            else:
                remove_ids += gone
        stats.unchanged = len(listed) - len(todo)

        pending: list[NewFace] = []
        for item in todo:
            vec = self.items.embed_item(item)
            if vec is None:
                stats.failed += 1
                continue
            pending.append(NewFace(item.person, item.key, content[item.key], vec))
            if len(pending) >= self.chunk:
                self._apply(mv, remove_ids, pending, stats)
                pending, remove_ids = [], []                                    # removals go with chunk 1
        if pending or remove_ids:
            self._apply(mv, remove_ids, pending, stats)

        self.store.flush()
        self.items.forget_except({i.key for i in listed})
        log.info("sync: +%d -%d =%d failed=%d", stats.added, stats.removed, stats.unchanged, stats.failed)

    def _apply(self, mv: str, remove_ids: list[int], pending: list[NewFace], stats: SyncStats) -> None:
        self.store.apply(mv, remove_ids, pending)
        stats.removed += len(remove_ids)
        stats.added += len(pending)