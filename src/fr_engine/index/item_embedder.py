from __future__ import annotations

import logging
import threading

import cv2
import numpy as np

from src.fr_engine.index.image_source import ImageSource, SourceItem
from src.fr_engine.ml.alignment import ENROLL_POLICY, align_face

log = logging.getLogger(__name__)


class ItemEmbedder:
    """One image item -> one face vector (read, decode, detect exactly one face, align, embed).

    Remembers images that FAILED (until the file changes) so bad images are not retried on every sync.
    keep_vectors=True also remembers successes: set it only when several syncers share this object
    and you want the second one to cost no model calls (it holds every vector in RAM).
    """

    def __init__(self, source: ImageSource, embedder, detector, policy=ENROLL_POLICY, *,
                 keep_vectors: bool = False):
        self.source, self.embedder, self.detector, self.policy = source, embedder, detector, policy
        self.keep_vectors = keep_vectors
        self._memo: dict[str, tuple[str, np.ndarray | None]] = {}   # key -> (sig, vec | None)
        self._memo_lock = threading.Lock()
        self._model_lock = threading.Lock()          # detector/embedder: one call at a time

    @property
    def dim(self) -> int:
        return self.embedder.dim

    @property
    def model_version(self) -> str:
        return self.embedder.model_version

    def forget_except(self, keys: set[str]) -> None:
        with self._memo_lock:
            self._memo = {k: v for k, v in self._memo.items() if k in keys}

    def embed_item(self, item: SourceItem) -> np.ndarray | None:
        """Vector for exactly one good face, else None. I/O errors propagate (retried next sync)."""
        with self._memo_lock:
            memo = self._memo.get(item.key)
        if memo and memo[0] == item.sig:
            return memo[1]

        vec = self._compute(item)
        if vec is None or self.keep_vectors:
            with self._memo_lock:
                self._memo[item.key] = (item.sig, vec)
        return vec

    def _compute(self, item: SourceItem) -> np.ndarray | None:
        data = self.source.read(item)                                # I/O outside the model lock
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            log.warning("cannot decode %s", item.key)
            return None
        with self._model_lock:
            faces = self.detector.detect_single(img).faces
            if len(faces) != 1:
                log.warning("expected 1 face in %s, got %d", item.key, len(faces))
                return None
            r = align_face(img, faces[0].landmarks, self.policy)     # full-frame landmarks, no crop
            if not r.ok:
                log.warning("alignment rejected %s: %s", item.key, r.reason)
                return None
            return self.embedder.get_face_embedding(r.image)