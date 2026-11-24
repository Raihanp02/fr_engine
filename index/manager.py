import logging, threading
from pathlib import Path
import numpy as np
import cv2
from typing import Protocol

from domain import EmbeddingBatch, PersonInfo, FaceModelInfo
from index.snapshot import IndexSnapshot
from ml.face_embedder import FaceEmbedder
from repositories.postgres import FaceRepository
from ml.face_detector import FaceDetector
from ml.alignment import align_face_from_landmarks, convert_landmark

log = logging.getLogger(__name__)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class SnapshotManager(Protocol):
    @property
    def snapshot(self) -> IndexSnapshot: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...

class PGIndexManager:
    def __init__(self, repo: FaceRepository, model: FaceModelInfo, poll_s=5):
        self.repo, self.model, self.poll_s = repo, model, poll_s
        self._snap = IndexSnapshot(model.dim)
        self._stop = threading.Event()

    @property
    def snapshot(self) -> IndexSnapshot:
        return self._snap                    # services grab this reference per call

    def reload(self):
        v = self.repo.current_version()      # read before build
        snap = IndexSnapshot(self.model.dim, version=v)
        snap.person_names = self.repo.person_names()
        for batch in self.repo.stream_embeddings(self.model):
            snap.add(batch)
        self._snap = snap                  # atomic swap

    def start(self):
        self.reload()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()
    
    def _loop(self):
        while not self._stop.wait(self.poll_s):
            try:
                if self.repo.current_version() != self._snap.version:
                    self.reload()
            except Exception:
                log.exception("reload failed, keeping old snapshot")


class FolderIndexManager:
    def __init__(self, folder_path, embedder: FaceEmbedder, detector: FaceDetector, poll_s=2.0, cache_name=".embed_cache.npz"):
        self.folder_path = Path(folder_path)
        self.cache_path = self.folder_path / cache_name
        self.embedder = embedder
        self.detector = detector
        self.dim = embedder.dim
        self.poll_s = poll_s
        self._snap = IndexSnapshot(self.dim)
        self._fingerprint: tuple = ()
        self._stop = threading.Event()
        self.person_names: dict[int, str] = {}      # person_id -> folder name

    @property
    def snapshot(self) -> IndexSnapshot:
        return self._snap

    # ---------- scanning ----------
    def _scan(self) -> list[tuple[str, Path]]:
        items = []
        for d in sorted(p for p in self.folder_path.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    items.append((d.name, f))
        return items

    @staticmethod
    def _sig(path: Path) -> str:
        st = path.stat()
        return f"{st.st_mtime_ns}:{st.st_size}"

    # ---------- cache ----------
    def _load_cache(self) -> dict[str, tuple[str, np.ndarray]]:
        if not self.cache_path.exists():
            return {}
        try:
            z = np.load(self.cache_path, allow_pickle=False)
            if str(z["model"]) != self.embedder.model_version:
                return {}
            return {p: (s, v) for p, s, v in zip(z["paths"], z["sigs"], z["vecs"])}
        except Exception:
            log.warning("cache unreadable, rebuilding")
            return {}

    def _save_cache(self, cache: dict[str, tuple[str, np.ndarray]]):
        if not cache:
            return
        paths = np.array(list(cache.keys()))
        sigs = np.array([v[0] for v in cache.values()])
        vecs = np.vstack([v[1] for v in cache.values()]).astype(np.float32)
        np.savez(self.cache_path, paths=paths, sigs=sigs, vecs=vecs,
                 model=np.array(self.embedder.model_version))

    # ---------- build ----------
    def embed_path(self, path):
        img = cv2.imread(str(path))
        if img is None:
            return None
        face = self.detector.detect_single(img).faces        # list of (5, 2) landmark arrays
        if len(face) != 1:
            return None

        aligned = align_face_from_landmarks(img, convert_landmark(face[0].landmarks))
        return self.embedder.get_face_embedding(aligned)

    def reload(self):
        items = self._scan()
        fingerprint = tuple((str(p), self._sig(p)) for _, p in items)

        cache = self._load_cache()
        new_cache: dict[str, tuple[str, np.ndarray]] = {}
        person_ids: dict[str, int] = {}
        ids, pids, vecs, names = [], [], [], {}
        skipped = 0

        for name, path in items:
            key, sig = str(path), self._sig(path)
            hit = cache.get(key)
            if hit and hit[0] == sig:
                vec = hit[1]
            else:
                vec = self.embedder.embed_path(path)
                if vec is None:
                    skipped += 1
                    log.warning("no single face in %s, skipped", path)
                    continue
            new_cache[key] = (sig, vec)

            pid = person_ids.setdefault(name, len(person_ids) + 1)
            names[pid] = name
            ids.append(len(ids) + 1)                  # FAISS int64 id
            pids.append(pid)
            vecs.append(vec)

        snap = IndexSnapshot(self.dim, version=hash(fingerprint))
        snap.set_persons([PersonInfo(id=pid, name=n) for pid, n in names.items()])
        if vecs:
            snap.add(EmbeddingBatch(
                ids=np.array(ids, dtype=np.int64),
                person_ids=pids,
                vectors=np.vstack(vecs).astype(np.float32),
            ))

        self._save_cache(new_cache)
        self.person_names = names
        self._fingerprint = fingerprint
        self._snap = snap                             # atomic swap
        log.info("indexed %d faces, %d people, %d skipped", len(ids), len(names), skipped)

    # ---------- watching ----------
    def _current_fingerprint(self) -> tuple:
        return tuple((str(p), self._sig(p)) for _, p in self._scan())

    def _loop(self):
        while not self._stop.wait(self.poll_s):
            try:
                if self._current_fingerprint() != self._fingerprint:
                    self.reload()
            except Exception:
                log.exception("folder reload failed, keeping old snapshot")

    def start(self, watch=True):
        self.reload()
        if watch:
            threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()