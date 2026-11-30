from src.fr_engine.ml.face_detector import FaceDetector, FaceDetection
from src.fr_engine.ml.face_embedder import FaceEmbeddingArcFace
from src.fr_engine.domain import Match
from src.fr_engine.ml.alignment import align_face, convert_landmark, LIVE_POLICY

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True, slots=True)
class RecognizedFace:
    detection: FaceDetection      # box, landmarks, det score
    match: Match                  # person, score

    @property
    def name(self) -> str:
        return self.match.name or "unknown"

class RecognitionPipeline:
    def __init__(self, detector: FaceDetector,
                 embedder: FaceEmbeddingArcFace,
                 index_manager,
                 threshold: float = 0.45):
        self.detector, self.embedder = detector, embedder
        self.index, self.threshold = index_manager, threshold

    def process(self, frame: np.ndarray) -> list[RecognizedFace]:
        # 1. detect
        dets = self.detector.detect([frame])[0]

        # 2. align on the FULL frame; keep faces and crops in step
        faces, aligned = [], []
        failed_results = []
    
        for face in dets.faces:
            crop = align_face(face.crop(frame), convert_landmark(face.landmarks,  face.box), LIVE_POLICY)
            if crop.image is None:
                failed_results.append(RecognizedFace(detection=face, match=Match(None, 0.0)))
                continue
            faces.append(face)
            aligned.append(crop.image)

        if not aligned:
            return []

        # 3. embed all faces in one batch
        embs = self.embedder.get_face_embeddings(aligned)

        # 4. search against one snapshot reference
        snap = self.index.snapshot
        return failed_results + [
            RecognizedFace(detection=f, match=snap.search(e, threshold=self.threshold))
            for f, e in zip(faces, embs)
        ]