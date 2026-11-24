
from ml.face_detector import FaceDetectionService
from ml.face_embedder import FaceEmbeddingArcFace
from index.snapshot import IndexSnapshot
from index.manager import SnapshotManager, FolderIndexManager, PGIndexManager
from dataclasses import dataclass

from services.recognition_pipeline import RecognitionPipeline


def build_pipeline(index_backend, detector: str, embedder: str, folder_path: str, cache_name: str, threshold: float):
    
    detector = FaceDetectionService(detector)
    embedder = FaceEmbeddingArcFace(embedder)

    if index_backend == "folder":
        index = FolderIndexManager(folder_path, embedder, detector, cache_name=cache_name)

    else:
        engine = create_engine(settings.database_url, pool_pre_ping=True, pool_recycle=1800)
        repo = FaceRepository(engine)
        model = FaceModelInfo(embedder.model_version, embedder.dim, True)
        index = IndexManager(repo, model)
        enrollment = EnrollmentService(detector, embedder, repo, index, ...)

    pipeline = RecognitionPipeline(detector, embedder, index, threshold)
    return pipeline