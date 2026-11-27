
from ml.face_detector import FaceDetectionService
from ml.face_embedder import FaceEmbeddingArcFace
from ml.model_resolver import build_detector, build_embedder
from index.snapshot import IndexSnapshot
from index.image_source import LocalFolderSource, ImageSource
from index.store import NpzStore, EmbeddingStore
from index.manager import StoreIndexManager
from index.item_embedder import ItemEmbedder
from index.syncer import Syncer

from dataclasses import dataclass

from services.recognition_pipeline import RecognitionPipeline

def build_pipeline(detector_name: str, embedder_name: str, image_source: ImageSource, store: EmbeddingStore):
    
    detector = build_detector(detector_name)
    embedder = build_embedder(embedder_name)

    itemembedder = ItemEmbedder(image_source, embedder, detector)
    syncer = Syncer(image_source, store, itemembedder)
    manager = StoreIndexManager(store, embedder.model_info, syncer=syncer)
    pipeline = RecognitionPipeline(detector, embedder, manager)

    return pipeline

