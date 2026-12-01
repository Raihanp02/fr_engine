
from fr_engine.ml.model_resolver import build_detector, build_embedder
from fr_engine.index.image_source import ImageSource
from fr_engine.index.store.protocol import EmbeddingStore
from fr_engine.index.manager import StoreIndexManager
from fr_engine.index.item_embedder import ItemEmbedder
from fr_engine.index.syncer import Syncer
from fr_engine.domain import FaceModelInfo

from fr_engine.services.recognition_pipeline import RecognitionPipeline

def build_pipeline(detector_name: str, embedder_name: str, image_source: ImageSource, store: EmbeddingStore):
    
    detector = build_detector(detector_name)
    embedder = build_embedder(embedder_name)

    itemembedder = ItemEmbedder(image_source, embedder, detector)
    syncer = Syncer(image_source, store, itemembedder)
    manager = StoreIndexManager(store, FaceModelInfo(embedder.model_version, embedder.dim), syncer=syncer)
    manager.start()

    pipeline = RecognitionPipeline(detector, embedder, manager._snap, threshold=0.5)

    return pipeline

