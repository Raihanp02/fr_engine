
from src.fr_engine.ml.model_resolver import build_detector, build_embedder
from src.fr_engine.index.image_source import ImageSource
from src.fr_engine.index.store.protocol import EmbeddingStore
from src.fr_engine.index.manager import StoreIndexManager
from src.fr_engine.index.item_embedder import ItemEmbedder
from src.fr_engine.index.syncer import Syncer

from src.fr_engine.services.recognition_pipeline import RecognitionPipeline

def build_pipeline(detector_name: str, embedder_name: str, image_source: ImageSource, store: EmbeddingStore):
    
    detector = build_detector(detector_name)
    embedder = build_embedder(embedder_name)

    itemembedder = ItemEmbedder(image_source, embedder, detector)
    syncer = Syncer(image_source, store, itemembedder)
    manager = StoreIndexManager(store, embedder.model_info, syncer=syncer)
    pipeline = RecognitionPipeline(detector, embedder, manager)

    return pipeline

