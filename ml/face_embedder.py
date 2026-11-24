import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
import requests
import gdown
from typing import Tuple, Protocol

class FaceEmbedder(Protocol):
    dim: int
    model_version: str

    def get_face_embedding(self, face: np.ndarray) -> np.ndarray: ...
    def get_face_embeddings(self, faces: list[np.ndarray]) -> np.ndarray: ...

class FaceEmbeddingInception:
    BASE_DIR = Path(__file__).resolve().parents[5]
    def __init__(self, embed_model_path = str(BASE_DIR / ".models" / "inception_resnet_v1.onnx")):
        self.face_embed_model = ort.InferenceSession(embed_model_path)

    def get_face_embedding(self, frame):
        blob = self.preprocess_face(frame)
        results = self.face_embed_model.run(None, {"input":blob})

        return results[0][0]
    
    def preprocess_face(self, face):
        blob = cv2.dnn.blobFromImage(
            image=face,
            scalefactor=1.0/255,
            size = (300,300),  # normalize 0-1
            mean=(131.0912/255, 103.8827/255, 91.4953/255),# target size
            swapRB=True,           # RGB <-> BGR, not needed for grayscale
            crop=False
        )
        return blob
    
class FaceEmbeddingArcFace:
    BASE_DIR = Path(__file__).resolve().parents[5]
    GDRIVE_IDS = {
        "w600k_r50.onnx": "1z6vNMivXh-rciF8ufyeXIZPllEcG5saT",
        "mobilefacenet.onnx": "1VPtElVGbEQrSgox_HAeXHUbqOsLMXtJ6",
    }

    def __init__(self, embed_model_path=None, providers=None):
        path = Path(embed_model_path or self.BASE_DIR / ".models" / "mobilefacenet.onnx")
        if not path.exists():
            gid = self.GDRIVE_IDS.get(path.name)
            if gid is None:
                raise FileNotFoundError(f"Embedding model not found: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            download_from_gdrive(gid, str(path))

        self.session = ort.InferenceSession(
            str(path), providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.model_version = f"arcface_{path.stem}"

        # read dim from the model itself
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        self.dim = int(self.session.run(None, {self.input_name: dummy})[0].shape[-1])

    @staticmethod
    def _blob(faces):
        return cv2.dnn.blobFromImages(
            faces, scalefactor=1 / 127.5, size=(112, 112),
            mean=(127.5, 127.5, 127.5), swapRB=True, crop=False).astype(np.float32)

    def get_face_embeddings(self, faces: list[np.ndarray]) -> np.ndarray:
        """faces: aligned 112x112 BGR crops -> [N, dim] L2-normalized."""
        out = self.session.run(None, {self.input_name: self._blob(faces)})[0]
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out.astype(np.float32)

    def get_face_embedding(self, face: np.ndarray) -> np.ndarray:
        return self.get_face_embeddings([face])[0]
    
def download_from_gdrive(file_id, output_path):
    """download from google drive"""
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, output_path, quiet=False)