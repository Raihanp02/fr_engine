import numpy as np

def encode_embedding(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype="<f4").tobytes()

def decode_embedding(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4", count=dim).copy()   # copy: frombuffer is read-only