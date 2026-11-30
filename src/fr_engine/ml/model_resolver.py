"""name/path -> model object.

models.py answers "where is the file?". This file answers "which class runs it?".
A model's `family` (set in its ModelSpec) picks the class. Add a new model family
with register_family(); no builder code changes.
"""
from __future__ import annotations

from pathlib import Path

from .face_detector import FaceDetectionService
from .face_embedder import FaceEmbeddingArcFace
from .model_register import find_spec, resolve_model

FAMILIES: dict[str, dict[str, type]] = {
    "detector": {"scrfd": FaceDetectionService},
    "embedder": {"arcface": FaceEmbeddingArcFace},
}
DEFAULT_FAMILY = {"detector": "scrfd", "embedder": "arcface"}   # used when you pass a raw file path


def register_family(kind: str, name: str, cls: type, *, replace: bool = False) -> None:
    if name in FAMILIES[kind] and not replace:
        raise ValueError(f"{kind} family '{name}' already registered")
    FAMILIES[kind][name] = cls


def _build(kind: str, ref, *, family, cache_dir, auto_download, providers, kwargs):
    path = resolve_model(ref, kind, cache_dir, download=auto_download)   # name/path -> real file
    spec = find_spec(ref, kind)
    fam = family or (spec.family if spec else DEFAULT_FAMILY[kind])
    cls = FAMILIES[kind].get(fam)
    if cls is None:
        raise ValueError(f"unknown {kind} family '{fam}'. Available: {', '.join(sorted(FAMILIES[kind]))}")
    if providers is not None:
        kwargs["providers"] = providers
    return cls(path, **kwargs)


def build_detector(ref: str | Path, *, family: str | None = None, cache_dir=None,
                   auto_download: bool = True, providers=None, **kwargs):
    return _build("detector", ref, family=family, cache_dir=cache_dir,
                  auto_download=auto_download, providers=providers, kwargs=kwargs)


def build_embedder(ref: str | Path, *, family: str | None = None, cache_dir=None,
                   auto_download: bool = True, providers=None, **kwargs):
    return _build("embedder", ref, family=family, cache_dir=cache_dir,
                  auto_download=auto_download, providers=providers, kwargs=kwargs)