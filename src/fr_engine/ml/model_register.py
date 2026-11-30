"""Model registry + resolver.

REGISTRY maps a short name ("w600k_r50") to a ModelSpec (family, filename, url, checksum).
resolve_model() turns a name OR a file path into a real local file, downloading
into the cache first if needed. Model classes never download anything themselves.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from src.fr_engine.errors import ModelNotFoundError

log = logging.getLogger(__name__)
DEFAULT_CACHE = Path.home() / ".cache" / "facerec" / "models"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    kind: str                    # "detector" | "embedder"
    family: str                  # which class runs it: "scrfd", "arcface", ...
    filename: str
    url: str | None = None       # None = no download, file must already be in the cache
    sha256: str | None = None    # strongly recommended once you have a URL


REGISTRY: dict[str, ModelSpec] = {}


def register(spec: ModelSpec, *, replace: bool = False) -> ModelSpec:
    if spec.name in REGISTRY and not replace:
        raise ValueError(f"model '{spec.name}' already registered")
    REGISTRY[spec.name] = spec
    return spec


# TODO: fill in url= and sha256= for each (host the files on GitHub Releases / HF).
# Until then, put the .onnx files in the cache dir, or pass a file path instead of a name.
register(ModelSpec("scrfd_500m", "detector", "scrfd", "scrfd_500m_bnkps_shape320x320.onnx", "https://github.com/Raihanp02/fr_engine/releases/download/v1.0.0/scrfd_500m_bnkps_shape320x320.onnx", "dcd607eb90048da446655114c76118bf1ec894579007a3207a71338136a7e67a"))
register(ModelSpec("mobilefacenet", "embedder", "arcface", "mobilefacenet.onnx", "https://github.com/Raihanp02/fr_engine/releases/download/v1.0.0/mobilefacenet.onnx", "a6b3024261c35f31dc1706917aaddfde43b8465005be85398564a7381604ae8c"))
register(ModelSpec("w600k_r50", "embedder", "arcface", "w600k_r50.onnx", "https://github.com/Raihanp02/fr_engine/releases/download/v1.0.0/w600k_r50.onnx", "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"))


def _looks_like_path(ref) -> bool:
    s = str(ref)
    return isinstance(ref, Path) or s.endswith(".onnx") or "/" in s or "\\" in s


def find_spec(ref, kind: str) -> ModelSpec | None:
    """Spec for a registered name, or None for a file path / unknown name."""
    if _looks_like_path(ref):
        return None
    spec = REGISTRY.get(str(ref))
    if spec is not None and spec.kind != kind:
        raise ValueError(f"'{ref}' is a {spec.kind} model, expected a {kind}")
    return spec


def resolve_model(ref: str | Path, kind: str, cache_dir: str | Path | None = None,
                  *, download: bool = True) -> Path:
    """ref = path to a .onnx file, OR a registered model name. Returns a local file path."""
    if _looks_like_path(ref):
        p = Path(ref).expanduser()
        if not p.is_file():
            raise ModelNotFoundError(f"{kind} model file not found: {p}")
        return p

    spec = find_spec(ref, kind)
    if spec is None:
        known = ", ".join(sorted(n for n, s in REGISTRY.items() if s.kind == kind))
        raise ValueError(f"unknown {kind} '{ref}'. Registered: {known}. Or pass a .onnx path.")

    root = Path(cache_dir).expanduser() if cache_dir else DEFAULT_CACHE
    target = root / spec.filename
    if target.is_file() and _verify(target, spec):
        return target
    if not download:
        raise ModelNotFoundError(f"{spec.name} not found at {target} (auto_download is off)")
    if spec.url is None:
        raise ModelNotFoundError(
            f"{spec.name} has no download URL registered. "
            f"Put the file at {target} or pass its path directly.")
    _download(spec, target)
    return target


def _verify(path: Path, spec: ModelSpec) -> bool:
    if spec.sha256 is None:
        return True
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    ok = h.hexdigest() == spec.sha256
    if not ok:
        log.warning("checksum mismatch for %s", path)
    return ok


def _download(spec: ModelSpec, target: Path, attempts: int = 3) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for i in range(1, attempts + 1):
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")   # same dir -> atomic rename
        tmp_path = Path(tmp)
        try:
            log.info("downloading %s -> %s (attempt %d)", spec.name, target, i)
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(spec.url, timeout=60) as r:
                shutil.copyfileobj(r, out)
            if not _verify(tmp_path, spec):
                raise RuntimeError("checksum mismatch after download")
            os.chmod(tmp_path, 0o644)
            tmp_path.replace(target)
            return
        except Exception as e:                      # noqa: BLE001
            last = e
            log.warning("download of %s failed: %s", spec.name, e)
            if i < attempts:
                time.sleep(0.5 * i)
        finally:
            tmp_path.unlink(missing_ok=True)
    raise ModelNotFoundError(f"could not download {spec.name} from {spec.url}") from last