"""Where face images come from. The manager and syncer only talk to the ImageSource interface,
so adding a backend (GCS, Azure, SFTP...) means writing one small adapter class, nothing else."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True, slots=True)
class SourceItem:
    person: str      # label = first path segment ("alice")
    key: str         # stable id inside the source, relative + posix ("alice/1.jpg")
    sig: str         # cheap change token: differs whenever the image changed


class ImageSource(Protocol):
    default_poll_s: float                             # how often it is sensible to re-list

    def list(self) -> list[SourceItem]: ...           # cheap: metadata only, never image bytes
    def read(self, item: SourceItem) -> bytes: ...    # raw encoded image (jpg/png bytes)
    def content_id(self, item: SourceItem) -> str: ...  # stable content hash (stored in Postgres)
    def default_cache_path(self) -> Path: ...         # where it is safe to keep the embedding cache


def _split_key(rel: str) -> tuple[str, str] | None:
    """'alice/1.jpg' -> ('alice', 'alice/1.jpg'); anything else (nested, hidden, non-image) -> None."""
    parts = rel.split("/")
    if len(parts) != 2 or any(not p or p.startswith(".") for p in parts):
        return None
    if Path(parts[1]).suffix.lower() not in IMG_EXT:
        return None
    return parts[0], rel


class LocalFolderSource:
    """root/<person>/<image>"""
    default_poll_s = 2.0

    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"face folder not found: {self.root}")
        self._hashes: dict[str, tuple[str, str]] = {}      # key -> (sig, sha256)

    def list(self) -> list[SourceItem]:
        items = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() in IMG_EXT:
                    st = f.stat()
                    items.append(SourceItem(d.name, f.relative_to(self.root).as_posix(),
                                            f"{st.st_mtime_ns}:{st.st_size}"))
        return items

    def read(self, item: SourceItem) -> bytes:
        return (self.root / item.key).read_bytes()

    def content_id(self, item: SourceItem) -> str:
        hit = self._hashes.get(item.key)
        if hit and hit[0] == item.sig:                      # unchanged on disk: skip re-reading
            return hit[1]
        h = hashlib.sha256(self.read(item)).hexdigest()
        self._hashes[item.key] = (item.sig, h)
        return h

    def default_cache_path(self) -> Path:
        return self.root / ".embed_cache.npz"


class S3Source:
    """s3://bucket/<prefix>/<person>/<image>

    Pass your own boto3 client (recommended: you control credentials/region/endpoint, e.g. MinIO),
    or pass client_kwargs (aws_access_key_id=..., region_name=..., endpoint_url=...).
    Each list() is billed LIST requests (1000 keys per request), hence the slow default poll.
    """
    default_poll_s = 60.0

    def __init__(self, bucket: str, prefix: str = "", *, client=None, **client_kwargs):
        if client is None:
            try:
                import boto3
            except ImportError as e:
                raise ImportError("S3 source needs: pip install boto3") from e
            client = boto3.client("s3", **client_kwargs)
        self.client, self.bucket = client, bucket
        p = prefix.strip("/")
        self.prefix = p + "/" if p else ""

    def list(self) -> list[SourceItem]:
        items = []
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix)
        for page in pages:
            for obj in page.get("Contents", []):
                parsed = _split_key(obj["Key"][len(self.prefix):])
                if parsed is None:
                    continue
                person, rel = parsed
                etag = obj["ETag"].strip('"')
                items.append(SourceItem(person, rel, f"{etag}:{obj['Size']}"))
        return sorted(items, key=lambda i: i.key)

    def read(self, item: SourceItem) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=self.prefix + item.key)["Body"].read()

    def content_id(self, item: SourceItem) -> str:
        return item.sig                                      # etag+size changes iff the object changed

    def default_cache_path(self) -> Path:
        tag = hashlib.sha1(f"{self.bucket}/{self.prefix}".encode()).hexdigest()[:8]
        return Path.home() / ".cache" / "facerec" / "embeddings" / f"s3-{self.bucket}-{tag}.npz"