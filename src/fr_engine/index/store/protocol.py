from typing import Iterator, Protocol

from .schema import NewFace
from src.fr_engine.domain import EmbeddingBatch, FaceModelInfo, PersonInfo
from typing import ContextManager, Iterator, Protocol


class EmbeddingStore(Protocol):
    def known(self, model_version: str) -> dict[str, tuple[int, str]]: ...      # key -> (row id, content_id)
    def apply(self, model_version: str, remove_ids: list[int], add: list[NewFace]) -> None: ...  # atomic
    def flush(self) -> None: ...                                  # make applied changes durable (may be a no-op)
    def version(self) -> int: ...                                 # changes after every apply
    def list_persons(self) -> list[PersonInfo]: ...
    def stream_embeddings(self, model: FaceModelInfo, batch: int = 10_000) -> Iterator[EmbeddingBatch]: ...
    def lock(self) -> ContextManager[bool]: ...                   # single writer: yields False if someone else syncs