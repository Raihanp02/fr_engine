from dataclasses import dataclass, field
import numpy as np

@dataclass(frozen=True, slots=True)
class FaceModelInfo:
    version: str
    dim: int
    is_active: bool

@dataclass(frozen=True, slots=True)
class Person:
    id: int
    name: str
    external_ref: str | None = None
    is_active: bool = True

@dataclass(frozen=True, slots=True)
class NewEmbedding:
    """Input to FaceRepository.add_embeddings."""
    person_id: int
    model_version: str
    vector: np.ndarray                 # float32 [dim]
    quality_score: float | None = None
    source_image: str | None = None

@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """One streamed chunk used to build a FAISS snapshot."""
    ids: np.ndarray                    # int64 [N]  -> FAISS ids
    person_ids: list[int]              # len N
    vectors: np.ndarray                # float32 [N, dim]

@dataclass(frozen=True, slots=True)
class PersonInfo:
    id: int
    name: str
    external_ref: str | None = None


@dataclass(frozen=True, slots=True)
class Match:
    person_id: int | None
    score: float
    embedding_id: int | None = None
    person: PersonInfo | None = None

    @property
    def matched(self) -> bool:
        return self.person_id is not None

    @property
    def name(self) -> str | None:
        return self.person.name if self.person else None

@dataclass(frozen=True, slots=True)
class QualityReport:
    ok: bool
    blur: float
    face_size_px: int
    yaw_deg: float
    reason: str | None = None

@dataclass(slots=True)
class EnrollmentResult:
    person_id: int
    embedding_ids: list[int] = field(default_factory=list)
    rejected: list[tuple[int, str]] = field(default_factory=list)   # (image index, reason)