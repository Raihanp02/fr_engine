from datetime import datetime
from sqlalchemy import (BigInteger, Boolean, CheckConstraint, ForeignKey, Index,
                        Integer, LargeBinary, Real, Text, func, text)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

TSTZ = TIMESTAMP(timezone=True)

class Base(DeclarativeBase):
    pass

class FaceModelORM(Base):
    __tablename__ = "face_models"
    version: Mapped[str] = mapped_column(Text, primary_key=True)
    dim: Mapped[int] = mapped_column(Integer)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(TSTZ, server_default=func.now())

class PersonORM(Base):
    __tablename__ = "persons"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    external_ref: Mapped[str | None] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(TSTZ, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(TSTZ, server_default=func.now())
    deleted_at: Mapped[datetime | None] = mapped_column(TSTZ)

    embeddings: Mapped[list["FaceEmbeddingORM"]] = relationship(
        back_populates="person", passive_deletes=True)

class FaceEmbeddingORM(Base):
    __tablename__ = "face_embeddings"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    person_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("persons.id", ondelete="CASCADE"), index=True)
    model_version: Mapped[str] = mapped_column(Text, ForeignKey("face_models.version"))
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    dim: Mapped[int] = mapped_column(Integer)
    quality_score: Mapped[float | None] = mapped_column(Real)
    source_image: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TSTZ, server_default=func.now())
    deleted_at: Mapped[datetime | None] = mapped_column(TSTZ)

    person: Mapped[PersonORM] = relationship(back_populates="embeddings")

    __table_args__ = (
        CheckConstraint("octet_length(embedding) = dim * 4", name="embedding_size_matches_dim"),
        Index("face_embeddings_active_idx", "model_version",
              postgresql_where=text("deleted_at IS NULL")),
    )

class FaceIndexStateORM(Base):
    __tablename__ = "face_index_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, server_default=text("1"))
    version: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    __table_args__ = (CheckConstraint("id = 1", name="single_row"),)

class FaceAuditLogORM(Base):
    __tablename__ = "face_audit_log"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    person_id: Mapped[int | None] = mapped_column(BigInteger)
    action: Mapped[str] = mapped_column(Text)
    detail: Mapped[dict | None] = mapped_column(JSONB)
    actor: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TSTZ, server_default=func.now())