

from src.fr_engine.domain import NewEmbedding, EmbeddingBatch, FaceModelInfo, FaceModelInfo
from src.fr_engine.codec import encode_embedding, decode_embedding

class FaceRepository:
    def __init__(self, engine): self.engine = engine

    def add_embeddings(self, session, items: list[NewEmbedding]) -> list[int]:
        rows = [FaceEmbeddingORM(
                    person_id=i.person_id, model_version=i.model_version,
                    embedding=encode_embedding(i.vector), dim=i.vector.shape[0],
                    quality_score=i.quality_score, source_image=i.source_image)
                for i in items]
        session.add_all(rows)
        session.flush()                       # populates ids
        return [r.id for r in rows]

    def get_active_model(self, session) -> FaceModelInfo:
        m = session.query(FaceModelORM).filter_by(is_active=True).one()
        return FaceModelInfo(m.version, m.dim, m.is_active)

    def soft_delete_person(self, session, person_id: int) -> None:
        now = func.now()
        session.query(FaceEmbeddingORM).filter(
            FaceEmbeddingORM.person_id == person_id,
            FaceEmbeddingORM.deleted_at.is_(None)).update({"deleted_at": now})
        session.query(PersonORM).filter_by(id=person_id).update(
            {"deleted_at": now, "is_active": False})

    def person_names(self) -> dict[int, str]:
        with self.engine.connect() as c:
            rows = c.execute(text(
                "SELECT id, name FROM persons WHERE deleted_at IS NULL"))
            return {r[0]: r[1] for r in rows}

    def stream_embeddings(self, model: FaceModelInfo, batch=10_000):
        # raw SQL on purpose: skip ORM overhead for bulk loads
        with self.engine.connect().execution_options(stream_results=True) as c:
            res = c.execute(text("""
                SELECT id, person_id, embedding FROM face_embeddings
                WHERE deleted_at IS NULL AND model_version = :mv
            """), {"mv": model.version})
            while rows := res.fetchmany(batch):
                yield EmbeddingBatch(
                    ids=np.array([r[0] for r in rows], dtype=np.int64),
                    person_ids=[r[1] for r in rows],
                    vectors=np.vstack([decode_embedding(r[2], model.dim) for r in rows]),
                )