from fr_engine.domain import EmbeddingBatch, Match, PersonInfo
import faiss
import numpy as np

class IndexSnapshot:
    def __init__(self, dim=512, version=-1):
        self.dim = dim
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self.id_to_person: dict[int, int] = {}
        self.persons: dict[int, PersonInfo] = {}      # person_id -> PersonInfo (has the name)
        self.version = version

    def set_persons(self, persons: list[PersonInfo]):
        self.persons = {p.id: p for p in persons}

    def add(self, batch: EmbeddingBatch):
        vecs = np.array(batch.vectors, dtype=np.float32, order="C", copy=True)
        ids = np.asarray(batch.ids, dtype=np.int64)

        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"expected (N, {self.dim}), got {vecs.shape}")
        if not (len(ids) == len(vecs) == len(batch.person_ids)):
            raise ValueError("ids, person_ids, vectors length mismatch")
        if len(ids) == 0:
            return

        faiss.normalize_L2(vecs)
        self.index.add_with_ids(vecs, ids)
        self.id_to_person.update(zip(ids.tolist(), batch.person_ids))

    def search(self, query, k=5, threshold=0.5) -> Match:
        q = np.array(query, dtype=np.float32, copy=True).reshape(1, -1)
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, k)
        eid, score = int(ids[0][0]), float(scores[0][0])
        if eid == -1 or score < threshold:
            return Match(None, score)
        pid = self.id_to_person[eid]
        return Match(pid, score, eid, person=self.persons.get(pid))

    @property
    def size(self) -> int:
        return int(self.index.ntotal)   