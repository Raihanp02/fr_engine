class EnrollmentService:
    def __init__(self, detector, embedder, repo, index_mgr, session_factory, model_version):
        ...

    def enroll(self, person_id, images):
        vecs = []
        for img in images:
            face = self.detector.detect_single(img)       # raises if 0 or >1 faces
            self.detector.check_quality(face)
            vecs.append(self.embedder.embed(face))

        for v in vecs:                                    # duplicate check via snapshot
            owner, score = self.index_mgr.snapshot.search(v, threshold=0.6)
            if owner is not None and owner != person_id:
                raise DuplicateIdentity(owner, score)

        with session_scope(self.session_factory) as s:    # one transaction
            for v in vecs:
                self.repo.add_embedding(s, person_id, v, self.model_version)
        # commit fires the DB trigger; the manager picks it up within poll_s


class RecognitionService:
    def __init__(self, embedder, index_mgr): ...

    def identify(self, face_crop):
        vec = self.embedder.embed(face_crop)
        return self.index_mgr.snapshot.search(vec)        # no DB involved