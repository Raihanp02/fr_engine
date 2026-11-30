from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True, slots=True, eq=False)
class NewFace:
    person: str            # person label, e.g. the folder name
    key: str               # source key, e.g. "alice/1.jpg"
    content_id: str        # content hash / etag: how the syncer detects changes
    vector: np.ndarray     # float32 [dim]