# FR Engine

A small, composable face-recognition engine: **detect → align → embed → search**.

- **Models** run on ONNX Runtime (SCRFD detector + ArcFace embedders).
- **Index** is built and kept in sync from an image source (local folder or S3) into an embedding store (`.npz` or Postgres), then served from an in-memory FAISS snapshot.
- **Pipeline builder** wires detector, embedder, source, store and index manager into one `RecognitionPipeline` you can feed frames to.

The design is interface-first: `ImageSource` and `EmbeddingStore` are protocols, so a new backend is a single adapter class.

---

## Requirements

- Python `>= 3.11`
- [uv](https://docs.astral.sh/uv/) (recommended)
- One of:
  - `uv sync --extra cpu` — CPU inference (`onnxruntime`)
  - `uv sync --extra gpu` — GPU inference (`onnxruntime-gpu`)
  - `uv sync --extra postgres` — Postgres store support (`sqlalchemy`, `psycopg`)

Model files are downloaded automatically into `.models/` on first use (with SHA-256 verification).

---

## Quick start

```
uv run python -m fr_engine.main
```

This opens the default webcam, runs the recognition pipeline on each frame, draws boxes + labels, and exits on `q`.

`main.py` is intentionally small:

```python
from fr_engine.services.pipeline_builder import build_pipeline
from fr_engine.index.image_source import LocalFolderSource
from fr_engine.index.store.npzstore import NpzStore

source = LocalFolderSource("data/images")
store = NpzStore("data/images/index.npz")
pipeline = build_pipeline("scrfd_500m", "mobilefacenet", source, store)

faces = pipeline.process(frame)   # list[RecognizedFace]
```

---

## Data layout

Images are grouped by person, one folder per identity:

```
data/images/
├── person1/
│   └── .jpeg
├── person2/
│   └── .jpg
└── index.npz          # generated embedding store
```

- The **first path segment is the label** (`person1`, `person2`).
- Supported extensions: `.jpg .jpeg .png .bmp .webp`.
- Nested folders and hidden files are ignored.

---

## Pipeline builder

`build_pipeline(detector_name, embedder_name, image_source, store)` composes everything and returns a ready-to-use pipeline:

```python
from fr_engine.services.pipeline_builder import build_pipeline

pipeline = build_pipeline(
    "scrfd_500m",      # registered detector name or a .onnx path
    "mobilefacenet",   # registered embedder name or a .onnx path
    source,            # any ImageSource
    store,             # any EmbeddingStore
)
```

What it does internally:

1. Resolves and builds the detector and embedder (`build_detector` / `build_embedder`).
2. Creates an `ItemEmbedder`, a `Syncer`, and a `StoreIndexManager`.
3. Starts the manager (background sync + reload threads).
4. Returns a `RecognitionPipeline` bound to the manager's live snapshot.

### Running inference

```python
recognized = pipeline.process(frame)

for face in recognized:
    print(face.name, face.match.score, face.match.matched)
```

`RecognizedFace` exposes:

- `detection` — box `[x1, y1, x2, y2]`, 5 landmarks, detection score
- `match` — `person_id`, `score`, `embedding_id`, `person`, plus `matched` / `name`
- `name` — matched person name, or `"unknown"`

Draw the result with:

```python
from fr_engine.services.drawer import draw_bbox

for face in recognized:
    draw_bbox(frame, face)
```

### Building a pipeline manually

Use this when you need to control sync timing, polling, or the threshold:

```python
from fr_engine.domain import FaceModelInfo
from fr_engine.ml.model_resolver import build_detector, build_embedder
from fr_engine.index.image_source import LocalFolderSource
from fr_engine.index.store.npzstore import NpzStore
from fr_engine.index.item_embedder import ItemEmbedder
from fr_engine.index.syncer import Syncer
from fr_engine.index.manager import StoreIndexManager
from fr_engine.services.recognition_pipeline import RecognitionPipeline

detector = build_detector("scrfd_500m")
embedder = build_embedder("mobilefacenet")

source = LocalFolderSource("data/images")
store = NpzStore("data/images/index.npz")

items = ItemEmbedder(source, embedder, detector)
syncer = Syncer(source, store, items)
manager = StoreIndexManager(
    store,
    FaceModelInfo(embedder.model_version, embedder.dim),
    syncer=syncer,
)

manager.start(wait_for_sync=True)          # block until the first sync finishes
pipeline = RecognitionPipeline(detector, embedder, manager.snapshot, threshold=0.5)
```

Call `manager.stop()` on shutdown.

### Registered models

| Name           | Kind     | Notes                          |
| -------------- | -------- | ------------------------------ |
| `scrfd_500m`   | detector | 320×320 SCRFD                  |
| `mobilefacenet`| embedder | small/fast ArcFace embedder    |
| `w600k_r50`    | embedder | larger, higher-quality ArcFace |

You can also pass a direct `.onnx` file path instead of a registered name. Register new models in `ml/model_register.py` and new model families in `ml/model_resolver.py`.

---

## Index

The index subsystem keeps a FAISS snapshot in memory and keeps an embedding store in sync with an image source.

```
ImageSource ──► Syncer ──► EmbeddingStore ──► StoreIndexManager ──► IndexSnapshot
   (list/read)   (diff)     (persist)          (reload on change)      (FAISS)
```

### 1. Image source

Where images come from. Implement the `ImageSource` protocol for a new backend.

```python
from fr_engine.index.image_source import LocalFolderSource, S3Source

source = LocalFolderSource("data/images")
# or
source = S3Source("my-bucket", prefix="faces")
```

Protocol methods: `list()`, `read(item)`, `content_id(item)`, `default_cache_path()`, plus `default_poll_s`.

### 2. Embedding store

Where vectors are persisted. Both stores implement `EmbeddingStore` (`known`, `apply`, `flush`, `version`, `list_persons`, `stream_embeddings`, `lock`).

**NpzStore** — single process, no database (good for dev/scripts):

```python
from fr_engine.index.store.npzstore import NpzStore

store = NpzStore("data/images/index.npz")
```

**PostgresStore** — production, many readers, advisory-lock single writer:

```python
from sqlalchemy import create_engine
from fr_engine.index.store.postgrestore import PostgresStore

engine = create_engine("postgresql+psycopg://user:pass@host/db")
store = PostgresStore(engine)
store.create_schema()   # idempotent
```

> `NpzStore` is a cache bound to one model version: switching embedders drops stored vectors.

### 3. Item embedder

Turns one image into one face vector: read → decode → detect exactly one face → align → embed. It memoizes failures so bad images are not retried every sync.

```python
from fr_engine.index.item_embedder import ItemEmbedder

items = ItemEmbedder(source, embedder, detector)
```

### 4. Syncer

Makes the store mirror the source. Only new/changed images are embedded; deleted/changed images are removed. A safety guard refuses mass deletion (e.g. an unmounted folder).

```python
from fr_engine.index.syncer import Syncer

syncer = Syncer(source, store, items)
stats = syncer.sync()   # SyncStats(added, removed, unchanged, failed, skipped)
```

### 5. Store index manager

Keeps the FAISS snapshot in step with the store, and (with a syncer) the store in step with the source. It runs background threads: one syncs, one reloads when the store version changes.

```python
from fr_engine.domain import FaceModelInfo
from fr_engine.index.manager import StoreIndexManager

manager = StoreIndexManager(
    store,
    FaceModelInfo(embedder.model_version, embedder.dim),
    syncer=syncer,
    poll_s=2.0,            # how often to check the store version
    sync_every_s=None,     # defaults to source.default_poll_s
)
manager.start()            # serve current store, sync in background
# manager.start(wait_for_sync=True)  # block until first sync done
# manager.refresh()                  # sync once + reload, for scripts/CLI
# manager.snapshot                   # the live IndexSnapshot
# manager.stop()                     # join threads
```

Without a syncer it is a read-only serving manager — no source, detector or embedder required.

### 6. Index snapshot

In-memory FAISS `IndexIDMap2(IndexFlatIP)` with L2-normalized vectors.

```python
match = manager.snapshot.search(vector, k=5, threshold=0.5)
match.matched, match.name, match.score
```

---

## Repository structure

```
src/fr_engine/
├── main.py                     # webcam demo / entry point
├── domain.py                   # dataclasses: FaceModelInfo, Match, EmbeddingBatch, PersonInfo, ...
├── errors.py                   # FaceRecError, ModelNotFoundError, EnrollmentError
├── codec.py                    # float32 embedding <-> bytes
├── ml/
│   ├── face_detector.py        # SCRFD detector + decoder
│   ├── face_embedder.py        # ArcFace embedder
│   ├── alignment.py            # 5-point alignment + pose policies
│   ├── model_register.py       # model registry + download/resolve
│   └── model_resolver.py       # name/path -> model object
├── index/
│   ├── image_source.py         # LocalFolderSource, S3Source
│   ├── item_embedder.py        # image -> vector
│   ├── syncer.py               # source -> store diff/sync
│   ├── manager.py              # StoreIndexManager (sync + reload threads)
│   ├── snapshot.py             # FAISS IndexSnapshot
│   └── store/
│       ├── protocol.py         # EmbeddingStore protocol
│       ├── schema.py           # NewFace
│       ├── npzstore.py         # .npz store
│       └── postgrestore.py     # Postgres store
└── services/
    ├── pipeline_builder.py     # build_pipeline(...)
    ├── recognition_pipeline.py # detect -> align -> embed -> search
    └── drawer.py               # draw boxes/labels with OpenCV
```

---

## Notes and limits

- `build_pipeline` reads the manager's live snapshot through its private `_snap`; prefer `manager.snapshot` when building manually.
- `NpzStore` is single-process only. Use `PostgresStore` for multi-process/readers.
- Threshold is cosine similarity on normalized embeddings; tune `threshold` per embedder.
- `ItemEmbedder` rejects images with zero or multiple faces and writes a warning.
