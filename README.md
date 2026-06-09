# CalibForge

> A pipeline tool that automates the construction of representative calibration datasets for Post-Training Quantization (PTQ), solving the pain point of suboptimal random sampling with feature-space-aware selection.

PTQ calibration quality depends heavily on the representativeness of the calibration set. **CalibForge** automates the full workflow — from raw data ingestion to intelligent sample selection — so that every calibration dataset is compact, diverse, and ready to drop into your quantization pipeline.

---

## Key Features

- **Multi-modal support** — vision (via `timm`) and text (via HuggingFace `transformers`) in a single unified pipeline
- **Flexible data sources** — local file system or streaming from HuggingFace Hub, both without loading the full dataset into memory
- **Intelligent feature selection** — random sampling (baseline) or KMeans clustering that picks the sample geometrically closest to each cluster centroid for maximum representativeness
- **Lazy loading mode** — `LazyBuffer` stores only file paths / byte offsets in RAM and pulls physical samples from disk only after selection, preventing OOM on large-scale datasets
- **High-performance operators** — zero-copy image patch extraction via tensor `unfold`, and sliding-window token chunking with configurable overlap
- **Rich export ecosystem** — serializes samples and features into `.npz`, `.pt` / `.pth`, or `.safetensors`, with automatic format inference from the file extension
- **Grid-search automation** — `scripts/grid.py` sweeps model × sample-count × selector combinations hands-free

---

## Architecture Overview

```text
Raw Data (local / Hub)
        │
        ▼
  IterableDataset  ──  Operator Chain  ──▶  DataLoader
                                                  │
                                                  ▼
                                            Embedder (timm / transformers / custom)
                                                  │
                                                  ▼
                                             Buffer (memory / disk / lazy)
                                                  │
                                                  ▼
                                           Feature Selector (random / clustering)
                                                  │
                                                  ▼
                                       CalibrationDataset  ──▶  Serializer (.npz / .pt / .safetensors)
```

All components communicate through narrow abstract base classes (`BaseBuffer`, `BaseEmbedder`, `BaseSelector`, `BaseOperator`), making each layer independently replaceable.

---

## Installation

Requires **Python ≥ 3.12**. It is recommended to use [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repository
git clone <your-repo-url>
cd CalibForge

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

Core dependencies installed automatically: `torch`, `transformers`, `timm`, `datasets`, `scikit-learn`, `zarr`, `tqdm`, `pexpect`.

> **Optional:** Install `safetensors` if you intend to export in that format:
>
> ```bash
> pip install safetensors
> ```
>

---

## Quick Start

### Vision — local image folder

```bash
uv run python -m src.main \
  --modality vision \
  --data-source local \
  --data-path /path/to/images \
  --embedder-model resnet50 \
  --n-samples 512 \
  --selector clustering \
  --output ./outputs/calib_resnet50.npz
```

### Text — HuggingFace Hub dataset

```bash
uv run python -m src.main \
  --modality text \
  --data-source hub \
  --data-path wikitext \
  --column text \
  --embedder-model bert-base-uncased \
  --n-samples 256 \
  --selector random \
  --output ./outputs/calib_bert.pt
```

### Generate dummy test fixtures

```bash
uv run python scripts/gen_dummy_dataset.py
# Writes 500 solid-color JPEG images and 500 text files to outputs/dummy_datasets/
```

---

## CLI Reference

| Argument           | Required | Default  | Description                                             |
|:-------------------|:--------:|:--------:|:--------------------------------------------------------|
| `--data-source`    |    ✅    |    —     | `local` or `hub`                                        |
| `--modality`       |    ✅    |    —     | `text` or `vision`                                      |
| `--data-path`      |    ✅    |    —     | Local folder path **or** HuggingFace dataset name       |
| `--embedder-model` |    ✅    |    —     | Model name (e.g. `resnet50`, `bert-base-uncased`)       |
| `--output`         |    ✅    |    —     | Output file path (e.g. `./outputs/calib.npz`)           |
| `--column`         |          |  `text`  | Hub dataset column name (text modality only)            |
| `--selector`       |          | `random` | `random` or `clustering`                                |
| `--patch-size`     |          |  `None`  | Image patch size, e.g. `224,224` (vision modality only) |
| `--lazy`           |          | `False`  | Lazy mode — store file references instead of tensors    |
| `--output-format`  |          |  `auto`  | `auto`, `npy`, `pt`, `safetensors`                      |
| `--chunk-overlap`  |          |   `64`   | Overlapping tokens between consecutive windows          |
| `--chunk-size`     |          |  `512`   | Token window size for text chunking                     |
| `--batch-size`     |          |   `16`   | DataLoader batch size                                   |
| `--n-samples`      |          |  `128`   | Number of samples in the final calibration set          |
| `--num-workers`    |          |   `0`    | DataLoader worker threads                               |

When `--output-format auto` is used, the format is inferred from the file extension (`.npz`, `.pt`, `.safetensors`).

---

## Output Formats

All formats persist both `samples` (raw preprocessed tensors) and `features` (embedder output vectors) in a single file.

| Format           | Extension              | Description                                        | Load example                                                                  |
| ---------------- | ---------------------- | -------------------------------------------------- | ----------------------------------------------------------------------------- |
| **Safetensors**  | `.safetensors` / `.st` | Recommended — safe, fast, zero-copy tensor loading | `from safetensors.torch import load_file; d = load_file("calib.safetensors")` |
| **PyTorch**      | `.pt` / `.pth`         | Standard PyTorch dictionary payload                | `payload = torch.load("calib.pt"); payload["samples"], payload["features"]`   |
| **NumPy Zipped** | `.npz`                 | Un-pickled zip archive, no `allow_pickle` required | `data = np.load("calib.npz"); data["samples"], data["features"]`              |

*Note: Every export automatically generates a `.meta.txt` sidecar file recording modality, selector type, sample counts, and lazy-loading references.*

> **Lazy mode**: when `--lazy` is enabled, raw samples are not stored as tensors. Instead, file paths (vision) or byte offsets (text) are written to the `.meta.txt` side-car so that the original data can be retrieved on demand downstream.

---

## Project Structure

```text
CalibForge/
├── pyproject.toml
├── scripts/
│   ├── gen_dummy_dataset.py   # Generate synthetic test fixtures
│   └── grid.py                # Automated grid search over configurations
└── src/
    ├── main.py                # CLI entry point
    ├── buffers/               # In-memory, disk-backed, and lazy sample caches
    │   ├── base.py
    │   ├── text_buffer.py
    │   └── vision_buffer.py
    ├── data_sources/          # IterableDataset implementations + factory
    │   ├── factory.py         # DatasetFactory: routes (modality, lazy) → DataLoader + Buffer
    │   ├── hub.py             # HuggingFace Hub streaming dataset
    │   ├── custom.py          # Local file datasets (vision & text)
    │   └── lazy_custom.py     # Lazy variants that yield (sample, file_ref) tuples
    ├── embedders/             # Feature extraction backends
    │   ├── base.py            # BaseEmbedder ABC
    │   ├── hub.py             # VisionEmbedder (timm) + TextEmbedder (transformers)
    │   └── custom.py          # TorchScriptEmbedder + DynamicSourceEmbedder
    ├── feature_selectors/     # Sample selection strategies
    │   ├── base.py            # BaseSelector ABC
    │   ├── random.py          # RandomSelector
    │   └── clustering.py      # ClusteringSelector (KMeans nearest-centroid)
    ├── operators/             # Composable preprocessing operators
    │   ├── base.py            # BaseOperator ABC
    │   ├── image_ops.py       # DynamicImagePreprocessOp, ImagePatchExtractOp
    │   └── text_ops.py        # TokenizeOp, TokenWindowExtractOp
    ├── pipelines/
    │   └── pipeline.py        # CalibrationPipeline + CalibrationDataset
    └── utils/
        ├── io.py              # Serializers (Npz / Torch / Safetensors) + CalibrationDatasetIO facade
        └── types.py           # Modality enum
```

---

## Grid Search

`scripts/grid.py` automates running multiple pipeline configurations in sequence. Edit the variables at the top of the file to define your search space:

```python
models    = ["resnet50"]
data_paths = ["~/Datasets/imagenet-val/"]
samples   = [1000, 2500, 5000]
selectors = ["random", "clustering"]
formats   = ["npz"]
```

Then run:

```bash
uv run python scripts/grid.py
```

Outputs land in `./outputs/<dataset_name>/` with filenames encoding the configuration (e.g. `calib_m-resnet50_s-clustering_n-2500.npz`). Errors are captured to per-run `.log` files. The script handles `Ctrl+C` gracefully and cleans up child processes.

---

## Extending the Pipeline

Every major component is designed to be subclassed, not modified.

**Custom embedder:**

```python
from src.embedders.base import BaseEmbedder
from src.utils.types import Modality

class MyEmbedder(BaseEmbedder):
    def _load_model(self, model_path_or_name, **kwargs):
        ...  # return a nn.Module

    def embed(self, batch) -> torch.Tensor:
        ...  # return [B, D] tensor
```

**Custom selector:**

```python
from src.feature_selectors.base import BaseSelector

class MySelector(BaseSelector):
    def select(self, features: np.ndarray) -> list[int]:
        ...  # return sorted list of selected indices
```

**Custom operator:**

```python
from src.operators.base import BaseOperator

class MyOp(BaseOperator):
    def __call__(self, data):
        ...  # transform and return
```

Pass your custom instances directly to `CalibrationPipeline` — no registration required.

---

## Memory Management Notes

- `VisionDiskBuffer` (the default for non-lazy vision mode) streams image batches to a temporary Zarr `.zip` archive on disk, keeping GPU and CPU RAM free for the embedding forward pass.
- `get_features()` in `VisionBuffer` uses pre-allocated NumPy arrays rather than `np.concatenate`, capping peak memory at 1× the feature matrix size instead of 2×.
- The `_tensors_to_numpy` utility in `io.py` applies the same 1× trick when serializing the sample tensors.
- Lazy mode (`--lazy`) stores only file paths / byte offsets in memory; the original samples are re-read from disk only after the final selection indices are known.

---

## License

See `LICENSE` for details.
