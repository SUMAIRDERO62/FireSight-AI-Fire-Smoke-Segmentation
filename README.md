# FireSight AI

FireSight AI is an image-based fire and smoke segmentation project with two
model pipelines: a two-channel U-Net semantic segmenter and YOLO11-seg instance
segmentation. A FastAPI backend serves inference and result artifacts; a React,
TypeScript, and Vite frontend provides image upload and result visualization.
The interface is for local development and research, not a deployed service.

The project prioritizes genuine segmentation annotations, reproducible
experiments, explicit limitations, and honest reporting. Detection bounding
boxes are never used as segmentation masks.

## Project information

| Field | Details |
|---|---|
| Project | FireSight AI |
| Author | Sumair Ahmed Dero |
| Role | Project developer and researcher |
| Academic background | BS Artificial Intelligence |
| Institution | University of Sindh, Jamshoro |
| Category | Academic/research computer vision |
| Primary domain | Artificial intelligence and deep learning |
| Models | U-Net semantic segmentation; YOLO11-seg instance segmentation |
| Backend / frontend | FastAPI / React, TypeScript, Vite |

## Project objectives

- Explore fire and smoke recognition with semantic and instance segmentation.
- Preserve annotation type, provenance, licensing, and split boundaries.
- Compare U-Net and YOLO11-seg using genuine segmentation labels and
  task-appropriate metrics.
- Keep inference outputs distinct from ground-truth evaluation.
- Make local setup, API behavior, test results, and remaining limitations
  reproducible and explicit.

## Current status

| Area | Verified status |
|---|---|
| Backend and frontend integration | Local health, model listing, prediction, metadata, artifact endpoints, and UI workflow have been exercised. |
| Automated backend tests | 80 passed; one Starlette/httpx deprecation warning remains. |
| Frontend checks | Lint and production build passed. Vite reports a large-chunk advisory. |
| Continuous integration | Latest observed remote run failed collection because `torch` was missing. The worktree includes a CPU PyTorch/segmentation dependency fix; a new remote run is pending. |
| Model evaluation | A 20-image Phase 05 comparison report exists locally; a separate 16-image YOLO evaluation reports poor segmentation. See [dataset and evaluation evidence](docs/PHASE_05_DATASET_AND_EVALUATION.md). |
| Deployment | Not configured. Public deployment is a separate future phase. |

Local tests and inference do not establish production readiness or general
model quality. Checkpoint, dataset, and generated result files are local
artifacts excluded from Git.

## Repository map

- `app/backend/` — FastAPI application, model loading, inference, and result storage.
- `app/frontend/` — React/TypeScript/Vite application.
- `src/firesight/` — reusable data, model, training, and evaluation components.
- `scripts/` — dataset preparation, training, prediction, and evaluation commands.
- `configs/` — model and training YAML configuration.
- `tests/` — backend, model, and API tests.
- `docs/` — architecture, methodology, dataset, and phase documentation.
- `data/`, `models/checkpoints/`, `runs/`, `outputs/`, and most report artifacts
  contain local/generated data and are not tracked.

See [architecture](docs/architecture.md), [methodology](docs/methodology.md),
and [API reference](docs/api_reference.md) for details.

## Project phases

The repository retains earlier phase records and implementation artifacts:
dataset research (Phase 01), dataset engineering (Phase 02), U-Net development
(Phase 03), YOLO11-seg development (Phase 04), and model comparison (Phase 05).
Phase 06 is the historical research-analysis phase.
See [Phase 01 research](docs/dataset_research.md),
[Phase 02 engineering](docs/PHASE_02_DATA_ENGINEERING.md),
[Phase 03 model development](docs/PHASE_03_MODEL_DEVELOPMENT.md),
[Phase 04 YOLO11-seg](docs/PHASE_04_YOLO11_SEGMENTATION.md), and
[Phase 05 evidence](docs/PHASE_05_DATASET_AND_EVALUATION.md). Historical
research notes are preserved as records of their original scope; read the
Phase 05 note for later data and evaluation evidence.

Phases 07–09 cover integration, documentation, and repository finalization.
Their current local verification and remaining remote-CI/owner-review steps
are recorded in the corresponding phase notes. Public deployment is Phase 10
and remains out of scope.

### Earlier project work

- **Phase 01:** Dataset research distinguished detection boxes from genuine
  segmentation annotation; the research notes preserve the original source
  review.
- **Phase 02:** D-Fire YOLO and inspected DataCluster Pascal VOC labels were
  audited as bounding boxes. Split integrity, duplicate checks, and data
  quality findings are recorded separately.
- **Phase 03:** U-Net model, training/evaluation components, and prediction
  utilities were implemented with tests.
- **Phase 04:** YOLO11-seg preparation, training, evaluation, and prediction
  components were implemented. An earlier one-epoch CPU checkpoint was only
  a pipeline smoke test, not evidence of final model quality.
- **Phase 05:** A later Roboflow COCO polygon source supported a 20-image
  comparison. Its results and limitations are documented independently of
  the Phase 01 candidate review.
- **Phase 06:** Historical research-analysis phase; retain and consult its
  existing artifacts rather than treating the later Phase 05 comparison as
  universal performance evidence.

These are concise context notes, not a replacement for the detailed phase
records linked above.

## Requirements

- Python 3.12.
- Node.js and npm compatible with the frontend lockfile.
- CPU is supported by the current API configuration. GPU availability and
  compatible PyTorch/CUDA versions depend on the machine.
- Local model checkpoints for inference. A fresh clone does not include them.

## Backend setup

From a directory where you want the repository clone, in PowerShell:

```powershell
git clone https://github.com/SUMAIRDERO62/FireSight-AI-Fire-Smoke-Segmentation.git
Set-Location FireSight-AI-Fire-Smoke-Segmentation
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,segmentation]"
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

For GPU training, install the PyTorch/torchvision build matching the machine's
CUDA setup instead of the CPU-wheel command. The API configuration currently
selects CPU inference.

The API is available at `http://127.0.0.1:8000`; interactive OpenAPI
documentation is at `http://127.0.0.1:8000/docs`. Check
`http://127.0.0.1:8000/api/v1/health` for service and checkpoint status.

Check the active checkpoint paths and inference settings in
[`app/backend/firesight_api/core/config.py`](app/backend/firesight_api/core/config.py):

- U-Net: `models/checkpoints/phase05_unet/unet_best.pth`
- YOLO11-seg: `runs/segment/firesight_phase05_fair_yolo11n_seg/weights/best.pt`

The API does not download weights. Missing checkpoints leave the API degraded
or the requested model unavailable; they are not replaced with dummy outputs.
See [`models/README.md`](models/README.md) for checkpoint notes.

## Frontend setup

With the backend running, use a second terminal:

```powershell
Set-Location app\frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the Vite URL, normally `http://127.0.0.1:5173/`. The development proxy
forwards `/api` requests to `http://127.0.0.1:8000`. See the
[frontend README](app/frontend/README.md).

## Tests and build checks

From the repository root:

```powershell
python -m pytest -q
```

Frontend checks:

```powershell
Set-Location app\frontend
npm run lint
npm run build
```

For focused model tests, run `python -m pytest tests/phase03 -q`,
`python -m pytest tests/phase04 -q`, or `python -m pytest tests/phase05 -q`.

The latest local verification recorded 80 passing backend tests with one
dependency deprecation warning. The frontend lint and build both passed. These
checks do not evaluate segmentation accuracy. CI uses CPU PyTorch wheels in
[`.github/workflows/test.yml`](.github/workflows/test.yml); remote CI status
must be checked on GitHub after an authorized push or pull request.
Python dependencies are specified as minimum-version ranges in
[`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt);
there is no Python lockfile, so exact environments may differ over time.

## Dataset provenance and annotation policy

The Phase 05 experiment uses the Roboflow Universe
[Fire and Smoke Segmentation dataset](https://universe.roboflow.com/roboflow-universe-projects/fire-and-smoke-segmentation),
exported as `Fire and Smoke Segmentation - v1 raw-images` on 2023-06-07.
Its embedded dataset README states CC BY 4.0. The archive documents 141 train,
40 validation, and 20 test images with COCO segmentation polygons. The tracked
dataset documentation records category mapping and the source attribution;
the archive itself is not distributed here.

D-Fire YOLO labels and the inspected DataCluster Pascal VOC labels are
bounding-box annotations, not segmentation ground truth. They must not be
converted to masks and reported as real segmentation labels. See
[`data/README.md`](data/README.md) and
[`docs/PHASE_02_DATA_ENGINEERING.md`](docs/PHASE_02_DATA_ENGINEERING.md).

## Evaluation findings and limitations

The Phase 05 report evaluates both models on the same 20 original COCO test
images. It reports macro pixel Dice/IoU of `0.82900`/`0.71488` for U-Net and
`0.86145`/`0.75827` for YOLO11-seg. The comparison script also reports native
YOLO instance-mask AP separately. These values apply only to those checkpoints,
that split, and that evaluation implementation; they are not a claim of
general performance.

A separate YOLO smoke-test evaluation used another checkpoint and a 16-image
split; it reported macro Dice `0.0110498` and IoU `0.0055748`, which are poor
results. It must not be conflated with the Phase 05 comparison. The dataset,
checkpoint, protocol, and evaluation caveats are in
[`docs/PHASE_05_DATASET_AND_EVALUATION.md`](docs/PHASE_05_DATASET_AND_EVALUATION.md).

Training/inference time is hardware-dependent. The current backend is
configured for CPU. Do not infer model quality from a live API smoke test or
from latency alone. The 20-image test set is small, and a fresh independent
reproduction with fully recorded hardware/software provenance remains
necessary before drawing broader conclusions.

## Integrity and scope

- Preserve original data and source provenance; respect the dataset's terms.
- Keep train, validation, and test splits separate.
- Never fabricate masks, metrics, charts, model outputs, or experimental findings.
- Distinguish pixel-level segmentation metrics from detection or native instance-mask metrics.
- Do not tune thresholds or model choices against the test set.
- Public deployment is outside Phases 07–09 and is not included in this repository setup.
