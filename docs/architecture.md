# Architecture

FireSight AI provides image-based fire and smoke segmentation through separate
training/evaluation code and an interactive local application.

## Model and data pipeline

- `src/firesight/data` contains datasets, annotation readers, transformations,
  and split helpers.
- `src/firesight/models` contains the U-Net and YOLO segmentation models.
- `src/firesight/training` and `src/firesight/evaluation` contain training,
  checkpoint, prediction, and metric logic.
- `scripts/` provides command-line entry points for preparation, training,
  inference, and evaluation.
- YAML settings are under `configs/`; data artifacts, checkpoints, and run
  outputs are local and ignored by Git.

The separate package-level scaffold in `src/firesight/inference/Predictor`
still has unimplemented concrete adapters in
`src/firesight/models/segmentation.py`. It is not used by the active FastAPI
inference path; the app uses the backend registry and loaders described below.
Do not treat that scaffold as a verified inference interface.

U-Net produces two independent semantic masks, one per class. YOLO11-seg
produces per-instance masks which the application unions by class for display.
Both preserve fire/smoke overlap as separate output channels.

## Application

- `app/backend/main.py` creates the FastAPI application. The versioned API is
  mounted at `/api/v1`; endpoint behavior is described in
  [`api_reference.md`](./api_reference.md).
- Backend services validate uploads, lazily load configured checkpoints, run
  inference, and store result images/metadata under `outputs/api_results/`.
- `app/frontend/` contains the React/TypeScript/Vite application. Its Vite
  development proxy forwards `/api` to the local backend on port 8000.
- The application is image-only; it does not expose video ingestion.

The backend configuration currently selects CPU inference. Checkpoints are
not committed; missing model weights are reported as unavailable rather than
replaced with fabricated predictions.

