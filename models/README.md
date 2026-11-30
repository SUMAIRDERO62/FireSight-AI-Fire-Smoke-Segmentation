# Model checkpoints

Model weights are local artifacts and are intentionally excluded from Git.
The current FastAPI integration expects:

- U-Net: `models/checkpoints/phase05_unet/unet_best.pth`
- YOLO11-seg: `runs/segment/firesight_phase05_fair_yolo11n_seg/weights/best.pt`

These are configured in
[`app/backend/firesight_api/core/config.py`](../app/backend/firesight_api/core/config.py).
Copy or train the required weights at those paths before using inference.
The health endpoint reports checkpoint availability; it does not download
weights automatically.

The model files present during the Phase 07 verification are local and will
not be present in a fresh clone. Their Phase 05 evaluation evidence and
limitations are recorded in
[`docs/PHASE_05_DATASET_AND_EVALUATION.md`](../docs/PHASE_05_DATASET_AND_EVALUATION.md).

`configs/model.yaml` retains earlier generic checkpoint placeholders and is
not read by the current API registry. Do not treat those placeholder paths as
the active inference configuration.

