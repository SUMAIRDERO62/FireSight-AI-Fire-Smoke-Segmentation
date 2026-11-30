# Phase 04 — YOLO11-seg pipeline

## Scope and implementation

Phase 04 added the Ultralytics YOLO11 instance-segmentation pipeline:

- Model construction with `task="segment"` in
  [`src/firesight/models/yolo_seg.py`](../src/firesight/models/yolo_seg.py).
- Configurable training through
  [`configs/yolo11_seg.yaml`](../configs/yolo11_seg.yaml) and
  [`scripts/train_yolo11_seg.py`](../scripts/train_yolo11_seg.py).
- Annotation review, split-safety checks, dataset preparation, evaluation,
  prediction, and visualization utilities under `scripts/`.
- Focused pipeline tests under [`tests/phase04/`](../tests/phase04/).

## Training and evaluation commands

From the repository root:

```powershell
python scripts/train_yolo11_seg.py --help
python scripts/evaluate_yolo11_seg.py --help
python scripts/predict_yolo11_seg.py --help
```

Training configuration defaults to `configs/yolo11_seg.yaml`, including
`task: segment`, `classes: [fire, smoke]`, image size 640, seed 42, and a
100-epoch maximum. The configured dataset YAML is a local processed artifact
and is not included in a fresh clone.

## Historical verification and limits

The original project record describes an early one-epoch CPU checkpoint as a
pipeline smoke test only. That checkpoint does not demonstrate final
segmentation quality. The later Phase 05 comparison used the separate
Roboflow COCO polygon source and separate checkpoints; see
[`PHASE_05_DATASET_AND_EVALUATION.md`](PHASE_05_DATASET_AND_EVALUATION.md).

Only genuine segmentation polygons/masks can support segmentation training
and evaluation. Detection bounding boxes must not be presented as segmentation
ground truth. Current end-to-end backend and UI verification is recorded in
[`PHASE_07_INTEGRATION_VERIFICATION.md`](PHASE_07_INTEGRATION_VERIFICATION.md).