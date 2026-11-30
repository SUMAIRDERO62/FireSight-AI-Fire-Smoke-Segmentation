# Phase 05 — Dataset and evaluation evidence

This note records the Phase 05 segmentation experiment separately from the
Phase 02 detection datasets and from the later 16-image YOLO smoke-test
evaluation. The results are experiment-specific and must not be generalized
beyond their checkpoints, split, and protocol.

## Dataset provenance

- Source: Roboflow Universe, [Fire and Smoke Segmentation](https://universe.roboflow.com/roboflow-universe-projects/fire-and-smoke-segmentation).
- Export name: `Fire and Smoke Segmentation - v1 raw-images`.
- Export date in the embedded `README.roboflow.txt`: 2023-06-07.
- Annotation format: COCO polygon segmentation.
- License statement in the embedded `README.dataset.txt`: CC BY 4.0.
- Source splits: 141 train, 40 validation, 20 test images.
- Categories: COCO ID 0 `fire-smoke`, ID 1 `fire`, ID 2 `smoke`. The preparation script verifies fire/smoke names and intentionally ignores category 0; the archive has zero category-0 annotations.
- Mapping: fire becomes YOLO class 0, smoke becomes YOLO class 1. U-Net uses two independent binary channels.
- Overlap: fire and smoke masks are rasterized independently; overlap is retained.

The source archive is local and not distributed with this repository. Preserve
source attribution and review applicable terms before redistribution. The
preparation implementation and protocol are in
[`prepare_phase05_fair_dataset.py`](../scripts/prepare_phase05_fair_dataset.py)
and [`evaluate_phase05_comparison.py`](../scripts/evaluate_phase05_comparison.py).

## Phase 05 comparison

Evidence was present locally in
`reports/results/phase05_comparison/comparison.json` and
`reports/results/phase05_comparison/model_comparison.md`. These outputs are
ignored generated artifacts and may not be present in a fresh clone; the
summary below preserves the reported values.

Both models were evaluated on the same 20 original COCO test images. U-Net
input was 256 × 256, YOLO input was 640, and pixel predictions used threshold
0.5. Pixel counts were accumulated per class, with macro metrics computed as
the mean of fire and smoke class metrics.

| Metric | U-Net | YOLO11-seg |
|---|---:|---:|
| Macro pixel Dice | 0.82900 | 0.86145 |
| Macro pixel IoU | 0.71488 | 0.75827 |
| Macro pixel precision | 0.80982 | 0.82977 |
| Macro pixel recall | 0.84912 | 0.89605 |
| Mean inference time per image (seconds) | 0.02417 | 0.10832 |
| Checkpoint size (MB) | 23.422 | 6.047 |

Per-class pixel metrics:

| Model | Class | Dice | IoU | Precision | Recall |
|---|---|---:|---:|---:|---:|
| U-Net | Fire | 0.90348 | 0.82395 | 0.88291 | 0.92502 |
| U-Net | Smoke | 0.75453 | 0.60582 | 0.73672 | 0.77322 |
| YOLO11-seg | Fire | 0.89639 | 0.81224 | 0.87521 | 0.91863 |
| YOLO11-seg | Smoke | 0.82650 | 0.70430 | 0.78433 | 0.87347 |

YOLO's native instance-mask metrics were separately reported as precision
0.85886, recall 0.69510, mAP50 0.77210, and mAP50-95 0.47972. These are not
pixel Dice/IoU and should not be substituted for them.

Inference timings are from the experiment runtime and are hardware-dependent;
the report does not preserve sufficient hardware details for a portable
throughput comparison. The 20-image test set is small. Do not tune thresholds
on this test set or describe these values as independently reproduced.

## Separate 16-image YOLO evaluation

A different local report,
`runs/evaluation/yolo11_seg_smoke_test/evaluation_report.json`, records a
different checkpoint (`runs/segment/firesight_yolo11n_seg-3/weights/best.pt`),
split (`data/processed/yolo11_seg_split_safe`), image size 320, and 16 test
images. Its aggregate pixel metrics are:

| Metric | Result |
|---|---:|
| Macro Dice | 0.0110498 |
| Macro IoU | 0.0055748 |
| Macro precision | 0.1346305 |
| Macro recall | 0.0060003 |

These are poor segmentation results, not a successful-accuracy claim. The
report is a separate experiment and must not be conflated with the Phase 05
20-image comparison. It is also a local ignored artifact.

## Training and reproducibility limits

- `configs/unet.yaml` records a 50-epoch maximum, batch size 4, 256 × 256
  inputs, seed 42, Adam-like optimizer settings, and early stopping. The
  local U-Net training history contains epochs 1–37; that history alone does
  not establish every execution detail or exact checkpoint-selection event.
- The Phase 05 YOLO checkpoint's complete training command/configuration and
  hardware record were not established in the tracked evidence. Do not claim
  a fully reproducible YOLO training run from the checkpoint alone.
- The original source archive, prepared split, checkpoints, and raw evaluation
  outputs are local/ignored artifacts. A fresh clone needs the data and
  checkpoints, obtained and prepared according to the source terms, before
  it can reproduce these experiments.
- D-Fire and DataCluster remain detection/bounding-box sources as documented
  in [`PHASE_02_DATA_ENGINEERING.md`](PHASE_02_DATA_ENGINEERING.md); they were
  not used as segmentation ground truth for these metrics.
