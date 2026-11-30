# Data directories and provenance

Large raw/processed datasets are local and ignored by Git. Do not commit the
archives, extracted images, masks, or generated dataset copies.

## Phase 05 segmentation source

The local `data/raw/roboflow_fire_smoke_seg_v1.zip` archive contains:

- Roboflow Universe source:
  <https://universe.roboflow.com/roboflow-universe-projects/fire-and-smoke-segmentation>
- Export name/version: `Fire and Smoke Segmentation - v1 raw-images`.
- Export date in `README.roboflow.txt`: 7 June 2023.
- Annotation format: COCO segmentation polygons.
- License stated in the embedded `README.dataset.txt`: CC BY 4.0.
- 201 images in source splits: 141 train, 40 validation, 20 test.

The archive's COCO categories are `0=fire-smoke`, `1=fire`, and `2=smoke`.
There are no annotations for category 0 in the archive. Preparation maps fire
to YOLO class 0 and smoke to YOLO class 1; U-Net stores the two masks as
separate channels. See
[`docs/PHASE_05_DATASET_AND_EVALUATION.md`](../docs/PHASE_05_DATASET_AND_EVALUATION.md)
and `scripts/prepare_phase05_fair_dataset.py` for transformations and counts.

The archive README attributes the dataset to a Roboflow user without naming
the individual contributor. Preserve the source URL and CC BY 4.0 attribution
statement, and confirm any additional source-specific terms before reuse.
This project does not redistribute the dataset.

## Detection-only sources

The Phase 02 audits classify D-Fire YOLO rows and the inspected DataCluster
Pascal VOC XML as bounding boxes, not segmentation ground truth. Do not use
their boxes as masks or polygons.

