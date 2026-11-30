# Methodology

## Annotation and data policy

Segmentation ground truth must contain genuine polygon/mask annotations.
D-Fire YOLO bounding boxes and DataCluster Pascal VOC boxes are detection
annotations; neither is converted to segmentation ground truth. The Phase 05
experiment uses the separate Roboflow COCO polygon export documented in
[`PHASE_05_DATASET_AND_EVALUATION.md`](./PHASE_05_DATASET_AND_EVALUATION.md).

The selected archive reports CC BY 4.0 in its embedded dataset README. Keep the
source URL and attribution with any redistribution; this project does not
redistribute the archive. Review the source terms before reuse beyond the
scope stated by that archive.

## Phase 05 comparison protocol

- Source split: 141 train, 40 validation, and 20 test images.
- The same original test image IDs are evaluated for both models.
- U-Net is evaluated at 256 × 256; YOLO11-seg at 640 input size.
- Fire and smoke are evaluated as independent binary channels. Overlapping
  class pixels are retained.
- Pixel Dice and IoU are computed per class from aggregate TP/FP/FN counts,
  then macro-averaged over fire and smoke.
- YOLO native instance-mask precision, recall, and mAP are reported
  separately; they are not interchangeable with pixel Dice/IoU.

The tracked evidence and the distinct 16-image YOLO evaluation are described
in [`PHASE_05_DATASET_AND_EVALUATION.md`](./PHASE_05_DATASET_AND_EVALUATION.md).
The small test set, missing benchmark hardware record, and unresolved
independent reproduction limit broader conclusions.

## Reproducibility

Record source/version/license, class mapping, split IDs, preprocessing,
checkpoint identity, thresholds, input size, device, software versions, and
metric implementation for each run. Keep test data out of model selection.
Never derive or report segmentation quality from detection boxes or a live
prediction without genuine ground-truth masks.

