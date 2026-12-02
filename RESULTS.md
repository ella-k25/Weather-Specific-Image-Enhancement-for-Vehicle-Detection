# Experiment Results

## Fog: RTTS test split

### Baseline (no enhancement)

The evaluator used YOLOv8n at its default 0.25 confidence threshold for
precision and recall. The dataset was converted with `--keep-empty`.

| Metric | Result |
| --- | ---: |
| Images | 3,458 |
| Ground-truth boxes | 22,825 |
| Detections | 12,175 |
| Precision | 0.8706 |
| Recall | 0.4644 |
| mAP50 | 0.6410 |
| mAP50-95 | 0.3618 |
| Mean confidence | 0.5796 |
| Mean confidence of true positives | 0.6089 |

At the 0.25 confidence threshold, approximately 87% of detections were
correct, while the detector found approximately 46% of labeled vehicles.

### Common enhancement (CLAHE)

| Metric | Result |
| --- | ---: |
| Images | 3,458 |
| Ground-truth boxes | 22,825 |
| Detections | 13,195 |
| Precision | 0.8615 |
| Recall | 0.4981 |
| mAP50 | 0.6731 |
| mAP50-95 | 0.3846 |
| Mean confidence | 0.5772 |
| Mean confidence of true positives | 0.6085 |

Compared with the baseline, CLAHE increased recall by 3.37 percentage points,
mAP50 by 3.21 points, and mAP50-95 by 2.28 points. Precision decreased by
0.91 points, while mean confidence was nearly unchanged.

### Fog-specific enhancement (DCP)

| Metric | Result |
| --- | ---: |
| Images | 3,458 |
| Ground-truth boxes | 22,825 |
| Detections | 13,422 |
| Precision | 0.8669 |
| Recall | 0.5098 |
| mAP50 | 0.6790 |
| mAP50-95 | 0.3857 |
| Mean confidence | 0.5747 |
| Mean confidence of true positives | 0.6050 |

Compared with the baseline, DCP increased recall by 4.54 percentage points,
mAP50 by 3.80 points, and mAP50-95 by 2.39 points; precision decreased by
0.37 points. Compared with CLAHE, DCP improved recall by 1.17 points and
mAP50 by 0.59 points, while mAP50-95 was nearly unchanged (+0.11 points).
Mean confidence was slightly lower with DCP than with either other method.
These observed differences do not by themselves establish statistical
significance.

## Low light: ExDark test split

### Baseline (no enhancement)

The evaluator used YOLOv8n at its default 0.25 confidence threshold for
precision and recall. The dataset was converted with `--keep-empty`.

| Metric | Result |
| --- | ---: |
| Images | 2,563 |
| Ground-truth boxes | 1,325 |
| Detections | 1,147 |
| Precision | 0.6888 |
| Recall | 0.5962 |
| mAP50 | 0.6499 |
| mAP50-95 | 0.3687 |
| Mean confidence | 0.5762 |
| Mean confidence of true positives | 0.6538 |

At the 0.25 confidence threshold, approximately 69% of detections were
correct, and the detector found approximately 60% of labeled vehicles.

### Common enhancement (CLAHE)

| Metric | Result |
| --- | ---: |
| Images | 2,563 |
| Ground-truth boxes | 1,325 |
| Detections | 1,159 |
| Precision | 0.6946 |
| Recall | 0.6075 |
| mAP50 | 0.6575 |
| mAP50-95 | 0.3735 |
| Mean confidence | 0.5790 |
| Mean confidence of true positives | 0.6540 |

Compared with the baseline, CLAHE increased precision by 0.58 percentage
points, recall by 1.13 points, mAP50 by 0.76 points, and mAP50-95 by
0.48 points. Mean confidence was nearly unchanged.

### Low-light-specific enhancement (LIME)

| Metric | Result |
| --- | ---: |
| Images | 2,563 |
| Ground-truth boxes | 1,325 |
| Detections | 972 |
| Precision | 0.7027 |
| Recall | 0.5155 |
| mAP50 | 0.5960 |
| mAP50-95 | 0.3328 |
| Mean confidence | 0.5648 |
| Mean confidence of true positives | 0.6425 |

Compared with the baseline, LIME increased precision by 1.39 percentage
points, but decreased recall by 8.07 points, mAP50 by 5.39 points, and
mAP50-95 by 3.59 points. It also had lower recall and mAP than CLAHE.

## Analysis

These are observations from one test split and one set of default enhancement
parameters. The explanations below are hypotheses, not causes established by
the results.

- **Fog:** Both enhancements improved recall and mAP over the original images,
  and DCP was slightly ahead of CLAHE on these metrics. Fog reduces contrast;
  increasing local contrast or estimating and removing haze could make vehicle
  features easier for the pretrained detector to recognize. However, DCP's
  advantage over CLAHE was small, and no uncertainty analysis was performed.
- **Low light:** CLAHE slightly improved both precision and recall, whereas
  LIME traded recall for precision and reduced mAP. At the 0.25 confidence
  threshold, LIME produced 683 matched detections and 289 unmatched detections,
  versus 790 and 357 for the baseline. Thus its higher precision came alongside
  fewer correct detections, not better recall. One possibility is that LIME's
  illumination correction changes textures or introduces artifacts that make
  some vehicles harder for YOLOv8n to detect; another is that its default
  parameters are not suitable for all lighting conditions. The aggregate
  results do not tell us which explanation is correct.
- **Confidence:** Mean confidence was slightly lower with DCP and LIME than
  with their baselines. Confidence is not the same as accuracy, and the set of
  detections changes between methods, so these averages alone do not explain
  detection quality.
