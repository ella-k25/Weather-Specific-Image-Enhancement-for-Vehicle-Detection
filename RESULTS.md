# Experiment Results

## Summary: what worked and what did not

The goal was to see whether condition-specific enhancement helps YOLOv8n
detect vehicles better than no enhancement or a general-purpose method
(CLAHE). The table summarizes the test-set results:

| Condition | Method | Precision | Recall | mAP50 |
| --- | --- | ---: | ---: | ---: |
| Fog | No enhancement | 87.06% | 46.44% | 64.10% |
| Fog | CLAHE | 86.15% | 49.81% | 67.31% |
| Fog | DCP (fog-specific) | 86.69% | 50.98% | 67.90% |
| Low light | No enhancement | 68.88% | 59.62% | 64.99% |
| Low light | CLAHE | 69.46% | 60.75% | 65.75% |
| Low light | LIME (low-light-specific) | 70.27% | 51.55% | 59.60% |

Precision is the fraction of reported detections that match a labeled
vehicle; recall is the fraction of labeled vehicles found. Both use a
0.25 confidence threshold and an IoU (box overlap) threshold of 0.5.
mAP50 summarizes precision and recall across confidence levels at IoU 0.5.

- **Working for fog:** Both CLAHE and DCP improved recall and mAP50 over
  the original images. DCP had the highest recall and mAP50, although its
  advantage over CLAHE was small and its precision was slightly below the
  baseline.
- **Working modestly for low light:** CLAHE slightly improved precision,
  recall, and mAP50 over the original images.
- **Not working as hoped:** LIME had slightly higher precision than the
  low-light baseline, but found fewer labeled vehicles and had lower mAP50
  than both the baseline and CLAHE.

Overall, condition-specific enhancement helped in the fog experiment, but
the current LIME implementation and settings did not improve low-light
detection overall. Follow-up analysis found that some LIME detections fell
below the confidence threshold, and a small validation sample showed worse
recall with stronger brightening. A full gamma sweep on the validation split
confirmed this: the weakest setting (gamma 0.1) only matched no enhancement,
so no LIME setting we tried meaningfully improved on the baseline or CLAHE.
The detailed results and limitations follow below.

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

## Follow-up investigation: ExDark

The following analysis uses the same test images and saved detection CSVs as
above. Precision and recall comparisons use confidence >= 0.25 and IoU >= 0.5.
Each image is paired across methods.

### Detection changes

The baseline had more matched detections than LIME on 120 images; LIME had
more on 23, and 2,420 had equal counts. Equal counts do not necessarily mean
the same vehicles were detected. Many images have no converted vehicle labels.

For the difference in recall (LIME minus baseline), a paired image-level
bootstrap with 5,000 resamples and seed 455 gave a 95% interval of
approximately **-10.18 to -6.10 percentage points** (observed difference:
-8.08 points). This reflects sampling uncertainty under an assumption of
independent images; it does not establish a cause or generalize automatically
to other datasets.

### Lighting groups

| ExDark lighting | Images | Labeled vehicles | Baseline recall | CLAHE recall | LIME recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| strong | 538 | 776 | 0.6005 | 0.6134 | 0.5258 |
| ambient | 925 | 169 | 0.6095 | 0.6272 | 0.5030 |
| weak | 232 | 164 | 0.5610 | 0.5427 | 0.4268 |
| single | 255 | 93 | 0.5914 | 0.6022 | 0.5376 |
| twilight | 174 | 60 | 0.6500 | 0.6500 | 0.5667 |
| object | 144 | 35 | 0.5143 | 0.5429 | 0.4857 |

LIME's recall was below the baseline in each of these groups, including the
three with the most labeled vehicles. These are exploratory subgroups, not
proof that lighting type caused the differences. The full breakdown includes
smaller groups; for example, `low` has only 11 labeled vehicles, so its
percentage is especially uncertain.

### Visual and confidence checks

The analysis script selected examples with a fixed seed, including images
where each method had more matches, unmatched LIME detections, and random
images. The comparisons show original, CLAHE, and LIME panels; green boxes
are ground truth, blue boxes are matched detections, and red boxes are
unmatched detections.

- In `2015_06243.jpg`, LIME visibly brightened the scene and revealed
  graininess. The baseline matched three labeled vehicles at the threshold,
  while LIME matched two. In a separate low-threshold rerun, one motorcycle's
  matched confidence dropped from 0.4192 to 0.1413, below the 0.25 reporting
  threshold. This suggests a loss of detector confidence in this example,
  but does not prove that the visual changes caused it.
- In `2015_06222.png`, a matched motorcycle's confidence similarly fell from
  0.6387 to 0.1030 in a low-threshold rerun. The visible bus is detected but
  marked unmatched because there is no corresponding converted ground-truth
  box; an apparent false positive can therefore reflect annotation coverage
  rather than an incorrect identification.
- In `2015_00445.JPEG`, LIME had three matched detections versus one for the
  baseline, showing that it did help on at least some images.

These are illustrative examples, not a representative estimate. The saved
detection CSVs contain only detections at or above 0.25; the two confidence
checks above reran inference at 0.001 using the evaluator's matching settings.
Neither these examples nor the grouped results establish why LIME performed
worse overall. The evaluator permits truck predictions while conversion keeps
car, bus, and motorbike labels, and missing or differently defined labels can
affect the metrics.

### Exploratory validation parameter check

On the validation split, a fixed-seed sample of 50 images with vehicle labels
and 50 without them contained 82 labeled vehicles. The same images and
YOLOv8n settings were used for each run:

| Method | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| No enhancement | 0.7407 | 0.7317 | 0.7752 | 0.4443 |
| LIME, gamma 0.5 (default) | 0.6923 | 0.6585 | 0.6935 | 0.4013 |
| LIME, gamma 0.8 | 0.7955 | 0.4268 | 0.4918 | 0.2884 |

With the current LIME formula, gamma 0.8 applies stronger brightening than
0.5. On this sample it had higher precision but substantially lower recall
and mAP, consistent with the possibility that stronger enhancement can hurt
detection. It does not show whether a less aggressive setting would help, or
why the differences occur. This small, deliberately stratified sample is not
representative of the full validation split, and its values should not be
compared directly to the test-set results.

### Full validation gamma sweep

To check whether a weaker LIME setting would help, we ran LIME on the full
ExDark validation split (1,799 images, 1,319
labeled vehicles) with six gamma values. In our LIME code a higher gamma means
stronger brightening.

| Method | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| No enhancement | 0.6664 | 0.6315 | 0.6771 | 0.3850 |
| LIME, gamma 0.1 | 0.6691 | 0.6270 | 0.6779 | 0.3868 |
| LIME, gamma 0.2 | 0.6774 | 0.6240 | 0.6728 | 0.3842 |
| LIME, gamma 0.3 | 0.6706 | 0.6096 | 0.6635 | 0.3766 |
| LIME, gamma 0.5 (default) | 0.6759 | 0.5550 | 0.6122 | 0.3452 |
| LIME, gamma 0.7 | 0.7029 | 0.4359 | 0.5082 | 0.2796 |
| LIME, gamma 0.9 | 0.6861 | 0.2138 | 0.2968 | 0.1537 |

mAP50 and recall drop steadily as gamma increases. The best setting,
gamma 0.1, barely changes the image and is within 0.001 mAP50 of no
enhancement. We then ran gamma 0.1 once on the ExDark test split (the
other rows are the test results from above):

| Method (ExDark test) | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| No enhancement | 0.6888 | 0.5962 | 0.6499 | 0.3687 |
| CLAHE | 0.6946 | 0.6075 | 0.6575 | 0.3735 |
| LIME, gamma 0.5 (default) | 0.7027 | 0.5155 | 0.5960 | 0.3328 |
| LIME, gamma 0.1 (tuned) | 0.6908 | 0.5985 | 0.6541 | 0.3717 |

Tuned LIME lands between no enhancement and CLAHE, and all three are within
about one mAP50 point of each other. So the default LIME result was not just a
bad parameter choice: within this range, brightening more hurt detection, and
brightening less only brought LIME back to roughly no enhancement.

We also swept CLAHE's clip limit (1.0 to 4.0) on both validation splits. Every
setting was within about one mAP50 point of the default 2.0 (RTTS 0.664 to
0.675, ExDark 0.672 to 0.685), so the CLAHE results above use the default.

**Noise level.** Rerunning the same evaluation on a different machine changed
mAP50 by up to about 0.001, and the validation and test splits ranked
DCP and CLAHE on fog differently by under one point (validation 0.675 vs
0.673, test 0.679 vs 0.673). We treat mAP50 differences under about one
point as ties.

To reproduce, run on the validation split for each setting, for example:

```bash
python src/evaluate.py --data data/yolo/exdark.yaml --split val --enhance lime --param gamma=0.1
python src/evaluate.py --data data/yolo/rtts.yaml --split val --enhance clahe --param clip_limit=3.0
```

### Reproducing the investigation

Run `python src/analyze_exdark.py` after preparing the datasets and running
the three ExDark test evaluations. It writes the lighting and paired-recall
summaries, a sample index, and side-by-side images to
`results/exdark_analysis/`. This folder is ignored by Git because it contains
generated outputs. Add `--validation-per-group 50` to repeat the parameter
check above. Further parameter selection should use validation data; because
the test results have already informed this investigation, an independent
held-out set is preferable for a final confirmation.
