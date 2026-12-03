
# Weather-Specific Image Enhancement for Vehicle Detection

CSE 455: Computer Vision — University of Washington

## Project Overview

This project investigates whether image enhancement techniques can improve vehicle detection performance under challenging weather and lighting conditions, particularly fog and low-light environments.

We compare three approaches:

1. **Baseline:** Vehicle detection without image enhancement.
2. **Common Enhancement:** General-purpose image enhancement applied before detection.
3. **Weather-Specific Enhancement:** Condition-specific enhancement, such as dehazing for fog and brightness enhancement for low-light images.

## Team Members

- Andrew Rios
- Carmelle Klimok
- Daniel Nguyen
- Varun Iyengar

## Technologies

- Python
- YOLOv8
- OpenCV
- PyTorch

## Evaluation Metrics

- Precision and recall (at confidence 0.25, IoU 0.5)
- mAP50 and mAP50-95
- Detection confidence scores

## Datasets

We use two datasets:

- [RTTS](https://sites.google.com/view/reside-dehaze-datasets/reside-β): 4,322 real foggy/hazy street photos with labeled cars, buses and motorbikes.
- [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset): 7,363 real low-light photos with labeled objects, including cars, buses and motorbikes.

The data isn't in the repo (it's too big, and ExDark can't be redistributed), so you need to download it yourself.

### Download

```bash
pip install -r requirements.txt
python src/download_data.py
```

This downloads about 2.5 GB into `data/`. If it gets interrupted, just run it again.

### Convert to YOLO format

```bash
python src/convert_to_yolo.py
```

This creates `data/yolo/` with YOLO labels and a `.yaml` file for each dataset. All vehicles are combined into one `vehicle` class. Images with no vehicles are kept, since a detector should also be tested on them. Use the `val` split for tuning and the `test` split for final results.

## Running experiments

`src/evaluate.py` enhances each image, runs YOLOv8n, and scores the vehicle detections against the labels.

```bash
# fog
python src/evaluate.py --data data/yolo/rtts.yaml --split test
python src/evaluate.py --data data/yolo/rtts.yaml --split test --enhance clahe
python src/evaluate.py --data data/yolo/rtts.yaml --split test --enhance dcp

# low light
python src/evaluate.py --data data/yolo/exdark.yaml --split test
python src/evaluate.py --data data/yolo/exdark.yaml --split test --enhance clahe
python src/evaluate.py --data data/yolo/exdark.yaml --split test --enhance lime
```

Each run saves its detections to `results/<name>/` and adds a row to `results/summary.csv`. Use `--param` to change a method's settings, e.g. `--enhance lime --param gamma=0.1` or `--enhance clahe --param clip_limit=3.0`. Add `--device mps` (Mac) or `--device 0` (NVIDIA GPU) to speed it up.

Results and analysis are in [RESULTS.md](RESULTS.md).

To make the charts and example images for the slides (saved to `results/figures/`):

```bash
python src/analyze_exdark.py
python src/make_figures.py
```

## Project Structure

- `data/` — Datasets (not in git)
- `src/` — Enhancement, detection, and evaluation scripts
- `test/` — Tests and sample images
- `results/` — Detection outputs and evaluation results (not in git)
