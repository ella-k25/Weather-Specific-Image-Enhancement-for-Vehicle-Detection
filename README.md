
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

We plan to evaluate detection performance using:

- Precision
- Recall
- Mean Average Precision (mAP)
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

This creates `data/yolo/` with YOLO labels and a `.yaml` file for each dataset. All vehicles are combined into one `vehicle` class. Use the `val` split for tuning and the `test` split for final results.

## Project Structure

The repository will contain:

- `data/` — Datasets and sample images
- `src/` — Python scripts for enhancement and detection
- `results/` — Detection outputs and evaluation results
- `notebooks/` — Experimental notebooks

## Project Status

Development in progress.
