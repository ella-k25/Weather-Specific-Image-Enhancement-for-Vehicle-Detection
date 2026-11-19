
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

## Project Structure

The repository will contain:

- `data/` — Datasets and sample images
- `src/` — Python scripts for enhancement and detection
- `results/` — Detection outputs and evaluation results
- `notebooks/` — Experimental notebooks

## Project Status

Development in progress.
