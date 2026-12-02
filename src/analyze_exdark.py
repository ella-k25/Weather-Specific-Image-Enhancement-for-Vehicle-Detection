"""Analyze saved ExDark test detections and optionally run a validation check.

    python src/analyze_exdark.py
    python src/analyze_exdark.py --validation-per-group 50

Outputs are written to results/exdark_analysis/.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from enhance import METHODS
from evaluate import evaluate, load_split, to_pixels
from low_light_enhancement import enhance_with_lime


METHODS_TO_COMPARE = ("none", "clahe", "lime")
SEED = 455


def read_manifest(path, split):
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    images = {Path(row["image"]).name: row for row in rows}
    if len(images) != len(rows):
        raise ValueError(f"Duplicate image names in {path}, split {split}")
    if not rows:
        raise ValueError(f"No images for split {split} in {path}")
    return images


def read_detections(path, images):
    by_image = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["image"] not in images:
                raise ValueError(f"Unknown image {row['image']} in {path}")
            if row["correct"] not in ("0", "1"):
                raise ValueError(f"Invalid correctness value in {path}: {row}")
            by_image[row["image"]].append(row)
    return by_image


def count_detections(rows):
    true_positives = sum(row["correct"] == "1" for row in rows)
    return true_positives, len(rows) - true_positives


def validate_runs(summary_path, images, detections):
    with summary_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    expected_gt = sum(int(image["vehicles"]) for image in images.values())
    if not expected_gt:
        raise ValueError("Cannot analyze a split with no ground-truth boxes")
    models = set()
    for method in METHODS_TO_COMPARE:
        name = f"exdark_test_{method}"
        matches = [row for row in rows if row["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one summary row for {name} in {summary_path}")
        row = matches[0]
        tp, fp = count_detections(
            [detection for image_rows in detections[method].values()
             for detection in image_rows]
        )
        if (row["dataset"] != "exdark" or row["split"] != "test"
                or row["enhance"] != method or float(row["conf"]) != 0.25
                or int(row["images"]) != len(images)
                or int(row["gt_boxes"]) != expected_gt
                or int(row["detections"]) != tp + fp
                or abs(float(row["recall"]) - tp / expected_gt) > 0.00005):
            raise ValueError(f"{name} summary does not match manifest or detections")
        models.add(row["model"])
    if len(models) != 1:
        raise ValueError("ExDark runs use different models")


def lighting_summary(images, detections):
    groups = defaultdict(lambda: {"images": 0, "gt_boxes": 0})
    for name, image in images.items():
        group = groups[image["lighting"]]
        group["images"] += 1
        group["gt_boxes"] += int(image["vehicles"])
        for method in METHODS_TO_COMPARE:
            tp, fp = count_detections(detections[method][name])
            group[method + "_tp"] = group.get(method + "_tp", 0) + tp
            group[method + "_fp"] = group.get(method + "_fp", 0) + fp
    rows = []
    for lighting, group in sorted(groups.items()):
        row = {"lighting": lighting, **group}
        for method in METHODS_TO_COMPARE:
            tp = group[method + "_tp"]
            row[method + "_recall"] = (
                round(tp / group["gt_boxes"], 4) if group["gt_boxes"] else ""
            )
        rows.append(row)
    return rows


def paired_recall_summary(images, detections, seed=SEED, replicates=5000):
    names = sorted(images)
    ground_truth = np.array([int(images[name]["vehicles"]) for name in names])
    if not ground_truth.sum():
        raise ValueError("Cannot compare recall without ground-truth boxes")
    counts = {
        method: np.array([count_detections(detections[method][name])[0]
                          for name in names])
        for method in METHODS_TO_COMPARE
    }
    rows = []
    for method in ("clahe", "lime"):
        baseline = counts["none"]
        comparison = counts[method]
        rng = np.random.default_rng(seed)
        differences = []
        for _ in range(replicates):
            indices = rng.integers(0, len(names), len(names))
            total_gt = ground_truth[indices].sum()
            if not total_gt:
                raise ValueError("Bootstrap sample has no ground-truth boxes")
            differences.append((comparison[indices].sum() - baseline[indices].sum())
                               / total_gt)
        low, high = np.percentile(differences, (2.5, 97.5))
        rows.append({
            "method": method,
            "baseline_more_tp_images": int((baseline > comparison).sum()),
            "method_more_tp_images": int((comparison > baseline).sum()),
            "same_tp_images": int((baseline == comparison).sum()),
            "recall_difference": (comparison.sum() - baseline.sum()) / ground_truth.sum(),
            "bootstrap_95_low": low,
            "bootstrap_95_high": high,
            "bootstrap_replicates": replicates,
            "seed": seed,
        })
    return rows


def choose_examples(images, detections, seed=SEED, per_category=3):
    rng = random.Random(seed)
    names = sorted(images)
    baseline_tp = {n: count_detections(detections["none"][n])[0] for n in names}
    lime_counts = {n: count_detections(detections["lime"][n]) for n in names}
    categories = {
        "baseline_more_tp": [n for n in names if baseline_tp[n] > lime_counts[n][0]],
        "lime_more_tp": [n for n in names if lime_counts[n][0] > baseline_tp[n]],
        "lime_false_positive": [n for n in names if lime_counts[n][1] > 0],
        "random": names,
    }
    selected = []
    used = set()
    for category, candidates in categories.items():
        candidates = [name for name in candidates if name not in used]
        chosen = rng.sample(candidates, min(per_category, len(candidates)))
        selected.extend((category, name) for name in chosen)
        used.update(chosen)
    return selected


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_example(image_path, label_path, detections, output_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    height, width = image.shape[:2]
    if label_path.stat().st_size:
        labels = np.loadtxt(label_path, ndmin=2)
        ground_truth = to_pixels(labels[:, 1:], width, height)
    else:
        ground_truth = np.empty((0, 4))

    panels = []
    for method in METHODS_TO_COMPARE:
        panel = METHODS[method](image.copy())
        for box in ground_truth:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for row in detections[method]:
            box = [int(round(float(row[key]))) for key in ("x1", "y1", "x2", "y2")]
            color = (255, 128, 0) if row["correct"] == "1" else (0, 0, 255)
            cv2.rectangle(panel, tuple(box[:2]), tuple(box[2:]), color, 2)
            cv2.putText(panel, row["confidence"], (box[0], max(12, box[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        scale = min(1.0, 600 / width)
        panel = cv2.resize(panel, (max(1, round(width * scale)),
                                   max(1, round(height * scale))))
        header = np.full((32, panel.shape[1], 3), 255, dtype=np.uint8)
        cv2.putText(header, method, (5, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(np.vstack((header, panel)))
    if not cv2.imwrite(str(output_path), np.hstack(panels)):
        raise OSError(f"Could not write {output_path}")


def validation_check(yaml_path, output_path, per_group):
    from ultralytics import YOLO

    items = load_split(yaml_path, "val")
    positive = [item for item in items if len(item[1])]
    empty = [item for item in items if not len(item[1])]
    if min(len(positive), len(empty)) < per_group:
        raise ValueError("Not enough validation images in each sampling group")
    rng = random.Random(SEED)
    sample = rng.sample(positive, per_group) + rng.sample(empty, per_group)
    sample.sort(key=lambda item: item[0].name)
    model = YOLO("yolov8n.pt")
    variants = [
        ("none", METHODS["none"]),
        ("lime_gamma_0.5", METHODS["lime"]),
        ("lime_gamma_0.8", lambda image: enhance_with_lime(image, gamma=0.8)),
    ]
    rows = []
    for name, method in variants:
        print(f"Evaluating validation sample: {name}", flush=True)
        stats, _ = evaluate(sample, model, method, 0.25, 640, None)
        rows.append({"method": name, "seed": SEED, "positive_images": per_group,
                     "empty_images": per_group, **stats})
    write_csv(output_path, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/yolo/exdark"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/yolo/exdark_manifest.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--validation-per-group", type=int, default=0,
                        help="sample this many positive and empty validation images")
    args = parser.parse_args()
    if args.validation_per_group < 0:
        parser.error("--validation-per-group must be nonnegative")

    images = read_manifest(args.manifest, "test")
    detections = {
        method: read_detections(
            args.results / f"exdark_test_{method}" / "detections.csv", images
        )
        for method in METHODS_TO_COMPARE
    }
    validate_runs(args.results / "summary.csv", images, detections)
    out = args.results / "exdark_analysis"
    out.mkdir(parents=True, exist_ok=True)
    lighting = lighting_summary(images, detections)
    write_csv(out / "lighting_summary.csv", lighting)
    write_csv(out / "paired_recall.csv", paired_recall_summary(images, detections))

    samples = choose_examples(images, detections)
    examples = []
    for index, (category, name) in enumerate(samples, 1):
        image = images[name]
        output_name = f"{index:02d}_{category}_{Path(name).stem}.png"
        render_example(
            args.data / Path(image["image"]),
            args.data / "labels" / "test" / f"{Path(name).stem}.txt",
            {method: detections[method][name] for method in METHODS_TO_COMPARE},
            out / output_name,
        )
        counts = {method + "_tp": count_detections(detections[method][name])[0]
                  for method in METHODS_TO_COMPARE}
        examples.append({"category": category, "image": name,
                         "lighting": image["lighting"], "gt_boxes": image["vehicles"],
                         **counts, "comparison": output_name})
    write_csv(out / "examples.csv", examples)
    print(f"Saved {len(lighting)} lighting groups and {len(examples)} examples to {out}")
    if args.validation_per_group:
        validation_check(args.data.parent / "exdark.yaml",
                         out / "validation_sample.csv", args.validation_per_group)


if __name__ == "__main__":
    main()
