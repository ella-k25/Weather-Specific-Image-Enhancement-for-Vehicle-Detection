"""Run enhancement + YOLO on a dataset split and score vehicle detection.

    python src/evaluate.py --data data/yolo/rtts.yaml --split test
    python src/evaluate.py --data data/yolo/exdark.yaml --split val --enhance clahe

Writes results/<name>/detections.csv and adds a row to results/summary.csv.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import compute_ap

from enhance import METHODS

# COCO ids: car, motorcycle, bus, truck
VEHICLE_CLASSES = [2, 3, 5, 7]
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)  # same as COCO / ultralytics
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def load_split(yaml_path, split):
    # (image path, gt boxes in pixels) for each image
    # our yamls are simple "key: value" lines, no need for pyyaml
    cfg = {}
    for line in Path(yaml_path).read_text().splitlines():
        key, sep, value = line.partition(":")
        if sep and not line.startswith((" ", "#")):
            cfg[key.strip()] = value.strip()
    image_dir = Path(cfg["path"]) / cfg[split]
    items = []
    for img in sorted(image_dir.iterdir()):
        if img.suffix.lower() not in IMAGE_TYPES:
            continue
        # images/<split>/x.jpg -> labels/<split>/x.txt
        label = image_dir.parent.parent / "labels" / cfg[split].split("/")[-1] / f"{img.stem}.txt"
        rows = np.loadtxt(label, ndmin=2) if label.stat().st_size else np.zeros((0, 5))
        items.append((img, rows[:, 1:]))  # drop class column, all vehicle
    return items


def to_pixels(xywhn, w, h):
    cx, cy, bw, bh = xywhn.T
    return np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h,
                     (cx + bw / 2) * w, (cy + bh / 2) * h], axis=1)


def box_iou(a, b):
    # a: (M,4) b: (N,4) -> (M,N)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(gt, pred):
    # which preds are correct at each IoU threshold
    # preds must be sorted by confidence, highest first
    correct = np.zeros((len(pred), len(IOU_THRESHOLDS)), dtype=bool)
    if len(gt) == 0 or len(pred) == 0:
        return correct
    iou = box_iou(gt, pred)
    taken = np.zeros((len(gt), len(IOU_THRESHOLDS)), dtype=bool)
    cols = np.arange(len(IOU_THRESHOLDS))
    for j in range(len(pred)):
        # best gt box not already matched, per threshold
        avail = np.where(taken, 0, iou[:, j, None])
        k = avail.argmax(0)
        correct[j] = avail[k, cols] >= IOU_THRESHOLDS
        taken[k, cols] |= correct[j]
    return correct


def average_precision(correct, conf, n_gt):
    # AP per IoU threshold
    order = np.argsort(-conf, kind="stable")
    tp = correct[order].cumsum(0)
    fp = (~correct[order]).cumsum(0)
    recall = tp / max(n_gt, 1)
    precision = tp / (tp + fp)
    return np.array([compute_ap(recall[:, i], precision[:, i])[0]
                     for i in range(correct.shape[1])])


def evaluate(items, model, enhance, conf_thresh, imgsz, device):
    detections = []
    all_correct, all_conf = [], []
    n_gt = 0
    # warm up, the first call is slow and can hit the NMS time limit
    model.predict(cv2.imread(str(items[0][0])), imgsz=imgsz, device=device, verbose=False)
    for img_path, gt_xywhn in items:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        img = enhance(img)
        gt = to_pixels(gt_xywhn, w, h)
        n_gt += len(gt)

        # low conf for mAP, filter to vehicles, then one box per object
        res = model.predict(img, conf=0.001, iou=0.7, imgsz=imgsz,
                            classes=VEHICLE_CLASSES, agnostic_nms=True,
                            max_det=300, device=device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-conf, kind="stable")
        boxes, conf, cls = boxes[order], conf[order], cls[order]

        correct = match(gt, boxes)
        all_correct.append(correct)
        all_conf.append(conf)
        for b, c, k, ok in zip(boxes, conf, cls, correct[:, 0]):
            if c >= conf_thresh:
                detections.append([img_path.name, model.names[k], round(float(c), 4),
                                   *np.round(b, 1).tolist(), int(ok)])

    correct = np.concatenate(all_correct)
    conf = np.concatenate(all_conf)
    ap = average_precision(correct, conf, n_gt)

    # precision / recall at the normal confidence threshold
    keep = conf >= conf_thresh
    tp = correct[keep, 0].sum()
    stats = {
        "images": len(items),
        "gt_boxes": n_gt,
        "detections": int(keep.sum()),
        "precision": float(tp / max(keep.sum(), 1)),
        "recall": float(tp / max(n_gt, 1)),
        "mAP50": float(ap[0]),
        "mAP50_95": float(ap.mean()),
        "mean_conf": float(conf[keep].mean()) if keep.any() else 0.0,
        "mean_conf_tp": float(conf[keep & correct[:, 0]].mean()) if tp else 0.0,
    }
    return stats, detections


def save(name, args, stats, detections, out_dir):
    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "detections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "class", "confidence", "x1", "y1", "x2", "y2", "correct"])
        w.writerows(detections)

    # one row per run name, rerunning replaces it
    row = {"name": name, "dataset": Path(args.data).stem, "split": args.split,
           "enhance": args.enhance, "params": " ".join(args.param),
           "model": Path(args.model).name, "conf": args.conf,
           **{k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()}}
    summary = out_dir / "summary.csv"
    rows = list(csv.DictReader(open(summary))) if summary.exists() else []
    rows = [r for r in rows if r["name"] != name] + [row]
    with open(summary, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="dataset yaml, e.g. data/yolo/rtts.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--enhance", default="none", choices=list(METHODS))
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                        help="setting for the enhancement, e.g. --param gamma=0.7")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", default=0.25, type=float,
                        help="confidence threshold for precision/recall")
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--device", default=None, help="e.g. cpu, mps, 0")
    parser.add_argument("--name", help="run name (default: dataset_split_enhance)")
    parser.add_argument("--out", default="results", type=Path)
    args = parser.parse_args()

    # "gamma=0.7" -> {"gamma": 0.7}
    params = {}
    for p in args.param:
        key, _, value = p.partition("=")
        params[key] = float(value) if "." in value else int(value)
    enhance = lambda img: METHODS[args.enhance](img, **params)

    name = args.name or "_".join([Path(args.data).stem, args.split, args.enhance]
                                 + [p.replace("=", "") for p in args.param])
    items = load_split(args.data, args.split)
    print(f"{name}: {len(items)} images")

    model = YOLO(args.model)
    stats, detections = evaluate(items, model, enhance,
                                 args.conf, args.imgsz, args.device)
    save(name, args, stats, detections, args.out)

    for k, v in stats.items():
        print(f"  {k:13s} {v:.4f}" if isinstance(v, float) else f"  {k:13s} {v}")
    print(f"saved to {args.out / name}/ and {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()
