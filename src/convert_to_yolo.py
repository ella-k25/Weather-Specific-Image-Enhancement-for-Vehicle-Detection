"""Convert RTTS and ExDark to YOLO format.

All vehicles become one class (0 = vehicle).
Output goes to data/yolo/.

    python src/convert_to_yolo.py
"""

import argparse
import csv
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

RTTS_VEHICLES = {"car", "bus", "motorbike"}
EXDARK_VEHICLES = {"Car", "Bus", "Motorbike"}

EXDARK_SPLITS = {"1": "train", "2": "val", "3": "test"}
EXDARK_LIGHT = {
    "1": "low", "2": "ambient", "3": "object", "4": "single", "5": "weak",
    "6": "strong", "7": "screen", "8": "window", "9": "shadow",
    "10": "twilight",
}
EXDARK_PLACE = {"1": "indoor", "2": "outdoor"}

EXIF_ORIENTATION = 274


def image_size(path):
    # (width, height) and EXIF rotation tag
    with Image.open(path) as im:
        return im.size, im.getexif().get(EXIF_ORIENTATION, 1)


def to_yolo_line(x1, y1, x2, y2, width, height):
    # clip to image
    x1, x2 = max(0.0, x1), min(float(width), x2)
    y1, y2 = max(0.0, y1), min(float(height), y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None  # too small
    cx = (x1 + x2) / 2 / width
    cy = (y1 + y2) / 2 / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def read_rtts(root, skip_difficult):
    for xml_path in sorted((root / "Annotations").glob("*.xml")):
        tree = ET.parse(xml_path)
        # use the xml name, <filename> has a typo in CQ_Google_521.xml
        image_path = root / "JPEGImages" / f"{xml_path.stem}.png"
        boxes = []
        for obj in tree.findall("object"):
            if obj.findtext("name") not in RTTS_VEHICLES:
                continue
            if skip_difficult and obj.findtext("difficult") == "1":
                continue
            bb = obj.find("bndbox")
            # VOC is 1-based
            boxes.append((
                float(bb.findtext("xmin")) - 1,
                float(bb.findtext("ymin")) - 1,
                float(bb.findtext("xmax")),
                float(bb.findtext("ymax")),
            ))
        yield image_path, boxes, {}


def read_exdark(root):
    # split + lighting info, keyed by name without extension
    # (list says .png but files are .jpg/.JPG/.png)
    info = {}
    with open(root / "imageclasslist.txt") as f:
        next(f)  # header
        for line in f:
            name, _cls, light, place, split = line.split()
            info[Path(name).stem] = {
                "split": EXDARK_SPLITS[split],
                "lighting": EXDARK_LIGHT[light],
                "place": EXDARK_PLACE[place],
            }

    for image_path in sorted((root / "images").glob("*/*")):
        ann_path = (root / "annotations" / image_path.parent.name
                    / f"{image_path.name}.txt")
        boxes = []
        with open(ann_path) as f:
            for line in f:
                parts = line.split()
                if not parts or parts[0].startswith("%"):
                    continue  # header line
                if parts[0] not in EXDARK_VEHICLES:
                    continue
                # left, top, width, height
                left, top, w, h = map(float, parts[1:5])
                boxes.append((left, top, left + w, top + h))
        yield image_path, boxes, info[image_path.stem]


def write_dataset(name, records, out_root, splits, keep_empty):
    out_dir = out_root / name
    if out_dir.exists():
        shutil.rmtree(out_dir)  # start fresh

    stats = {"images": 0, "boxes": 0, "empty_skipped": 0,
             "rotated_skipped": 0, "boxes_dropped": 0}
    manifest = []

    for image_path, boxes, meta in records:
        (width, height), orientation = image_size(image_path)

        # YOLO would rotate the image but not the boxes
        if orientation not in (0, 1):
            print(f"  skipping {image_path.name}: EXIF-rotated image")
            stats["rotated_skipped"] += 1
            continue

        lines = []
        for box in boxes:
            line = to_yolo_line(*box, width, height)
            if line is None:
                stats["boxes_dropped"] += 1
            else:
                lines.append(line)

        if not lines and not keep_empty:
            stats["empty_skipped"] += 1
            continue

        split = meta.get("split") or splits[image_path.stem]
        img_dst = out_dir / "images" / split / image_path.name
        lbl_dst = out_dir / "labels" / split / f"{image_path.stem}.txt"
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)

        # hard link to save space, copy if that fails
        try:
            os.link(image_path, img_dst)
        except OSError:
            shutil.copy2(image_path, img_dst)
        lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""))

        stats["images"] += 1
        stats["boxes"] += len(lines)
        manifest.append({
            "image": f"images/{split}/{image_path.name}",
            "split": split,
            "width": width,
            "height": height,
            "vehicles": len(lines),
            "lighting": meta.get("lighting", ""),
            "place": meta.get("place", ""),
            "source": str(image_path),
        })

    with open(out_root / f"{name}_manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    # yaml for model.val()
    present = sorted({row["split"] for row in manifest})
    # ultralytics needs a train entry even if we don't train
    train = "train" if "train" in present else "val"
    yaml_lines = [
        f"# Generated by src/convert_to_yolo.py. Do not edit by hand.",
        f"path: {out_dir.resolve()}",
        f"train: images/{train}",
    ]
    yaml_lines += [f"{s}: images/{s}" for s in present if s != "train"]
    yaml_lines += ["names:", "  0: vehicle", ""]
    (out_root / f"{name}.yaml").write_text("\n".join(yaml_lines))

    per_split = {s: sum(r["split"] == s for r in manifest) for s in present}
    print(f"{name}: {stats['images']} images, {stats['boxes']} vehicle boxes "
          f"{per_split}")
    print(f"  skipped {stats['empty_skipped']} images with no vehicles, "
          f"{stats['rotated_skipped']} rotated images; "
          f"dropped {stats['boxes_dropped']} degenerate boxes")


def rtts_splits(records, val_frac, seed):
    # RTTS has no split, so make a random one
    stems = sorted(path.stem for path, _, _ in records)
    random.Random(seed).shuffle(stems)
    n_val = round(len(stems) * val_frac)
    return {s: ("val" if i < n_val else "test") for i, s in enumerate(stems)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", default="data", type=Path)
    parser.add_argument("--out", default="data/yolo", type=Path)
    parser.add_argument("--val-frac", default=0.2, type=float,
                        help="fraction of RTTS used for tuning (default 0.2)")
    parser.add_argument("--seed", default=455, type=int)
    # on by default so results match RESULTS.md
    parser.add_argument("--keep-empty", action=argparse.BooleanOptionalAction, default=True,
                        help="keep images with no vehicle boxes (default on, "
                             "--no-keep-empty to drop them)")
    parser.add_argument("--skip-difficult", action="store_true",
                        help="drop RTTS boxes marked difficult")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # fog
    rtts = list(read_rtts(args.data_root / "RTTS", args.skip_difficult))
    if not args.keep_empty:
        kept = [r for r in rtts if r[1]]  # only split images we keep
    else:
        kept = rtts
    write_dataset("rtts", rtts, args.out,
                  rtts_splits(kept, args.val_frac, args.seed), args.keep_empty)

    # low light (uses the authors' split)
    write_dataset("exdark", read_exdark(args.data_root / "ExDark"), args.out,
                  {}, args.keep_empty)


if __name__ == "__main__":
    main()
