"""Make charts and example images for the slides and report.

    python src/make_figures.py

Needs the test runs (and the LIME val sweep) in results/summary.csv, and
results/exdark_analysis/ from analyze_exdark.py for the lighting chart.
Writes PNGs to results/figures/.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from enhance import METHODS
from evaluate import load_split, to_pixels

# colors
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3de"
NONE = "#a3a19b"     # baseline, neutral gray
CLAHE = "#2a78d6"    # common method, blue
SPECIFIC = "#eb6834" # condition-specific, orange

# box colors on images (BGR)
GT_BOX = (0, 190, 0)        # green
HIT_BOX = (214, 120, 42)    # blue
MISS_BOX = (72, 73, 227)    # red

plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 16, "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def read_summary(path):
    return {r["name"]: r for r in csv.DictReader(open(path))}


def style_y(ax, label):
    ax.set_ylabel(label)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main_results(summary, out):
    # mAP50 per condition and method, the headline chart
    rows = [("Fog (RTTS)", "rtts", "dcp", "DCP"),
            ("Low light (ExDark)", "exdark", "lime", "LIME")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    width = 0.26
    for i, (label, ds, spec, spec_name) in enumerate(rows):
        bars = [("No enhancement", summary[f"{ds}_test_none"], NONE),
                ("CLAHE", summary[f"{ds}_test_clahe"], CLAHE),
                (spec_name, summary[f"{ds}_test_{spec}"], SPECIFIC)]
        for j, (name, r, color) in enumerate(bars):
            x = i + (j - 1) * (width + 0.02)
            v = float(r["mAP50"])
            ax.bar(x, v, width, color=color, label=name if i == 0 or j < 2 else None)
            ax.text(x, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=11, color=TEXT)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=14, color=TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.8)
    style_y(ax, "mAP50 (test)")
    ax.set_title("Enhancement helps in fog, not in low light")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (NONE, CLAHE, SPECIFIC)]
    ax.legend(handles, ["No enhancement", "CLAHE (common)", "Condition-specific (DCP / LIME)"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=11)
    fig.savefig(out / "main_results_map50.png")
    plt.close(fig)


def precision_recall(summary, out):
    # recall gain vs precision, same layout as the main chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, metric in zip(axes, ("precision", "recall")):
        for i, (ds, spec, spec_name) in enumerate([("rtts", "dcp", "DCP"), ("exdark", "lime", "LIME")]):
            for j, (key, color) in enumerate([("none", NONE), ("clahe", CLAHE), (spec, SPECIFIC)]):
                x = i + (j - 1) * 0.28
                v = float(summary[f"{ds}_test_{key}"][metric])
                ax.bar(x, v, 0.26, color=color)
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks([0, 1], ["Fog", "Low light"], fontsize=13, color=TEXT)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1)
        style_y(ax, "")
        ax.set_title(metric.capitalize(), fontsize=14)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (NONE, CLAHE, SPECIFIC)]
    fig.legend(handles, ["No enhancement", "CLAHE", "DCP (fog) / LIME (low light)"],
               frameon=False, loc="lower center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("The changes show up in recall; precision barely moves",
                 x=0.06, y=1.05, ha="left", fontweight="bold", fontsize=15)
    fig.savefig(out / "precision_recall.png")
    plt.close(fig)


def lime_gamma(summary, out):
    # val sweep: stronger brightening -> worse detection
    pts = sorted((float(r["params"].split("=")[1]), float(r["mAP50"]), float(r["recall"]))
                 for r in summary.values()
                 if r["dataset"] == "exdark" and r["split"] == "val" and r["enhance"] == "lime"
                 and r["params"].startswith("gamma="))
    if not pts:
        print("skipping LIME chart, no val sweep in summary.csv")
        return
    g, m, rec = map(np.array, zip(*pts))
    base = summary["exdark_val_none"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.axhline(float(base["mAP50"]), color=NONE, linestyle="--", linewidth=1.5)
    ax.text(0.92, float(base["mAP50"]) + 0.012, "no enhancement (mAP50)",
            ha="right", fontsize=11, color=TEXT_2)
    ax.plot(g, m, color=CLAHE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label="mAP50")
    ax.plot(g, rec, color=SPECIFIC, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label="Recall")
    ax.text(g[-1] + 0.02, m[-1], "mAP50", va="center", color=TEXT, fontsize=12)
    ax.text(g[-1] + 0.02, rec[-1], "Recall", va="center", color=TEXT, fontsize=12)
    # mark the default setting
    ax.axvline(0.5, color=TEXT_2, linestyle=":", linewidth=1, zorder=0)
    ax.text(0.51, 0.03, "default", fontsize=11, color=TEXT_2)
    ax.set_xticks(g)
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("LIME gamma (higher = brighter)")
    style_y(ax, "Score (ExDark val)")
    ax.legend(frameon=False, loc="lower left", fontsize=11)
    ax.set_title("The more LIME brightens, the worse YOLO does")
    fig.savefig(out / "lime_gamma_sweep.png")
    plt.close(fig)


def lighting_recall(analysis_dir, out, min_vehicles=30):
    # recall per ExDark lighting type, groups with enough vehicles
    path = analysis_dir / "lighting_summary.csv"
    if not path.exists():
        print(f"skipping lighting chart, run analyze_exdark.py first ({path} missing)")
        return
    rows = [r for r in csv.DictReader(open(path)) if int(r["gt_boxes"]) >= min_vehicles]
    rows.sort(key=lambda r: -int(r["gt_boxes"]))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, r in enumerate(rows):
        for j, (key, color) in enumerate([("none", NONE), ("clahe", CLAHE), ("lime", SPECIFIC)]):
            ax.bar(i + (j - 1) * 0.27, float(r[f"{key}_recall"]), 0.25, color=color)
    ax.set_xticks(range(len(rows)), [f"{r['lighting']}\n{r['gt_boxes']} vehicles" for r in rows],
                  fontsize=11.5, color=TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.8)
    style_y(ax, "Recall (ExDark test)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (NONE, CLAHE, SPECIFIC)]
    ax.legend(handles, ["No enhancement", "CLAHE", "LIME"], frameon=False, ncol=3,
              loc="upper right", fontsize=11)
    ax.set_title("LIME lowers recall in every lighting type")
    fig.savefig(out / "exdark_lighting_recall.png")
    plt.close(fig)


def read_detections(path):
    by_image = defaultdict(list)
    for r in csv.DictReader(open(path)):
        by_image[r["image"]].append(r)
    return by_image


def pick_examples(items, dets, base, method, n, max_gt=10):
    # images where the method found the most extra vehicles
    scored = []
    for img, gt in items:
        if not 2 <= len(gt) <= max_gt:
            continue
        hits = lambda m: sum(r["correct"] == "1" for r in dets[m][img.name])
        scored.append((hits(method) - hits(base), -len(gt), img.name, img, gt))
    scored.sort(reverse=True)
    return [(img, gt) for *_, img, gt in scored[:n]]


def draw_panels(img_path, gt_xywhn, methods, dets, out_path, boxes=True):
    image = cv2.imread(str(img_path))
    h, w = image.shape[:2]
    gt = to_pixels(gt_xywhn, w, h)
    thick = max(2, round(w / 300))
    panels = []
    for key, label in methods:
        p = METHODS[key](image.copy())
        if boxes:
            for b in gt:
                x1, y1, x2, y2 = np.rint(b).astype(int)
                cv2.rectangle(p, (x1, y1), (x2, y2), GT_BOX, thick)
            for r in dets[key][img_path.name]:
                x1, y1, x2, y2 = (int(round(float(r[k]))) for k in ("x1", "y1", "x2", "y2"))
                cv2.rectangle(p, (x1, y1), (x2, y2),
                              HIT_BOX if r["correct"] == "1" else MISS_BOX, thick)
        scale = 640 / w
        p = cv2.resize(p, (640, round(h * scale)), interpolation=cv2.INTER_AREA)
        header = np.full((44, 640, 3), 255, np.uint8)
        found = sum(r["correct"] == "1" for r in dets[key][img_path.name])
        text = f"{label}: {found}/{len(gt)} found" if boxes else label
        cv2.putText(header, text, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (11, 11, 11), 2, cv2.LINE_AA)
        panels.append(np.vstack([header, p]))
    gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = np.hstack([row, gap, p])
    if boxes:
        row = np.vstack([row, box_key(row.shape[1])])
    cv2.imwrite(str(out_path), row)


def box_key(width):
    # strip under the panels explaining box colors
    key = np.full((40, width, 3), 255, np.uint8)
    x = 8
    for color, text in ((GT_BOX, "labeled vehicle"), (HIT_BOX, "correct detection"),
                        (MISS_BOX, "detection with no matching label")):
        cv2.rectangle(key, (x, 10), (x + 30, 30), color, 3)
        cv2.putText(key, text, (x + 40, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (60, 60, 60), 1, cv2.LINE_AA)
        x += 60 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0][0]
    return key


def examples(data_dir, results, out, n):
    sets = [("rtts", "dcp", [("none", "Original"), ("clahe", "CLAHE"), ("dcp", "DCP")]),
            ("exdark", "lime", [("none", "Original"), ("clahe", "CLAHE"), ("lime", "LIME")])]
    for ds, spec, methods in sets:
        files = {k: results / f"{ds}_test_{k}" / "detections.csv" for k, _ in methods}
        if not all(f.exists() for f in files.values()):
            print(f"skipping {ds} examples, missing test runs")
            continue
        dets = {k: read_detections(f) for k, f in files.items()}
        items = load_split(data_dir / f"{ds}.yaml", "test")
        # where the condition-specific method helped most, and where it hurt most
        helped = pick_examples(items, dets, "none", spec, n)
        hurt = pick_examples(items, dets, spec, "none", n)
        for tag, chosen in (("helped", helped), ("hurt", hurt)):
            for k, (img, gt) in enumerate(chosen, 1):
                draw_panels(img, gt, methods, dets, out / f"{ds}_{spec}_{tag}_{k}_{img.stem}.png")
        # one clean before/after without boxes
        img, gt = helped[0]
        draw_panels(img, gt, methods, dets, out / f"{ds}_before_after_{img.stem}.png", boxes=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument("--data", default="data/yolo", type=Path)
    parser.add_argument("--examples", default=3, type=int, help="example images per case")
    args = parser.parse_args()
    out = args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    summary = read_summary(args.results / "summary.csv")
    main_results(summary, out)
    precision_recall(summary, out)
    lime_gamma(summary, out)
    lighting_recall(args.results / "exdark_analysis", out)
    examples(args.data, args.results, out, args.examples)
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
