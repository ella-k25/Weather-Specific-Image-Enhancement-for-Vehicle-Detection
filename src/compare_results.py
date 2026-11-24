
import argparse
import csv
from pathlib import Path


def summarize_results(csv_path):
    detections = []

    with open(csv_path, "r", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            detections.append(row)

    total = len(detections)

    if total > 0:
        average_confidence = sum(
            float(row["confidence"]) for row in detections
        ) / total
    else:
        average_confidence = 0.0

    return total, average_confidence


def compare_results(inputs, output_path):
    summaries = []

    for name, csv_path in inputs:
        total, average = summarize_results(csv_path)

        summaries.append({
            "method": name,
            "detections": total,
            "average_confidence": round(average, 4),
        })

    for summary in summaries:
        print(
            f"{summary['method']}: "
            f"{summary['detections']} detections, "
            f"average confidence {summary['average_confidence']:.4f}"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "detections",
                "average_confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Comparison saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        nargs=2,
        action="append",
        metavar=("METHOD", "CSV_PATH"),
        required=True,
        help="Method name followed by its detections CSV",
    )

    parser.add_argument(
        "--output",
        default="results/comparison.csv",
    )

    args = parser.parse_args()

    compare_results(args.input, args.output)
