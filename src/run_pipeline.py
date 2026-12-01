
import argparse
from pathlib import Path

from clahe_enhancement import process_images as apply_clahe
from fog_enhancement import process_images as apply_dcp
from low_light_enhancement import process_images as apply_lime
from run_baseline import run_detection
from compare_results import compare_results


def run_pipeline(input_dir, condition, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise ValueError(f"Invalid input directory: {input_dir}")

    enhancement_dir = output_dir / "enhanced"
    detection_dir = output_dir / "detections"

    common_dir = enhancement_dir / "clahe"
    specific_dir = enhancement_dir / condition

    # Step 1: Generate enhanced images
    print("\nApplying CLAHE enhancement...")
    apply_clahe(input_dir, common_dir)

    if condition == "fog":
        print("\nApplying DCP enhancement...")
        apply_dcp(input_dir, specific_dir)
    else:
        print("\nApplying LIME enhancement...")
        apply_lime(input_dir, specific_dir)

    # Step 2: Run YOLOv8 on each version
    print("\nRunning baseline detection...")
    run_detection(str(input_dir), detection_dir / "original")

    print("\nRunning CLAHE detection...")
    run_detection(str(common_dir), detection_dir / "clahe")

    print("\nRunning condition-specific detection...")
    run_detection(str(specific_dir), detection_dir / condition)

    # Step 3: Compare detections
    inputs = [
        ("original", detection_dir / "original" / "detections.csv"),
        ("clahe", detection_dir / "clahe" / "detections.csv"),
        (condition, detection_dir / condition / "detections.csv"),
    ]

    print("\nGenerating comparison...")
    compare_results(inputs, output_dir / "comparison.csv")

    print("\nPipeline complete!")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run enhancement and vehicle detection pipeline"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Directory containing original images"
    )

    parser.add_argument(
        "--condition",
        required=True,
        choices=["fog", "low_light"],
        help="Image condition"
    )

    parser.add_argument(
        "--output",
        default="results/pipeline",
        help="Directory for pipeline outputs"
    )

    args = parser.parse_args()

    run_pipeline(args.input, args.condition, args.output)
