
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

# COCO class IDs: car, motorcycle, bus, truck
#VEHICLE_CLASSES = [2, 3, 5, 7]
# car = 2, motorcycle = 3, bus = 5
VEHICLE_CLASSES = [2, 3, 5]



def run_detection(input_path, output_dir):
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Load the pretrained YOLOv8 model
    model = YOLO("yolov8n.pt")

    # Detect vehicles in the input images
    results = model.predict(
        source=input_path,
        classes=VEHICLE_CLASSES,
        conf=0.25,
        imgsz=640,
        stream=True,
        verbose=False,
    )

    csv_path = output_dir / "detections.csv"
    total_detections = 0

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "image", "class", "confidence",
            "x1", "y1", "x2", "y2"
        ])

        for result in results:
            image_name = Path(result.path).name

            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                writer.writerow([
                    image_name,
                    model.names[class_id],
                    confidence,
                    x1, y1, x2, y2,
                ])

                total_detections += 1

            # Save annotated image
            annotated = result.plot()
            cv2.imwrite(
                str(images_dir / image_name),
                annotated
            )

            print(f"Processed: {image_name}")

    print(f"Total vehicle detections: {total_detections}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="Image file or directory of images"
    )
    parser.add_argument(
        "--output",
        default="results/baseline",
        help="Directory for saved results"
    )

    args = parser.parse_args()
    run_detection(args.input, args.output)
