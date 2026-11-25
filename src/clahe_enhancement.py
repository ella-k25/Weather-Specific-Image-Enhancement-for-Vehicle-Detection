import cv2
import argparse
from pathlib import Path

"""
applies clahe onto luminance and returns enhanced image in BGR format 
"""
def enhance_with_clahe(img, clip_limit = 2.0, tile_grid_size=(8,8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clip_limit, tile_grid_size)
    l_enhance = clahe.apply(l)
    enhance_lab = cv2.merge((l_enhance, a, b))

    return cv2.cvtColor(enhance_lab, cv2.COLOR_LAB2BGR)

"""
applies clahe to a directory of images

use:
    python src/clahe_enhancement.py \
        --input {directory path here (ex: data/yolo/exdark/images/test)} \
        --output {directory path here (ex: data/enhancement_results/exdark/clahe)}
"""
def process_images(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"{input_dir} not valid input directory")

    output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    failed = 0

    image_extensions = {".jpg", ".jpeg", ".png"}
    image_files = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in image_extensions
    ]

    image_files.sort()

    for path in image_files:
        image = cv2.imread(str(path))

        if image is None:
            print(f"unreadable file: {path}")
            failed += 1
            continue

        enhanced_image = enhance_with_clahe(image)

        r_path = path.relative_to(input_dir)
        output_path = output_dir / r_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        success = cv2.imwrite(str(output_path), enhanced_image)
        
        if success:
            processed += 1
        else: 
            print(f"{output_path} failed to save")
            failed += 1

    print("\n CLAHE complete...")
    print(f"{processed} images processed")
    print(f"{failed} images failed to be processed")
    

def main():
    parser = argparse.ArgumentParser(description="CLAHE image enhancement")

    parser.add_argument(
        "--input",
        required=True,
        help="Input image directory"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output image directory"
    )
    args = parser.parse_args()
    process_images(args.input, args.output)

if __name__ == "__main__":
    main()
