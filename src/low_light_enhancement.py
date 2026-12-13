import cv2
import numpy as np
import argparse
from pathlib import Path

"""
for more info on lime: https://static.aminer.org/pdf/20170130/pdfs/mm/ie1jnvijgy0pefzylonmow2rvh56q8k4.pdf
"""

def refine_illum(illumination, epsilon = 1e-3, alpha =0.02, iterations=10, tolerance=1e-6, sigma=2):

    original = illumination.copy()
    height, width = illumination.shape

    # Get gradients
    grad_h = np.diff(original, axis=1)
    grad_v = np.diff(original, axis=0)

    # Apply gaussian
    smooth_h = cv2.GaussianBlur(grad_h, (0, 0), sigma)
    smooth_v = cv2.GaussianBlur(grad_v, (0, 0), sigma)
    
    # Filter neighbors
    ones_h = np.ones_like(grad_h, dtype=np.float32)
    ones_v = np.ones_like(grad_v, dtype=np.float32)

    # Normalize
    normalize_h = cv2.GaussianBlur(ones_h,(0, 0), sigma)
    normalize_v = cv2.GaussianBlur(ones_v, (0, 0), sigma)
    
    # Calculate weights
    weight_h = normalize_h / (np.abs(smooth_h) + epsilon)
    weight_v = normalize_v / (np.abs(smooth_v) + epsilon)

    # Calculate refinement coefficients
    coeff_h = weight_h / (np.abs(grad_h) + epsilon)
    coeff_v = weight_v / (np.abs(grad_v) + epsilon)

    # A(T) = T + alpha * D^T C D(T)
    def apply_operator(x):
        gradient_h = np.diff(x, axis=1)
        gradient_v = np.diff(x, axis=0)
        weighted_h = coeff_h * gradient_h
        weighted_v = coeff_v * gradient_v

        divergence_h = np.zeros((height, width), dtype=np.float32)
        divergence_h[:, :-1] -= weighted_h
        divergence_h[:, 1:] += weighted_h

        divergence_v = np.zeros((height, width), dtype=np.float32)
        divergence_v[:-1, :] -= weighted_v
        divergence_v[1:, :] += weighted_v

        result = (x + alpha * (divergence_h + divergence_v))
        return result

    # Solve A(T) = original
    x = original.copy()

    residual = original - apply_operator(x)
    direction = residual.copy()
    residual_norm = np.sum(residual * residual)

    for _ in range(iterations):

        applied = apply_operator(direction)
        denominator = np.sum(direction * applied)

        if denominator <= 1e-20:
            break

        step = residual_norm / denominator
        x = x + step * direction

        new_residual = (residual - step * applied)
        new_norm = np.sum(new_residual * new_residual)

        if np.sqrt(new_norm) < tolerance:
            residual = new_residual
            break

        beta = new_norm / (residual_norm + 1e-20)
        direction = (new_residual + beta * direction)
        residual = new_residual
        residual_norm = new_norm

    return np.clip(x, 0.0, 1.0)

"""
applies lime to image

general process:
    1) low-light image input
    2) get initial illumination map estimate (max of channels)
    3) refine illumination with weights 
    4) gamma adjustment
    5) enhance image 

"""
def enhance_with_lime(image, gamma=0.5):

    # Convert image to float [0, 1]
    image_float = image.astype(np.float32) / 255.0

    # Estimate initial illumination
    illum = np.max(image_float, axis=2)
    illum = illum.astype(np.float32)

    # Refine illumination
    refined_illum = (refine_illum(illum))

    # Prevent division by zero
    refined_illum = np.clip(refined_illum, 0.001, 1.0)

    # Gamma adjustment
    adjusted_illum = np.power(refined_illum, gamma)

    # Enhance image
    enhanced = (image_float / adjusted_illum[:, :, np.newaxis])

    # Convert back
    enhanced = np.clip(enhanced, 0.0, 1.0)
    enhanced = (enhanced * 255).astype(np.uint8)

    return enhanced

"""
applies lime to a directory of images

use:
    python src/low_light_enhancement.py \
        --input {directory path here (ex: data/yolo/exdark/images/test)} \
        --output {directory path here (ex: data/enhancement_results/exdark/lime)}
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

        enhanced_image = enhance_with_lime(image)

        r_path = path.relative_to(input_dir)
        output_path = output_dir / r_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        success = cv2.imwrite(str(output_path), enhanced_image)
        
        if success:
            processed += 1
        else: 
            print(f"{output_path} failed to save")
            failed += 1

    print("\n LIME complete...")
    print(f"{processed} images processed")
    print(f"{failed} images failed to be processed")
    

def main():
    parser = argparse.ArgumentParser(description="LIME image enhancement")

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
