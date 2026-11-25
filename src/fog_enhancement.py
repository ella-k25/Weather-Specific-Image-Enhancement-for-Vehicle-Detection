import cv2
import numpy as np
import argparse
from pathlib import Path
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import cg, LinearOperator


def dark_channel(image, patch_size = 15):

    min_channel = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_channel, kernel)

    return dark

def estimate_atmospheric_light(image, dark):

    height, width = dark.shape
    total_pixels = height * width

    # Select brightest 0.1% of dark channel
    num_pixels = max(int(total_pixels * 0.001), 1)
    dark_flat = dark.reshape(-1)
    indices = np.argpartition(dark_flat, -num_pixels)[-num_pixels:]
    image_flat = image.reshape(-1, 3)

    """
    # Select the brightest original image pixel
    # from the candidate dark-channel pixels
    brightness = np.sum(image_flat[indices], axis=1)

    brightest_index = indices[np.argmax(brightness)]
    atmospheric_light = image_flat[brightest_index]
    """
    atmospheric_light = np.mean(image_flat[indices], axis=0)

    return atmospheric_light

def estimate_transmission(image, atmospheric_light, omega=0.95):

    normalized = image / np.maximum(atmospheric_light.reshape(1, 1, 3), 1e-6)
    dark = dark_channel(normalized)
    transmission = (1.0 - omega * dark)

    return transmission

def matting_laplacian(image, epsilon=1e-7):

    height, width, channels = image.shape
    window_size = 3
    window_area = window_size * window_size

    rows = []
    cols = []
    values = []

    identity = np.eye(window_area)

    for y in range(height - window_size + 1):
        for x in range(width - window_size + 1):

            # Extract a 3x3 color window
            window = image[y:y + window_size, x:x + window_size].reshape(window_area, channels)

            # Mean color
            mean = np.mean(window, axis=0)

            # Center the colors
            centered = window - mean

            # Color covariance
            covariance = (centered.T @ centered) / window_area

            # Regularize covariance
            covariance += (epsilon / window_area) * np.eye(channels)

            # Inverse covariance
            inverse_covariance = np.linalg.inv(covariance)

            # Local matting Laplacian
            local_matrix = identity - (1.0 / window_area) * (1.0 + centered @ inverse_covariance @ centered.T)

            # Convert window coordinates to image indices
            local_y, local_x = np.mgrid[y:y + window_size, x:x + window_size]

            indices = (local_y * width + local_x).reshape(-1)

            # Store sparse matrix entries
            rows.extend(np.repeat(indices, window_area))

            cols.extend(np.tile(indices, window_area))

            values.extend(local_matrix.reshape(-1))

    # Assemble sparse Laplacian
    laplacian = coo_matrix((np.asarray(values, dtype=np.float64),
                            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
                            shape=(height * width, height * width)).tocsr()
    return laplacian

def refine_transmission(image, transmission, max_refine_dim = 320, lambd = 1e-4, tolerance=1e-5, iter=100):

    """ old implementation
    original_height, original_width = transmission.shape

    # reduce image size to control memory use
    if max_refine_dim is not None:
        scale = min(1.0, max_refine_dim / max(original_height, original_width))
    else:
        scale = 1.0

    if scale < 1.0:
        new_width = max(3, int(original_width * scale))

        new_height = max(3, int(original_height * scale))

        small_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        small_transmission = cv2.resize(transmission, (new_width, new_height), interpolation=cv2.INTER_AREA)
    else:
        small_image = image
        small_transmission = transmission

    height, width = small_transmission.shape

    # Flatten initial transmission
    t_initial = small_transmission.reshape(-1).astype(np.float64)

    # Construct matting Laplacian
    laplacian = matting_laplacian(small_image.astype(np.float64))
    pixel_count = height * width

    
    # (L + lambda * I)t = lambda * t_initial
    system = (laplacian + lambd * eye(pixel_count, format="csr"))
    right_hand_side = (lambd * t_initial)

    # Diagonal preconditioner for conjugate gradient
    diagonal = system.diagonal()
    diagonal = np.maximum(diagonal, 1e-12)

    preconditioner = LinearOperator(system.shape, matvec=lambda x: x / diagonal)

    # Solve sparse linear system
    refined, info = cg(system, right_hand_side, M=preconditioner, rtol=tolerance, atol=0.0, maxiter=iter)

    if info < 0:
        raise RuntimeError("Conjugate gradient encountered an error")

    if info > 0:
        print("Warning: soft matting solver reached maximum iterations. Info:", info)

    refined = refined.reshape(height, width)

    # Resize transmission back to original dimensions
    if scale < 1.0:
        refined = cv2.resize(refined.astype(np.float32), (original_width, original_height), interpolation=cv2.INTER_LINEAR)

    refined = np.clip(refined, 0.0, 1.0)
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0

    refined = cv2.ximgproc.guidedFilter(guide=gray, src=transmission.astype(np.float32), radius=40, eps=1e-3)

    # Remove isolated transmission artifacts
    refined = np.clip(refined, 0.0, 1.0)
    refined = cv2.medianBlur(refined, 5)

    return refined 

def recover_image(image, atmospheric_light, transmission, t_min = 0.2):

    transmission = np.maximum(transmission, t_min)

    atmospheric_light = atmospheric_light.reshape(1, 1, 3)

    transmission = transmission[:, :, np.newaxis]

    recovered = (image - atmospheric_light) / transmission + atmospheric_light
    recovered = np.clip(recovered, 0.0, 1.0)

    return recovered

def enhance_with_DCP(image):

    # Convert image to float [0, 1]
    image_float = image.astype(np.float32) / 255.0

    # Calculate dark channel
    dark = dark_channel(image_float)

    # Estimate atmospheric light
    atmospheric_light = (estimate_atmospheric_light(image_float, dark))

    # Estimate initial transmission
    transmission = estimate_transmission(image_float,atmospheric_light)

    # Refine transmission using soft matting
    transmission = refine_transmission(image_float,transmission)

    # Recover scene radiance
    recovered = recover_image(image_float, atmospheric_light, transmission)

    # Convert to uint8
    recovered = np.clip(recovered * 255.0, 0, 255).astype(np.uint8)

    #correct color
    lab = cv2.cvtColor(recovered, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    a = cv2.add(a, 3)
    corrected = cv2.merge((l, a, b))
    result = cv2.cvtColor(corrected, cv2.COLOR_LAB2BGR)

    return result

"""
applies lime to a directory of images

use:
    python src/fog_enhancement.py \
        --input {directory path here (ex: data/yolo/exdark/images/test)} \
        --output {directory path here (ex: data/enhancement_results/exdark/dcp)}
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

        enhanced_image = enhance_with_DCP(image)

        r_path = path.relative_to(input_dir)
        output_path = output_dir / r_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        success = cv2.imwrite(str(output_path), enhanced_image)
        
        if success:
            processed += 1
        else: 
            print(f"{output_path} failed to save")
            failed += 1

    print("\n DCP complete...")
    print(f"{processed} images processed")
    print(f"{failed} images failed to be processed")
    

def main():
    parser = argparse.ArgumentParser(description="DCP image enhancement")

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

