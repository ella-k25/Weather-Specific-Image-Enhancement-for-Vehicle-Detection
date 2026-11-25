"""
be sure to run: pip install pytest
run test with python -m pytest test/test_clahe.py -s
""" 

import cv2
import numpy as np
import pytest
from pathlib import Path

from src.clahe_enhancement import enhance_with_clahe

def test_clahe():
    image_path = "test/fog_image.jpg"
    img = cv2.imread(image_path)
  
    if img is None:
        raise FileNotFoundError(f"couldnt load image: {image_path}")
    original = img.copy()

    enhanced = enhance_with_clahe(img)

    #save before and after images
    output_dir = Path("test/clahe_test_images")
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "before.png"), original)
    cv2.imwrite(str(output_dir / "after.png"), enhanced)


    #test image is returned
    assert enhanced is not None
    #test shape is preserved
    assert enhanced.shape == img.shape

    #test pixels are valid 
    assert enhanced.min() >= 0
    assert enhanced.max() <= 255

    print("All test passed for CLAHE")


