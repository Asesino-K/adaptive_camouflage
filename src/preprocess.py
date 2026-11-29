"""
Image preprocessing module.
"""

import cv2
import numpy as np


def read_image(image_path: str):
    """
    Read an image from path.

    Args:
        image_path: Path to image.

    Returns:
        RGB image as numpy array.
    """
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb


def resize_image(image: np.ndarray, size=(224, 224)):
    """
    Resize image to fixed size.
    """
    return cv2.resize(image, size)


def rgb_to_hsv(image: np.ndarray):
    """
    Convert RGB image to HSV.
    """
    return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


def rgb_to_gray(image: np.ndarray):
    """
    Convert RGB image to grayscale.
    """
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def preprocess_image(image_path: str, size=(224, 224)):
    """
    Full preprocessing pipeline.

    Returns:
        resized_rgb, hsv, gray
    """
    image = read_image(image_path)
    image = resize_image(image, size)
    hsv = rgb_to_hsv(image)
    gray = rgb_to_gray(image)
    return image, hsv, gray
