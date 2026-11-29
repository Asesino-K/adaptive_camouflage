"""
Feature extraction module.
"""

import cv2
import numpy as np


def extract_color_features(rgb_image: np.ndarray, hsv_image: np.ndarray):
    """
    Extract basic color features.
    """
    mean_rgb = np.mean(rgb_image, axis=(0, 1))
    mean_hsv = np.mean(hsv_image, axis=(0, 1))

    r, g, b = rgb_image[:, :, 0], rgb_image[:, :, 1], rgb_image[:, :, 2]
    h, s, v = hsv_image[:, :, 0], hsv_image[:, :, 1], hsv_image[:, :, 2]

    total_pixels = rgb_image.shape[0] * rgb_image.shape[1]

    # Approximate color ratios
    green_mask = (g > r * 1.1) & (g > b * 1.1)
    blue_mask = (b > r * 1.1) & (b > g * 1.05)
    yellow_brown_mask = (r > b * 1.1) & (g > b * 1.05) & (r > 80) & (g > 60)

    features = {
        "mean_R": float(mean_rgb[0]),
        "mean_G": float(mean_rgb[1]),
        "mean_B": float(mean_rgb[2]),
        "mean_H": float(mean_hsv[0]),
        "mean_S": float(mean_hsv[1]),
        "mean_V": float(mean_hsv[2]),
        "green_ratio": float(np.sum(green_mask) / total_pixels),
        "blue_ratio": float(np.sum(blue_mask) / total_pixels),
        "yellow_brown_ratio": float(np.sum(yellow_brown_mask) / total_pixels),
    }

    return features


def extract_edge_features(gray_image: np.ndarray):
    """
    Extract edge density using Canny edge detector.
    """
    edges = cv2.Canny(gray_image, 80, 160)
    edge_density = np.sum(edges > 0) / edges.size

    return {
        "edge_density": float(edge_density)
    }


def extract_texture_features(gray_image: np.ndarray):
    """
    Extract simple texture features.
    """
    gray = gray_image.astype(np.float32)

    gray_variance = np.var(gray)

    laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
    laplacian_variance = laplacian.var()

    # Direction score: compare horizontal and vertical gradients
    sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

    gx = np.mean(np.abs(sobel_x))
    gy = np.mean(np.abs(sobel_y))

    direction_score = abs(gx - gy) / (gx + gy + 1e-6)

    return {
        "gray_variance": float(gray_variance),
        "laplacian_variance": float(laplacian_variance),
        "direction_score": float(direction_score),
    }


def extract_all_features(rgb_image, hsv_image, gray_image):
    """
    Extract all handcrafted features.
    """
    features = {}
    features.update(extract_color_features(rgb_image, hsv_image))
    features.update(extract_edge_features(gray_image))
    features.update(extract_texture_features(gray_image))
    return features


def feature_dict_to_vector(feature_dict):
    """
    Convert feature dictionary to fixed-order vector.
    """
    keys = [
        "mean_R", "mean_G", "mean_B",
        "mean_H", "mean_S", "mean_V",
        "green_ratio", "blue_ratio", "yellow_brown_ratio",
        "edge_density",
        "gray_variance", "laplacian_variance", "direction_score"
    ]

    return np.array([feature_dict[k] for k in keys], dtype=np.float32), keys
