"""
Camouflage pattern generation module.
"""

import numpy as np
from PIL import Image, ImageFilter


def normalize(arr):
    arr = arr.astype(np.float32)
    arr = arr - arr.min()
    arr = arr / (arr.max() + 1e-8)
    return arr


def generate_value_noise(width, height, scale=32, octaves=4, seed=None):
    """
    Generate smooth value noise using vectorized numpy interpolation.
    This is much faster than nested Python loops.
    """
    rng = np.random.default_rng(seed)
    total = np.zeros((height, width), dtype=np.float32)

    amplitude = 1.0
    max_amplitude = 0.0

    yy, xx = np.mgrid[0:height, 0:width]

    for octave in range(octaves):
        step = max(2, int(scale / (2 ** octave)))

        grid_w = width // step + 3
        grid_h = height // step + 3
        grid = rng.random((grid_h, grid_w), dtype=np.float32)

        gx = xx / step
        gy = yy / step

        x0 = gx.astype(np.int32)
        y0 = gy.astype(np.int32)

        xf = gx - x0
        yf = gy - y0

        # Smoothstep interpolation
        xf = xf * xf * (3 - 2 * xf)
        yf = yf * yf * (3 - 2 * yf)

        v00 = grid[y0, x0]
        v10 = grid[y0, x0 + 1]
        v01 = grid[y0 + 1, x0]
        v11 = grid[y0 + 1, x0 + 1]

        v0 = v00 * (1 - xf) + v10 * xf
        v1 = v01 * (1 - xf) + v11 * xf

        layer = v0 * (1 - yf) + v1 * yf

        total += layer * amplitude
        max_amplitude += amplitude
        amplitude *= 0.5

    return normalize(total / max_amplitude)

def apply_palette(noise, palette):
    """
    Map noise values to color palette.
    """
    h, w = noise.shape
    output = np.zeros((h, w, 3), dtype=np.uint8)

    thresholds = np.linspace(0, 1, len(palette) + 1)

    for i, color in enumerate(palette):
        mask = (noise >= thresholds[i]) & (noise < thresholds[i + 1])
        output[mask] = color

    output[noise >= thresholds[-2]] = palette[-1]
    return output


def generate_sand_pattern(width=512, height=512, seed=None):
    rng = np.random.default_rng(seed)
    base = np.zeros((height, width, 3), dtype=np.uint8)
    base[:, :] = np.array([190, 165, 110], dtype=np.uint8)

    noise = rng.normal(0, 15, size=(height, width, 1))
    pattern = np.clip(base + noise, 0, 255).astype(np.uint8)

    # small darker grains
    grain_mask = rng.random((height, width)) > 0.965
    pattern[grain_mask] = np.array([105, 85, 55], dtype=np.uint8)

    return Image.fromarray(pattern).filter(ImageFilter.GaussianBlur(0.6))


def generate_rock_pattern(width=512, height=512, seed=None):
    noise = generate_value_noise(width, height, scale=96, octaves=5, seed=seed)
    palette = [
        [45, 42, 38],
        [80, 72, 63],
        [120, 105, 85],
        [165, 145, 110],
    ]
    pattern = apply_palette(noise, palette)
    return Image.fromarray(pattern).filter(ImageFilter.GaussianBlur(0.8))


def generate_seaweed_pattern(width=512, height=512, seed=None):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]

    waves = np.sin(x / 18 + np.sin(y / 40) * 2.0)
    noise = generate_value_noise(width, height, scale=64, octaves=3, seed=seed)

    combined = normalize(waves + noise * 1.2)

    palette = [
        [12, 40, 30],
        [22, 75, 45],
        [35, 105, 58],
        [70, 130, 75],
    ]

    pattern = apply_palette(combined, palette)

    # darker vertical streaks
    for _ in range(20):
        x0 = int(rng.integers(0, width))
        thickness = int(rng.integers(2, 6))
        pattern[:, max(0, x0-thickness):min(width, x0+thickness)] = np.clip(
            pattern[:, max(0, x0-thickness):min(width, x0+thickness)] * 0.7,
            0,
            255
        )

    return Image.fromarray(pattern).filter(ImageFilter.GaussianBlur(0.8))


def generate_open_water_pattern(width=512, height=512, seed=None):
    """
    Generate open water camouflage pattern.

    Output shape:
        height x width x 3
    """
    noise = generate_value_noise(width, height, scale=128, octaves=3, seed=seed)

    # vertical gradient: shape (height, 1)
    y = np.linspace(0, 1, height, dtype=np.float32).reshape(height, 1)

    # expand gradient to full image width: shape (height, width)
    gradient = np.repeat(y, width, axis=1)

    base_r = 20 + 10 * noise
    base_g = 80 + 45 * (1 - gradient) + 15 * noise
    base_b = 130 + 80 * (1 - gradient) + 20 * noise

    pattern = np.stack([base_r, base_g, base_b], axis=-1)

    pattern = np.clip(pattern, 0, 255).astype(np.uint8)

    return Image.fromarray(pattern).filter(ImageFilter.GaussianBlur(1.0))

def generate_coral_pattern(width=512, height=512, seed=None):
    noise1 = generate_value_noise(width, height, scale=64, octaves=4, seed=seed)
    noise2 = generate_value_noise(width, height, scale=24, octaves=3, seed=None if seed is None else seed + 10)

    combined = normalize(noise1 * 0.7 + noise2 * 0.3)

    palette = [
        [65, 35, 55],
        [120, 55, 75],
        [185, 95, 85],
        [230, 160, 120],
        [80, 120, 115],
    ]

    pattern = apply_palette(combined, palette)
    return Image.fromarray(pattern).filter(ImageFilter.GaussianBlur(0.7))


def generate_pattern(category: str, width=512, height=512, seed=None):
    """
    Generate camouflage pattern according to category.
    """
    if category == "sand":
        return generate_sand_pattern(width, height, seed)
    if category == "rock":
        return generate_rock_pattern(width, height, seed)
    if category == "seaweed":
        return generate_seaweed_pattern(width, height, seed)
    if category == "open_water":
        return generate_open_water_pattern(width, height, seed)
    if category == "coral":
        return generate_coral_pattern(width, height, seed)

    raise ValueError(f"Unknown category: {category}")
