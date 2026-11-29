"""
Learn data-driven weights for Composite Quality Score.

This experiment does not modify the original dataset or the existing
camouflage quality implementation. It samples underwater background images,
generates Top-1 and probability-blended camouflage patterns, constructs a
pseudo quality target from image similarity, and learns four non-negative
weights:

    Q_pred = w1 * ColorMatch
           + w2 * BrightnessMatch
           + w3 * TextureMatch
           + w4 * EdgeMatch

Constraints:
    w_i >= 0, sum(w_i) = 1

Usage:
    python experiments/learn_quality_weights.py
    python experiments/learn_quality_weights.py --max-per-class 20
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from game_api import generate_blended_pattern, predict_probabilities  # noqa: E402
from pattern_generator import generate_pattern  # noqa: E402


CLASSES = ["coral", "open_water", "rock", "sand", "seaweed"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(data_dir: Path, max_per_class: int) -> list[tuple[Path, str]]:
    """Collect a balanced subset from data_dir/<class>."""
    items: list[tuple[Path, str]] = []
    for cls in CLASSES:
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            continue
        paths = [p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in VALID_EXTS]
        if max_per_class > 0:
            paths = paths[:max_per_class]
        items.extend((p, cls) for p in paths)
    return items


def load_rgb(path: Path, size: int) -> np.ndarray:
    """Load image as RGB float32 array in [0, 255]."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img).astype(np.float32)


def pil_to_rgb_array(img: Image.Image, size: int) -> np.ndarray:
    img = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img).astype(np.float32)


def rgb_to_gray(arr: np.ndarray) -> np.ndarray:
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)


def normalized_color_distance(bg: np.ndarray, pattern: np.ndarray) -> float:
    mean_bg = bg.mean(axis=(0, 1))
    mean_pat = pattern.mean(axis=(0, 1))
    max_dist = np.sqrt(3 * (255 ** 2))
    return float(np.linalg.norm(mean_bg - mean_pat) / max_dist)


def brightness_difference_norm(bg_gray: np.ndarray, pat_gray: np.ndarray) -> float:
    return float(min(abs(bg_gray.mean() - pat_gray.mean()) / 255.0, 1.0))


def texture_variance_diff_norm(bg_gray: np.ndarray, pat_gray: np.ndarray) -> float:
    max_var = (255 ** 2) / 4
    return float(min(abs(bg_gray.var() - pat_gray.var()) / max_var, 1.0))


def edge_strength(gray: np.ndarray) -> float:
    """Mean Canny edge density in [0, 1]."""
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gray_u8, 80, 160)
    return float(np.mean(edges > 0))


def edge_density_diff_norm(bg_gray: np.ndarray, pat_gray: np.ndarray) -> float:
    return float(min(abs(edge_strength(bg_gray) - edge_strength(pat_gray)), 1.0))


def histogram_similarity(bg: np.ndarray, pattern: np.ndarray, bins: int = 32) -> float:
    """RGB histogram correlation normalized from [-1, 1] to [0, 1]."""
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
    pat_u8 = np.clip(pattern, 0, 255).astype(np.uint8)
    hist_bg = cv2.calcHist(
        [cv2.cvtColor(bg_u8, cv2.COLOR_RGB2BGR)],
        [0, 1, 2],
        None,
        [bins, bins, bins],
        [0, 256, 0, 256, 0, 256],
    )
    hist_pat = cv2.calcHist(
        [cv2.cvtColor(pat_u8, cv2.COLOR_RGB2BGR)],
        [0, 1, 2],
        None,
        [bins, bins, bins],
        [0, 256, 0, 256, 0, 256],
    )
    cv2.normalize(hist_bg, hist_bg)
    cv2.normalize(hist_pat, hist_pat)
    corr = cv2.compareHist(hist_bg, hist_pat, cv2.HISTCMP_CORREL)
    if not np.isfinite(corr):
        return 0.5
    return float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))


def ssim_like(bg_gray: np.ndarray, pat_gray: np.ndarray) -> float:
    """
    Lightweight global SSIM-like score.

    It approximates SSIM with global luminance, contrast, and covariance terms.
    This avoids adding skimage as a dependency while preserving a structure-aware
    pseudo target component.
    """
    x = bg_gray.astype(np.float64)
    y = pat_gray.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mux = x.mean()
    muy = y.mean()
    varx = x.var()
    vary = y.var()
    cov = ((x - mux) * (y - muy)).mean()

    numerator = (2 * mux * muy + c1) * (2 * cov + c2)
    denominator = (mux**2 + muy**2 + c1) * (varx + vary + c2)
    if denominator <= 1e-12:
        return 0.0
    return float(np.clip((numerator / denominator + 1.0) / 2.0, 0.0, 1.0))


def compute_metrics(bg: np.ndarray, pattern: np.ndarray) -> dict[str, float]:
    bg_gray = rgb_to_gray(bg)
    pat_gray = rgb_to_gray(pattern)

    color_match = 1.0 - normalized_color_distance(bg, pattern)
    brightness_match = 1.0 - brightness_difference_norm(bg_gray, pat_gray)
    texture_match = 1.0 - texture_variance_diff_norm(bg_gray, pat_gray)
    edge_match = 1.0 - edge_density_diff_norm(bg_gray, pat_gray)
    hist_sim = histogram_similarity(bg, pattern)
    structure = ssim_like(bg_gray, pat_gray)

    pseudo_quality = (
        0.5 * structure
        + 0.3 * hist_sim
        + 0.2 * texture_match
    )

    return {
        "color_match": float(np.clip(color_match, 0.0, 1.0)),
        "brightness_match": float(np.clip(brightness_match, 0.0, 1.0)),
        "texture_match": float(np.clip(texture_match, 0.0, 1.0)),
        "edge_match": float(np.clip(edge_match, 0.0, 1.0)),
        "ssim_like": structure,
        "histogram_similarity": hist_sim,
        "pseudo_quality": float(np.clip(pseudo_quality, 0.0, 1.0)),
    }


def make_patterns(image_path: Path, size: int, top_k: int) -> tuple[str, float, dict[str, float], dict[str, float], Image.Image, Image.Image]:
    image = Image.open(image_path).convert("RGB")
    pred_label, pred_prob, prob_dict = predict_probabilities(image)
    top1_pattern = generate_pattern(pred_label, width=size, height=size, seed=42)
    blended_pattern, used_probs = generate_blended_pattern(prob_dict, width=size, height=size, top_k=top_k, seed=42)
    return pred_label, pred_prob, prob_dict, used_probs, top1_pattern, blended_pattern


def learn_weights(feature_matrix: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Learn non-negative weights summing to one using constrained least squares."""
    feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=1.0, neginf=0.0)
    target = np.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0)
    n_features = feature_matrix.shape[1]
    initial = np.ones(n_features, dtype=np.float64) / n_features

    def objective(w: np.ndarray) -> float:
        pred = feature_matrix @ w
        return float(np.mean((pred - target) ** 2))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0) for _ in range(n_features)]
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if result.success:
        weights = np.clip(result.x, 0.0, 1.0)
    else:
        # Deterministic fallback: enumerate normalized non-negative weights.
        # Step 0.01 gives enough resolution for reporting while remaining fast.
        best_weights = initial
        best_loss = float("inf")
        grid_total = 100
        for i in range(grid_total + 1):
            for j in range(grid_total - i + 1):
                for k in range(grid_total - i - j + 1):
                    l = grid_total - i - j - k
                    candidate = np.array([i, j, k, l], dtype=np.float64) / grid_total
                    loss = objective(candidate)
                    if loss < best_loss:
                        best_loss = loss
                        best_weights = candidate
        weights = best_weights

    weights = weights / weights.sum()
    predictions = feature_matrix @ weights
    mse = float(np.mean((predictions - target) ** 2))
    corr = float(np.corrcoef(predictions, target)[0, 1]) if len(target) > 1 else 0.0
    return weights, mse, corr


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No rows to write.")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, weights: np.ndarray, rows: list[dict], mse: float, corr: float, data_dir: Path, max_per_class: int) -> None:
    num_backgrounds = len({row["image_path"] for row in rows})
    num_pairs = len(rows)
    w_color, w_brightness, w_texture, w_edge = weights
    report = f"""# Composite Quality Score 权重学习报告

## 实验设置

- 数据目录：`{data_dir}`
- 每类最多采样：{max_per_class if max_per_class > 0 else "all"}
- Background-Pattern 样本组数：{num_pairs}
- 背景图片数：{num_backgrounds}
- 每张背景图生成两种图案：`top1` 与 `blended`
- 优化方法：非负线性回归，约束 `w_i >= 0` 且 `sum(w_i) = 1`

## 四个基础指标定义

- Color Match：`1 - normalized mean RGB color distance`，越大表示平均颜色越接近。
- Brightness Match：`1 - normalized mean grayscale brightness difference`，越大表示整体亮度越接近。
- Texture Match：`1 - normalized grayscale variance difference`，越大表示纹理强度越接近。
- Edge Match：`1 - edge density difference`，边缘密度由 Canny 边缘比例计算，越大表示结构边缘复杂度越接近。

## Pseudo Quality Target 定义

本实验不使用人工评分，而是用图像相似度构造伪标签：

`Q_pseudo = 0.5 * SSIM_like + 0.3 * Color Histogram Similarity + 0.2 * Texture Similarity`

其中 `SSIM_like` 是基于灰度图全局亮度、对比度和协方差的轻量结构相似度近似；Color Histogram Similarity 使用 RGB 直方图相关性并归一化到 `[0, 1]`；Texture Similarity 使用灰度方差差异转成相似度。

## 学习得到的权重

- w1 Color Match = {w_color:.4f}
- w2 Brightness Match = {w_brightness:.4f}
- w3 Texture Match = {w_texture:.4f}
- w4 Edge Match = {w_edge:.4f}

训练拟合结果：

- MSE = {mse:.6f}
- Pearson correlation = {corr:.4f}

## 为什么这些权重合理

学习目标同时包含结构相似度、颜色直方图相似度和纹理相似度，因此最终权重会倾向于保留对整体亮度/颜色一致性和纹理结构的共同约束。若某个指标权重较高，说明它在当前数据集的背景-图案匹配中更能解释伪标签变化；若权重较低，说明该指标与伪标签中其他指标存在冗余，或对当前生成图案的区分度较弱。

## 可直接放进 PPT 的中文解释

为了避免 Composite Quality Score 的权重完全依赖人工设定，本实验使用数据驱动方式学习颜色、亮度、纹理和边缘四个指标的贡献。我们对数据集背景图生成 Top-1 与概率融合伪装纹理，并用结构相似度、颜色直方图相似度和纹理相似度构造无需人工标注的 pseudo quality target。随后在非负且权重和为 1 的约束下进行线性回归，得到四个指标的归一化权重。该方法使综合评分更贴合当前数据集和图案生成策略，同时保持公式可解释。
"""
    path.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learn Composite Quality Score weights.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "test")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "quality_weight_learning")
    parser.add_argument("--config-path", type=Path, default=PROJECT_ROOT / "config" / "quality_weights.json")
    parser.add_argument("--max-per-class", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.config_path.parent.mkdir(parents=True, exist_ok=True)

    items = collect_images(args.data_dir, max_per_class=args.max_per_class)
    if not items:
        raise RuntimeError(f"No images found under {args.data_dir}")

    rows: list[dict] = []
    for image_path, true_label in items:
        bg = load_rgb(image_path, size=args.image_size)
        pred_label, pred_prob, prob_dict, used_probs, top1_pattern, blended_pattern = make_patterns(
            image_path,
            size=args.image_size,
            top_k=args.top_k,
        )

        pattern_items = [
            ("top1", top1_pattern, {pred_label: 1.0}),
            ("blended", blended_pattern, used_probs),
        ]

        for pattern_type, pattern_img, blend_weights in pattern_items:
            pat = pil_to_rgb_array(pattern_img, size=args.image_size)
            metrics = compute_metrics(bg, pat)
            rows.append({
                "image_path": str(image_path.relative_to(PROJECT_ROOT)),
                "true_label": true_label,
                "pattern_type": pattern_type,
                "pred_label": pred_label,
                "pred_prob": pred_prob,
                "blend_weights_json": json.dumps(blend_weights, sort_keys=True),
                **metrics,
            })

    feature_cols = ["color_match", "brightness_match", "texture_match", "edge_match"]
    x = np.asarray([[float(row[col]) for col in feature_cols] for row in rows], dtype=np.float64)
    y = np.asarray([float(row["pseudo_quality"]) for row in rows], dtype=np.float64)
    weights, mse, corr = learn_weights(x, y)
    y_pred = x @ weights

    for row, pred in zip(rows, y_pred):
        row["learned_quality_pred"] = float(pred)
        row["learned_quality_error"] = float(pred - float(row["pseudo_quality"]))

    results_csv = args.output_dir / "quality_weight_learning_results.csv"
    weights_json = args.output_dir / "learned_weights.json"
    report_md = args.output_dir / "learned_weights_report.md"

    write_csv(results_csv, rows)

    payload = {
        "color_match_weight": float(weights[0]),
        "brightness_match_weight": float(weights[1]),
        "texture_match_weight": float(weights[2]),
        "edge_match_weight": float(weights[3]),
        "method": "non-negative least squares with normalized weights",
        "target": "pseudo quality constructed from image similarity",
        "num_background_images": len(items),
        "num_background_pattern_pairs": len(rows),
        "mse": mse,
        "pearson_correlation": corr,
        "feature_order": feature_cols,
        "pseudo_target_formula": "0.5 * SSIM_like + 0.3 * Color Histogram Similarity + 0.2 * Texture Similarity",
    }
    weights_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(report_md, weights, rows, mse, corr, args.data_dir, args.max_per_class)

    print(f"Background images: {len(items)}")
    print(f"Background-pattern pairs: {len(rows)}")
    print("Learned weights:")
    print(f"  color_match_weight      = {weights[0]:.4f}")
    print(f"  brightness_match_weight = {weights[1]:.4f}")
    print(f"  texture_match_weight    = {weights[2]:.4f}")
    print(f"  edge_match_weight       = {weights[3]:.4f}")
    print(f"MSE: {mse:.6f}")
    print(f"Pearson correlation: {corr:.4f}")
    print(f"Saved: {weights_json}")
    print(f"Saved: {report_md}")
    print(f"Saved: {results_csv}")
    print(f"Saved: {args.config_path}")


if __name__ == "__main__":
    main()
