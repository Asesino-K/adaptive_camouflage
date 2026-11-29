"""
Learn Composite Quality Score weights with the CRITIC objective weighting method.

CRITIC (Criteria Importance Through Intercriteria Correlation) estimates each
metric's objective weight from:
1. contrast intensity: metric standard deviation
2. conflict / non-redundancy: 1 - correlation with other metrics

No original dataset files are modified.

Usage:
    python3 experiments/learn_quality_weights_critic.py
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from game_api import generate_blended_pattern, predict_probabilities  # noqa: E402
from pattern_generator import generate_pattern  # noqa: E402


CLASSES = ["coral", "open_water", "rock", "sand", "seaweed"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
METRIC_NAMES = [
    "color_similarity",
    "histogram_similarity",
    "texture_similarity",
    "edge_similarity",
]


def collect_images(data_dir: Path, max_per_class: int) -> list[tuple[Path, str]]:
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
    img = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img).astype(np.float32)


def image_to_rgb(img: Image.Image, size: int) -> np.ndarray:
    img = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img).astype(np.float32)


def rgb_to_gray(arr: np.ndarray) -> np.ndarray:
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)


def color_similarity(bg: np.ndarray, pattern: np.ndarray) -> float:
    mean_bg = bg.mean(axis=(0, 1))
    mean_pat = pattern.mean(axis=(0, 1))
    max_dist = np.sqrt(3 * (255 ** 2))
    value = 1.0 - np.linalg.norm(mean_bg - mean_pat) / max_dist
    return float(np.clip(value, 0.0, 1.0))


def histogram_similarity(bg: np.ndarray, pattern: np.ndarray, bins: int = 32) -> float:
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


def texture_similarity(bg_gray: np.ndarray, pat_gray: np.ndarray) -> float:
    max_var = (255 ** 2) / 4
    diff_norm = min(abs(bg_gray.var() - pat_gray.var()) / max_var, 1.0)
    return float(np.clip(1.0 - diff_norm, 0.0, 1.0))


def edge_density(gray: np.ndarray) -> float:
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gray_u8, 80, 160)
    return float(np.mean(edges > 0))


def edge_similarity(bg_gray: np.ndarray, pat_gray: np.ndarray) -> float:
    diff = min(abs(edge_density(bg_gray) - edge_density(pat_gray)), 1.0)
    return float(np.clip(1.0 - diff, 0.0, 1.0))


def compute_metric_values(bg: np.ndarray, pattern: np.ndarray) -> dict[str, float]:
    bg_gray = rgb_to_gray(bg)
    pat_gray = rgb_to_gray(pattern)
    return {
        "color_similarity": color_similarity(bg, pattern),
        "histogram_similarity": histogram_similarity(bg, pattern),
        "texture_similarity": texture_similarity(bg_gray, pat_gray),
        "edge_similarity": edge_similarity(bg_gray, pat_gray),
    }


def compute_critic_weights(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return weights, std values, correlation matrix, and CRITIC information C."""
    x = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0)
    # Metrics are already benefit indicators in [0, 1]. Clip for safety.
    x = np.clip(x, 0.0, 1.0)

    std = np.std(x, axis=0, ddof=1)
    corr = np.corrcoef(x, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -1.0, 1.0)

    conflict = np.sum(1.0 - corr, axis=1)
    information = std * conflict
    total = information.sum()
    if total <= 1e-12:
        weights = np.ones(len(METRIC_NAMES), dtype=np.float64) / len(METRIC_NAMES)
    else:
        weights = information / total
    return weights, std, corr, information


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_correlation_matrix(path: Path, corr: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", *METRIC_NAMES])
        for name, row in zip(METRIC_NAMES, corr):
            writer.writerow([name, *[float(v) for v in row]])


def write_report(path: Path, weights: np.ndarray, std: np.ndarray, information: np.ndarray, corr: np.ndarray, rows: list[dict], data_dir: Path, max_per_class: int) -> None:
    order = sorted(zip(METRIC_NAMES, weights, std, information), key=lambda x: x[1], reverse=True)
    weight_lines = "\n".join(f"- {name}: {weight:.4f}" for name, weight, _, _ in order)
    high = order[0][0]
    low = order[-1][0]
    report = f"""# CRITIC 客观赋权报告

## 实验设置

- 数据目录：`{data_dir}`
- 每类最多采样：{max_per_class if max_per_class > 0 else "all"}
- Background-Pattern 样本组数：{len(rows)}
- 背景图片数：{len(set(row["image_path"] for row in rows))}
- 每张背景图生成两种图案：`top1` 与 `blended`

## 为什么不用人工固定权重

人工固定权重虽然直观，但容易受到主观经验影响，难以说明不同指标在当前数据集中的真实区分能力。CRITIC 方法根据指标自身的波动程度和指标之间的冗余关系自动赋权，可以让 Composite Quality Score 更有数据依据。

## CRITIC 方法原理

CRITIC 的核心思想是：如果一个指标在样本中变化越明显，说明它能提供更多区分信息；如果它与其他指标相关性越低，说明它提供的信息越不冗余。对第 j 个指标，计算：

`C_j = std_j * sum_k(1 - corr_jk)`

再归一化得到权重：

`w_j = C_j / sum_j(C_j)`

所有基础指标都已经转成 `[0, 1]` 范围，且越大表示越相似、质量越好。

## 最终权重

{weight_lines}

## 指标信息量

| Metric | Std | CRITIC information |
|---|---:|---:|
{chr(10).join(f"| {name} | {s:.4f} | {c:.4f} |" for name, _, s, c in order)}

## 哪些指标权重较高，为什么

本次实验中 `{high}` 权重最高，说明它在当前 Background-Pattern 样本中的波动较大，且与其他指标存在较强互补性；`{low}` 权重最低，说明它与其他指标的信息较重合，或在当前样本上的区分度相对有限。CRITIC 权重不是人工偏好，而是由指标标准差和相关性共同决定。

## 可以直接放进 PPT 的中文解释

为了避免综合伪装质量分数依赖人工拍脑袋设权重，本项目引入 CRITIC 客观赋权法。该方法先计算颜色相似度、直方图相似度、纹理相似度和边缘相似度在样本中的标准差，再结合指标之间的相关系数衡量信息冗余。标准差越大、与其他指标越不相关的指标，说明提供的信息越多，因此获得更高权重。最终权重完全由当前数据集和生成图案的统计特征决定，使 Composite Quality Score 更具客观性和可解释性。
"""
    path.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learn quality weights with CRITIC.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "test")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "quality_weight_learning")
    parser.add_argument("--config-path", type=Path, default=PROJECT_ROOT / "config" / "quality_weights.json")
    parser.add_argument("--backup-path", type=Path, default=PROJECT_ROOT / "config" / "quality_weights_backup.json")
    parser.add_argument("--max-per-class", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.config_path.parent.mkdir(parents=True, exist_ok=True)

    if args.config_path.exists() and not args.backup_path.exists():
        shutil.copy2(args.config_path, args.backup_path)

    items = collect_images(args.data_dir, args.max_per_class)
    if not items:
        raise RuntimeError(f"No dataset images found under {args.data_dir}")

    rows: list[dict] = []
    for image_path, true_label in items:
        bg = load_rgb(image_path, args.image_size)
        pil_img = Image.open(image_path).convert("RGB")
        pred_label, pred_prob, prob_dict = predict_probabilities(pil_img)
        top1_pattern = generate_pattern(pred_label, width=args.image_size, height=args.image_size, seed=42)
        blended_pattern, used_probs = generate_blended_pattern(prob_dict, width=args.image_size, height=args.image_size, top_k=args.top_k, seed=42)

        for pattern_type, pattern_img, weights in [
            ("top1", top1_pattern, {pred_label: 1.0}),
            ("blended", blended_pattern, used_probs),
        ]:
            pattern = image_to_rgb(pattern_img, args.image_size)
            metrics = compute_metric_values(bg, pattern)
            rows.append({
                "image_path": str(image_path.relative_to(PROJECT_ROOT)),
                "true_label": true_label,
                "pattern_type": pattern_type,
                "pred_label": pred_label,
                "pred_prob": pred_prob,
                "blend_weights_json": json.dumps(weights, sort_keys=True),
                **metrics,
            })

    values = np.asarray([[row[name] for name in METRIC_NAMES] for row in rows], dtype=np.float64)
    critic_weights, std, corr, information = compute_critic_weights(values)
    weight_map = {name: float(weight) for name, weight in zip(METRIC_NAMES, critic_weights)}

    for row in rows:
        row["critic_composite_quality"] = float(sum(row[name] * weight_map[name] for name in METRIC_NAMES))

    weights_payload = {
        "method": "CRITIC objective weighting",
        "metrics": weight_map,
        "formula": "C_j = std_j * sum(1 - corr_jk), w_j = C_j / sum(C_j)",
        "num_background_images": len(items),
        "num_background_pattern_pairs": len(rows),
        "metric_std": {name: float(value) for name, value in zip(METRIC_NAMES, std)},
        "critic_information": {name: float(value) for name, value in zip(METRIC_NAMES, information)},
    }

    weights_json = args.output_dir / "critic_weights.json"
    report_md = args.output_dir / "critic_weights_report.md"
    metric_csv = args.output_dir / "critic_metric_values.csv"
    corr_csv = args.output_dir / "critic_correlation_matrix.csv"

    weights_json.write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")
    args.config_path.write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")
    write_csv(metric_csv, rows)
    write_correlation_matrix(corr_csv, corr)
    write_report(report_md, critic_weights, std, information, corr, rows, args.data_dir, args.max_per_class)

    print("CRITIC weights:")
    for name, value in weight_map.items():
        print(f"  {name}: {value:.4f}")
    print(f"Background images: {len(items)}")
    print(f"Background-pattern pairs: {len(rows)}")
    print(f"Saved: {weights_json}")
    print(f"Saved: {report_md}")
    print(f"Saved: {metric_csv}")
    print(f"Saved: {corr_csv}")
    print(f"Saved config: {args.config_path}")
    print(f"Backup config: {args.backup_path}")


if __name__ == "__main__":
    main()
