"""
Camouflage quality evaluation.

This script evaluates how similar generated camouflage patterns are to
the input background image.

It compares:
1. Input background vs Top-1 generated pattern
2. Input background vs Probability-blended generated pattern

Input:
    outputs/blended_patterns/blended_summary.csv

Required columns:
    image
    true_label
    pred_label
    top1_pattern_path
    blended_pattern_path

Output:
    outputs/camouflage_quality/
        camouflage_quality_results.csv
        quality_summary_by_pattern_type.csv
        quality_summary_by_class.csv
        quality_comparison.png
        quality_by_class.png

Usage:
    python src/camouflage_quality.py
"""

from pathlib import Path
import argparse
import csv
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUALITY_WEIGHTS_PATH = PROJECT_ROOT / "config" / "quality_weights.json"
DEFAULT_QUALITY_WEIGHTS = {
    "color_similarity": 0.25,
    "histogram_similarity": 0.25,
    "texture_similarity": 0.25,
    "edge_similarity": 0.25,
}


def load_quality_weights(config_path=QUALITY_WEIGHTS_PATH):
    """
    Load CRITIC quality weights from config/quality_weights.json.

    Fallback is equal weights so old evaluations still run when the config is
    unavailable.
    """
    path = Path(config_path)
    if not path.exists():
        return DEFAULT_QUALITY_WEIGHTS.copy(), "equal weights fallback"

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        weights = {
            name: float(metrics[name])
            for name in DEFAULT_QUALITY_WEIGHTS
            if name in metrics
        }
        if set(weights) != set(DEFAULT_QUALITY_WEIGHTS):
            raise ValueError("Missing quality weight keys.")
        total = sum(max(v, 0.0) for v in weights.values())
        if total <= 1e-12:
            raise ValueError("Quality weights sum to zero.")
        weights = {k: max(v, 0.0) / total for k, v in weights.items()}
        return weights, payload.get("method", "configured quality weights")
    except Exception as exc:  # noqa: BLE001
        print(f"[Warning] Could not load quality weights from {path}: {exc}")
        return DEFAULT_QUALITY_WEIGHTS.copy(), "equal weights fallback"


def read_rgb_image(path, size=(512, 512)):
    """
    Read image as RGB numpy array.
    """
    path = Path(path)
    image_bgr = cv2.imread(str(path))

    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    image_bgr = cv2.resize(image_bgr, size)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    return image_rgb


def rgb_to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def mean_color_distance(img1, img2):
    """
    Euclidean distance between mean RGB colors.

    Smaller is better.
    """
    mean1 = np.mean(img1.astype(np.float32), axis=(0, 1))
    mean2 = np.mean(img2.astype(np.float32), axis=(0, 1))

    dist = np.linalg.norm(mean1 - mean2)

    # normalized by maximum possible RGB distance sqrt(3 * 255^2)
    max_dist = np.sqrt(3 * (255 ** 2))
    norm_dist = dist / max_dist

    return float(dist), float(norm_dist)


def color_histogram_similarity(img1, img2, bins=32):
    """
    RGB histogram correlation using OpenCV compareHist.

    Larger is better.
    Range is usually [-1, 1], where 1 means most similar.
    """
    hist1 = cv2.calcHist(
        [cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)],
        [0, 1, 2],
        None,
        [bins, bins, bins],
        [0, 256, 0, 256, 0, 256],
    )

    hist2 = cv2.calcHist(
        [cv2.cvtColor(img2, cv2.COLOR_RGB2BGR)],
        [0, 1, 2],
        None,
        [bins, bins, bins],
        [0, 256, 0, 256, 0, 256],
    )

    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)

    corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

    # Normalize correlation from [-1, 1] to [0, 1]
    corr_norm = (corr + 1.0) / 2.0

    return float(corr), float(corr_norm)


def gray_variance(gray):
    return float(np.var(gray.astype(np.float32)))


def edge_density(gray, threshold1=80, threshold2=160):
    """
    Edge density using Canny edge detection.

    Larger means more edge pixels.
    """
    edges = cv2.Canny(gray, threshold1, threshold2)
    return float(np.sum(edges > 0) / edges.size)


def texture_metrics(img1, img2):
    """
    Compare gray variance and edge density.

    Smaller differences are better.
    """
    gray1 = rgb_to_gray(img1)
    gray2 = rgb_to_gray(img2)

    var1 = gray_variance(gray1)
    var2 = gray_variance(gray2)

    edge1 = edge_density(gray1)
    edge2 = edge_density(gray2)

    var_diff = abs(var1 - var2)
    edge_diff = abs(edge1 - edge2)

    # Normalize gray variance difference.
    # Max theoretical variance for 8-bit image is about 16256.25.
    max_var = (255 ** 2) / 4
    var_diff_norm = min(var_diff / max_var, 1.0)

    # Edge density is already in [0, 1].
    edge_diff_norm = min(edge_diff, 1.0)

    return {
        "background_gray_variance": var1,
        "pattern_gray_variance": var2,
        "texture_variance_diff": float(var_diff),
        "texture_variance_diff_norm": float(var_diff_norm),
        "background_edge_density": edge1,
        "pattern_edge_density": edge2,
        "edge_density_diff": float(edge_diff),
        "edge_density_diff_norm": float(edge_diff_norm),
    }


def composite_quality_score(
    color_distance_norm,
    hist_corr_norm,
    texture_variance_diff_norm,
    edge_density_diff_norm,
):
    """
    Composite camouflage quality score in [0, 1], larger is better.

    Components:
    - color similarity: 1 - normalized color distance
    - histogram similarity: normalized histogram correlation
    - texture similarity: 1 - normalized texture variance difference
    - edge similarity: 1 - edge density difference

    Weights are loaded from config/quality_weights.json when available. The
    expected current method is CRITIC objective weighting.
    """
    color_similarity = 1.0 - color_distance_norm
    texture_similarity = 1.0 - texture_variance_diff_norm
    edge_similarity = 1.0 - edge_density_diff_norm
    weights, _method = load_quality_weights()

    score = (
        weights["color_similarity"] * color_similarity
        + weights["histogram_similarity"] * hist_corr_norm
        + weights["texture_similarity"] * texture_similarity
        + weights["edge_similarity"] * edge_similarity
    )

    return float(np.clip(score, 0.0, 1.0))


def evaluate_pair(background_path, pattern_path, size=(512, 512)):
    """
    Evaluate one background-pattern pair.
    """
    background = read_rgb_image(background_path, size=size)
    pattern = read_rgb_image(pattern_path, size=size)

    color_dist, color_dist_norm = mean_color_distance(background, pattern)
    hist_corr, hist_corr_norm = color_histogram_similarity(background, pattern)
    tex = texture_metrics(background, pattern)

    score = composite_quality_score(
        color_distance_norm=color_dist_norm,
        hist_corr_norm=hist_corr_norm,
        texture_variance_diff_norm=tex["texture_variance_diff_norm"],
        edge_density_diff_norm=tex["edge_density_diff_norm"],
    )
    weights, method = load_quality_weights()

    result = {
        "color_distance": color_dist,
        "color_distance_norm": color_dist_norm,
        "histogram_correlation": hist_corr,
        "histogram_correlation_norm": hist_corr_norm,
        "camouflage_quality_score": score,
        "quality_weighting_method": method,
        "quality_weight_color_similarity": weights["color_similarity"],
        "quality_weight_histogram_similarity": weights["histogram_similarity"],
        "quality_weight_texture_similarity": weights["texture_similarity"],
        "quality_weight_edge_similarity": weights["edge_similarity"],
    }

    result.update(tex)

    return result


def evaluate_from_blended_summary(
    blended_summary_csv="outputs/blended_patterns/blended_summary.csv",
    output_dir="outputs/camouflage_quality",
    size=(512, 512),
):
    """
    Evaluate all generated top-1 and blended patterns.
    """
    blended_summary_csv = Path(blended_summary_csv)

    if not blended_summary_csv.exists():
        raise FileNotFoundError(
            f"{blended_summary_csv} not found. "
            "Run python src/blended_pattern.py --max_per_class -1 --top_k 3 first."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(blended_summary_csv)

    required_cols = [
        "image",
        "true_label",
        "pred_label",
        "top1_pattern_path",
        "blended_pattern_path",
    ]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column in blended summary: {col}")

    rows = []

    print("=" * 80)
    print("Camouflage quality evaluation")
    print("=" * 80)
    print(f"Input CSV: {blended_summary_csv}")
    print(f"Samples: {len(df)}")

    for idx, row in df.iterrows():
        image_path = row["image"]
        true_label = row["true_label"]
        pred_label = row["pred_label"]
        correct = bool(row.get("correct", true_label == pred_label))

        pattern_pairs = [
            ("top1", row["top1_pattern_path"]),
            ("blended", row["blended_pattern_path"]),
        ]

        for pattern_type, pattern_path in pattern_pairs:
            try:
                metrics = evaluate_pair(
                    background_path=image_path,
                    pattern_path=pattern_path,
                    size=size,
                )

                out_row = {
                    "image": image_path,
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "correct": correct,
                    "pattern_type": pattern_type,
                    "pattern_path": pattern_path,
                }

                # Include probabilities if present
                for col in df.columns:
                    if col.startswith("prob_") or col.startswith("blend_weight_"):
                        out_row[col] = row[col]

                out_row.update(metrics)
                rows.append(out_row)

                print(
                    f"[OK] {Path(image_path).name} | "
                    f"{pattern_type} | "
                    f"score={metrics['camouflage_quality_score']:.4f} | "
                    f"color_dist={metrics['color_distance_norm']:.4f} | "
                    f"hist={metrics['histogram_correlation_norm']:.4f}"
                )

            except Exception as e:
                print(f"[Error] {image_path} vs {pattern_path}: {e}")

    results_csv = output_dir / "camouflage_quality_results.csv"
    save_csv(rows, results_csv)

    summary_type = summarize_by_pattern_type(rows)
    summary_type_csv = output_dir / "quality_summary_by_pattern_type.csv"
    save_csv(summary_type, summary_type_csv)

    summary_class = summarize_by_class(rows)
    summary_class_csv = output_dir / "quality_summary_by_class.csv"
    save_csv(summary_class, summary_class_csv)

    plot_quality_comparison(summary_type, output_dir / "quality_comparison.png")
    plot_quality_by_class(summary_class, output_dir / "quality_by_class.png")

    print("=" * 80)
    print("Finished")
    print("=" * 80)
    print(f"Detailed results: {results_csv}")
    print(f"Pattern type summary: {summary_type_csv}")
    print(f"Class summary: {summary_class_csv}")
    print(f"Quality comparison plot: {output_dir / 'quality_comparison.png'}")
    print(f"Quality by class plot: {output_dir / 'quality_by_class.png'}")


def save_csv(rows, path):
    if not rows:
        return

    # collect all keys
    keys = []
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize_by_pattern_type(rows):
    """
    Summarize metrics by top1 vs blended.
    """
    df = pd.DataFrame(rows)

    metrics = [
        "color_distance_norm",
        "histogram_correlation_norm",
        "texture_variance_diff_norm",
        "edge_density_diff_norm",
        "camouflage_quality_score",
    ]

    summary_rows = []

    for pattern_type, group in df.groupby("pattern_type"):
        out = {
            "pattern_type": pattern_type,
            "num_samples": len(group),
        }

        for m in metrics:
            out[f"mean_{m}"] = float(group[m].mean())
            out[f"std_{m}"] = float(group[m].std())

        summary_rows.append(out)

    return summary_rows


def summarize_by_class(rows):
    """
    Summarize metrics by true class and pattern type.
    """
    df = pd.DataFrame(rows)

    metrics = [
        "color_distance_norm",
        "histogram_correlation_norm",
        "texture_variance_diff_norm",
        "edge_density_diff_norm",
        "camouflage_quality_score",
    ]

    summary_rows = []

    for (true_label, pattern_type), group in df.groupby(["true_label", "pattern_type"]):
        out = {
            "true_label": true_label,
            "pattern_type": pattern_type,
            "num_samples": len(group),
        }

        for m in metrics:
            out[f"mean_{m}"] = float(group[m].mean())
            out[f"std_{m}"] = float(group[m].std())

        summary_rows.append(out)

    return summary_rows


def plot_quality_comparison(summary_rows, save_path):
    """
    Plot mean quality score for top1 vs blended.
    """
    if not summary_rows:
        return

    df = pd.DataFrame(summary_rows)

    plt.figure(figsize=(7, 5))
    plt.bar(df["pattern_type"], df["mean_camouflage_quality_score"])
    plt.ylim(0, 1)
    plt.ylabel("Mean Camouflage Quality Score")
    plt.xlabel("Pattern Type")
    plt.title("Top-1 vs Probability-blended Pattern Quality")

    for i, v in enumerate(df["mean_camouflage_quality_score"]):
        plt.text(i, v + 0.02, f"{v:.3f}", ha="center")

    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_quality_by_class(summary_rows, save_path):
    """
    Plot quality score by class and pattern type.
    """
    if not summary_rows:
        return

    df = pd.DataFrame(summary_rows)

    pivot = df.pivot(
        index="true_label",
        columns="pattern_type",
        values="mean_camouflage_quality_score",
    )

    pivot.plot(kind="bar", figsize=(9, 5))
    plt.ylim(0, 1)
    plt.ylabel("Mean Camouflage Quality Score")
    plt.xlabel("True Class")
    plt.title("Camouflage Quality by Class")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--blended_summary_csv",
        type=str,
        default="outputs/blended_patterns/blended_summary.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/camouflage_quality",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Image size for metric comparison.",
    )

    args = parser.parse_args()

    evaluate_from_blended_summary(
        blended_summary_csv=args.blended_summary_csv,
        output_dir=args.output_dir,
        size=(args.size, args.size),
    )


if __name__ == "__main__":
    main()
