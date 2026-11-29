"""
Evaluate prediction uncertainty metrics on the test set.

Metrics:
- top1 confidence
- top2 confidence
- margin
- entropy
- normalized entropy
- uncertainty label
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from adaptive_analysis import uncertainty_metrics  # noqa: E402
from game_api import predict_probabilities  # noqa: E402


CLASSES = ["coral", "open_water", "rock", "sand", "seaweed"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(data_dir: Path, max_per_class: int) -> list[tuple[Path, str]]:
    items = []
    for cls in CLASSES:
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            continue
        paths = [p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in VALID_EXTS]
        if max_per_class > 0:
            paths = paths[:max_per_class]
        items.extend((p, cls) for p in paths)
    return items


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate uncertainty metrics.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "test")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "uncertainty")
    parser.add_argument("--max-per-class", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for image_path, true_label in collect_images(args.data_dir, args.max_per_class):
        image = Image.open(image_path).convert("RGB")
        pred_label, pred_prob, prob_dict = predict_probabilities(image)
        metrics = uncertainty_metrics(prob_dict)
        rows.append({
            "image_path": str(image_path.relative_to(PROJECT_ROOT)),
            "true_label": true_label,
            "pred_label": pred_label,
            "pred_prob": pred_prob,
            "correct": pred_label == true_label,
            **metrics,
        })

    if not rows:
        raise RuntimeError(f"No images found under {args.data_dir}")

    csv_path = args.output_dir / "uncertainty_results.csv"
    report_path = args.output_dir / "uncertainty_report.md"
    write_csv(csv_path, rows)

    label_counts = {}
    for row in rows:
        label = row["uncertainty_label"]
        label_counts[label] = label_counts.get(label, 0) + 1
    mean_top1 = sum(float(row["top1_confidence"]) for row in rows) / len(rows)
    mean_entropy = sum(float(row["normalized_entropy"]) for row in rows) / len(rows)
    accuracy = sum(1 for row in rows if row["correct"]) / len(rows)

    report = f"""# Uncertainty Detection Report

## Setup

- Data directory: `{args.data_dir}`
- Images evaluated: {len(rows)}

## Metrics

- Top-1 confidence: highest class probability.
- Top-2 confidence: second highest class probability.
- Margin: top1 - top2.
- Entropy: distribution uncertainty.
- Normalized entropy: entropy divided by maximum possible entropy.

## Results

- Accuracy under current inference path: {accuracy:.4f}
- Mean top-1 confidence: {mean_top1:.4f}
- Mean normalized entropy: {mean_entropy:.4f}
- Label counts: {label_counts}

## Interpretation

Large margin and low normalized entropy indicate a reliable prediction. Small
margin or high entropy means the model is unsure, often because the scene is
mixed or visually ambiguous. In those cases the Web Demo recommends Adaptive
Confidence-aware Blending.
"""
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {csv_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
