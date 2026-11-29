"""
Evaluate Manual Top-k vs Adaptive Confidence-aware Blending.

This script keeps the existing pattern generator and quality score. If torch is
unavailable, src.game_api.predict_probabilities falls back to the project's
lightweight heuristic, so the experiment remains runnable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from adaptive_analysis import adaptive_blend_weights  # noqa: E402
from game_api import generate_blended_pattern, predict_probabilities, quality_score  # noqa: E402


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
    parser = argparse.ArgumentParser(description="Evaluate adaptive blending.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "test")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "adaptive_blending")
    parser.add_argument("--max-per-class", type=int, default=20)
    parser.add_argument("--manual-top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for image_path, true_label in collect_images(args.data_dir, args.max_per_class):
        image = Image.open(image_path).convert("RGB")
        pred_label, pred_prob, prob_dict = predict_probabilities(image)

        manual_pattern, manual_weights = generate_blended_pattern(
            prob_dict,
            width=512,
            height=512,
            top_k=args.manual_top_k,
            seed=42,
        )
        manual_quality = quality_score(image, manual_pattern)["quality_score"]

        decision, adaptive_weights = adaptive_blend_weights(prob_dict)
        adaptive_pattern, adaptive_weights = generate_blended_pattern(
            adaptive_weights,
            width=512,
            height=512,
            top_k=len(adaptive_weights),
            seed=42,
        )
        adaptive_quality = quality_score(image, adaptive_pattern)["quality_score"]

        rows.append({
            "image_path": str(image_path.relative_to(PROJECT_ROOT)),
            "true_label": true_label,
            "pred_label": pred_label,
            "pred_prob": pred_prob,
            "manual_top_k": args.manual_top_k,
            "manual_weights_json": json.dumps(manual_weights, sort_keys=True),
            "manual_quality": manual_quality,
            "adaptive_confidence_level": decision.confidence_level,
            "adaptive_top_k": decision.top_k,
            "adaptive_temperature": decision.temperature,
            "adaptive_weights_json": json.dumps(adaptive_weights, sort_keys=True),
            "adaptive_quality": adaptive_quality,
            "quality_delta_adaptive_minus_manual": adaptive_quality - manual_quality,
        })

    if not rows:
        raise RuntimeError(f"No images found under {args.data_dir}")

    csv_path = args.output_dir / "adaptive_blending_results.csv"
    report_path = args.output_dir / "adaptive_blending_report.md"
    write_csv(csv_path, rows)

    manual_mean = float(np.mean([row["manual_quality"] for row in rows]))
    adaptive_mean = float(np.mean([row["adaptive_quality"] for row in rows]))
    delta_mean = adaptive_mean - manual_mean
    levels = {}
    for row in rows:
        levels[row["adaptive_confidence_level"]] = levels.get(row["adaptive_confidence_level"], 0) + 1

    report = f"""# Adaptive Confidence-aware Blending Evaluation

## Setup

- Data directory: `{args.data_dir}`
- Images evaluated: {len(rows)}
- Manual baseline: top-k = {args.manual_top_k}
- Adaptive rule:
  - high confidence: top_k=2, temperature=0.6
  - medium confidence: top_k=3, temperature=1.0
  - low confidence: top_k=4, temperature=1.35

## Results

- Mean manual quality: {manual_mean:.4f}
- Mean adaptive quality: {adaptive_mean:.4f}
- Mean adaptive - manual delta: {delta_mean:.4f}
- Adaptive confidence groups: {levels}

## Interpretation

Adaptive Confidence-aware Blending changes how many candidate classes are mixed
according to model confidence. Reliable predictions keep sharper blends, while
uncertain predictions use more classes and a warmer temperature. This preserves
the original Manual Top-k mode while adding a data-dependent blending strategy
for ambiguous underwater scenes.
"""
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {csv_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
