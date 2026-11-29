"""
Analyze Grad-CAM attention metrics.

If torch / pytorch-grad-cam is unavailable, the script writes a clear skipped
report and exits successfully. Existing Grad-CAM image outputs are not modified.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

from adaptive_analysis import gradcam_attention_metrics  # noqa: E402


CLASSES = ["coral", "open_water", "rock", "sand", "seaweed"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Grad-CAM attention metrics.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "test")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "gradcam_attention")
    parser.add_argument("--max-per-class", type=int, default=5)
    return parser.parse_args()


def write_skipped_report(path: Path, reason: str) -> None:
    report = f"""# Grad-CAM Attention Metrics Report

Status: skipped

Reason: {reason}

The script is present and ready to run in an environment with torch,
torchvision, and pytorch-grad-cam installed. It will compute:

- attention_entropy
- high_attention_area_ratio
- center_bias_score
- focus_quality_label
"""
    path.write_text(report, encoding="utf-8")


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


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "gradcam_attention_report.md"
    csv_path = args.output_dir / "gradcam_attention_metrics.csv"

    try:
        import torch
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        import game_api
    except Exception as exc:  # noqa: BLE001
        write_skipped_report(report_path, f"Grad-CAM dependencies unavailable: {exc}")
        print(f"Skipped Grad-CAM attention analysis: {exc}")
        print(f"Saved: {report_path}")
        return

    game_api.load_inference_model()
    if game_api.MODEL is None or game_api.TRANSFORM is None:
        write_skipped_report(report_path, "MobileNetV2 model is unavailable.")
        print("Skipped Grad-CAM attention analysis: MobileNetV2 model unavailable.")
        print(f"Saved: {report_path}")
        return

    rows = []
    target_layers = [game_api.MODEL.features[-1]]
    cam = GradCAM(model=game_api.MODEL, target_layers=target_layers)

    for image_path, true_label in collect_images(args.data_dir, args.max_per_class):
        image = Image.open(image_path).convert("RGB")
        tensor = game_api.TRANSFORM(image).unsqueeze(0).to(game_api.DEVICE)
        logits = game_api.MODEL(tensor)
        pred_idx = int(torch.argmax(logits, dim=1).item())
        pred_label = game_api.CLASSES[pred_idx]

        heatmap = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(pred_idx)])[0, :]
        metrics = gradcam_attention_metrics(np.asarray(heatmap))
        rows.append({
            "image_path": str(image_path.relative_to(PROJECT_ROOT)),
            "true_label": true_label,
            "pred_label": pred_label,
            **metrics,
        })

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    label_counts = {}
    for row in rows:
        label_counts[row["focus_quality_label"]] = label_counts.get(row["focus_quality_label"], 0) + 1
    mean_entropy = sum(float(row["attention_entropy"]) for row in rows) / max(len(rows), 1)
    mean_area = sum(float(row["high_attention_area_ratio"]) for row in rows) / max(len(rows), 1)

    report = f"""# Grad-CAM Attention Metrics Report

## Setup

- Images evaluated: {len(rows)}
- Data directory: `{args.data_dir}`
- Model: `MobileNetV2`
- Checkpoint: `outputs/transfer/mobilenet_v2_best.pt`

## Metrics

- attention_entropy: normalized heatmap entropy.
- high_attention_area_ratio: fraction of pixels with heatmap value >= 0.60.
- center_bias_score: weighted attention closeness to image center.
- focus_quality_label: qualitative attention focus label.

## Results

- Mean attention entropy: {mean_entropy:.4f}
- Mean high-attention area ratio: {mean_area:.4f}
- Focus label counts: {label_counts}

## Interpretation

Focused attention suggests that the model relies on a compact visual region.
Diffuse attention suggests weak or mixed cues and should be interpreted with
uncertainty metrics.
"""
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {csv_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
