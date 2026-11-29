"""
Probability-weighted camouflage pattern generation.

This module uses the trained SmallCNN to predict class probabilities,
then generates a blended camouflage pattern:

    final_pattern = sum(prob[class] * pattern[class])

Input:
    data/test/<class>/*.jpg
    outputs/cnn/best_cnn_model.pt

Output:
    outputs/blended_patterns/
        blended_summary.csv
        visuals/
        patterns/

Usage:
    python src/blended_pattern.py --max_per_class 5
    python src/blended_pattern.py --max_per_class -1
    python src/blended_pattern.py --image data/test/sand/example.jpg
"""

from pathlib import Path
import argparse
import csv
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import matplotlib.pyplot as plt
from torchvision import transforms

from pattern_generator import generate_pattern


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SmallCNN(nn.Module):
    """
    Must match src/cnn_classifier.py SmallCNN architecture.
    """

    def __init__(self, num_classes=5):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_device(force_cpu=False):
    if force_cpu:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_checkpoint(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)

    classes = checkpoint["classes"]
    image_size = checkpoint.get("image_size", 128)

    model = SmallCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, classes, image_size


def build_transform(image_size=128):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def collect_images(data_dir, classes, max_per_class=None):
    data_dir = Path(data_dir)
    items = []

    for cls in classes:
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            print(f"[Warning] Missing folder: {cls_dir}")
            continue

        paths = [p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in VALID_EXTS]

        if max_per_class is not None:
            paths = paths[:max_per_class]

        for p in paths:
            items.append({
                "path": p,
                "true_label": cls,
            })

    return items


def load_pil_rgb(image_path, size=None):
    img = Image.open(image_path).convert("RGB")
    if size is not None:
        img = img.resize((size, size))
    return img


@torch.no_grad()
def predict_probabilities(model, image_path, transform, device, classes):
    pil_img = Image.open(image_path).convert("RGB")
    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    prob_dict = {
        classes[i]: float(probs[i])
        for i in range(len(classes))
    }

    pred_idx = int(np.argmax(probs))
    pred_label = classes[pred_idx]
    pred_prob = float(probs[pred_idx])

    return pred_label, pred_prob, prob_dict


def normalize_probs(prob_dict, top_k=None):
    """
    Optionally keep only top-k probabilities, then renormalize.
    """
    items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)

    if top_k is not None and top_k > 0:
        items = items[:top_k]

    total = sum(v for _, v in items)

    if total <= 1e-8:
        return {k: 0.0 for k, _ in items}

    return {
        k: float(v / total)
        for k, v in items
    }


def generate_blended_pattern(prob_dict, width=512, height=512, seed=42, top_k=3):
    """
    Generate a probability-weighted blended pattern.

    Args:
        prob_dict: class -> probability
        top_k: blend only top-k classes. Use -1 or None for all.

    Returns:
        PIL.Image
        normalized probability dict used for blending
    """
    if top_k == -1:
        top_k = None

    used_probs = normalize_probs(prob_dict, top_k=top_k)

    final = np.zeros((height, width, 3), dtype=np.float32)

    # Use fixed class-specific seeds so each category has stable texture
    class_seed_offset = {
        "sand": 10,
        "rock": 20,
        "seaweed": 30,
        "open_water": 40,
        "coral": 50,
    }

    for cls, weight in used_probs.items():
        if weight <= 0:
            continue

        cls_seed = seed + class_seed_offset.get(cls, 0)

        pattern = generate_pattern(
            category=cls,
            width=width,
            height=height,
            seed=cls_seed,
        )

        arr = np.array(pattern).astype(np.float32)
        final += weight * arr

    final = np.clip(final, 0, 255).astype(np.uint8)
    return Image.fromarray(final), used_probs


def make_prob_text(prob_dict, used_probs=None):
    lines = []

    sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    lines.append("CNN probabilities:")
    for cls, prob in sorted_probs:
        lines.append(f"{cls:12s}: {prob:.3f}")

    if used_probs is not None:
        lines.append("")
        lines.append("Blend weights:")
        for cls, prob in sorted(used_probs.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"{cls:12s}: {prob:.3f}")

    return "\n".join(lines)


def save_visualization(input_img, top1_pattern, blended_pattern, true_label, pred_label, pred_prob, prob_text, save_path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(input_img)
    axes[0].set_title(f"Input\nTrue: {true_label}")
    axes[0].axis("off")

    axes[1].imshow(top1_pattern)
    axes[1].set_title(f"Top-1 Pattern\nPred: {pred_label} ({pred_prob:.2f})")
    axes[1].axis("off")

    axes[2].imshow(blended_pattern)
    axes[2].set_title("Probability-blended Pattern")
    axes[2].axis("off")

    axes[3].axis("off")
    axes[3].set_title("Probability Info")
    axes[3].text(
        0.02,
        0.98,
        prob_text,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def process_one_image(
    image_path,
    true_label,
    model,
    classes,
    transform,
    device,
    output_dir,
    width=512,
    height=512,
    seed=42,
    top_k=3,
):
    start = time.perf_counter()

    pred_label, pred_prob, prob_dict = predict_probabilities(
        model=model,
        image_path=image_path,
        transform=transform,
        device=device,
        classes=classes,
    )

    input_img = load_pil_rgb(image_path, size=width)

    top1_pattern = generate_pattern(
        category=pred_label,
        width=width,
        height=height,
        seed=seed,
    )

    blended_pattern, used_probs = generate_blended_pattern(
        prob_dict=prob_dict,
        width=width,
        height=height,
        seed=seed,
        top_k=top_k,
    )

    runtime = time.perf_counter() - start

    output_dir = Path(output_dir)
    patterns_dir = output_dir / "patterns"
    visuals_dir = output_dir / "visuals"
    patterns_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(image_path).stem

    blended_path = patterns_dir / f"{stem}_true-{true_label}_pred-{pred_label}_blended.png"
    top1_path = patterns_dir / f"{stem}_true-{true_label}_pred-{pred_label}_top1.png"
    visual_path = visuals_dir / f"{stem}_true-{true_label}_pred-{pred_label}_comparison.png"

    blended_pattern.save(blended_path)
    top1_pattern.save(top1_path)

    prob_text = make_prob_text(prob_dict, used_probs)

    save_visualization(
        input_img=input_img,
        top1_pattern=top1_pattern,
        blended_pattern=blended_pattern,
        true_label=true_label,
        pred_label=pred_label,
        pred_prob=pred_prob,
        prob_text=prob_text,
        save_path=visual_path,
    )

    row = {
        "image": str(image_path),
        "true_label": true_label,
        "pred_label": pred_label,
        "correct": true_label == pred_label,
        "pred_prob": pred_prob,
        "runtime": runtime,
        "top_k": top_k,
        "top1_pattern_path": str(top1_path),
        "blended_pattern_path": str(blended_path),
        "visual_path": str(visual_path),
    }

    for cls, prob in prob_dict.items():
        row[f"prob_{cls}"] = prob

    for cls, weight in used_probs.items():
        row[f"blend_weight_{cls}"] = weight

    return row


def save_rows(rows, csv_path):
    if not rows:
        return

    # collect all keys because blend weights may vary
    keys = []
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_batch(
    model_path="outputs/cnn/best_cnn_model.pt",
    data_dir="data/test",
    output_dir="outputs/blended_patterns",
    max_per_class=5,
    top_k=3,
    force_cpu=False,
):
    device = get_device(force_cpu=force_cpu)
    model, classes, image_size = load_checkpoint(model_path, device)
    transform = build_transform(image_size=image_size)

    max_per_class = None if max_per_class == -1 else max_per_class

    items = collect_images(
        data_dir=data_dir,
        classes=classes,
        max_per_class=max_per_class,
    )

    if not items:
        print("[Error] No images found.")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Probability-weighted blended pattern generation")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Images: {len(items)}")
    print(f"Top-k blending: {top_k}")
    print(f"Output: {output_dir}")

    rows = []

    for item in items:
        row = process_one_image(
            image_path=item["path"],
            true_label=item["true_label"],
            model=model,
            classes=classes,
            transform=transform,
            device=device,
            output_dir=output_dir,
            top_k=top_k,
        )
        rows.append(row)

        print(
            f"[OK] {Path(item['path']).name} | "
            f"true={row['true_label']} | pred={row['pred_label']} | "
            f"prob={row['pred_prob']:.3f} | runtime={row['runtime']:.3f}s"
        )

    csv_path = output_dir / "blended_summary.csv"
    save_rows(rows, csv_path)

    print("=" * 80)
    print("Finished")
    print("=" * 80)
    print(f"Summary CSV: {csv_path}")


def run_single_image(
    image_path,
    model_path="outputs/cnn/best_cnn_model.pt",
    output_dir="outputs/blended_patterns",
    top_k=3,
    force_cpu=False,
):
    device = get_device(force_cpu=force_cpu)
    model, classes, image_size = load_checkpoint(model_path, device)
    transform = build_transform(image_size=image_size)

    image_path = Path(image_path)
    true_label = image_path.parent.name if image_path.parent.name in classes else "unknown"

    row = process_one_image(
        image_path=image_path,
        true_label=true_label,
        model=model,
        classes=classes,
        transform=transform,
        device=device,
        output_dir=output_dir,
        top_k=top_k,
    )

    print("=" * 80)
    print("Single image blended pattern result")
    print("=" * 80)
    for k, v in row.items():
        print(f"{k}: {v}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str, default="outputs/cnn/best_cnn_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/test")
    parser.add_argument("--output_dir", type=str, default="outputs/blended_patterns")
    parser.add_argument("--max_per_class", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--force_cpu", action="store_true")

    args = parser.parse_args()

    if args.image is not None:
        run_single_image(
            image_path=args.image,
            model_path=args.model_path,
            output_dir=args.output_dir,
            top_k=args.top_k,
            force_cpu=args.force_cpu,
        )
    else:
        run_batch(
            model_path=args.model_path,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            max_per_class=args.max_per_class,
            top_k=args.top_k,
            force_cpu=args.force_cpu,
        )


if __name__ == "__main__":
    main()
