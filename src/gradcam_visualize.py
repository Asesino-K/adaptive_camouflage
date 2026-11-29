"""
Grad-CAM visualization for the trained SmallCNN model.

Input:
    outputs/cnn/best_cnn_model.pt
    data/test/<class>/*.jpg

Output:
    outputs/gradcam/<class>/*.png
    outputs/gradcam/gradcam_summary.csv

Usage:
    python src/gradcam_visualize.py

Optional:
    python src/gradcam_visualize.py --max_per_class 8
    python src/gradcam_visualize.py --model_path outputs/cnn/best_cnn_model.pt
"""

from pathlib import Path
import argparse
import csv

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import matplotlib.pyplot as plt

from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SmallCNN(nn.Module):
    """
    Must match the SmallCNN architecture used in src/cnn_classifier.py.

    Input: 3 x 128 x 128
    Output: num_classes logits
    """

    def __init__(self, num_classes=5):
        super().__init__()

        self.features = nn.Sequential(
            # 3 x 128 x 128 -> 16 x 64 x 64
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 16 x 64 x 64 -> 32 x 32 x 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 32 x 32 x 32 -> 64 x 16 x 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 64 x 16 x 16 -> 128 x 8 x 8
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


def get_device():
    """
    Use MPS on Apple Silicon if available; otherwise CUDA or CPU.
    Grad-CAM sometimes works more reliably on CPU, but MPS/CUDA may also work.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_checkpoint(model_path: str, device):
    """
    Load trained SmallCNN checkpoint.

    The checkpoint was saved by src/cnn_classifier.py and should contain:
        model_state_dict
        classes
        class_to_idx
        image_size
    """
    checkpoint = torch.load(model_path, map_location=device)

    classes = checkpoint["classes"]
    image_size = checkpoint.get("image_size", 128)

    model = SmallCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, classes, image_size


def build_transform(image_size=128):
    """
    Same test transform as cnn_classifier.py.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def collect_images(test_dir: str, classes, max_per_class=None):
    """
    Collect image paths from data/test/<class>/.
    """
    test_dir = Path(test_dir)
    items = []

    for cls in classes:
        cls_dir = test_dir / cls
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


def load_image_for_model(image_path: Path, transform, device):
    """
    Load image for model inference.
    """
    pil_img = Image.open(image_path).convert("RGB")
    input_tensor = transform(pil_img).unsqueeze(0).to(device)
    return pil_img, input_tensor


def load_image_for_overlay(image_path: Path, image_size=128):
    """
    Load image as RGB float array in [0, 1] for Grad-CAM overlay.
    """
    pil_img = Image.open(image_path).convert("RGB")
    pil_img = pil_img.resize((image_size, image_size))

    rgb_img = np.array(pil_img).astype(np.float32) / 255.0
    return rgb_img


@torch.no_grad()
def predict(model, input_tensor, classes):
    """
    Predict class probabilities.
    """
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs).item())
    pred_label = classes[pred_idx]
    pred_prob = float(probs[pred_idx].item())

    prob_dict = {
        classes[i]: float(probs[i].item())
        for i in range(len(classes))
    }

    return pred_idx, pred_label, pred_prob, prob_dict


def make_probability_text(prob_dict, top_k=5):
    """
    Format probability dict into multiline text.
    """
    sorted_items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    lines = []
    for cls, prob in sorted_items[:top_k]:
        lines.append(f"{cls}: {prob:.3f}")
    return "\n".join(lines)


def save_gradcam_figure(
    original_rgb,
    cam_overlay,
    true_label,
    pred_label,
    pred_prob,
    prob_text,
    save_path,
):
    """
    Save a three-panel visualization:
    1. Original image
    2. Grad-CAM overlay
    3. Probability text panel
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    axes[0].imshow(original_rgb)
    axes[0].set_title(f"Original\nTrue: {true_label}")
    axes[0].axis("off")

    axes[1].imshow(cam_overlay)
    axes[1].set_title(f"Grad-CAM\nPred: {pred_label} ({pred_prob:.2f})")
    axes[1].axis("off")

    axes[2].axis("off")
    axes[2].set_title("Class Probabilities")
    axes[2].text(
        0.05,
        0.95,
        prob_text,
        va="top",
        ha="left",
        fontsize=12,
        family="monospace",
    )

    status = "Correct" if true_label == pred_label else "Wrong"
    plt.suptitle(f"{status}: true={true_label}, pred={pred_label}", fontsize=14)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def generate_gradcam_for_images(
    model,
    classes,
    image_size,
    test_dir="data/test",
    output_dir="outputs/gradcam",
    max_per_class=10,
    device=None,
):
    """
    Generate Grad-CAM visualizations for test images.
    """
    if device is None:
        device = get_device()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = build_transform(image_size=image_size)

    items = collect_images(
        test_dir=test_dir,
        classes=classes,
        max_per_class=max_per_class,
    )

    if not items:
        print("[Error] No test images found.")
        return

    # Last convolution layer in SmallCNN:
    # features = [Conv, BN, ReLU, Pool, Conv, BN, ReLU, Pool, Conv, BN, ReLU, Pool, Conv, BN, ReLU, Pool]
    # The last Conv2d is features[12].
    target_layers = [model.features[12]]

    # Some versions of pytorch-grad-cam support use_cuda;
    # newer versions infer device from model/input.
    cam = GradCAM(
        model=model,
        target_layers=target_layers,
    )

    rows = []

    print("=" * 80)
    print("Generating Grad-CAM visualizations")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Images: {len(items)}")
    print(f"Output: {output_dir}")

    for item in items:
        image_path = item["path"]
        true_label = item["true_label"]

        try:
            cls_out_dir = output_dir / true_label
            cls_out_dir.mkdir(parents=True, exist_ok=True)

            pil_img, input_tensor = load_image_for_model(
                image_path=image_path,
                transform=transform,
                device=device,
            )

            pred_idx, pred_label, pred_prob, prob_dict = predict(
                model=model,
                input_tensor=input_tensor,
                classes=classes,
            )

            targets = [ClassifierOutputTarget(pred_idx)]

            # grayscale_cam shape: [batch, height, width]
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=targets,
            )

            grayscale_cam = grayscale_cam[0, :]

            rgb_for_overlay = load_image_for_overlay(
                image_path=image_path,
                image_size=image_size,
            )

            cam_overlay = show_cam_on_image(
                rgb_for_overlay,
                grayscale_cam,
                use_rgb=True,
            )

            prob_text = make_probability_text(prob_dict)

            save_name = f"{image_path.stem}_true-{true_label}_pred-{pred_label}.png"
            save_path = cls_out_dir / save_name

            save_gradcam_figure(
                original_rgb=rgb_for_overlay,
                cam_overlay=cam_overlay,
                true_label=true_label,
                pred_label=pred_label,
                pred_prob=pred_prob,
                prob_text=prob_text,
                save_path=save_path,
            )

            row = {
                "image": str(image_path),
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": true_label == pred_label,
                "pred_prob": pred_prob,
                "output_path": str(save_path),
            }

            for cls, prob in prob_dict.items():
                row[f"prob_{cls}"] = prob

            rows.append(row)

            print(
                f"[OK] {image_path.name} | "
                f"true={true_label} | pred={pred_label} | prob={pred_prob:.3f}"
            )

        except Exception as e:
            print(f"[Error] Failed on {image_path}: {e}")

    summary_csv = output_dir / "gradcam_summary.csv"
    save_summary_csv(rows, summary_csv)

    print("=" * 80)
    print("Grad-CAM finished")
    print("=" * 80)
    print(f"Summary CSV: {summary_csv}")


def save_summary_csv(rows, csv_path):
    """
    Save Grad-CAM prediction summary.
    """
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        default="outputs/cnn/best_cnn_model.pt",
        help="Path to trained SmallCNN checkpoint.",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="data/test",
        help="Test image folder.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/gradcam",
        help="Output folder for Grad-CAM visualizations.",
    )
    parser.add_argument(
        "--max_per_class",
        type=int,
        default=10,
        help="Maximum number of images per class to visualize. Use -1 for all.",
    )
    parser.add_argument(
        "--force_cpu",
        action="store_true",
        help="Force CPU. Use this if Grad-CAM has issues on MPS.",
    )

    args = parser.parse_args()

    if args.force_cpu:
        device = torch.device("cpu")
    else:
        device = get_device()

    max_per_class = None if args.max_per_class == -1 else args.max_per_class

    model, classes, image_size = load_checkpoint(
        model_path=args.model_path,
        device=device,
    )

    generate_gradcam_for_images(
        model=model,
        classes=classes,
        image_size=image_size,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        max_per_class=max_per_class,
        device=device,
    )


if __name__ == "__main__":
    main()
