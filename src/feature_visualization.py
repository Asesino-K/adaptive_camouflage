"""
Feature visualization for underwater environment classification.

This script compares:
1. Handcrafted features
2. SmallCNN deep features

Dimensionality reduction:
- PCA
- t-SNE

Input:
    data/test/<class>/*.jpg
    outputs/cnn/best_cnn_model.pt

Output:
    outputs/feature_viz/
        handcrafted_pca.png
        handcrafted_tsne.png
        smallcnn_pca.png
        smallcnn_tsne.png
        feature_visualization_summary.csv

Usage:
    python src/feature_visualization.py

Optional:
    python src/feature_visualization.py --max_per_class 20
    python src/feature_visualization.py --force_cpu
"""

from pathlib import Path
import argparse
import csv

import cv2
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from preprocess import preprocess_image
from feature_extraction import extract_all_features, feature_dict_to_vector


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SmallCNN(nn.Module):
    """
    Must match src/cnn_classifier.py SmallCNN architecture.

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


def collect_images(data_dir, classes=None, max_per_class=None):
    """
    Collect image paths from data/test/<class>/.

    If classes is None, infer classes from folder names.
    """
    data_dir = Path(data_dir)

    if classes is None:
        classes = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])

    items = []

    for cls in classes:
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            print(f"[Warning] Missing class folder: {cls_dir}")
            continue

        paths = [p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in VALID_EXTS]

        if max_per_class is not None:
            paths = paths[:max_per_class]

        for p in paths:
            items.append({
                "path": p,
                "label": cls,
            })

    return items, classes


def extract_handcrafted_features(items):
    """
    Extract handcrafted feature vectors from images.
    """
    X = []
    y = []
    image_paths = []
    feature_keys = None

    print("\n[Stage] Extracting handcrafted features")

    for item in items:
        image_path = item["path"]
        label = item["label"]

        try:
            rgb, hsv, gray = preprocess_image(str(image_path))
            features = extract_all_features(rgb, hsv, gray)
            vector, keys = feature_dict_to_vector(features)

            if feature_keys is None:
                feature_keys = keys

            X.append(vector)
            y.append(label)
            image_paths.append(str(image_path))

            print(f"[Handcrafted] {image_path.name} -> {label}")

        except Exception as e:
            print(f"[Error] Handcrafted feature failed on {image_path}: {e}")

    return np.array(X, dtype=np.float32), np.array(y), image_paths, feature_keys


@torch.no_grad()
def extract_cnn_features(model, items, transform, device):
    """
    Extract CNN deep features from the penultimate hidden layer.

    We register a forward hook on:
        model.classifier[3]

    In SmallCNN classifier:
        Flatten
        Dropout
        Linear(8192 -> 128)
        ReLU  <-- hook output here, 128-dim activated feature
        Dropout
        Linear(128 -> num_classes)
    """
    X = []
    y = []
    image_paths = []

    captured = {}

    def hook_fn(module, input, output):
        captured["feature"] = output.detach().cpu().numpy()

    hook = model.classifier[3].register_forward_hook(hook_fn)

    print("\n[Stage] Extracting SmallCNN deep features")

    for item in items:
        image_path = item["path"]
        label = item["label"]

        try:
            pil_img = Image.open(image_path).convert("RGB")
            input_tensor = transform(pil_img).unsqueeze(0).to(device)

            _ = model(input_tensor)

            feature = captured["feature"][0]

            X.append(feature)
            y.append(label)
            image_paths.append(str(image_path))

            print(f"[SmallCNN] {image_path.name} -> {label}")

        except Exception as e:
            print(f"[Error] CNN feature failed on {image_path}: {e}")

    hook.remove()

    return np.array(X, dtype=np.float32), np.array(y), image_paths


def reduce_pca(X, random_state=42):
    """
    Reduce features to 2D using PCA.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=random_state)
    X_2d = pca.fit_transform(X_scaled)

    explained = pca.explained_variance_ratio_

    return X_2d, explained


def reduce_tsne(X, random_state=42):
    """
    Reduce features to 2D using t-SNE.

    For small datasets, perplexity must be smaller than number of samples.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_samples = X_scaled.shape[0]

    if n_samples < 10:
        perplexity = max(2, n_samples // 3)
    else:
        perplexity = min(30, max(5, n_samples // 4))

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )

    X_2d = tsne.fit_transform(X_scaled)

    return X_2d, perplexity


def plot_embedding(
    X_2d,
    y,
    classes,
    title,
    save_path,
    subtitle=None,
):
    """
    Plot 2D embedding scatter.
    """
    plt.figure(figsize=(8, 6))

    # Use matplotlib default color cycle, no explicit colors.
    for cls in classes:
        mask = y == cls
        if np.sum(mask) == 0:
            continue

        plt.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            label=cls,
            alpha=0.8,
            s=35,
        )

    plt.title(title if subtitle is None else f"{title}\n{subtitle}")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def save_embedding_csv(X_2d, y, image_paths, csv_path):
    """
    Save 2D embedding coordinates to CSV.
    """
    rows = []

    for i in range(len(y)):
        rows.append({
            "image": image_paths[i],
            "label": y[i],
            "x": float(X_2d[i, 0]),
            "y_coord": float(X_2d[i, 1]),
        })

    if not rows:
        return

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["image", "label", "x", "y_coord"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_visualization(
    data_dir="data/test",
    model_path="outputs/cnn/best_cnn_model.pt",
    output_dir="outputs/feature_viz",
    max_per_class=None,
    force_cpu=False,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(force_cpu=force_cpu)

    print("=" * 80)
    print("Feature Visualization")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Data dir: {data_dir}")
    print(f"Model path: {model_path}")
    print(f"Output dir: {output_dir}")

    model, classes, image_size = load_checkpoint(
        model_path=model_path,
        device=device,
    )

    items, classes = collect_images(
        data_dir=data_dir,
        classes=classes,
        max_per_class=max_per_class,
    )

    if not items:
        print("[Error] No images found.")
        return

    print(f"Total images: {len(items)}")
    print(f"Classes: {classes}")

    # 1. Handcrafted features
    X_hand, y_hand, hand_paths, feature_keys = extract_handcrafted_features(items)

    # 2. CNN features
    transform = build_transform(image_size=image_size)
    X_cnn, y_cnn, cnn_paths = extract_cnn_features(
        model=model,
        items=items,
        transform=transform,
        device=device,
    )

    summary_rows = []

    # Handcrafted PCA
    hand_pca, hand_pca_explained = reduce_pca(X_hand)
    hand_pca_path = output_dir / "handcrafted_pca.png"
    plot_embedding(
        X_2d=hand_pca,
        y=y_hand,
        classes=classes,
        title="PCA of Handcrafted Features",
        subtitle=f"Explained variance: {hand_pca_explained[0]:.2f}, {hand_pca_explained[1]:.2f}",
        save_path=hand_pca_path,
    )
    save_embedding_csv(
        X_2d=hand_pca,
        y=y_hand,
        image_paths=hand_paths,
        csv_path=output_dir / "handcrafted_pca_coordinates.csv",
    )

    summary_rows.append({
        "feature_type": "handcrafted",
        "method": "PCA",
        "output_path": str(hand_pca_path),
        "note": f"explained_variance={hand_pca_explained.tolist()}",
    })

    # Handcrafted t-SNE
    hand_tsne, hand_perplexity = reduce_tsne(X_hand)
    hand_tsne_path = output_dir / "handcrafted_tsne.png"
    plot_embedding(
        X_2d=hand_tsne,
        y=y_hand,
        classes=classes,
        title="t-SNE of Handcrafted Features",
        subtitle=f"perplexity={hand_perplexity}",
        save_path=hand_tsne_path,
    )
    save_embedding_csv(
        X_2d=hand_tsne,
        y=y_hand,
        image_paths=hand_paths,
        csv_path=output_dir / "handcrafted_tsne_coordinates.csv",
    )

    summary_rows.append({
        "feature_type": "handcrafted",
        "method": "t-SNE",
        "output_path": str(hand_tsne_path),
        "note": f"perplexity={hand_perplexity}",
    })

    # SmallCNN PCA
    cnn_pca, cnn_pca_explained = reduce_pca(X_cnn)
    cnn_pca_path = output_dir / "smallcnn_pca.png"
    plot_embedding(
        X_2d=cnn_pca,
        y=y_cnn,
        classes=classes,
        title="PCA of SmallCNN Deep Features",
        subtitle=f"Explained variance: {cnn_pca_explained[0]:.2f}, {cnn_pca_explained[1]:.2f}",
        save_path=cnn_pca_path,
    )
    save_embedding_csv(
        X_2d=cnn_pca,
        y=y_cnn,
        image_paths=cnn_paths,
        csv_path=output_dir / "smallcnn_pca_coordinates.csv",
    )

    summary_rows.append({
        "feature_type": "smallcnn",
        "method": "PCA",
        "output_path": str(cnn_pca_path),
        "note": f"explained_variance={cnn_pca_explained.tolist()}",
    })

    # SmallCNN t-SNE
    cnn_tsne, cnn_perplexity = reduce_tsne(X_cnn)
    cnn_tsne_path = output_dir / "smallcnn_tsne.png"
    plot_embedding(
        X_2d=cnn_tsne,
        y=y_cnn,
        classes=classes,
        title="t-SNE of SmallCNN Deep Features",
        subtitle=f"perplexity={cnn_perplexity}",
        save_path=cnn_tsne_path,
    )
    save_embedding_csv(
        X_2d=cnn_tsne,
        y=y_cnn,
        image_paths=cnn_paths,
        csv_path=output_dir / "smallcnn_tsne_coordinates.csv",
    )

    summary_rows.append({
        "feature_type": "smallcnn",
        "method": "t-SNE",
        "output_path": str(cnn_tsne_path),
        "note": f"perplexity={cnn_perplexity}",
    })

    summary_csv = output_dir / "feature_visualization_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["feature_type", "method", "output_path", "note"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n[Saved]")
    print(f"Handcrafted PCA: {hand_pca_path}")
    print(f"Handcrafted t-SNE: {hand_tsne_path}")
    print(f"SmallCNN PCA: {cnn_pca_path}")
    print(f"SmallCNN t-SNE: {cnn_tsne_path}")
    print(f"Summary CSV: {summary_csv}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/test",
        help="Data folder with class subfolders.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="outputs/cnn/best_cnn_model.pt",
        help="Trained SmallCNN checkpoint.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/feature_viz",
        help="Output folder.",
    )
    parser.add_argument(
        "--max_per_class",
        type=int,
        default=-1,
        help="Maximum images per class. Use -1 for all.",
    )
    parser.add_argument(
        "--force_cpu",
        action="store_true",
        help="Force CPU if MPS has issues.",
    )

    args = parser.parse_args()

    max_per_class = None if args.max_per_class == -1 else args.max_per_class

    run_visualization(
        data_dir=args.data_dir,
        model_path=args.model_path,
        output_dir=args.output_dir,
        max_per_class=max_per_class,
        force_cpu=args.force_cpu,
    )


if __name__ == "__main__":
    main()
