"""
Main entry of the adaptive camouflage system.

Usage:
    python src/main.py --image data/sample_images/example.jpg
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt

from preprocess import preprocess_image
from feature_extraction import extract_all_features
from rule_classifier import classify_by_rules
from pattern_generator import generate_pattern


def run_single_image(image_path: str, output_dir: str):
    start_time = time.time()

    rgb, hsv, gray = preprocess_image(image_path)
    features = extract_all_features(rgb, hsv, gray)

    category = classify_by_rules(features)

    pattern = generate_pattern(category, width=512, height=512, seed=42)

    runtime = time.time() - start_time

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_name = Path(image_path).stem
    pattern_path = output_dir / f"{image_name}_{category}_pattern.png"
    result_path = output_dir / f"{image_name}_{category}_result.png"

    pattern.save(pattern_path)

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(rgb)
    axes[0].set_title("Input Background")
    axes[0].axis("off")

    axes[1].imshow(pattern)
    axes[1].set_title(f"Generated Pattern: {category}")
    axes[1].axis("off")

    plt.suptitle(f"Predicted Category: {category} | Runtime: {runtime:.4f}s")
    plt.tight_layout()
    plt.savefig(result_path, dpi=200)
    plt.close()

    print("=" * 60)
    print("Adaptive Camouflage Result")
    print("=" * 60)
    print(f"Input image: {image_path}")
    print(f"Predicted category: {category}")
    print(f"Runtime: {runtime:.4f}s")
    print(f"Generated pattern: {pattern_path}")
    print(f"Result visualization: {result_path}")
    print("\nExtracted features:")
    for k, v in features.items():
        print(f"  {k}: {v:.4f}")

    return {
        "image_path": image_path,
        "category": category,
        "runtime": runtime,
        "pattern_path": str(pattern_path),
        "result_path": str(result_path),
        "features": features,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/generated_patterns",
        help="Output directory"
    )

    args = parser.parse_args()

    run_single_image(args.image, args.output)


if __name__ == "__main__":
    main()
