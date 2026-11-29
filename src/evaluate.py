"""
Batch evaluation for adaptive camouflage system.

Functions:
1. Read images from data/test/<category>/
2. Predict class using rule-based classifier
3. Generate camouflage pattern
4. Save visual comparison images
5. Save CSV result table
6. Print accuracy and average runtime
"""

from pathlib import Path
import time
import csv

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import preprocess_image
from feature_extraction import extract_all_features
from rule_classifier import classify_by_rules
from pattern_generator import generate_pattern


CATEGORIES = ["sand", "rock", "seaweed", "open_water", "coral"]


def collect_images(test_dir: str):
    """
    Collect image paths and labels from data/test/<category>/.
    """
    test_dir = Path(test_dir)
    image_items = []

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for category in CATEGORIES:
        category_dir = test_dir / category
        if not category_dir.exists():
            print(f"[Warning] Missing folder: {category_dir}")
            continue

        for path in category_dir.iterdir():
            if path.suffix.lower() in valid_exts:
                image_items.append((path, category))

    return image_items


def save_result_visualization(rgb, pattern, true_label, pred_label, runtime, save_path):
    """
    Save input image and generated camouflage pattern side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(rgb)
    axes[0].set_title(f"Input Image\nTrue: {true_label}")
    axes[0].axis("off")

    axes[1].imshow(pattern)
    axes[1].set_title(f"Generated Pattern\nPred: {pred_label}")
    axes[1].axis("off")

    correct = "Correct" if true_label == pred_label else "Wrong"
    plt.suptitle(f"{correct} | Runtime: {runtime:.4f}s")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate_rule_based(
    test_dir="data/test",
    output_dir="outputs/comparison_results",
    csv_path="outputs/metrics/rule_based_results.csv",
):
    """
    Evaluate rule-based classifier on test images.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    image_items = collect_images(test_dir)

    if not image_items:
        print("[Error] No test images found.")
        print("Please put images into data/test/sand, rock, seaweed, open_water, coral.")
        return

    y_true = []
    y_pred = []
    runtimes = []

    rows = []

    for image_path, true_label in image_items:
        start = time.time()

        try:
            rgb, hsv, gray = preprocess_image(str(image_path))
            features = extract_all_features(rgb, hsv, gray)
            pred_label = classify_by_rules(features)
            pattern = generate_pattern(pred_label, width=512, height=512, seed=42)

            runtime = time.time() - start

            y_true.append(true_label)
            y_pred.append(pred_label)
            runtimes.append(runtime)

            result_name = f"{image_path.stem}_true-{true_label}_pred-{pred_label}.png"
            result_path = output_dir / result_name

            save_result_visualization(
                rgb=rgb,
                pattern=pattern,
                true_label=true_label,
                pred_label=pred_label,
                runtime=runtime,
                save_path=result_path,
            )

            row = {
                "image": str(image_path),
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": true_label == pred_label,
                "runtime": runtime,
                "result_path": str(result_path),
            }

            # Add features to CSV
            for k, v in features.items():
                row[k] = v

            rows.append(row)

            print(f"[Done] {image_path.name} | true={true_label} | pred={pred_label} | {runtime:.4f}s")

        except Exception as e:
            print(f"[Error] Failed on {image_path}: {e}")

    # Save CSV
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Print metrics
    accuracy = accuracy_score(y_true, y_pred)
    avg_runtime = sum(runtimes) / len(runtimes) if runtimes else 0

    print("\n" + "=" * 70)
    print("Rule-based Evaluation Result")
    print("=" * 70)
    print(f"Total images: {len(y_true)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Average runtime: {avg_runtime:.4f}s")
    print(f"CSV saved to: {csv_path}")
    print(f"Visual results saved to: {output_dir}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=CATEGORIES, zero_division=0))

    print("Confusion Matrix:")
    print(CATEGORIES)
    print(confusion_matrix(y_true, y_pred, labels=CATEGORIES))


def main():
    evaluate_rule_based()


if __name__ == "__main__":
    main()
