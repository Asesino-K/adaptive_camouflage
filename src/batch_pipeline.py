"""
Unified batch pipeline for the adaptive camouflage system.

This script provides a fairer pipeline-level comparison:

For each image and each method:
1. preprocess image
2. extract handcrafted features
3. predict environment class
4. generate camouflage pattern
5. save visualization
6. record module-level runtime

Methods:
- Rule-based
- KNN
- DecisionTree
- RandomForest

Outputs:
- outputs/batch_pipeline/batch_results.csv
- outputs/batch_pipeline/summary_by_method.csv
- outputs/batch_pipeline/visuals/*.png
- terminal classification reports
"""

from pathlib import Path
import csv
import time
import json

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import preprocess_image
from feature_extraction import extract_all_features, feature_dict_to_vector
from rule_classifier import classify_by_rules
from pattern_generator import generate_pattern


CATEGORIES = ["sand", "rock", "seaweed", "open_water", "coral"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(data_dir="data/test"):
    """
    Collect all images from:
        data/test/<category>/*.jpg

    Returns:
        list of dict:
        {
            "path": Path,
            "label": str
        }
    """
    data_dir = Path(data_dir)
    items = []

    for category in CATEGORIES:
        category_dir = data_dir / category
        if not category_dir.exists():
            print(f"[Warning] Missing category folder: {category_dir}")
            continue

        for path in sorted(category_dir.iterdir()):
            if path.suffix.lower() in VALID_EXTS:
                items.append({
                    "path": path,
                    "label": category
                })

    return items


def extract_dataset_features(items):
    """
    Preprocess and extract features once for all images.

    This avoids repeating feature extraction when training ML models.
    """
    X = []
    y = []
    cache = []
    feature_keys = None

    print("\n[Stage] Preprocessing and feature extraction")

    for item in items:
        image_path = item["path"]
        label = item["label"]

        try:
            t0 = time.perf_counter()
            rgb, hsv, gray = preprocess_image(str(image_path))
            preprocess_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            features = extract_all_features(rgb, hsv, gray)
            vector, keys = feature_dict_to_vector(features)
            feature_time = time.perf_counter() - t1

            if feature_keys is None:
                feature_keys = keys

            X.append(vector)
            y.append(label)

            cache.append({
                "path": image_path,
                "label": label,
                "rgb": rgb,
                "features": features,
                "vector": vector,
                "preprocess_time": preprocess_time,
                "feature_time": feature_time,
            })

            print(f"[OK] {image_path.name} -> {label}")

        except Exception as e:
            print(f"[Error] Failed to process {image_path}: {e}")

    return np.array(X), np.array(y), cache, feature_keys


def build_ml_models():
    """
    Build ML models.

    KNN uses StandardScaler because distance-based methods
    are sensitive to feature scale.
    """
    models = {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=3)),
        ]),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
        ),
    }

    return models


def train_ml_models(X_train, y_train):
    """
    Train all ML models and record training time.
    """
    models = build_ml_models()
    trained = {}
    train_times = {}

    print("\n[Stage] Training ML models")

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        trained[name] = model
        train_times[name] = train_time

        print(f"[Train] {name}: {train_time:.6f}s")

    return trained, train_times


def save_visualization(rgb, pattern, method, true_label, pred_label, total_time, save_path):
    """
    Save side-by-side visualization.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(rgb)
    axes[0].set_title(f"Input\nTrue: {true_label}")
    axes[0].axis("off")

    axes[1].imshow(pattern)
    axes[1].set_title(f"{method}\nPred: {pred_label}")
    axes[1].axis("off")

    status = "Correct" if true_label == pred_label else "Wrong"
    plt.suptitle(f"{status} | {method} | Total Time: {total_time:.4f}s")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def predict_one_method(method_name, model, features, vector):
    """
    Predict one image using a selected method.

    Returns:
        pred_label, predict_time
    """
    t0 = time.perf_counter()

    if method_name == "Rule-based":
        pred_label = classify_by_rules(features)
    else:
        pred_label = model.predict(vector.reshape(1, -1))[0]

    predict_time = time.perf_counter() - t0
    return pred_label, predict_time


def run_batch_pipeline(
    data_dir="data/test",
    output_dir="outputs/batch_pipeline",
    test_size=0.4,
    random_state=42,
):
    """
    Full unified batch pipeline.
    """
    output_dir = Path(output_dir)
    visuals_dir = output_dir / "visuals"
    patterns_dir = output_dir / "patterns"

    output_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)
    patterns_dir.mkdir(parents=True, exist_ok=True)

    items = collect_images(data_dir)

    if not items:
        print("[Error] No images found.")
        print("Expected folders: data/test/sand, rock, seaweed, open_water, coral")
        return

    X, y, cache, feature_keys = extract_dataset_features(items)

    print("\n[Dataset]")
    print(f"Total samples: {len(X)}")
    print(f"Feature dimension: {X.shape[1] if len(X) > 0 else 0}")
    print(f"Classes: {CATEGORIES}")

    indices = np.arange(len(y))

    try:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
        )

    X_train = X[train_idx]
    y_train = y[train_idx]

    trained_models, train_times = train_ml_models(X_train, y_train)

    methods = {
        "Rule-based": None,
        **trained_models,
    }

    rows = []

    print("\n[Stage] Batch prediction + rendering")

    # Evaluate on all images, not only split test set.
    # Reason: this is a system pipeline demonstration.
    # The split is only used to train ML models.
    for i, item in enumerate(cache):
        image_path = item["path"]
        true_label = item["label"]
        rgb = item["rgb"]
        features = item["features"]
        vector = item["vector"]

        for method_name, model in methods.items():
            t_total_start = time.perf_counter()

            pred_label, predict_time = predict_one_method(
                method_name=method_name,
                model=model,
                features=features,
                vector=vector,
            )

            t_render_start = time.perf_counter()
            pattern = generate_pattern(pred_label, width=512, height=512, seed=42)
            render_time = time.perf_counter() - t_render_start

            total_time = (
                item["preprocess_time"]
                + item["feature_time"]
                + predict_time
                + render_time
            )

            pattern_name = f"{image_path.stem}_{method_name}_pred-{pred_label}_pattern.png"
            pattern_path = patterns_dir / pattern_name
            pattern.save(pattern_path)

            visual_name = f"{image_path.stem}_{method_name}_true-{true_label}_pred-{pred_label}.png"
            visual_path = visuals_dir / visual_name

            save_visualization(
                rgb=rgb,
                pattern=pattern,
                method=method_name,
                true_label=true_label,
                pred_label=pred_label,
                total_time=total_time,
                save_path=visual_path,
            )

            row = {
                "image": str(image_path),
                "method": method_name,
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": true_label == pred_label,
                "preprocess_time": item["preprocess_time"],
                "feature_time": item["feature_time"],
                "predict_time": predict_time,
                "render_time": render_time,
                "total_time": total_time,
                "train_time": 0.0 if method_name == "Rule-based" else train_times[method_name],
                "pattern_path": str(pattern_path),
                "visual_path": str(visual_path),
            }

            for k, v in features.items():
                row[k] = v

            rows.append(row)

            print(
                f"[{method_name}] {image_path.name} | "
                f"true={true_label} | pred={pred_label} | "
                f"total={total_time:.4f}s"
            )

    save_batch_results(rows, output_dir)
    print_reports(rows, output_dir)

    return rows


def save_batch_results(rows, output_dir):
    """
    Save detailed CSV and summary CSV.
    """
    output_dir = Path(output_dir)

    detail_csv = output_dir / "batch_results.csv"
    summary_csv = output_dir / "summary_by_method.csv"

    if not rows:
        print("[Warning] No rows to save.")
        return

    # Save detailed CSV
    fieldnames = list(rows[0].keys())
    with open(detail_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Build summary
    methods = sorted(set(row["method"] for row in rows))
    summary_rows = []

    for method in methods:
        method_rows = [r for r in rows if r["method"] == method]
        y_true = [r["true_label"] for r in method_rows]
        y_pred = [r["pred_label"] for r in method_rows]

        summary = {
            "method": method,
            "num_samples": len(method_rows),
            "accuracy": accuracy_score(y_true, y_pred),
            "avg_preprocess_time": float(np.mean([r["preprocess_time"] for r in method_rows])),
            "avg_feature_time": float(np.mean([r["feature_time"] for r in method_rows])),
            "avg_predict_time": float(np.mean([r["predict_time"] for r in method_rows])),
            "avg_render_time": float(np.mean([r["render_time"] for r in method_rows])),
            "avg_total_time": float(np.mean([r["total_time"] for r in method_rows])),
            "train_time": float(method_rows[0]["train_time"]),
        }

        summary_rows.append(summary)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(summary_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n[Saved]")
    print(f"Detailed results: {detail_csv}")
    print(f"Summary results: {summary_csv}")


def print_reports(rows, output_dir):
    """
    Print classification reports and save confusion matrices.
    """
    output_dir = Path(output_dir)

    methods = sorted(set(row["method"] for row in rows))
    report_path = output_dir / "classification_reports.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        for method in methods:
            method_rows = [r for r in rows if r["method"] == method]
            y_true = [r["true_label"] for r in method_rows]
            y_pred = [r["pred_label"] for r in method_rows]

            acc = accuracy_score(y_true, y_pred)
            report = classification_report(
                y_true,
                y_pred,
                labels=CATEGORIES,
                zero_division=0,
            )
            cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)

            text = (
                "\n" + "=" * 80 + "\n"
                f"Method: {method}\n"
                f"Accuracy: {acc:.4f}\n\n"
                "Classification Report:\n"
                f"{report}\n"
                "Confusion Matrix:\n"
                f"Labels: {CATEGORIES}\n"
                f"{cm}\n"
            )

            print(text)
            f.write(text)

    print(f"[Saved] Reports: {report_path}")


def main():
    run_batch_pipeline()


if __name__ == "__main__":
    main()
