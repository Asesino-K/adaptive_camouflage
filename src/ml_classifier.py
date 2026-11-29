"""
Traditional machine learning classifiers for underwater environment classification.

This module:
1. Loads images from data/test/<category>/
2. Extracts handcrafted features
3. Trains and evaluates KNN, Decision Tree, Random Forest
4. Saves metrics to CSV
"""

from pathlib import Path
import time
import csv
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import preprocess_image
from feature_extraction import extract_all_features, feature_dict_to_vector


CATEGORIES = ["sand", "rock", "seaweed", "open_water", "coral"]


def collect_images(data_dir="data/test"):
    """
    Collect images from class folders.
    """
    data_dir = Path(data_dir)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    image_paths = []
    labels = []

    for category in CATEGORIES:
        category_dir = data_dir / category
        if not category_dir.exists():
            print(f"[Warning] Missing folder: {category_dir}")
            continue

        for path in category_dir.iterdir():
            if path.suffix.lower() in valid_exts:
                image_paths.append(path)
                labels.append(category)

    return image_paths, labels


def build_feature_dataset(data_dir="data/test"):
    """
    Extract features for all images.
    """
    image_paths, labels = collect_images(data_dir)

    X = []
    y = []
    rows = []
    feature_keys = None

    for path, label in zip(image_paths, labels):
        try:
            rgb, hsv, gray = preprocess_image(str(path))
            features = extract_all_features(rgb, hsv, gray)
            vector, keys = feature_dict_to_vector(features)

            if feature_keys is None:
                feature_keys = keys

            X.append(vector)
            y.append(label)

            row = {
                "image": str(path),
                "label": label,
            }
            row.update(features)
            rows.append(row)

            print(f"[Feature] {path.name} -> {label}")

        except Exception as e:
            print(f"[Error] Failed to process {path}: {e}")

    return np.array(X), np.array(y), rows, feature_keys


def get_models():
    """
    Define traditional ML models.
    """
    models = {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=3))
        ]),

        "DecisionTree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        ),
    }

    return models


def evaluate_models(data_dir="data/test", output_csv="outputs/metrics/ml_results.csv"):
    """
    Train and evaluate traditional ML classifiers.
    """
    X, y, feature_rows, feature_keys = build_feature_dataset(data_dir)

    if len(X) == 0:
        print("[Error] No images found.")
        return

    print("\n" + "=" * 70)
    print("Dataset Summary")
    print("=" * 70)
    print(f"Total samples: {len(X)}")
    print(f"Feature dimension: {X.shape[1]}")
    print(f"Classes: {CATEGORIES}")

    # Small dataset: use stratified split if possible
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.4,
            random_state=42,
            stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.4,
            random_state=42
        )

    models = get_models()
    results = []

    for model_name, model in models.items():
        start_train = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_train

        start_pred = time.time()
        y_pred = model.predict(X_test)
        pred_time = time.time() - start_pred

        acc = accuracy_score(y_test, y_pred)

        print("\n" + "=" * 70)
        print(f"Model: {model_name}")
        print("=" * 70)
        print(f"Accuracy: {acc:.4f}")
        print(f"Training time: {train_time:.6f}s")
        print(f"Prediction time: {pred_time:.6f}s")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, labels=CATEGORIES, zero_division=0))

        print("Confusion Matrix:")
        print(CATEGORIES)
        print(confusion_matrix(y_test, y_pred, labels=CATEGORIES))

        results.append({
            "model": model_name,
            "accuracy": acc,
            "train_time": train_time,
            "prediction_time": pred_time,
            "num_train": len(X_train),
            "num_test": len(X_test),
            "feature_dim": X.shape[1],
        })

    # Save results
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "model",
            "accuracy",
            "train_time",
            "prediction_time",
            "num_train",
            "num_test",
            "feature_dim",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print("ML results saved")
    print("=" * 70)
    print(f"CSV: {output_csv}")

    return results


def main():
    evaluate_models()


if __name__ == "__main__":
    main()
