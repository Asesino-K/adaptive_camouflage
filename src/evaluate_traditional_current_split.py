"""
Evaluate traditional methods on the current train/test split.

This script uses:
    data/train/<class>/*.jpg
    data/test/<class>/*.jpg

Methods:
    - Rule-based
    - KNN
    - DecisionTree
    - RandomForest

Outputs:
    outputs/traditional_current_split/
        traditional_summary.csv
        traditional_reports.txt
        traditional_predictions.csv
"""

from pathlib import Path
import csv
import time

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import preprocess_image
from feature_extraction import extract_all_features, feature_dict_to_vector
from rule_classifier import classify_by_rules


CATEGORIES = ["coral", "open_water", "rock", "sand", "seaweed"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(data_dir):
    data_dir = Path(data_dir)
    items = []

    for cls in CATEGORIES:
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            print(f"[Warning] Missing folder: {cls_dir}")
            continue

        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in VALID_EXTS:
                items.append((p, cls))

    return items


def build_feature_dataset(data_dir):
    items = collect_images(data_dir)

    X = []
    y = []
    rows = []

    feature_keys = None

    print(f"\n[Feature extraction] {data_dir}")

    for path, label in items:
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

            print(f"[OK] {path.name} -> {label}")

        except Exception as e:
            print(f"[Error] {path}: {e}")

    return np.array(X, dtype=np.float32), np.array(y), rows, feature_keys


def build_models():
    return {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=6,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            random_state=42,
        ),
    }


def evaluate_rule_based(test_rows):
    y_true = []
    y_pred = []
    pred_rows = []

    start = time.perf_counter()

    for row in test_rows:
        features = {
            k: v for k, v in row.items()
            if k not in ["image", "label"]
        }

        pred = classify_by_rules(features)

        y_true.append(row["label"])
        y_pred.append(pred)

        pred_rows.append({
            "image": row["image"],
            "method": "Rule-based",
            "true_label": row["label"],
            "pred_label": pred,
            "correct": row["label"] == pred,
        })

    elapsed = time.perf_counter() - start

    return {
        "method": "Rule-based",
        "accuracy": accuracy_score(y_true, y_pred),
        "train_time": 0.0,
        "predict_time": elapsed,
        "y_true": y_true,
        "y_pred": y_pred,
        "pred_rows": pred_rows,
    }


def evaluate_ml_models(X_train, y_train, X_test, y_test, test_rows):
    results = []

    models = build_models()

    for name, model in models.items():
        train_start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - train_start

        pred_start = time.perf_counter()
        y_pred = model.predict(X_test)
        pred_time = time.perf_counter() - pred_start

        acc = accuracy_score(y_test, y_pred)

        pred_rows = []
        for row, pred in zip(test_rows, y_pred):
            pred_rows.append({
                "image": row["image"],
                "method": name,
                "true_label": row["label"],
                "pred_label": pred,
                "correct": row["label"] == pred,
            })

        results.append({
            "method": name,
            "accuracy": acc,
            "train_time": train_time,
            "predict_time": pred_time,
            "y_true": list(y_test),
            "y_pred": list(y_pred),
            "pred_rows": pred_rows,
        })

    return results


def save_csv(rows, path):
    if not rows:
        return

    keys = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    output_dir = Path("outputs/traditional_current_split")
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, train_rows, feature_keys = build_feature_dataset("data/train")
    X_test, y_test, test_rows, _ = build_feature_dataset("data/test")

    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Feature dimension: {X_train.shape[1] if len(X_train) else 0}")
    print(f"Classes: {CATEGORIES}")

    all_results = []

    rule_result = evaluate_rule_based(test_rows)
    all_results.append(rule_result)

    ml_results = evaluate_ml_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_rows=test_rows,
    )
    all_results.extend(ml_results)

    summary_rows = []
    prediction_rows = []

    report_path = output_dir / "traditional_reports.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        for result in all_results:
            method = result["method"]
            y_true = result["y_true"]
            y_pred = result["y_pred"]
            acc = result["accuracy"]

            report = classification_report(
                y_true,
                y_pred,
                labels=CATEGORIES,
                zero_division=0,
            )

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=CATEGORIES,
            )

            text = (
                "\n" + "=" * 80 + "\n"
                f"Method: {method}\n"
                f"Accuracy: {acc:.4f}\n"
                f"Train time: {result['train_time']:.6f}s\n"
                f"Predict time: {result['predict_time']:.6f}s\n\n"
                "Classification Report:\n"
                f"{report}\n"
                "Confusion Matrix:\n"
                f"Labels: {CATEGORIES}\n"
                f"{cm}\n"
            )

            print(text)
            f.write(text)

            summary_rows.append({
                "method": method,
                "accuracy": acc,
                "train_time": result["train_time"],
                "predict_time": result["predict_time"],
                "num_train": len(X_train) if method != "Rule-based" else 0,
                "num_test": len(X_test),
                "feature_dim": X_train.shape[1] if len(X_train) else 0,
            })

            prediction_rows.extend(result["pred_rows"])

    save_csv(summary_rows, output_dir / "traditional_summary.csv")
    save_csv(prediction_rows, output_dir / "traditional_predictions.csv")

    print("\n[Saved]")
    print(output_dir / "traditional_summary.csv")
    print(output_dir / "traditional_predictions.csv")
    print(report_path)


if __name__ == "__main__":
    main()
