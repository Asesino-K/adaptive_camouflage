"""
Merge CNN result with previous batch pipeline summary.

Inputs:
    outputs/batch_pipeline/summary_by_method.csv
    outputs/cnn/cnn_summary.csv

Output:
    outputs/final_results/final_model_summary.csv
"""

from pathlib import Path
import pandas as pd


def main():
    batch_csv = Path("outputs/batch_pipeline/summary_by_method.csv")
    cnn_csv = Path("outputs/cnn/cnn_summary.csv")

    if not batch_csv.exists():
        raise FileNotFoundError("Missing outputs/batch_pipeline/summary_by_method.csv")

    if not cnn_csv.exists():
        raise FileNotFoundError("Missing outputs/cnn/cnn_summary.csv")

    batch_df = pd.read_csv(batch_csv)
    cnn_df = pd.read_csv(cnn_csv)

    cnn_row_raw = cnn_df.iloc[0]

    cnn_row = {
        "method": "CNN",
        "num_samples": int(cnn_row_raw["num_test"]),
        "accuracy": float(cnn_row_raw["final_accuracy"]),
        "avg_preprocess_time": None,
        "avg_feature_time": None,
        "avg_predict_time": None,
        "avg_render_time": None,
        "avg_total_time": None,
        "train_time": float(cnn_row_raw["total_training_time"]),
    }

    final_df = pd.concat(
        [batch_df, pd.DataFrame([cnn_row])],
        ignore_index=True
    )

    out_dir = Path("outputs/final_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / "final_model_summary.csv"
    final_df.to_csv(out_csv, index=False)

    print("Final model summary saved:")
    print(out_csv)
    print()
    print(final_df)


if __name__ == "__main__":
    main()
