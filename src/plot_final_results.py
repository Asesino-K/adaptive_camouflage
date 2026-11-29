"""
Plot final comparison including CNN.

Input:
    outputs/final_results/final_model_summary.csv

Output:
    outputs/final_results/final_accuracy_comparison.png
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    csv_path = Path("outputs/final_results/final_model_summary.csv")
    if not csv_path.exists():
        raise FileNotFoundError("Run python src/merge_cnn_results.py first.")

    df = pd.read_csv(csv_path)
    df = df.sort_values("accuracy", ascending=False)

    out_dir = Path("outputs/final_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.bar(df["method"], df["accuracy"])
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.xlabel("Method")
    plt.title("Final Classification Accuracy Comparison")

    for i, v in enumerate(df["accuracy"]):
        plt.text(i, v + 0.02, f"{v:.2f}", ha="center")

    plt.tight_layout()
    out_path = out_dir / "final_accuracy_comparison.png"
    plt.savefig(out_path, dpi=200)
    plt.close()

    print("Saved:")
    print(out_path)


if __name__ == "__main__":
    main()
