from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


OUT_DIR = Path("outputs/final_report_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

traditional_path = Path("outputs/traditional_current_split/traditional_summary.csv")
cnn_path = Path("outputs/cnn/cnn_summary.csv")
transfer_path = Path("outputs/transfer/transfer_comparison.csv")

rows = []

# Traditional methods
if traditional_path.exists():
    df = pd.read_csv(traditional_path)
    for _, r in df.iterrows():
        rows.append({
            "method": str(r["method"]),
            "accuracy": float(r["accuracy"]),
            "type": "Traditional",
        })
else:
    print(f"[Warning] Missing: {traditional_path}")

# SmallCNN
if cnn_path.exists():
    df = pd.read_csv(cnn_path)
    for _, r in df.iterrows():
        rows.append({
            "method": "SmallCNN\nfinal",
            "accuracy": float(r["final_accuracy"]),
            "type": "CNN",
        })
        rows.append({
            "method": "SmallCNN\nbest",
            "accuracy": float(r["best_accuracy"]),
            "type": "CNN",
        })
else:
    print(f"[Warning] Missing: {cnn_path}")

# Transfer learning
if transfer_path.exists():
    df = pd.read_csv(transfer_path)
    for _, r in df.iterrows():
        name = str(r["model"])
        rows.append({
            "method": f"{name}\nfinal",
            "accuracy": float(r["final_accuracy"]),
            "type": "Transfer",
        })
        rows.append({
            "method": f"{name}\nbest",
            "accuracy": float(r["best_accuracy"]),
            "type": "Transfer",
        })
else:
    print(f"[Warning] Missing: {transfer_path}")

if not rows:
    raise RuntimeError("No result CSV files found.")

plot_df = pd.DataFrame(rows)

# Recommended order
order = [
    "Rule-based",
    "KNN",
    "DecisionTree",
    "RandomForest",
    "SmallCNN\nfinal",
    "SmallCNN\nbest",
    "resnet18\nfinal",
    "resnet18\nbest",
    "mobilenet_v2\nfinal",
    "mobilenet_v2\nbest",
]

plot_df["method"] = pd.Categorical(plot_df["method"], categories=order, ordered=True)
plot_df = plot_df.sort_values("method")

plt.figure(figsize=(12, 5.8))
bars = plt.bar(plot_df["method"].astype(str), plot_df["accuracy"])

plt.ylim(0, 1.0)
plt.ylabel("Accuracy")
plt.xlabel("Method")
plt.title("Classification Accuracy Comparison on the Reconstructed Dataset")
plt.xticks(rotation=30, ha="right")

for bar, acc in zip(bars, plot_df["accuracy"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        acc + 0.015,
        f"{acc:.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()

out_path = OUT_DIR / "final_accuracy_comparison_reconstructed.png"
plt.savefig(out_path, dpi=220)
plt.close()

print(f"[Saved] {out_path}")
