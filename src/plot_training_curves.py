from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


OUT_DIR = Path("outputs/final_report_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "SmallCNN": Path("outputs/cnn/cnn_training_log.csv"),
    "ResNet18": Path("outputs/transfer/resnet18_training_log.csv"),
    "MobileNetV2": Path("outputs/transfer/mobilenet_v2_training_log.csv"),
}

plt.figure(figsize=(9.5, 5.8))

plotted = False

for name, path in files.items():
    if not path.exists():
        print(f"[Warning] Missing: {path}")
        continue

    df = pd.read_csv(path)

    # Support possible column-name variants
    if "epoch" not in df.columns:
        print(f"[Warning] Missing epoch column in {path}")
        continue

    acc_col = None
    for candidate in ["test_acc", "test_accuracy", "val_acc", "val_accuracy", "accuracy"]:
        if candidate in df.columns:
            acc_col = candidate
            break

    if acc_col is None:
        print(f"[Warning] Cannot find accuracy column in {path}. Columns: {list(df.columns)}")
        continue

    plt.plot(
        df["epoch"],
        df[acc_col],
        marker="o",
        linewidth=2,
        markersize=4,
        label=name,
    )
    plotted = True

if not plotted:
    raise RuntimeError("No training curves were plotted. Check log CSV files and column names.")

plt.ylim(0, 1.0)
plt.xlabel("Epoch")
plt.ylabel("Test Accuracy")
plt.title("Training Curves of CNN-based Models")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

out_path = OUT_DIR / "cnn_transfer_training_curves_reconstructed.png"
plt.savefig(out_path, dpi=220)
plt.close()

print(f"[Saved] {out_path}")
