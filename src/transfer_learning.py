"""
Transfer learning for underwater environment classification.

Models:
    - ResNet18
    - MobileNetV2

Data format:
    data/train/<class>/*.jpg
    data/test/<class>/*.jpg

Usage:
    python src/transfer_learning.py --epochs 10 --batch_size 16 --lr 0.0005

Run only one model:
    python src/transfer_learning.py --model resnet18 --epochs 10
    python src/transfer_learning.py --model mobilenet_v2 --epochs 10

Outputs:
    outputs/transfer/
        resnet18_best.pt
        mobilenet_v2_best.pt
        resnet18_training_log.csv
        mobilenet_v2_training_log.csv
        resnet18_report.txt
        mobilenet_v2_report.txt
        resnet18_summary.csv
        mobilenet_v2_summary.csv
        transfer_comparison.csv
"""

from pathlib import Path
import argparse
import csv
import time

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix


def get_device():
    """
    Use Apple Silicon MPS if available, otherwise CUDA or CPU.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_transforms(image_size=224):
    """
    ImageNet-pretrained models expect ImageNet-style normalization.
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, test_transform


def load_datasets(train_dir, test_dir, image_size=224):
    train_transform, test_transform = build_transforms(image_size=image_size)

    train_dataset = datasets.ImageFolder(
        root=train_dir,
        transform=train_transform,
    )

    test_dataset = datasets.ImageFolder(
        root=test_dir,
        transform=test_transform,
    )

    return train_dataset, test_dataset


def build_model(model_name, num_classes, freeze_backbone=False):
    """
    Build a transfer learning model.

    Args:
        model_name: "resnet18" or "mobilenet_v2"
        num_classes: number of output classes
        freeze_backbone: if True, only train classifier head
    """
    model_name = model_name.lower()

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def get_trainable_parameters(model):
    """
    Return parameters that require gradients.
    """
    return [p for p in model.parameters() if p.requires_grad]


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)

    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    y_true = []
    y_pred = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)

        preds = torch.argmax(logits, dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)

    return avg_loss, acc, y_true, y_pred


def save_csv(rows, path, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    if fieldnames is None:
        fieldnames = list(rows[0].keys())

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_transfer_model(
    model_name,
    train_dir="data/train",
    test_dir="data/test",
    output_dir="outputs/transfer",
    epochs=10,
    batch_size=16,
    lr=0.0005,
    image_size=224,
    freeze_backbone=False,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print("=" * 80)
    print(f"Training transfer model: {model_name}")
    print("=" * 80)
    print(f"[Device] {device}")
    print(f"[Freeze backbone] {freeze_backbone}")

    train_dataset, test_dataset = load_datasets(
        train_dir=train_dir,
        test_dir=test_dir,
        image_size=image_size,
    )

    print("[Class mapping]")
    print(train_dataset.class_to_idx)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    num_classes = len(train_dataset.classes)

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        freeze_backbone=freeze_backbone,
    )

    model = model.to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        get_trainable_parameters(model),
        lr=lr,
        weight_decay=1e-4,
    )

    best_acc = 0.0
    best_model_path = output_dir / f"{model_name}_best.pt"

    log_rows = []

    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        test_loss, test_acc, y_true, y_pred = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
        )

        epoch_time = time.perf_counter() - epoch_start

        log_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "epoch_time": epoch_time,
        })

        print(
            f"Epoch [{epoch:03d}/{epochs}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} "
            f"test_acc={test_acc:.4f} "
            f"time={epoch_time:.2f}s"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "classes": train_dataset.classes,
                "image_size": image_size,
                "freeze_backbone": freeze_backbone,
            }, best_model_path)

    total_training_time = time.perf_counter() - total_start

    # Final evaluation
    test_loss, final_acc, y_true, y_pred = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}
    y_true_names = [idx_to_class[i] for i in y_true]
    y_pred_names = [idx_to_class[i] for i in y_pred]

    labels = train_dataset.classes

    report = classification_report(
        y_true_names,
        y_pred_names,
        labels=labels,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true_names,
        y_pred_names,
        labels=labels,
    )

    log_path = output_dir / f"{model_name}_training_log.csv"
    save_csv(
        rows=log_rows,
        path=log_path,
        fieldnames=[
            "epoch",
            "train_loss",
            "train_acc",
            "test_loss",
            "test_acc",
            "epoch_time",
        ],
    )

    report_path = output_dir / f"{model_name}_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Best test accuracy: {best_acc:.4f}\n")
        f.write(f"Final test accuracy: {final_acc:.4f}\n")
        f.write(f"Total training time: {total_training_time:.4f}s\n")
        f.write(f"Epochs: {epochs}\n")
        f.write(f"Batch size: {batch_size}\n")
        f.write(f"Learning rate: {lr}\n")
        f.write(f"Freeze backbone: {freeze_backbone}\n\n")

        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(labels))
        f.write("\n")
        f.write(str(cm))

    summary = {
        "model": model_name,
        "best_accuracy": best_acc,
        "final_accuracy": final_acc,
        "total_training_time": total_training_time,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "image_size": image_size,
        "num_train": len(train_dataset),
        "num_test": len(test_dataset),
        "freeze_backbone": freeze_backbone,
    }

    summary_path = output_dir / f"{model_name}_summary.csv"
    save_csv(
        rows=[summary],
        path=summary_path,
        fieldnames=list(summary.keys()),
    )

    print("\n[Saved]")
    print(f"Best model: {best_model_path}")
    print(f"Training log: {log_path}")
    print(f"Report: {report_path}")
    print(f"Summary: {summary_path}")

    print("\n[Final Report]")
    print(f"Model: {model_name}")
    print(f"Best test accuracy: {best_acc:.4f}")
    print(f"Final test accuracy: {final_acc:.4f}")
    print(report)
    print("Confusion Matrix:")
    print(labels)
    print(cm)

    return summary


def save_transfer_comparison(summaries, output_dir):
    output_dir = Path(output_dir)
    comparison_path = output_dir / "transfer_comparison.csv"

    if not summaries:
        return

    fieldnames = list(summaries[0].keys())
    save_csv(
        rows=summaries,
        path=comparison_path,
        fieldnames=fieldnames,
    )

    print("\n[Transfer comparison saved]")
    print(comparison_path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "resnet18", "mobilenet_v2"],
        help="Which transfer model to train.",
    )
    parser.add_argument("--train_dir", type=str, default="data/train")
    parser.add_argument("--test_dir", type=str, default="data/test")
    parser.add_argument("--output_dir", type=str, default="outputs/transfer")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument(
        "--freeze_backbone",
        action="store_true",
        help="Freeze pretrained backbone and train only classifier head.",
    )

    args = parser.parse_args()

    if args.model == "all":
        model_names = ["resnet18", "mobilenet_v2"]
    else:
        model_names = [args.model]

    summaries = []

    for model_name in model_names:
        summary = train_transfer_model(
            model_name=model_name,
            train_dir=args.train_dir,
            test_dir=args.test_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            image_size=args.image_size,
            freeze_backbone=args.freeze_backbone,
        )
        summaries.append(summary)

    save_transfer_comparison(
        summaries=summaries,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
