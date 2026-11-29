"""
CNN classifier for underwater environment classification.

This module trains a lightweight CNN using PyTorch.

Data format:
    data/train/sand/*.jpg
    data/train/rock/*.jpg
    data/train/seaweed/*.jpg
    data/train/open_water/*.jpg
    data/train/coral/*.jpg

    data/test/sand/*.jpg
    data/test/rock/*.jpg
    data/test/seaweed/*.jpg
    data/test/open_water/*.jpg
    data/test/coral/*.jpg

Usage:
    python src/cnn_classifier.py --epochs 20 --batch_size 8 --lr 0.001
"""

from pathlib import Path
import argparse
import time
import csv

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


CATEGORIES = ["sand", "rock", "seaweed", "open_water", "coral"]


class SmallCNN(nn.Module):
    """
    A lightweight CNN for small underwater image classification.

    Input: 3 x 128 x 128
    Output: num_classes logits
    """

    def __init__(self, num_classes=5):
        super().__init__()

        self.features = nn.Sequential(
            # 3 x 128 x 128 -> 16 x 64 x 64
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 16 x 64 x 64 -> 32 x 32 x 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 32 x 32 x 32 -> 64 x 16 x 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 64 x 16 x 16 -> 128 x 8 x 8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_device():
    """
    Use MPS on Apple Silicon if available; otherwise CPU.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_transforms(image_size=128):
    """
    Data transforms.

    Training uses simple augmentation to reduce overfitting.
    Test uses deterministic preprocessing.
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


def load_datasets(train_dir, test_dir, image_size=128):
    train_transform, test_transform = build_transforms(image_size)

    train_dataset = datasets.ImageFolder(
        root=train_dir,
        transform=train_transform,
    )

    test_dataset = datasets.ImageFolder(
        root=test_dir,
        transform=test_transform,
    )

    return train_dataset, test_dataset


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
    accuracy = correct / max(total, 1)

    return avg_loss, accuracy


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
    accuracy = correct / max(total, 1)

    return avg_loss, accuracy, y_true, y_pred


def save_training_log(log_rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "epoch",
            "train_loss",
            "train_acc",
            "test_loss",
            "test_acc",
            "epoch_time",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)


def train_cnn(
    train_dir="data/train",
    test_dir="data/test",
    output_dir="outputs/cnn",
    epochs=20,
    batch_size=8,
    lr=0.001,
    image_size=128,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"[Device] {device}")

    train_dataset, test_dataset = load_datasets(
        train_dir=train_dir,
        test_dir=test_dir,
        image_size=image_size,
    )

    print("[Class mapping]")
    print(train_dataset.class_to_idx)

    if len(train_dataset) == 0:
        raise RuntimeError("No training images found. Put images into data/train/<class>/")

    if len(test_dataset) == 0:
        raise RuntimeError("No test images found. Put images into data/test/<class>/")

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

    num_classes = len(train_dataset.classes)

    model = SmallCNN(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_acc = 0.0
    best_model_path = output_dir / "best_cnn_model.pt"

    log_rows = []

    print("\n[Training CNN]")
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

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "epoch_time": epoch_time,
        }

        log_rows.append(row)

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
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "classes": train_dataset.classes,
                "image_size": image_size,
            }, best_model_path)

    total_time = time.perf_counter() - total_start

    log_path = output_dir / "cnn_training_log.csv"
    save_training_log(log_rows, log_path)

    # Final evaluation
    test_loss, test_acc, y_true, y_pred = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}

    y_true_names = [idx_to_class[i] for i in y_true]
    y_pred_names = [idx_to_class[i] for i in y_pred]

    report = classification_report(
        y_true_names,
        y_pred_names,
        labels=train_dataset.classes,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true_names,
        y_pred_names,
        labels=train_dataset.classes,
    )

    report_path = output_dir / "cnn_classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Best test accuracy: {best_acc:.4f}\n")
        f.write(f"Final test accuracy: {test_acc:.4f}\n")
        f.write(f"Total training time: {total_time:.4f}s\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(train_dataset.classes))
        f.write("\n")
        f.write(str(cm))

    summary_path = output_dir / "cnn_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "best_accuracy",
                "final_accuracy",
                "total_training_time",
                "epochs",
                "batch_size",
                "learning_rate",
                "image_size",
                "num_train",
                "num_test",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "model": "SmallCNN",
            "best_accuracy": best_acc,
            "final_accuracy": test_acc,
            "total_training_time": total_time,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "image_size": image_size,
            "num_train": len(train_dataset),
            "num_test": len(test_dataset),
        })

    print("\n[Saved]")
    print(f"Best model: {best_model_path}")
    print(f"Training log: {log_path}")
    print(f"Report: {report_path}")
    print(f"Summary: {summary_path}")

    print("\n[Final Report]")
    print(f"Best test accuracy: {best_acc:.4f}")
    print(f"Final test accuracy: {test_acc:.4f}")
    print(report)
    print("Confusion Matrix:")
    print(train_dataset.classes)
    print(cm)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_dir", type=str, default="data/train")
    parser.add_argument("--test_dir", type=str, default="data/test")
    parser.add_argument("--output_dir", type=str, default="outputs/cnn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--image_size", type=int, default=128)

    args = parser.parse_args()

    train_cnn(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
    )


if __name__ == "__main__":
    main()
