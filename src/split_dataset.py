"""
Split raw image dataset into train/test folders.

Input:
    data/raw/<class>/*.jpg

Output:
    data/train/<class>/
    data/test/<class>/

Usage:
    python src/split_dataset.py --train_ratio 0.8 --seed 42
"""

from pathlib import Path
import argparse
import random
import shutil


CATEGORIES = ["sand", "rock", "seaweed", "open_water", "coral"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def clear_folder(folder: Path):
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)


def split_dataset(raw_dir="data/raw", train_dir="data/train", test_dir="data/test", train_ratio=0.8, seed=42):
    raw_dir = Path(raw_dir)
    train_dir = Path(train_dir)
    test_dir = Path(test_dir)

    random.seed(seed)

    clear_folder(train_dir)
    clear_folder(test_dir)

    summary = []

    for category in CATEGORIES:
        src_dir = raw_dir / category
        if not src_dir.exists():
            print(f"[Warning] Missing raw folder: {src_dir}")
            continue

        images = [p for p in src_dir.iterdir() if p.suffix.lower() in VALID_EXTS]
        images = sorted(images)
        random.shuffle(images)

        n_train = int(len(images) * train_ratio)
        train_images = images[:n_train]
        test_images = images[n_train:]

        dst_train = train_dir / category
        dst_test = test_dir / category
        dst_train.mkdir(parents=True, exist_ok=True)
        dst_test.mkdir(parents=True, exist_ok=True)

        for p in train_images:
            shutil.copy2(p, dst_train / p.name)

        for p in test_images:
            shutil.copy2(p, dst_test / p.name)

        summary.append((category, len(images), len(train_images), len(test_images)))

    print("=" * 60)
    print("Dataset split summary")
    print("=" * 60)
    for category, total, n_train, n_test in summary:
        print(f"{category:12s} total={total:4d} train={n_train:4d} test={n_test:4d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="data/raw")
    parser.add_argument("--train_dir", type=str, default="data/train")
    parser.add_argument("--test_dir", type=str, default="data/test")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    split_dataset(
        raw_dir=args.raw_dir,
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
