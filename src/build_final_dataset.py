"""
Build final cleaned and replenished dataset.

Input:
    data/raw_clean/<class>/*.jpg
    data/raw_added/<class>/*.jpg

Output:
    data/raw_final/<class>/*.jpg

Target:
    100 images per class

Usage:
    python src/build_final_dataset.py
"""

from pathlib import Path
import shutil


CATEGORIES = ["coral", "open_water", "rock", "sand", "seaweed"]

TARGET_PER_CLASS = {
    "coral": 100,
    "open_water": 100,
    "rock": 100,
    "sand": 100,
    "seaweed": 100,
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

RAW_CLEAN = Path("data/raw_clean")
RAW_ADDED = Path("data/raw_added")
RAW_FINAL = Path("data/raw_final")


def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def collect_images(folder: Path):
    if not folder.exists():
        return []

    return sorted([
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in VALID_EXTS
        and p.name != ".DS_Store"
    ])


def copy_images(paths, dst_dir: Path, prefix: str, start_index: int = 1):
    copied = []

    for i, src in enumerate(paths, start=start_index):
        ext = ".jpg"
        dst = dst_dir / f"{prefix}_{i:03d}{ext}"

        shutil.copy2(src, dst)
        copied.append(dst)

    return copied


def main():
    if not RAW_CLEAN.exists():
        raise FileNotFoundError(f"Missing folder: {RAW_CLEAN}")

    if not RAW_ADDED.exists():
        raise FileNotFoundError(f"Missing folder: {RAW_ADDED}")

    reset_dir(RAW_FINAL)

    print("=" * 80)
    print("Build final dataset")
    print("=" * 80)

    all_ok = True

    for cls in CATEGORIES:
        clean_dir = RAW_CLEAN / cls
        added_dir = RAW_ADDED / cls
        final_dir = RAW_FINAL / cls
        final_dir.mkdir(parents=True, exist_ok=True)

        clean_paths = collect_images(clean_dir)
        added_paths = collect_images(added_dir)

        target = TARGET_PER_CLASS[cls]
        needed_added = target - len(clean_paths)

        if needed_added < 0:
            selected_clean = clean_paths[:target]
            selected_added = []
            status = "TRUNCATED_CLEAN"
        else:
            selected_clean = clean_paths
            selected_added = added_paths[:needed_added]
            status = "OK" if len(selected_added) == needed_added else "INSUFFICIENT_ADDED"

        copy_images(
            selected_clean,
            final_dir,
            prefix=f"{cls}_clean",
            start_index=1,
        )

        copy_images(
            selected_added,
            final_dir,
            prefix=f"{cls}_add",
            start_index=1,
        )

        final_count = len(collect_images(final_dir))

        if final_count != target:
            all_ok = False

        print(
            f"{cls:12s} | "
            f"clean={len(clean_paths):3d} | "
            f"added={len(added_paths):3d} | "
            f"needed_added={max(needed_added, 0):3d} | "
            f"final={final_count:3d}/{target} | "
            f"{status}"
        )

    print("=" * 80)
    print("Final counts")
    print("=" * 80)

    total = 0
    for cls in CATEGORIES:
        count = len(collect_images(RAW_FINAL / cls))
        total += count
        print(f"{cls:12s}: {count}")

    print(f"total       : {total}")

    if all_ok and total == 500:
        print("\n[OK] Final dataset built successfully.")
    else:
        print("\n[Warning] Final dataset count is not complete. Check the messages above.")


if __name__ == "__main__":
    main()
