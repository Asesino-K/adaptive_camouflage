"""
Build cleaned dataset according to data/data_audit.csv.

Input:
    data/raw/<class>/*.jpg
    data/data_audit.csv

Output:
    data/raw_clean/<class>/
    data/rejected/<class>/
    data/review/<class>/
    outputs/data_cleaning/cleaning_summary.csv

Rules:
    - action == reject -> copy to data/rejected/<class>/
    - action == review -> copy to data/review/<class>/
    - not listed in audit csv -> copy to data/raw_clean/<class>/

Usage:
    python src/build_clean_dataset.py
"""

from pathlib import Path
import csv
import shutil
from collections import defaultdict


RAW_DIR = Path("data/raw")
AUDIT_CSV = Path("data/data_audit.csv")

CLEAN_DIR = Path("data/raw_clean")
REJECTED_DIR = Path("data/rejected")
REVIEW_DIR = Path("data/review")
SUMMARY_DIR = Path("outputs/data_cleaning")

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CATEGORIES = ["coral", "open_water", "rock", "sand", "seaweed"]


def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def read_audit_csv(path: Path):
    audit = {}

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create data/data_audit.csv first."
        )

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"action", "raw_path", "issue"}

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"CSV must contain columns: {required}. "
                f"Found: {reader.fieldnames}"
            )

        for row in reader:
            raw_path = Path(row["raw_path"]).as_posix()
            action = row["action"].strip().lower()
            issue = row["issue"].strip()

            if action not in {"reject", "review"}:
                raise ValueError(f"Unsupported action: {action} in {raw_path}")

            audit[raw_path] = {
                "action": action,
                "issue": issue,
            }

    return audit


def infer_class_from_path(path: Path):
    # expected: data/raw/<class>/<filename>
    try:
        return path.parent.name
    except Exception:
        return "unknown"


def copy_image(src: Path, dst_root: Path):
    cls = infer_class_from_path(src)
    dst_dir = dst_root / cls
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)
    return dst_dir / src.name


def build_clean_dataset():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Missing raw dir: {RAW_DIR}")

    audit = read_audit_csv(AUDIT_CSV)

    reset_dir(CLEAN_DIR)
    reset_dir(REJECTED_DIR)
    reset_dir(REVIEW_DIR)
    reset_dir(SUMMARY_DIR)

    for root in [CLEAN_DIR, REJECTED_DIR, REVIEW_DIR]:
        for cls in CATEGORIES:
            (root / cls).mkdir(parents=True, exist_ok=True)

    summary = defaultdict(lambda: {"clean": 0, "reject": 0, "review": 0})
    detail_rows = []

    all_images = []
    for cls in CATEGORIES:
        cls_dir = RAW_DIR / cls
        if not cls_dir.exists():
            print(f"[Warning] missing class folder: {cls_dir}")
            continue

        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in VALID_EXTS:
                all_images.append(p)

    for src in all_images:
        raw_key = src.as_posix()
        cls = src.parent.name

        if raw_key in audit:
            action = audit[raw_key]["action"]
            issue = audit[raw_key]["issue"]

            if action == "reject":
                dst = copy_image(src, REJECTED_DIR)
                summary[cls]["reject"] += 1
            elif action == "review":
                dst = copy_image(src, REVIEW_DIR)
                summary[cls]["review"] += 1
            else:
                raise ValueError(action)

        else:
            action = "clean"
            issue = ""
            dst = copy_image(src, CLEAN_DIR)
            summary[cls]["clean"] += 1

        detail_rows.append({
            "class": cls,
            "filename": src.name,
            "raw_path": str(src),
            "action": action,
            "issue": issue,
            "output_path": str(dst),
        })

    summary_rows = []
    for cls in CATEGORIES:
        row = {
            "class": cls,
            "clean": summary[cls]["clean"],
            "reject": summary[cls]["reject"],
            "review": summary[cls]["review"],
            "total": (
                summary[cls]["clean"]
                + summary[cls]["reject"]
                + summary[cls]["review"]
            ),
        }
        summary_rows.append(row)

    save_csv(SUMMARY_DIR / "cleaning_summary.csv", summary_rows)
    save_csv(SUMMARY_DIR / "cleaning_details.csv", detail_rows)

    print("=" * 80)
    print("Cleaning summary")
    print("=" * 80)
    for row in summary_rows:
        print(
            f"{row['class']:12s} "
            f"clean={row['clean']:3d} "
            f"reject={row['reject']:3d} "
            f"review={row['review']:3d} "
            f"total={row['total']:3d}"
        )

    print("\nSaved:")
    print(SUMMARY_DIR / "cleaning_summary.csv")
    print(SUMMARY_DIR / "cleaning_details.csv")


def save_csv(path: Path, rows):
    if not rows:
        return

    keys = list(rows[0].keys())

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    build_clean_dataset()
