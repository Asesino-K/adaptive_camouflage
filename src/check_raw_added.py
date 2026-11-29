from pathlib import Path
import pandas as pd
from PIL import Image
import hashlib

CATEGORIES = ["coral", "open_water", "rock", "sand", "seaweed"]
TARGETS = {
    "coral": 47,
    "open_water": 28,
    "rock": 73,
    "sand": 65,
    "seaweed": 58,
}
VALID_EXTS = {".jpg", ".jpeg"}

root = Path("data/raw_added")
meta_path = Path("data/raw_added_metadata.csv")

print("=" * 80)
print("Raw Added File Count Check")
print("=" * 80)

all_files = []
for cls in CATEGORIES:
    files = sorted([p for p in (root / cls).glob("*") if p.is_file()])
    all_files.extend(files)
    print(f"{cls:12s}: {len(files):3d} / {TARGETS[cls]}")

print(f"\nTotal files: {len(all_files)} / {sum(TARGETS.values())}")

print("\nNon-JPG or suspicious files:")
for p in all_files:
    if p.suffix.lower() not in VALID_EXTS:
        print("  ", p)

print("\nUnreadable / small image check:")
bad = []
for p in all_files:
    try:
        img = Image.open(p)
        w, h = img.size
        if w < 512 or h < 512:
            bad.append((p, w, h, "too small"))
    except Exception as e:
        bad.append((p, None, None, f"unreadable: {e}"))

for item in bad:
    print("  ", item)

print("\nDuplicate hash check:")
hash_map = {}
dups = []
for p in all_files:
    try:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in hash_map:
            dups.append((p, hash_map[h]))
        else:
            hash_map[h] = p
    except Exception:
        pass

for p, old in dups:
    print(f"  duplicate: {p} == {old}")

print("\nMetadata check:")
if not meta_path.exists():
    print("Missing metadata CSV:", meta_path)
else:
    df = pd.read_csv(meta_path)
    print("Metadata rows:", len(df))

    required = [
        "class", "filename", "local_path", "source_url",
        "source_site", "license_or_terms", "width", "height",
        "reason_accepted", "notes"
    ]

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        print("Missing columns:", missing_cols)

    empty_required = df[
        df["source_url"].isna()
        | (df["source_url"].astype(str).str.strip() == "")
        | df["source_site"].isna()
        | (df["source_site"].astype(str).str.strip() == "")
        | df["license_or_terms"].isna()
        | (df["license_or_terms"].astype(str).str.strip() == "")
    ]

    print("Rows with missing source/license:", len(empty_required))
    if len(empty_required) > 0:
        print(empty_required[["class", "filename", "local_path", "source_url", "source_site", "license_or_terms"]].to_string(index=False))

    missing_files = []
    for _, row in df.iterrows():
        p = Path(str(row["local_path"]))
        if not p.exists():
            missing_files.append(p)

    print("Metadata rows pointing to missing files:", len(missing_files))
    for p in missing_files[:20]:
        print("  ", p)

    local_paths_in_meta = set(df["local_path"].astype(str))
    files_not_in_meta = [p for p in all_files if str(p) not in local_paths_in_meta]
    print("Accepted files not in metadata:", len(files_not_in_meta))
    for p in files_not_in_meta[:30]:
        print("  ", p)
