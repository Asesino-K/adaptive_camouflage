#!/usr/bin/env python3
"""Collect NOAA-origin FathomNet crops for hard-to-fill environment classes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, ImageOps
from fathomnet.api import images


ROOT = Path(__file__).resolve().parents[1]
RAW_CLEAN = ROOT / "data/raw_clean"
RAW_ADDED = ROOT / "data/raw_added"
REJECTED = ROOT / "data/raw_added_rejected"
METADATA_CSV = ROOT / "data/raw_added_metadata.csv"
CANDIDATES_CSV = ROOT / "data/raw_added_candidates_fathomnet_noaa.csv"
TARGETS = {"coral": 47, "open_water": 28, "rock": 73, "sand": 65, "seaweed": 58}

CONCEPTS = {
    "sand": [
        "Pennatulacea",
        "Ceriantharia",
        "Pleuronectiformes",
        "Actiniaria",
        "Holothuroidea",
        "sea cucumber",
        "Asteroidea",
        "Ophiuroidea",
        "Crab",
        "Hermit crab",
        "echinoderm",
    ],
    "open_water": ["Siphonophorae", "Cnidaria", "Ctenophora", "Medusa", "jellyfish", "Actinopterygii"],
    "rock": ["Rock", "Actiniaria", "Coral"],
}

META_FIELDS = [
    "class",
    "filename",
    "local_path",
    "source_url",
    "source_site",
    "license_or_terms",
    "width",
    "height",
    "reason_accepted",
    "notes",
]
CAND_FIELDS = [
    "class",
    "status",
    "filename",
    "source_url",
    "source_site",
    "license_or_terms",
    "width",
    "height",
    "concept",
    "reject_reason",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def count(label: str) -> int:
    return len(list((RAW_ADDED / label).glob("*.jpg")))


def next_index(label: str) -> int:
    nums = []
    for p in (RAW_ADDED / label).glob(f"{label}_add_*.jpg"):
        m = re.search(r"_add_(\d+)\.jpg$", p.name)
        if m:
            nums.append(int(m.group(1)))
    return max(nums, default=0) + 1


def seen_hashes() -> set[str]:
    out = set()
    for base in [RAW_CLEAN, RAW_ADDED]:
        for p in base.glob("*/*.jpg"):
            try:
                out.add(hashlib.sha256(p.read_bytes()).hexdigest())
            except OSError:
                pass
    return out


def seen_urls() -> set[str]:
    out = set()
    for p in [
        METADATA_CSV,
        ROOT / "data/raw_added_candidates_wikimedia.csv",
        ROOT / "data/raw_added_candidates_categories.csv",
        CANDIDATES_CSV,
    ]:
        for row in read_csv(p):
            out.add(row.get("source_url", ""))
    return {u for u in out if u}


def download_image(url: str) -> Image.Image:
    response = requests.get(url, timeout=16, headers={"User-Agent": "adaptive-camouflage-course-project/1.0"})
    response.raise_for_status()
    img = Image.open(BytesIO(response.content))
    return ImageOps.exif_transpose(img).convert("RGB")


def bboxes(im) -> list[tuple[int, int, int, int]]:
    out = []
    for box in im.boundingBoxes or []:
        if box.x is None or box.y is None or box.width is None or box.height is None:
            continue
        pad = 50
        out.append((box.x - pad, box.y - pad, box.x + box.width + pad, box.y + box.height + pad))
    return out


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def crop_environment(img: Image.Image, boxes: list[tuple[int, int, int, int]], label: str) -> Image.Image | None:
    if img.width < 512 or img.height < 512:
        return None
    size = min(900, img.width, img.height)
    size = max(512, size)
    candidates = []
    steps_x = [0, (img.width - size) // 2, img.width - size]
    steps_y = [0, (img.height - size) // 2, img.height - size]
    if label == "open_water":
        steps_y = [0, max(0, (img.height - size) // 4), (img.height - size) // 2]
    for x in steps_x:
        for y in steps_y:
            rect = (max(0, x), max(0, y), max(0, x) + size, max(0, y) + size)
            bad = sum(overlap(rect, b) for b in boxes)
            candidates.append((bad, rect))
    candidates.sort(key=lambda item: item[0])
    bad, rect = candidates[0]
    if bad > size * size * 0.10:
        return None
    cropped = img.crop(rect)
    if cropped.width > 1200 or cropped.height > 1200:
        cropped.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    return cropped


def collect(label: str, meta_rows: list[dict[str, str]], cand_rows: list[dict[str, str]]) -> None:
    target = TARGETS[label]
    idx = next_index(label)
    hashes = seen_hashes()
    urls = seen_urls()
    print(f"[start] {label}: {count(label)}/{target}", flush=True)
    for concept in CONCEPTS[label]:
        if count(label) >= target:
            break
        try:
            found = images.find_by_concept(concept)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] concept {concept}: {exc}", flush=True)
            continue
        for im in found:
            if count(label) >= target:
                break
            url = im.url or ""
            reject = ""
            if "NOAA_OER" not in url:
                reject = "not NOAA_OER source"
            elif url in urls:
                reject = "duplicate URL"
            elif not im.valid:
                reject = "invalid FathomNet image"
            crop = None
            if not reject:
                try:
                    full = download_image(url)
                    crop = crop_environment(full, bboxes(im), label)
                    if crop is None:
                        reject = "could not crop clean environment area or image too small"
                except Exception as exc:  # noqa: BLE001
                    reject = f"download/crop failed: {exc}"
            digest = ""
            if not reject and crop is not None:
                buf = BytesIO()
                crop.save(buf, "JPEG", quality=93)
                digest = hashlib.sha256(buf.getvalue()).hexdigest()
                if digest in hashes:
                    reject = "exact duplicate hash"
            if reject:
                status = "rejected"
                filename = ""
            else:
                filename = f"{label}_add_{idx:03d}.jpg"
                out = RAW_ADDED / label / filename
                crop.save(out, "JPEG", quality=93, optimize=True)
                hashes.add(digest)
                urls.add(url)
                meta_rows.append(
                    {
                        "class": label,
                        "filename": filename,
                        "local_path": str(out.relative_to(ROOT)),
                        "source_url": url,
                        "source_site": "NOAA via FathomNet",
                        "license_or_terms": "NOAA public domain source image via FathomNet",
                        "width": str(crop.width),
                        "height": str(crop.height),
                        "reason_accepted": f"NOAA 真实水下图像，裁剪掉 FathomNet 标注主体后保留 {label} 环境背景。",
                        "notes": f"concept={concept}; fathomnet_uuid={im.uuid}; cropped=true",
                    }
                )
                write_csv(METADATA_CSV, meta_rows, META_FIELDS)
                status = "accepted"
                print(f"[ok] {label}: {filename}", flush=True)
                idx += 1
            cand_rows.append(
                {
                    "class": label,
                    "status": status,
                    "filename": filename,
                    "source_url": url,
                    "source_site": "NOAA via FathomNet",
                    "license_or_terms": "NOAA public domain source image via FathomNet",
                    "width": str(im.width or ""),
                    "height": str(im.height or ""),
                    "concept": concept,
                    "reject_reason": reject,
                }
            )
            write_csv(CANDIDATES_CSV, cand_rows, CAND_FIELDS)
            time.sleep(0.03)
    print(f"[end] {label}: {count(label)}/{target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="*", default=["sand", "open_water", "rock"])
    args = parser.parse_args()
    for label in TARGETS:
        (RAW_ADDED / label).mkdir(parents=True, exist_ok=True)
        (REJECTED / label).mkdir(parents=True, exist_ok=True)
    meta_rows = read_csv(METADATA_CSV)
    cand_rows = read_csv(CANDIDATES_CSV)
    for label in args.classes:
        collect(label, meta_rows, cand_rows)


if __name__ == "__main__":
    main()
