#!/usr/bin/env python3
"""Collect raw_added images from Wikimedia Commons categories."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from collections import deque
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
RAW_CLEAN = ROOT / "data" / "raw_clean"
RAW_ADDED = ROOT / "data" / "raw_added"
REJECTED = ROOT / "data" / "raw_added_rejected"
METADATA_CSV = ROOT / "data" / "raw_added_metadata.csv"
CANDIDATES_CSV = ROOT / "data" / "raw_added_candidates_categories.csv"
UA = "adaptive-camouflage-course-project/1.0"

TARGETS = {"coral": 47, "open_water": 28, "rock": 73, "sand": 65, "seaweed": 58}

CATEGORIES = {
    "coral": [
        "Category:Coral reefs",
        "Category:Underwater photographs of corals in the Egyptian Red Sea",
        "Category:Coral reefs in Thailand",
        "Category:Mesophotic coral reef",
    ],
    "open_water": [
        "Category:Underwater",
        "Category:Underwater photography",
        "Category:Blue holes",
        "Category:Pelagic zone",
    ],
    "rock": [
        "Category:Rocky reefs",
        "Category:Seafloor",
        "Category:Underwater caves",
        "Category:Submerged rocks",
        "Category:Reefs",
    ],
    "sand": [
        "Category:Underwater sand ripples",
        "Category:Seafloor",
        "Category:Underwater pebbles",
        "Category:Sandy beaches underwater",
    ],
    "seaweed": [
        "Category:Kelp forests",
        "Category:Underwater photographs of kelp forests",
        "Category:Seagrass meadows",
        "Category:Seagrasses",
        "Category:Macrocystis pyrifera",
        "Category:Posidonia oceanica",
    ],
}

BAD = re.compile(
    r"\b(diagram|map|chart|graph|illustration|drawing|painting|render|3d|"
    r"logo|poster|screenshot|collage|micrograph|microscope|aquarium|pool|"
    r"beach|shore|coast|aerial|satellite|river|lake|freshwater|market|"
    r"boat|ship|person|portrait|close-up|close up|macro)\b",
    re.I,
)
POS = {
    "coral": re.compile(r"coral|reef|acropora|porites|gorgonian", re.I),
    "open_water": re.compile(r"underwater|blue|pelagic|ocean|water column|open water", re.I),
    "rock": re.compile(r"rock|rocky|reef|boulder|seafloor|cave|wall|substrate", re.I),
    "sand": re.compile(r"sand|sandy|seafloor|seabed|ripples|bottom|pebbles", re.I),
    "seaweed": re.compile(r"kelp|seaweed|seagrass|eelgrass|posidonia|zostera|macrocystis|algae", re.I),
}


def request_json(params: dict[str, str]) -> dict:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=14) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.8 + attempt)
    raise RuntimeError(str(last))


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
        ROOT / "data/raw_added_candidates_openverse.csv",
        CANDIDATES_CSV,
    ]:
        for row in read_csv(p):
            out.add(row.get("source_url", ""))
            out.add(row.get("file_url", ""))
    return {u for u in out if u}


def next_index(label: str) -> int:
    nums = []
    for p in (RAW_ADDED / label).glob(f"{label}_add_*.jpg"):
        m = re.search(r"_add_(\d+)\.jpg$", p.name)
        if m:
            nums.append(int(m.group(1)))
    return max(nums, default=0) + 1


def count(label: str) -> int:
    return len(list((RAW_ADDED / label).glob("*.jpg")))


def category_members(category: str, cont: str | None = None) -> tuple[list[dict], str | None]:
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category,
        "cmlimit": "50",
        "cmtype": "file|subcat",
        "format": "json",
    }
    if cont:
        params["cmcontinue"] = cont
    data = request_json(params)
    return data.get("query", {}).get("categorymembers", []), data.get("continue", {}).get("cmcontinue")


def image_info(title: str) -> dict | None:
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo|categories",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": "1400",
        "cllimit": "max",
        "format": "json",
    }
    data = request_json(params)
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        if info:
            return {"page": page, "info": info}
    return None


def iter_file_titles(label: str, max_depth: int = 2):
    queue = deque((cat, 0) for cat in CATEGORIES[label])
    visited = set()
    yielded = set()
    while queue:
        cat, depth = queue.popleft()
        if cat in visited:
            continue
        visited.add(cat)
        cont = None
        while True:
            try:
                members, cont = category_members(cat, cont)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] category {cat}: {exc}", flush=True)
                break
            for m in members:
                title = m.get("title", "")
                if title.startswith("Category:") and depth < max_depth:
                    queue.append((title, depth + 1))
                elif title.startswith("File:") and title not in yielded:
                    yielded.add(title)
                    yield title, cat
            if not cont:
                break
            time.sleep(0.1)


def decode(content: bytes):
    digest = hashlib.sha256(content).hexdigest()
    img = Image.open(BytesIO(content))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.width < 512 or img.height < 512:
        raise ValueError(f"too small: {img.width}x{img.height}")
    img.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    return img, digest


def collect(label: str, meta_rows: list[dict[str, str]], cand_rows: list[dict[str, str]]) -> None:
    target = TARGETS[label]
    if count(label) >= target:
        print(f"[skip] {label}: {count(label)}/{target}", flush=True)
        return
    hashes = seen_hashes()
    urls = seen_urls()
    idx = next_index(label)
    rej_idx = len(list((REJECTED / label).glob("*.jpg"))) + 1
    print(f"[start] {label}: {count(label)}/{target}", flush=True)
    for title, source_cat in iter_file_titles(label):
        if count(label) >= target:
            break
        reject = ""
        try:
            payload = image_info(title)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] info {title}: {exc}", flush=True)
            continue
        if not payload:
            continue
        page, info = payload["page"], payload["info"]
        meta = info.get("extmetadata", {})
        text = " ".join(
            [
                title,
                source_cat,
                re.sub(r"<[^>]+>", " ", meta.get("ImageDescription", {}).get("value", "") or ""),
                " ".join(c.get("title", "") for c in page.get("categories", [])),
            ]
        )
        mime = info.get("mime", "")
        source_url = info.get("descriptionurl", "")
        file_url = info.get("url", "")
        license_name = re.sub(r"<[^>]+>", " ", meta.get("LicenseShortName", {}).get("value", "") or "").strip()
        width, height = int(info.get("width") or 0), int(info.get("height") or 0)
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            reject = "unsupported mime"
        elif width < 512 or height < 512:
            reject = "too small"
        elif not source_url or not file_url or not license_name:
            reject = "missing URL or license"
        elif source_url in urls or file_url in urls:
            reject = "duplicate URL"
        elif BAD.search(text) or not POS[label].search(text):
            reject = "metadata failed content rules"
        img = None
        digest = ""
        if not reject:
            try:
                img, digest = decode(download(info.get("thumburl") or file_url))
            except Exception as exc:  # noqa: BLE001
                reject = f"download/decode failed: {exc}"
        if not reject and digest in hashes:
            reject = "exact duplicate hash"
        if reject:
            filename = ""
            status = "rejected"
            if img is not None:
                filename = f"{label}_rejected_{rej_idx:03d}.jpg"
                img.save(REJECTED / label / filename, "JPEG", quality=90, optimize=True)
                rej_idx += 1
        else:
            filename = f"{label}_add_{idx:03d}.jpg"
            out = RAW_ADDED / label / filename
            img.save(out, "JPEG", quality=93, optimize=True)
            hashes.add(digest)
            urls.add(source_url)
            urls.add(file_url)
            meta_rows.append(
                {
                    "class": label,
                    "filename": filename,
                    "local_path": str(out.relative_to(ROOT)),
                    "source_url": source_url,
                    "source_site": "Wikimedia",
                    "license_or_terms": license_name,
                    "width": str(img.width),
                    "height": str(img.height),
                    "reason_accepted": f"真实水下摄影候选，来源于 Commons 分类 {source_cat}，符合 {label} 环境定义。",
                    "notes": f"category={source_cat}; title={title[:120]}",
                }
            )
            write_csv(METADATA_CSV, meta_rows, META_FIELDS)
            status = "accepted"
            reject = ""
            print(f"[ok] {label}: {filename}", flush=True)
            idx += 1
        cand_rows.append(
            {
                "class": label,
                "status": status,
                "filename": filename,
                "source_url": source_url,
                "file_url": file_url,
                "source_site": "Wikimedia",
                "license_or_terms": license_name,
                "width": str(width),
                "height": str(height),
                "category": source_cat,
                "title": title,
                "reject_reason": reject,
            }
        )
        write_csv(CANDIDATES_CSV, cand_rows, CAND_FIELDS)
        time.sleep(0.05)
    print(f"[end] {label}: {count(label)}/{target}", flush=True)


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
    "file_url",
    "source_site",
    "license_or_terms",
    "width",
    "height",
    "category",
    "title",
    "reject_reason",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="*", default=list(TARGETS))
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
