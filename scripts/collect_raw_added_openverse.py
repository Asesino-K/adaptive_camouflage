#!/usr/bin/env python3
"""Top up raw_added images using Openverse results with explicit licenses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
RAW_CLEAN = ROOT / "data" / "raw_clean"
RAW_ADDED = ROOT / "data" / "raw_added"
REJECTED = ROOT / "data" / "raw_added_rejected"
METADATA_CSV = ROOT / "data" / "raw_added_metadata.csv"
CANDIDATES_CSV = ROOT / "data" / "raw_added_candidates_openverse.csv"
USER_AGENT = "adaptive-camouflage-course-project/1.0"

TARGETS = {
    "coral": 47,
    "open_water": 28,
    "rock": 73,
    "sand": 65,
    "seaweed": 58,
}

QUERIES = {
    "coral": [
        "underwater coral reef environment",
        "coral reef underwater photography",
        "reefscape coral underwater",
        "coral reef habitat underwater",
    ],
    "open_water": [
        "underwater blue ocean water column",
        "open ocean underwater blue water",
        "deep blue underwater ocean",
        "underwater sunlight blue water ocean",
        "pelagic underwater ocean water",
        "blue water dive underwater ocean",
    ],
    "rock": [
        "underwater rocky reef",
        "underwater rocks ocean",
        "rocky seabed underwater",
        "underwater rock wall ocean",
        "submerged rocks underwater ocean",
        "rocky bottom underwater ocean",
        "boulder reef underwater",
    ],
    "sand": [
        "sandy seabed underwater",
        "sand bottom underwater ocean",
        "underwater sand ripples ocean",
        "sandy ocean floor underwater",
        "underwater sandy bottom seafloor",
        "white sand underwater ocean",
    ],
    "seaweed": [
        "kelp forest underwater",
        "seagrass meadow underwater",
        "underwater seaweed ocean",
        "eelgrass underwater ocean",
        "Posidonia oceanica underwater",
        "underwater kelp forest",
        "seagrass bed underwater",
    ],
}

BAD_TEXT = re.compile(
    r"\b(diagram|chart|graph|map|illustration|drawing|painting|render|3d|"
    r"logo|icon|poster|screenshot|collage|contact sheet|micrograph|microscope|"
    r"beach|shore|shoreline|coast|aerial|satellite|pool|swimming pool|"
    r"aquarium|tank|river|lake|pond|freshwater|stream|creek|waterfall|"
    r"market|dead fish|boat|ship|ai generated|generative)\b",
    re.IGNORECASE,
)

POSITIVE = {
    "coral": re.compile(r"\b(coral|reef|reefscape)\b", re.IGNORECASE),
    "open_water": re.compile(r"\b(blue|open water|water column|pelagic|ocean|underwater)\b", re.IGNORECASE),
    "rock": re.compile(r"\b(rock|rocky|boulder|reef wall|substrate|submerged)\b", re.IGNORECASE),
    "sand": re.compile(r"\b(sand|sandy|seabed|seafloor|ocean floor|bottom|ripples)\b", re.IGNORECASE),
    "seaweed": re.compile(r"\b(seaweed|seagrass|kelp|eelgrass|zostera|posidonia|algae|meadow)\b", re.IGNORECASE),
}

SUBJECT_TOO_STRONG = re.compile(
    r"\b(portrait|close-up|close up|macro|turtle|octopus|dolphin|whale|seal|"
    r"diver portrait|snorkeler portrait|fish portrait)\b",
    re.IGNORECASE,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def request_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def openverse_url(query: str, page: int) -> str:
    params = {"q": query, "page": str(page), "page_size": "50", "mature": "false"}
    return "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(params)


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=14) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.8 + attempt)
    raise RuntimeError(str(last))


def load_seen_hashes() -> set[str]:
    hashes: set[str] = set()
    for base in [RAW_CLEAN, RAW_ADDED]:
        for path in base.glob("*/*.jpg"):
            try:
                hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
            except OSError:
                pass
    return hashes


def load_seen_urls() -> set[str]:
    urls: set[str] = set()
    for path in [METADATA_CSV, CANDIDATES_CSV, ROOT / "data" / "raw_added_candidates_wikimedia.csv"]:
        if not path.exists():
            continue
        for row in read_csv(path):
            urls.add(row.get("source_url", ""))
            urls.add(row.get("file_url", ""))
    return {u for u in urls if u}


def decode_image(content: bytes) -> tuple[Image.Image, str]:
    digest = hashlib.sha256(content).hexdigest()
    img = Image.open(BytesIO(content))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.width < 512 or img.height < 512:
        raise ValueError(f"too small: {img.width}x{img.height}")
    img.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    return img, digest


def next_index(label: str) -> int:
    nums = []
    for path in (RAW_ADDED / label).glob(f"{label}_add_*.jpg"):
        m = re.search(r"_add_(\d+)\.jpg$", path.name)
        if m:
            nums.append(int(m.group(1)))
    return max(nums, default=0) + 1


def accepted_count(label: str) -> int:
    return len(list((RAW_ADDED / label).glob("*.jpg")))


def classify_source(source: str) -> str:
    lower = source.lower()
    if "wikimedia" in lower or "commons" in lower:
        return "Wikimedia"
    if "flickr" in lower:
        return "Flickr/Openverse"
    return f"Openverse/{source or 'other'}"


def collect(label: str, accepted_rows: list[dict[str, str]], candidate_rows: list[dict[str, str]]) -> None:
    target = TARGETS[label]
    need = target - accepted_count(label)
    if need <= 0:
        print(f"[skip] {label}: {target}/{target}", flush=True)
        return
    seen_hashes = load_seen_hashes()
    seen_urls = load_seen_urls()
    idx = next_index(label)
    rejected_idx = len(list((REJECTED / label).glob("*.jpg"))) + 1
    print(f"[start] {label}: need {need}", flush=True)
    for query in QUERIES[label]:
        for page in range(1, 9):
            if accepted_count(label) >= target:
                print(f"[done] {label}: {accepted_count(label)}/{target}", flush=True)
                return
            try:
                data = request_json(openverse_url(query, page))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] openverse {label}/{query}/p{page}: {exc}", flush=True)
                break
            for item in data.get("results", []):
                if accepted_count(label) >= target:
                    break
                title = item.get("title") or ""
                creator = item.get("creator") or ""
                source = item.get("source") or ""
                source_url = item.get("foreign_landing_url") or item.get("url") or ""
                image_url = item.get("url") or item.get("thumbnail") or ""
                license_name = " ".join(filter(None, [item.get("license"), item.get("license_version")])).strip()
                text = " ".join([title, creator, source, item.get("category") or "", query])
                reject_reason = ""
                if not image_url.startswith(("http://", "https://")) or not source_url.startswith(("http://", "https://")):
                    reject_reason = "missing usable source or image URL"
                elif source_url in seen_urls or image_url in seen_urls:
                    reject_reason = "duplicate URL"
                elif not license_name:
                    reject_reason = "missing license"
                elif BAD_TEXT.search(text) or not POSITIVE[label].search(text):
                    reject_reason = "metadata failed content rules"
                elif SUBJECT_TOO_STRONG.search(text):
                    reject_reason = "single subject likely too strong"
                img = None
                digest = ""
                if not reject_reason:
                    try:
                        img, digest = decode_image(download(image_url))
                    except Exception as exc:  # noqa: BLE001
                        reject_reason = f"download/decode failed: {exc}"
                if not reject_reason and digest in seen_hashes:
                    reject_reason = "exact duplicate hash"
                if reject_reason:
                    filename = ""
                    status = "rejected"
                    if img is not None:
                        filename = f"{label}_rejected_{rejected_idx:03d}.jpg"
                        (REJECTED / label).mkdir(parents=True, exist_ok=True)
                        img.save(REJECTED / label / filename, "JPEG", quality=90, optimize=True)
                        rejected_idx += 1
                else:
                    status = "accepted"
                    filename = f"{label}_add_{idx:03d}.jpg"
                    out = RAW_ADDED / label / filename
                    out.parent.mkdir(parents=True, exist_ok=True)
                    img.save(out, "JPEG", quality=93, optimize=True)
                    seen_hashes.add(digest)
                    seen_urls.add(source_url)
                    seen_urls.add(image_url)
                    accepted_rows.append(
                        {
                            "class": label,
                            "filename": filename,
                            "local_path": str(out.relative_to(ROOT)),
                            "source_url": source_url,
                            "source_site": classify_source(source),
                            "license_or_terms": license_name,
                            "width": str(img.width),
                            "height": str(img.height),
                            "reason_accepted": f"真实水下摄影候选，主体符合 {label} 类环境定义；Openverse 返回明确授权。",
                            "notes": f"query={query}; title={title[:120]}",
                        }
                    )
                    write_csv(
                        METADATA_CSV,
                        accepted_rows,
                        [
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
                        ],
                    )
                    print(f"[ok] {label}: {filename}", flush=True)
                    idx += 1
                candidate_rows.append(
                    {
                        "class": label,
                        "status": status,
                        "filename": filename,
                        "source_url": source_url,
                        "file_url": image_url,
                        "source_site": classify_source(source),
                        "license_or_terms": license_name,
                        "width": str(item.get("width") or ""),
                        "height": str(item.get("height") or ""),
                        "query": query,
                        "title": title,
                        "reject_reason": reject_reason,
                    }
                )
                write_csv(
                    CANDIDATES_CSV,
                    candidate_rows,
                    [
                        "class",
                        "status",
                        "filename",
                        "source_url",
                        "file_url",
                        "source_site",
                        "license_or_terms",
                        "width",
                        "height",
                        "query",
                        "title",
                        "reject_reason",
                    ],
                )
            time.sleep(0.2)
    print(f"[end] {label}: {accepted_count(label)}/{target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="*", default=list(TARGETS))
    args = parser.parse_args()
    for label in TARGETS:
        (RAW_ADDED / label).mkdir(parents=True, exist_ok=True)
        (REJECTED / label).mkdir(parents=True, exist_ok=True)
    accepted_rows = read_csv(METADATA_CSV)
    candidate_rows = read_csv(CANDIDATES_CSV)
    for label in args.classes:
        collect(label, accepted_rows, candidate_rows)


if __name__ == "__main__":
    main()
