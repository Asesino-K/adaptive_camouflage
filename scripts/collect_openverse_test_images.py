#!/usr/bin/env python3
"""Collect Openverse images for the underwater CNN test set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "test"
SOURCE_CSV = DATA_ROOT / "SOURCES.csv"
USER_AGENT = "adaptive-camouflage-course-project/1.0"


QUERIES = {
    "sand": [
        "underwater sandy bottom fish",
        "sandy seabed underwater",
        "sandy ocean floor underwater",
        "sand bottom scuba",
        "sandy seafloor marine life",
        "flounder sandy bottom underwater",
        "stingray sandy bottom underwater",
        "goby sandy bottom underwater",
        "underwater sand seafloor",
        "tropical sandy bottom underwater",
    ],
    "rock": [
        "underwater rocky reef",
        "rocky seabed underwater",
        "underwater rocks fish",
        "rocky bottom underwater",
        "reef wall underwater",
        "underwater rock formations",
        "boulder reef underwater",
        "rocky substrate marine life",
        "underwater reef rocks",
        "submerged rocks underwater",
    ],
    "seaweed": [
        "underwater seagrass meadow",
        "seagrass underwater fish",
        "kelp forest underwater",
        "underwater kelp forest fish",
        "seaweed underwater",
        "Posidonia oceanica underwater",
        "eelgrass underwater",
        "Zostera underwater",
        "marine vegetation underwater",
        "seaweed covered underwater rocks",
    ],
    "open_water": [
        "blue water dive underwater",
        "open water scuba underwater",
        "underwater blue ocean",
        "water column underwater",
        "pelagic underwater fish",
        "blue shark underwater",
        "diver blue water underwater",
        "underwater sunlight blue water",
        "open ocean underwater",
        "underwater surface blue ocean",
    ],
    "coral": [
        "underwater coral reef",
        "coral reef fish underwater",
        "hard coral underwater",
        "soft coral underwater",
        "coral garden underwater",
        "tropical coral reef underwater",
        "Red Sea coral underwater",
        "Great Barrier Reef underwater coral",
        "coral outcrop underwater",
        "reefscape coral underwater",
    ],
}


BAD_TEXT = re.compile(
    r"\b(map|diagram|chart|graph|logo|icon|stamp|poster|illustration|drawing|"
    r"painting|book|scan|scanned|page|newspaper|micrograph|microscope|pool|"
    r"aquarium sign|toy|cartoon|clipart|render|3d|ai generated|beach cleanup|"
    r"training|police|military|rescue|bridge|waterfall|river|creek)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    title: str
    image_url: str
    page_url: str
    license_name: str
    creator: str
    source: str
    query: str


def request_json(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=35) as response:
        return json.loads(response.read().decode("utf-8"))


def openverse_url(query: str, page: int) -> str:
    params = {
        "q": query,
        "page": str(page),
        "page_size": "50",
        "mature": "false",
    }
    return "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(params)


def iter_candidates(label: str, pages_per_query: int = 6) -> Iterable[Candidate]:
    for query in QUERIES[label]:
        for page in range(1, pages_per_query + 1):
            try:
                data = request_json(openverse_url(query, page))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] Openverse failed for {label}/{query}/p{page}: {exc}")
                break
            results = data.get("results", [])
            if not results:
                break
            for item in results:
                title = item.get("title") or ""
                text = " ".join(
                    [
                        title,
                        item.get("creator") or "",
                        item.get("source") or "",
                        item.get("category") or "",
                    ]
                )
                if BAD_TEXT.search(text):
                    continue
                image_url = item.get("url") or item.get("thumbnail") or ""
                if not image_url.startswith(("http://", "https://")):
                    continue
                yield Candidate(
                    title=title[:180],
                    image_url=image_url,
                    page_url=item.get("foreign_landing_url") or item.get("url") or "",
                    license_name=" ".join(filter(None, [item.get("license"), item.get("license_version")])).strip(),
                    creator=(item.get("creator") or "")[:180],
                    source=item.get("source") or "",
                    query=query,
                )
            time.sleep(0.2)


def existing_count(label: str) -> int:
    return len(list((DATA_ROOT / label).glob("*.jpg")))


def next_index(label: str) -> int:
    indices = []
    for path in (DATA_ROOT / label).glob(f"{label}_*.jpg"):
        match = re.search(r"_(\d+)\.jpg$", path.name)
        if match:
            indices.append(int(match.group(1)))
    return max(indices, default=0) + 1


def load_seen_urls() -> set[str]:
    urls = set()
    if SOURCE_CSV.exists():
        with SOURCE_CSV.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                urls.add(row.get("file_url", ""))
                urls.add(row.get("page_url", ""))
    md = DATA_ROOT / "SOURCES.md"
    if md.exists():
        urls.update(re.findall(r"https?://\S+", md.read_text(encoding="utf-8")))
    return {u.rstrip(").,") for u in urls if u}


def load_seen_hashes() -> set[str]:
    hashes = set()
    for path in DATA_ROOT.glob("*/*.jpg"):
        try:
            hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
        except OSError:
            pass
    return hashes


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=35) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(0.8 + attempt)
    raise RuntimeError(f"download failed: {last_error}")


def save_jpg(content: bytes, path: Path) -> str:
    with Image.open(BytesIO(content)) as img:
        if img.width < 250 or img.height < 180:
            raise ValueError(f"image too small: {img.width}x{img.height}")
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, "JPEG", quality=92, optimize=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_source(row: dict[str, str]) -> None:
    first = not SOURCE_CSV.exists()
    fields = ["class", "filename", "title", "page_url", "file_url", "license", "artist", "description", "query"]
    with SOURCE_CSV.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if first:
            writer.writeheader()
        writer.writerow(row)


def collect(label: str, target: int) -> None:
    if existing_count(label) >= target:
        print(f"[skip] {label}: {existing_count(label)}/{target}")
        return
    print(f"[start] {label}: {existing_count(label)}/{target}")
    seen_urls = load_seen_urls()
    seen_hashes = load_seen_hashes()
    idx = next_index(label)
    for cand in iter_candidates(label):
        if existing_count(label) >= target:
            break
        if cand.image_url in seen_urls or cand.page_url in seen_urls:
            continue
        out = DATA_ROOT / label / f"{label}_{idx:02d}.jpg"
        try:
            image_hash = save_jpg(download(cand.image_url), out)
            if image_hash in seen_hashes:
                out.unlink(missing_ok=True)
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {label}: {cand.title}: {exc}")
            seen_urls.add(cand.image_url)
            continue
        append_source(
            {
                "class": label,
                "filename": out.name,
                "title": cand.title,
                "page_url": cand.page_url,
                "file_url": cand.image_url,
                "license": cand.license_name,
                "artist": cand.creator,
                "description": cand.source,
                "query": cand.query,
            }
        )
        seen_urls.add(cand.image_url)
        seen_urls.add(cand.page_url)
        seen_hashes.add(image_hash)
        idx += 1
        print(f"[ok] {label}: {existing_count(label)}/{target} {out.name}")
        time.sleep(0.05)
    print(f"[end] {label}: {existing_count(label)}/{target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--classes", nargs="*", default=list(QUERIES))
    args = parser.parse_args()
    for label in args.classes:
        collect(label, args.target)


if __name__ == "__main__":
    main()
