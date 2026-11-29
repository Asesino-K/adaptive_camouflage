#!/usr/bin/env python3
"""Collect Wikimedia Commons images for the underwater test set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.error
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
USER_AGENT = "adaptive-camouflage-course-project/1.0 (Wikimedia Commons image collection)"


QUERIES = {
    "sand": [
        '"sandy bottom" underwater',
        '"sandy seabed" underwater',
        '"sandy ocean floor" underwater',
        '"sand bottom" scuba',
        '"sandy sea floor" fish',
        '"sandy bottom" fish',
        '"sandy bottom" Bahamas underwater',
        '"sandy bottom" reef',
        '"sandy bottom" ocean',
        '"sand" "underwater photography"',
        '"seabed" "sand" underwater',
        '"sea floor" "sand" fish',
    ],
    "rock": [
        '"rocky bottom" underwater',
        '"underwater rocks"',
        '"rocky seabed" underwater',
        '"rocky reef" underwater',
        '"rocky bottom" fish',
        '"underwater rock formations"',
        '"underwater rocks" fish',
        '"rock reef" underwater',
        '"boulder reef" underwater',
        '"rocky substrate" underwater',
        '"reef wall" underwater',
        '"submerged rocks" underwater',
    ],
    "seaweed": [
        '"seagrass meadow" underwater',
        '"Posidonia oceanica" underwater',
        '"kelp forest" underwater',
        '"seaweed" underwater',
        '"seagrass" underwater photography',
        '"kelp forest" fish',
        '"kelp forest" reef',
        '"seaweed covered" underwater',
        '"eelgrass" underwater',
        '"Zostera" underwater',
        '"marine vegetation" underwater',
        '"underwater kelp"',
    ],
    "open_water": [
        '"blue water dive"',
        '"open water" underwater',
        '"blue water" underwater scuba',
        '"water column" underwater',
        '"pelagic" underwater',
        '"open ocean" underwater',
        '"underwater blue ocean"',
        '"underwater surface" blue water',
        '"underwater sunlight" blue water',
        '"blue shark" underwater Azores',
        '"diver" "blue water"',
        '"underwater" "water column" fish',
    ],
    "coral": [
        '"coral reef" underwater',
        '"coral reef" fish underwater',
        '"hard coral" underwater',
        '"soft coral" underwater',
        '"coral outcrop" underwater',
        '"coral community" reef',
        '"Red Sea" coral underwater',
        '"Great Barrier Reef" underwater coral',
        '"reefscape" coral underwater',
        '"Acropora" underwater',
        '"coral garden" underwater',
        '"coral" "underwater photography"',
    ],
}


BAD_TEXT = re.compile(
    r"\b(pdf|map|diagram|chart|graph|plot|logo|icon|stamp|seal|coat of arms|"
    r"patent|model|illustration|drawing|painting|poster|scan|scanned|page|"
    r"book|journal|newspaper|micrograph|microscope|aquarium exhibit sign|"
    r"landing|police|marines|military|training|egress|rescue|bridge|ford|"
    r"waterfall|river|creek|loch|shore|harbor|harbour|shipwreck model)\b",
    re.IGNORECASE,
)

POSITIVE_TEXT = {
    "sand": re.compile(r"sand|sandy|seabed|sea floor|ocean floor|bottom|benthic", re.IGNORECASE),
    "rock": re.compile(r"rock|rocky|reef|boulder|wall|substrate|formation", re.IGNORECASE),
    "seaweed": re.compile(r"seaweed|seagrass|kelp|posidonia|zostera|eelgrass|vegetation|meadow", re.IGNORECASE),
    "open_water": re.compile(r"blue water|open water|water column|pelagic|ocean|underwater|diver|shark", re.IGNORECASE),
    "coral": re.compile(r"coral|reef|acropora|gorgonian|soft coral|hard coral", re.IGNORECASE),
}


@dataclass(frozen=True)
class Candidate:
    title: str
    file_url: str
    download_url: str
    page_url: str
    mime: str
    width: int
    height: int
    license_name: str
    artist: str
    description: str
    query: str


def request_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def clean_html(value: str) -> str:
    value = re.sub(r"<[^>]*>", " ", value or "")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def api_url(query: str, limit: int, offset: int) -> str:
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "gsroffset": str(offset),
        "gsrsearch": query,
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": "1400",
        "format": "json",
    }
    return "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)


def iter_candidates(label: str, per_query_limit: int = 180) -> Iterable[Candidate]:
    for query in QUERIES[label]:
        offset = 0
        while offset < per_query_limit:
            try:
                data = request_json(api_url(query, limit=50, offset=offset))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] API failed for {label}/{query}: {exc}")
                break

            pages = data.get("query", {}).get("pages", {})
            if not pages:
                break

            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                mime = info.get("mime", "")
                width = int(info.get("width") or 0)
                height = int(info.get("height") or 0)
                if mime not in {"image/jpeg", "image/png"}:
                    continue
                if width < 500 or height < 350:
                    continue

                meta = info.get("extmetadata", {})
                description = clean_html(meta.get("ImageDescription", {}).get("value", ""))
                title = page.get("title", "")
                text = f"{title} {description} {meta.get('Categories', {}).get('value', '')}"
                if BAD_TEXT.search(text):
                    continue
                if not POSITIVE_TEXT[label].search(text):
                    continue

                yield Candidate(
                    title=title,
                    file_url=info.get("url", ""),
                    download_url=info.get("thumburl") or info.get("url", ""),
                    page_url=info.get("descriptionurl", ""),
                    mime=mime,
                    width=width,
                    height=height,
                    license_name=clean_html(meta.get("LicenseShortName", {}).get("value", "")),
                    artist=clean_html(meta.get("Artist", {}).get("value", ""))[:180],
                    description=description[:240],
                    query=query,
                )

            offset += 50
            if "continue" not in data:
                break
            time.sleep(0.25)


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
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in {429, 500, 502, 503, 504}:
                time.sleep(2 + attempt * 3)
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(1 + attempt)
    raise RuntimeError(f"download failed after retries: {last_error}")


def save_as_jpg(content: bytes, path: Path) -> str:
    with Image.open(BytesIO(content)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, format="JPEG", quality=92, optimize=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_source(row: dict[str, str]) -> None:
    first = not SOURCE_CSV.exists()
    fields = [
        "class",
        "filename",
        "title",
        "page_url",
        "file_url",
        "license",
        "artist",
        "description",
        "query",
    ]
    with SOURCE_CSV.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if first:
            writer.writeheader()
        writer.writerow(row)


def collect(label: str, target: int, dry_run: bool = False) -> None:
    current = existing_count(label)
    if current >= target:
        print(f"[skip] {label}: already has {current}/{target}")
        return

    needed = target - current
    seen_urls = load_seen_urls()
    seen_hashes = load_seen_hashes()
    added = 0
    idx = next_index(label)
    print(f"[start] {label}: {current}/{target}, need {needed}")

    for cand in iter_candidates(label):
        if existing_count(label) >= target:
            break
        if cand.file_url in seen_urls or cand.page_url in seen_urls:
            continue
        if not cand.file_url:
            continue

        out = DATA_ROOT / label / f"{label}_{idx:02d}.jpg"
        if dry_run:
            print(f"[candidate] {label} {out.name}: {cand.title}")
            idx += 1
            added += 1
            if added >= needed:
                break
            continue

        try:
            content = download(cand.download_url)
            image_hash = save_as_jpg(content, out)
            if image_hash in seen_hashes:
                out.unlink(missing_ok=True)
                seen_urls.add(cand.file_url)
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {label}: failed {cand.title}: {exc}")
            seen_urls.add(cand.file_url)
            continue

        append_source(
            {
                "class": label,
                "filename": out.name,
                "title": cand.title,
                "page_url": cand.page_url,
                "file_url": cand.file_url,
                "license": cand.license_name,
                "artist": cand.artist,
                "description": cand.description,
                "query": cand.query,
            }
        )
        seen_urls.add(cand.file_url)
        seen_urls.add(cand.page_url)
        seen_hashes.add(image_hash)
        added += 1
        idx += 1
        print(f"[ok] {label}: {existing_count(label)}/{target} {out.name}")
        time.sleep(0.15)

    final = existing_count(label)
    if final < target:
        print(f"[incomplete] {label}: {final}/{target}")
    else:
        print(f"[done] {label}: {final}/{target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--classes", nargs="*", default=list(QUERIES))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for label in args.classes:
        if label not in QUERIES:
            raise SystemExit(f"unknown class: {label}")
        collect(label, args.target, args.dry_run)


if __name__ == "__main__":
    main()
