#!/usr/bin/env python3
"""Faster Wikimedia Commons collector using candidate batching and thumbnails."""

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "test"
SOURCE_CSV = DATA_ROOT / "SOURCES.csv"
USER_AGENT = "adaptive-camouflage-course-project/1.0 (course dataset collection)"


QUERIES = {
    "sand": [
        '"sandy bottom" underwater',
        '"sandy bottom" fish',
        '"sandy bottom" scuba',
        '"sand bottom" underwater',
        '"sandy seabed" underwater',
        '"sandy ocean floor" underwater',
        '"sea floor" sand underwater',
        '"seabed" sand fish',
        '"flounder" "sandy bottom"',
        '"stingray" "sandy bottom"',
        '"goby" "sandy bottom"',
        '"crocodile fish" "sandy bottom"',
        '"EastTimor-Dive Sandy-Bottom"',
        '"tropical" "sandy bottom" underwater',
        '"sand" "underwater photography" fish',
    ],
    "rock": [
        '"rocky bottom" underwater',
        '"underwater rocks"',
        '"rocky seabed" underwater',
        '"rocky reef" underwater',
        '"rocky bottom" fish',
        '"underwater rock formations"',
        '"underwater rocks" fish',
        '"reef wall" underwater',
        '"boulder reef" underwater',
        '"rocky substrate" underwater',
        '"kelp forest on high profile reef"',
        '"underwater reef rocks"',
        '"submerged rocks" underwater',
        '"Lithodes maja" rocks',
    ],
    "seaweed": [
        '"seagrass meadow" underwater',
        '"seagrass" underwater',
        '"Posidonia oceanica" underwater',
        '"kelp forest" underwater',
        '"kelp forest" fish',
        '"underwater kelp"',
        '"seaweed" underwater',
        '"eelgrass" underwater',
        '"Zostera" underwater',
        '"marine vegetation" underwater',
        '"kelp forest at" underwater',
        '"seaweed covered underwater rock"',
        '"Sargassum" underwater',
    ],
    "open_water": [
        '"blue water dive"',
        '"open water" underwater',
        '"blue water" underwater scuba',
        '"water column" underwater',
        '"pelagic" underwater',
        '"open ocean" underwater',
        '"underwater blue ocean"',
        '"underwater sunlight" blue water',
        '"blue shark" underwater',
        '"diver" "blue water"',
        '"Expl" "NOAA Photo Library" "blue water"',
        '"bubble ring" underwater',
        '"underwater surface" blue',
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
        '"Norman Reef" coral',
        '"Flynn Reef" coral',
    ],
}


BAD_TEXT = re.compile(
    r"\b(pdf|map|diagram|chart|graph|plot|logo|icon|stamp|seal|coat of arms|"
    r"patent|model|illustration|drawing|painting|poster|scan|scanned|page|"
    r"book|journal|newspaper|micrograph|microscope|landing|police|marines|"
    r"military|training|egress|rescue|bridge|ford|waterfall|river|creek|"
    r"loch|harbor|harbour|satellite|landsat|aerial)\b",
    re.IGNORECASE,
)


POSITIVE_TEXT = {
    "sand": re.compile(r"sand|sandy|seabed|sea floor|ocean floor|bottom|benthic", re.IGNORECASE),
    "rock": re.compile(r"rock|rocky|reef|boulder|wall|substrate|formation", re.IGNORECASE),
    "seaweed": re.compile(r"seaweed|seagrass|kelp|posidonia|zostera|eelgrass|vegetation|meadow|sargassum", re.IGNORECASE),
    "open_water": re.compile(r"blue water|open water|water column|pelagic|ocean|underwater|diver|shark|bubble", re.IGNORECASE),
    "coral": re.compile(r"coral|reef|acropora|gorgonian|soft coral|hard coral", re.IGNORECASE),
}


@dataclass(frozen=True)
class Candidate:
    title: str
    file_url: str
    download_url: str
    page_url: str
    license_name: str
    artist: str
    description: str
    query: str


def clean_html(value: str) -> str:
    value = re.sub(r"<[^>]*>", " ", value or "")
    return re.sub(r"\s+", " ", value).strip()


def request_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def api_url(query: str, offset: int) -> str:
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrlimit": "50",
        "gsroffset": str(offset),
        "gsrsearch": query,
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": "1200",
        "format": "json",
    }
    return "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)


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


def collect_candidates(label: str, need: int, seen_urls: set[str]) -> list[Candidate]:
    candidates: list[Candidate] = []
    candidate_urls = set(seen_urls)
    for query in QUERIES[label]:
        for offset in range(0, 250, 50):
            try:
                data = request_json(api_url(query, offset))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] API {label}/{query}/{offset}: {exc}")
                break
            pages = data.get("query", {}).get("pages", {})
            if not pages:
                break
            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                mime = info.get("mime", "")
                width = int(info.get("width") or 0)
                height = int(info.get("height") or 0)
                if mime not in {"image/jpeg", "image/png"} or width < 450 or height < 300:
                    continue
                meta = info.get("extmetadata", {})
                title = page.get("title", "")
                description = clean_html(meta.get("ImageDescription", {}).get("value", ""))
                text = f"{title} {description} {meta.get('Categories', {}).get('value', '')}"
                if BAD_TEXT.search(text) or not POSITIVE_TEXT[label].search(text):
                    continue
                file_url = info.get("url", "")
                page_url = info.get("descriptionurl", "")
                if not file_url or file_url in candidate_urls or page_url in candidate_urls:
                    continue
                candidate_urls.add(file_url)
                candidate_urls.add(page_url)
                candidates.append(
                    Candidate(
                        title=title,
                        file_url=file_url,
                        download_url=info.get("thumburl") or file_url,
                        page_url=page_url,
                        license_name=clean_html(meta.get("LicenseShortName", {}).get("value", "")),
                        artist=clean_html(meta.get("Artist", {}).get("value", ""))[:180],
                        description=description[:240],
                        query=query,
                    )
                )
                if len(candidates) >= need * 3:
                    return candidates
            if "continue" not in data:
                break
            time.sleep(0.1)
    return candidates


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in {429, 500, 502, 503, 504}:
                time.sleep(1.5 + attempt * 2)
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(0.8 + attempt)
    raise RuntimeError(str(last_error))


def decode_image(content: bytes) -> tuple[Image.Image, str]:
    digest = hashlib.sha256(content).hexdigest()
    img = Image.open(BytesIO(content))
    if img.width < 250 or img.height < 180:
        raise ValueError(f"too small: {img.width}x{img.height}")
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    return img, digest


def fetch_candidate(cand: Candidate) -> tuple[Candidate, Image.Image, str]:
    content = download(cand.download_url)
    img, digest = decode_image(content)
    return cand, img, digest


def append_source(row: dict[str, str]) -> None:
    first = not SOURCE_CSV.exists()
    fields = ["class", "filename", "title", "page_url", "file_url", "license", "artist", "description", "query"]
    with SOURCE_CSV.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if first:
            writer.writeheader()
        writer.writerow(row)


def collect(label: str, target: int, workers: int) -> None:
    current = existing_count(label)
    if current >= target:
        print(f"[skip] {label}: {current}/{target}")
        return
    need = target - current
    print(f"[start] {label}: {current}/{target}, need {need}")
    seen_urls = load_seen_urls()
    seen_hashes = load_seen_hashes()
    candidates = collect_candidates(label, need, seen_urls)
    print(f"[info] {label}: {len(candidates)} candidates")
    idx = next_index(label)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_candidate, cand) for cand in candidates]
        for future in as_completed(futures):
            if existing_count(label) >= target:
                break
            try:
                cand, img, digest = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {label}: fetch failed: {exc}")
                continue
            if digest in seen_hashes:
                continue
            out = DATA_ROOT / label / f"{label}_{idx:02d}.jpg"
            img.save(out, "JPEG", quality=92, optimize=True)
            seen_hashes.add(digest)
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
            idx += 1
            print(f"[ok] {label}: {existing_count(label)}/{target} {out.name}")
    print(f"[end] {label}: {existing_count(label)}/{target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--classes", nargs="*", default=list(QUERIES))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for label in args.classes:
        collect(label, args.target, args.workers)


if __name__ == "__main__":
    main()
