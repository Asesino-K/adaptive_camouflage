#!/usr/bin/env python3
"""Collect additional clean underwater environment images from Wikimedia Commons.

The script is intentionally conservative: it only uses files with a source page,
an explicit Commons license field, adequate dimensions, and class-relevant
metadata. Visual review is still expected after collection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import argparse
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
RAW_CLEAN = ROOT / "data" / "raw_clean"
RAW_ADDED = ROOT / "data" / "raw_added"
REJECTED = ROOT / "data" / "raw_added_rejected"
METADATA_CSV = ROOT / "data" / "raw_added_metadata.csv"
ALL_CANDIDATES_CSV = ROOT / "data" / "raw_added_candidates_wikimedia.csv"

USER_AGENT = (
    "adaptive-camouflage-course-project/1.0 "
    "(underwater image dataset; contact: course-project-local)"
)

TARGETS = {
    "coral": 47,
    "open_water": 28,
    "rock": 73,
    "sand": 65,
    "seaweed": 58,
}

QUERIES = {
    "coral": [
        '"coral reef" underwater -illustration -diagram',
        '"coral reef" "underwater photography"',
        '"reefscape" coral underwater',
        '"coral garden" underwater',
        '"hard coral" underwater reef',
        '"soft coral" underwater reef',
        '"Acropora" underwater reef',
        '"benthic coral" underwater',
        '"coral reef" "NOAA"',
        '"coral reef habitat" underwater',
    ],
    "open_water": [
        '"blue water" underwater ocean -diver -pool',
        '"underwater water column" ocean',
        '"open ocean" underwater blue',
        '"deep blue underwater" ocean',
        '"underwater sunlight" "blue water"',
        '"pelagic" underwater ocean water',
        '"underwater ocean background" blue',
        '"water column" "NOAA" ocean',
        '"underwater visibility" ocean blue',
        '"underwater blue" "Pacific Ocean"',
        '"underwater blue" "Atlantic Ocean"',
        '"underwater ocean" "sun rays"',
        '"underwater ocean" "light rays"',
        '"ocean water column" underwater',
        '"blue ocean" "underwater photography"',
        '"underwater scene" "blue water"',
        '"open water dive" ocean blue',
        '"pelagic water" underwater',
    ],
    "rock": [
        '"underwater rocks" ocean',
        '"rocky seabed" underwater',
        '"rocky reef" underwater',
        '"underwater rock wall" ocean',
        '"submerged rocks" underwater ocean',
        '"rocky bottom" underwater',
        '"boulder reef" underwater',
        '"underwater rocky substrate"',
        '"reef wall" underwater rock',
        '"underwater lava rock" ocean',
    ],
    "sand": [
        '"sandy seabed" underwater',
        '"sand bottom" underwater ocean',
        '"underwater sand ripples" ocean',
        '"sandy ocean floor" underwater',
        '"underwater sandy bottom"',
        '"sea floor" sand underwater',
        '"white sand" underwater ocean',
        '"benthic sand" underwater',
        '"sandy seafloor" underwater',
    ],
    "seaweed": [
        '"kelp forest" underwater',
        '"seagrass meadow" underwater',
        '"underwater seaweed" ocean',
        '"eelgrass" underwater',
        '"Zostera" underwater',
        '"Posidonia oceanica" underwater',
        '"underwater kelp forest" fish',
        '"marine vegetation" underwater',
        '"seaweed forest" underwater',
        '"seagrass bed" underwater',
    ],
}

BAD_TEXT = re.compile(
    r"\b("
    r"diagram|chart|graph|map|illustration|drawing|painting|render|3d|model|"
    r"logo|icon|poster|screenshot|contact sheet|collage|montage|"
    r"microscope|micrograph|histology|SEM|scanning electron|"
    r"beach|shore|shoreline|coast|coastal aerial|aerial|satellite|"
    r"aquarium|tank|pool|swimming pool|"
    r"boat|ship|submarine|ROV|diver portrait|snorkeler|"
    r"river|lake|pond|freshwater|stream|creek|"
    r"AI generated|generative"
    r")\b",
    re.IGNORECASE,
)

CLASS_POSITIVE = {
    "coral": re.compile(r"\b(coral|reef|acropora|porites|gorgonian|reefscape)\b", re.IGNORECASE),
    "open_water": re.compile(r"\b(blue water|open water|water column|pelagic|deep blue|ocean|underwater visibility|sun rays|light rays)\b", re.IGNORECASE),
    "rock": re.compile(r"\b(rock|rocky|boulder|reef wall|substrate|lava|outcrop)\b", re.IGNORECASE),
    "sand": re.compile(r"\b(sand|sandy|seabed|seafloor|sea floor|ocean floor|bottom|ripples)\b", re.IGNORECASE),
    "seaweed": re.compile(r"\b(seaweed|seagrass|kelp|eelgrass|zostera|posidonia|algae|vegetation|meadow)\b", re.IGNORECASE),
}

CLASS_NEGATIVE = {
    "coral": re.compile(r"\b(aquarium|illustration|drawing|single coral|close-up|fossil)\b", re.IGNORECASE),
    "open_water": re.compile(r"\b(coral reef|sandy seabed|rocky seabed|kelp forest|seagrass meadow|seaweed|pool|diver close|portrait)\b", re.IGNORECASE),
    "rock": re.compile(r"\b(beach|shore|cliff above water|terrestrial|coral garden)\b", re.IGNORECASE),
    "sand": re.compile(r"\b(beach|desert|dune|terrestrial|dead fish|market)\b", re.IGNORECASE),
    "seaweed": re.compile(r"\b(beach|washed ashore|terrestrial|microscope|micrograph|aquarium plant)\b", re.IGNORECASE),
}


@dataclass(frozen=True)
class Candidate:
    label: str
    title: str
    page_url: str
    file_url: str
    download_url: str
    license_name: str
    width: int
    height: int
    description: str
    query: str


def clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def request_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                raise
            time.sleep(0.8 + attempt)
    raise RuntimeError(str(last_error))


def commons_api_url(query: str, offset: int) -> str:
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrlimit": "50",
        "gsroffset": str(offset),
        "gsrsearch": query,
        "prop": "imageinfo|categories",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": "1400",
        "cllimit": "max",
        "format": "json",
    }
    return "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)


def candidate_text(page: dict, info: dict) -> str:
    meta = info.get("extmetadata", {})
    categories = " ".join(c.get("title", "") for c in page.get("categories", []))
    return " ".join(
        [
            page.get("title", ""),
            clean_html(meta.get("ImageDescription", {}).get("value", "")),
            clean_html(meta.get("ObjectName", {}).get("value", "")),
            clean_html(meta.get("Categories", {}).get("value", "")),
            categories,
        ]
    )


def passes_text(label: str, text: str) -> tuple[bool, str]:
    if BAD_TEXT.search(text):
        return False, "bad metadata keyword"
    if CLASS_NEGATIVE[label].search(text):
        return False, "class-negative metadata keyword"
    if not CLASS_POSITIVE[label].search(text):
        return False, "missing class-positive metadata"
    return True, "metadata matches class"


def collect_candidates(label: str, limit: int, seen_urls: set[str]) -> list[Candidate]:
    found: list[Candidate] = []
    local_seen = set(seen_urls)
    for query in QUERIES[label]:
        for offset in range(0, 500, 50):
            try:
                data = request_json(commons_api_url(query, offset))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {label} query failed {query!r}/{offset}: {exc}")
                break
            pages = data.get("query", {}).get("pages", {})
            if not pages:
                break
            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                mime = info.get("mime", "")
                width = int(info.get("width") or 0)
                height = int(info.get("height") or 0)
                if mime not in {"image/jpeg", "image/png", "image/webp"}:
                    continue
                if width < 512 or height < 512:
                    continue
                meta = info.get("extmetadata", {})
                license_name = clean_html(meta.get("LicenseShortName", {}).get("value", ""))
                usage_terms = clean_html(meta.get("UsageTerms", {}).get("value", ""))
                if not license_name and not usage_terms:
                    continue
                page_url = info.get("descriptionurl", "")
                file_url = info.get("url", "")
                if not page_url or not file_url:
                    continue
                if page_url in local_seen or file_url in local_seen:
                    continue
                text = candidate_text(page, info)
                ok, _ = passes_text(label, text)
                if not ok:
                    continue
                local_seen.add(page_url)
                local_seen.add(file_url)
                found.append(
                    Candidate(
                        label=label,
                        title=page.get("title", ""),
                        page_url=page_url,
                        file_url=file_url,
                        download_url=info.get("thumburl") or file_url,
                        license_name=license_name or usage_terms,
                        width=width,
                        height=height,
                        description=clean_html(meta.get("ImageDescription", {}).get("value", ""))[:280],
                        query=query,
                    )
                )
                if len(found) >= limit:
                    return found
            if "continue" not in data:
                break
            time.sleep(0.15)
    return found


def existing_hashes() -> set[str]:
    hashes: set[str] = set()
    for base in [RAW_CLEAN, RAW_ADDED]:
        if not base.exists():
            continue
        for path in base.glob("*/*.jpg"):
            try:
                hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
            except OSError:
                pass
    return hashes


def existing_urls() -> set[str]:
    urls: set[str] = set()
    for csv_path in [METADATA_CSV, ALL_CANDIDATES_CSV]:
        if not csv_path.exists():
            continue
        with csv_path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                urls.add(row.get("source_url", ""))
                urls.add(row.get("file_url", ""))
    return {u for u in urls if u}


def load_image(content: bytes) -> tuple[Image.Image, str]:
    digest = hashlib.sha256(content).hexdigest()
    img = Image.open(BytesIO(content))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.width < 512 or img.height < 512:
        raise ValueError(f"too small after decode: {img.width}x{img.height}")
    return img, digest


def is_probably_not_environment(label: str, cand: Candidate) -> str | None:
    text = f"{cand.title} {cand.description}"
    animal_words = re.compile(
        r"\b(turtle|shark|ray|octopus|seal|dolphin|whale|fish portrait|close-up|close up|macro)\b",
        re.IGNORECASE,
    )
    if animal_words.search(text) and label in {"sand", "open_water", "coral", "rock"}:
        return "animal/person subject likely too strong"
    if label == "open_water" and re.search(r"\b(diver close|diver portrait|scuba portrait|snorkeler close)\b", text, re.IGNORECASE):
        return "diver subject likely too strong"
    return None


def make_dirs() -> None:
    for label in TARGETS:
        (RAW_ADDED / label).mkdir(parents=True, exist_ok=True)
        (REJECTED / label).mkdir(parents=True, exist_ok=True)


def next_index(label: str) -> int:
    nums = []
    for path in (RAW_ADDED / label).glob(f"{label}_add_*.jpg"):
        match = re.search(r"_add_(\d+)\.jpg$", path.name)
        if match:
            nums.append(int(match.group(1)))
    return max(nums, default=0) + 1


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="*", default=list(TARGETS))
    args = parser.parse_args()

    make_dirs()
    accepted_rows: list[dict[str, str]] = read_csv(METADATA_CSV)
    candidate_rows: list[dict[str, str]] = read_csv(ALL_CANDIDATES_CSV)
    seen_hashes = existing_hashes()
    seen_urls = existing_urls()

    for label, target in TARGETS.items():
        if label not in args.classes:
            continue
        current = len(list((RAW_ADDED / label).glob("*.jpg")))
        need = max(0, target - current)
        if need == 0:
            print(f"[skip] {label}: already {target}")
            continue
        limit = max(need + 15, int(need * 1.6))
        print(f"[search] {label}: need {need}, collecting up to {limit} candidates", flush=True)
        candidates = collect_candidates(label, limit, seen_urls)
        print(f"[candidates] {label}: {len(candidates)}", flush=True)
        idx = next_index(label)
        rejected_idx = len(list((REJECTED / label).glob("*.jpg"))) + 1
        for cand in candidates:
            if len(list((RAW_ADDED / label).glob("*.jpg"))) >= target:
                break
            status = "accepted"
            reject_reason = ""
            note = is_probably_not_environment(label, cand)
            try:
                content = download(cand.download_url)
                img, digest = load_image(content)
            except Exception as exc:  # noqa: BLE001
                status = "rejected"
                reject_reason = f"download/decode failed: {exc}"
                img = None
                digest = ""
            if status == "accepted" and digest in seen_hashes:
                status = "rejected"
                reject_reason = "exact duplicate hash"
            if status == "accepted" and note:
                status = "rejected"
                reject_reason = note
            if status == "accepted" and img is not None:
                filename = f"{label}_add_{idx:03d}.jpg"
                out = RAW_ADDED / label / filename
                img.save(out, "JPEG", quality=93, optimize=True)
                seen_hashes.add(digest)
                seen_urls.add(cand.page_url)
                seen_urls.add(cand.file_url)
                accepted_rows.append(
                    {
                        "class": label,
                        "filename": filename,
                        "local_path": str(out.relative_to(ROOT)),
                        "source_url": cand.page_url,
                        "source_site": "Wikimedia",
                        "license_or_terms": cand.license_name,
                        "width": str(img.width),
                        "height": str(img.height),
                        "reason_accepted": f"真实水下摄影，主体符合 {label} 类环境定义；Commons 元数据关键词匹配。",
                        "notes": f"query={cand.query}; title={cand.title[:120]}",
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
            else:
                filename = ""
                if img is not None:
                    filename = f"{label}_rejected_{rejected_idx:03d}.jpg"
                    out = REJECTED / label / filename
                    img.save(out, "JPEG", quality=90, optimize=True)
                    rejected_idx += 1
            candidate_rows.append(
                {
                    "class": label,
                    "status": status,
                    "filename": filename,
                    "source_url": cand.page_url,
                    "file_url": cand.file_url,
                    "source_site": "Wikimedia",
                    "license_or_terms": cand.license_name,
                    "width": str(cand.width),
                    "height": str(cand.height),
                    "query": cand.query,
                    "title": cand.title,
                    "description": cand.description,
                    "reject_reason": reject_reason,
                }
            )
            write_csv(
                ALL_CANDIDATES_CSV,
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
                    "description",
                    "reject_reason",
                ],
            )
        print(f"[done] {label}: {len(list((RAW_ADDED / label).glob('*.jpg')))}/{target}", flush=True)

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
    write_csv(
        ALL_CANDIDATES_CSV,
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
            "description",
            "reject_reason",
        ],
    )


if __name__ == "__main__":
    main()
