#!/usr/bin/env python3
"""Collect open-water replacement candidates from Wikimedia Commons.

The goal is not to auto-accept images. This script builds a visually reviewable
candidate pool with source metadata, favoring complete underwater open-water
scenes over cropped blue-water fragments.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data" / "raw_added_candidates_manual"
SHEET_ROOT = ROOT / "outputs" / "data_collection" / "contact_sheets_reclass"

USER_AGENT = (
    "adaptive-camouflage-course-project/1.0 "
    "(open-water replacement dataset; educational use)"
)

QUERIES = [
    '"TauchSport-Steininger" "Open Water Diver"',
    '"Open Water Diver" "Great Barrier Reef" "US Navy"',
    '"scuba diver" "blue water" "DVIDS"',
    '"scuba diver" "open water" "US Navy"',
    '"scuba diver" "Pacific Ocean" underwater',
    '"diver" "blue water" "NOAA Photo Library"',
    '"open water" underwater scuba diver ocean',
    '"blue water" underwater diver ocean',
    '"water column" underwater ocean diver',
    '"underwater" "open water" "scuba"',
    '"underwater" "blue water" "scuba"',
    '"underwater" "sun rays" ocean',
    '"underwater" "light rays" ocean',
    '"underwater visibility" ocean diver',
    '"pelagic" underwater diver',
    '"safety stop" underwater blue water',
    '"deep blue" underwater ocean diver',
    '"underwater scene" "blue water"',
    '"ocean" "water column" underwater',
]

BAD_TEXT = re.compile(
    r"\b("
    r"diagram|map|illustration|drawing|painting|render|animation|artist|"
    r"aquarium|pool|swimming pool|tank|"
    r"beach|shore|shoreline|coast|aerial|surface|split level|over-under|"
    r"boat|ship|submarine|ROV|wreck|cave|ice|river|lake|freshwater|"
    r"coral reef|reef wall|kelp forest|seagrass|seaweed|sandy seabed|rocky seabed|"
    r"portrait|selfie|close-up|logo|poster|collage|contact sheet"
    r")\b",
    re.IGNORECASE,
)

GOOD_TEXT = re.compile(
    r"\b("
    r"open water|blue water|water column|underwater|scuba|diver|pelagic|"
    r"sun rays|light rays|visibility|ocean|sea"
    r")\b",
    re.IGNORECASE,
)


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as res:
        return json.loads(res.read().decode("utf-8"))


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as res:
                return res.read()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(6 + attempt * 5)
    raise RuntimeError(str(last_error))


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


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
        "iiurlwidth": "960",
        "cllimit": "max",
        "format": "json",
    }
    return "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)


def page_text(page: dict, info: dict) -> str:
    meta = info.get("extmetadata", {})
    cats = " ".join(c.get("title", "") for c in page.get("categories", []))
    fields = [
        page.get("title", ""),
        strip_html(meta.get("ImageDescription", {}).get("value", "")),
        strip_html(meta.get("ObjectName", {}).get("value", "")),
        strip_html(meta.get("Categories", {}).get("value", "")),
        cats,
    ]
    return " ".join(fields)


def make_sheet(tag: str, paths: list[Path]) -> None:
    if not paths:
        return
    tiles = []
    for i, path in enumerate(paths, 1):
        img = Image.open(path).convert("RGB")
        img.thumbnail((220, 155), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (240, 202), "white")
        tile.paste(img, ((240 - img.width) // 2, 8))
        draw = ImageDraw.Draw(tile)
        draw.text((8, 168), f"{i:02d} {path.name}", fill=(0, 0, 0), font=ImageFont.load_default())
        tiles.append(tile)
    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 240, rows * 202), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 240, (i // cols) * 202))
    SHEET_ROOT.mkdir(parents=True, exist_ok=True)
    sheet.save(SHEET_ROOT / f"{tag}_candidates.jpg", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="open_water_replacement")
    parser.add_argument("--max-candidates", type=int, default=120)
    parser.add_argument("--offset-limit", type=int, default=350)
    args = parser.parse_args()

    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    paths: list[Path] = []
    seen_urls: set[str] = set()
    idx = 1

    for query in QUERIES:
        if len(paths) >= args.max_candidates:
            break
        for offset in range(0, args.offset_limit, 50):
            if len(paths) >= args.max_candidates:
                break
            try:
                data = fetch_json(commons_api_url(query, offset))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] query failed {query!r}/{offset}: {exc}", flush=True)
                break
            pages = data.get("query", {}).get("pages", {})
            if not pages:
                break
            for page in pages.values():
                if len(paths) >= args.max_candidates:
                    break
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
                    continue
                width = int(info.get("width") or 0)
                height = int(info.get("height") or 0)
                if width < 512 or height < 512:
                    continue
                image_url = info.get("thumburl") or info.get("url") or ""
                source_url = info.get("descriptionurl") or ""
                if not image_url or image_url in seen_urls:
                    continue
                text = page_text(page, info)
                if BAD_TEXT.search(text) or not GOOD_TEXT.search(text):
                    continue
                seen_urls.add(image_url)
                time.sleep(2.5)
                try:
                    img = Image.open(BytesIO(fetch_bytes(image_url)))
                    img = ImageOps.exif_transpose(img).convert("RGB")
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] image failed {image_url}: {exc}", flush=True)
                    continue
                if img.width < 512 or img.height < 512:
                    continue
                if img.width > 1800 or img.height > 1800:
                    img.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
                filename = f"open_water_candidate_{idx:03d}.jpg"
                out = out_dir / filename
                img.save(out, "JPEG", quality=93, optimize=True)
                meta = info.get("extmetadata", {})
                rows.append(
                    {
                        "candidate": filename,
                        "local_path": str(out.relative_to(ROOT)),
                        "source_url": source_url,
                        "image_url": image_url,
                        "source_site": "Wikimedia",
                        "license_or_terms": strip_html(meta.get("LicenseShortName", {}).get("value", "")),
                        "width": str(img.width),
                        "height": str(img.height),
                        "query": query,
                        "title": page.get("title", ""),
                    }
                )
                paths.append(out)
                print(f"[ok] {filename} <- {page.get('title', '')[:80]}", flush=True)
                idx += 1
                time.sleep(0.15)

    with (out_dir / "candidates.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "candidate",
                "local_path",
                "source_url",
                "image_url",
                "source_site",
                "license_or_terms",
                "width",
                "height",
                "query",
                "title",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    make_sheet(args.tag, paths)
    print(f"[done] collected {len(paths)} candidates in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
