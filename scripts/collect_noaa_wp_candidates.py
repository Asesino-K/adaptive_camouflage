#!/usr/bin/env python3
"""Collect NOAA Ocean Exploration multimedia candidates for manual review."""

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

USER_AGENT = "adaptive-camouflage-course-project/1.0 (NOAA educational image collection)"

TERMS = {
    "open_water": [
        "open water scuba",
        "blue water dive",
        "underwater water column",
        "underwater blue water",
        "underwater divers blue water",
        "ocean water column",
        "pelagic underwater",
        "underwater sunlight ocean",
        "underwater light rays",
        "deep blue underwater",
        "clear blue water underwater",
        "open ocean underwater",
    ],
    "rock": [
        "rocky seafloor",
        "rock wall underwater",
        "carbonate ledge",
        "basalt seafloor",
        "pillow basalt",
        "pillow lava underwater",
        "lava flow seafloor",
        "rock outcrop seafloor",
        "ledge seafloor",
        "hardbottom seafloor",
        "seamount rocky",
        "rocky slope seafloor",
        "hard substrate seafloor",
        "boulder reef",
        "rocky reef",
    ],
    "sand": [
        "sandy seafloor",
        "sandy sediment",
        "soft sediment",
        "sandy bottom",
        "soft sediment seafloor",
        "sediment seafloor",
        "sediment plain",
        "sand ripples seafloor",
        "muddy seafloor",
        "flat seafloor",
        "sediment plain seafloor",
        "soft bottom",
        "sand waves seafloor",
    ],
    "seaweed": [
        "kelp forest",
        "seagrass meadow",
        "eelgrass underwater",
        "marine vegetation underwater",
        "underwater algae",
    ],
}

BAD_TEXT = re.compile(
    r"\b(diagram|map|illustration|model|animation|artist|aerial|shore|beach|"
    r"surface|ship|boat|submarine|ROV|vehicle|laboratory|aquarium)\b",
    re.IGNORECASE,
)


def fetch_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as res:
        return json.loads(res.read().decode("utf-8"))


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as res:
        return res.read()


def strip_tags(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def search(term: str, pages: int) -> list[dict]:
    rows: list[dict] = []
    for page in range(1, pages + 1):
        params = urllib.parse.urlencode({"search": term, "per_page": 50, "page": page})
        url = f"https://oceanexplorer.noaa.gov/wp-json/wp/v2/search?{params}"
        try:
            data = fetch_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] search {term!r}/{page}: {exc}", flush=True)
            break
        if not data:
            break
        rows.extend(data)
        time.sleep(0.2)
    return rows


def get_post(result: dict) -> dict | None:
    href = (((result.get("_links") or {}).get("self") or [{}])[0]).get("href")
    if not href:
        return None
    try:
        return fetch_json(href)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] post {href}: {exc}", flush=True)
        return None


def get_media(media_id: int) -> dict | None:
    if not media_id:
        return None
    url = f"https://oceanexplorer.noaa.gov/wp-json/wp/v2/media/{media_id}"
    try:
        media = fetch_json(url)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] media {media_id}: {exc}", flush=True)
        return None
    if media.get("media_type") != "image":
        return None
    return media


def make_sheet(label: str, img_paths: list[Path]) -> None:
    if not img_paths:
        return
    thumbs = []
    for path in img_paths:
        img = Image.open(path).convert("RGB")
        img.thumbnail((220, 160), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (240, 205), "white")
        tile.paste(img, ((240 - img.width) // 2, 8))
        draw = ImageDraw.Draw(tile)
        draw.text((8, 174), path.name, fill=(0, 0, 0), font=ImageFont.load_default())
        thumbs.append(tile)
    cols = 5
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 240, rows * 205), "white")
    for i, tile in enumerate(thumbs):
        sheet.paste(tile, ((i % cols) * 240, (i // cols) * 205))
    SHEET_ROOT.mkdir(parents=True, exist_ok=True)
    sheet.save(SHEET_ROOT / f"noaa_wp_{label}_candidates.jpg", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", default=list(TERMS))
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--max-per-class", type=int, default=80)
    parser.add_argument("--tag", default="noaa_wp")
    args = parser.parse_args()

    for label in args.classes:
        out_dir = OUT_ROOT / f"{args.tag}_{label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        seen_pages = set()
        seen_images = set()
        img_paths: list[Path] = []
        idx = 1
        for term in TERMS[label]:
            if len(img_paths) >= args.max_per_class:
                break
            for result in search(term, args.pages):
                if len(img_paths) >= args.max_per_class:
                    break
                page_url = result.get("url") or ""
                if not page_url or page_url in seen_pages:
                    continue
                seen_pages.add(page_url)
                post = get_post(result)
                if not post:
                    continue
                title = strip_tags((post.get("title") or {}).get("rendered", ""))
                text = " ".join(
                    [
                        title,
                        strip_tags((post.get("content") or {}).get("rendered", "")),
                        strip_tags((post.get("excerpt") or {}).get("rendered", "")),
                    ]
                )
                if BAD_TEXT.search(text):
                    continue
                media = get_media(int(post.get("featured_media") or 0))
                if not media:
                    continue
                image_url = media.get("source_url") or ""
                if not image_url or image_url in seen_images:
                    continue
                seen_images.add(image_url)
                details = media.get("media_details") or {}
                width = int(details.get("width") or 0)
                height = int(details.get("height") or 0)
                if width < 512 or height < 512:
                    continue
                try:
                    img = Image.open(BytesIO(fetch_bytes(image_url)))
                    img = ImageOps.exif_transpose(img).convert("RGB")
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] image {image_url}: {exc}", flush=True)
                    continue
                if img.width > 1600 or img.height > 1600:
                    img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                filename = f"{label}_noaa_wp_{idx:03d}.jpg"
                out = out_dir / filename
                img.save(out, "JPEG", quality=93, optimize=True)
                rows.append(
                    {
                        "class": label,
                        "filename": filename,
                        "local_path": str(out.relative_to(ROOT)),
                        "source_url": page_url,
                        "image_url": image_url,
                        "source_site": "NOAA Ocean Exploration",
                        "license_or_terms": "NOAA public domain / U.S. Government work; source page credited",
                        "width": str(img.width),
                        "height": str(img.height),
                        "term": term,
                        "title": title,
                    }
                )
                img_paths.append(out)
                idx += 1
                print(f"[ok] {label}: {filename} <- {title[:80]}", flush=True)
                time.sleep(0.25)
        with (out_dir / "candidates.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "class",
                    "filename",
                    "local_path",
                    "source_url",
                    "image_url",
                    "source_site",
                    "license_or_terms",
                    "width",
                    "height",
                    "term",
                    "title",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        make_sheet(f"{args.tag}_{label}", img_paths)
        print(f"[done] {label}: {len(img_paths)} candidates", flush=True)


if __name__ == "__main__":
    main()
