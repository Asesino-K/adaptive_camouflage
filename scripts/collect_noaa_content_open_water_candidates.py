#!/usr/bin/env python3
"""Collect NOAA page content images for open-water replacement candidates."""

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
USER_AGENT = "adaptive-camouflage-course-project/1.0 (NOAA open water image review)"

TERMS = [
    "open water diver",
    "blue water diver",
    "scuba diver underwater",
    "underwater blue water",
    "underwater water column",
    "underwater light rays",
    "underwater ocean",
    "pelagic underwater",
    "ROV water column",
    "expedition open water",
]

IMG_RE = re.compile(r'<img[^>]+(?:src|data-src)=["\']([^"\']+)["\'][^>]*>', re.I)
ALT_RE = re.compile(r'(?:alt|title)=["\']([^"\']+)["\']', re.I)
BAD_URL = re.compile(r"(logo|icon|banner|avatar|sprite|svg|placeholder|loading)", re.I)
BAD_TEXT = re.compile(
    r"\b("
    r"diagram|map|illustration|animation|artist|aquarium|pool|tank|"
    r"beach|shore|surface|ship|boat|submarine|cave|wreck|laboratory|"
    r"coral reef|kelp forest|seagrass|seaweed|sandy seafloor|rocky seafloor"
    r")\b",
    re.I,
)


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as res:
        return res.read().decode("utf-8", "ignore")


def fetch_json(url: str) -> dict | list:
    return json.loads(fetch_text(url))


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as res:
        return res.read()


def strip_tags(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def abs_url(url: str) -> str:
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("/"):
        return "https://oceanexplorer.noaa.gov" + url
    return url


def search(term: str, pages: int) -> list[dict]:
    rows = []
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


def get_post_url(result: dict) -> str:
    return result.get("url") or ""


def content_images(page_url: str) -> list[tuple[str, str]]:
    try:
        text = fetch_text(page_url)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] page {page_url}: {exc}", flush=True)
        return []
    rows = []
    for match in IMG_RE.finditer(text):
        tag = match.group(0)
        url = abs_url(html.unescape(match.group(1)))
        if not url.startswith("https://") or BAD_URL.search(url):
            continue
        if not re.search(r"\.(jpg|jpeg|png|webp)(\?|$)", url, re.I):
            continue
        alt_match = ALT_RE.search(tag)
        alt = strip_tags(alt_match.group(1)) if alt_match else ""
        rows.append((url, alt))
    return rows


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
    parser.add_argument("--tag", default="open_water_noaa_content")
    parser.add_argument("--pages", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=120)
    args = parser.parse_args()

    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    paths = []
    seen_pages = set()
    seen_images = set()
    idx = 1

    for term in TERMS:
        if len(paths) >= args.max_candidates:
            break
        for result in search(term, args.pages):
            if len(paths) >= args.max_candidates:
                break
            page_url = get_post_url(result)
            if not page_url or page_url in seen_pages:
                continue
            seen_pages.add(page_url)
            title = strip_tags(result.get("title") or "")
            if BAD_TEXT.search(title):
                continue
            for image_url, alt in content_images(page_url):
                if len(paths) >= args.max_candidates:
                    break
                if image_url in seen_images:
                    continue
                seen_images.add(image_url)
                if BAD_TEXT.search(" ".join([title, alt, image_url])):
                    continue
                try:
                    img = Image.open(BytesIO(fetch_bytes(image_url)))
                    img = ImageOps.exif_transpose(img).convert("RGB")
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] image {image_url}: {exc}", flush=True)
                    continue
                if img.width < 512 or img.height < 512:
                    continue
                if img.width > 1800 or img.height > 1800:
                    img.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
                filename = f"open_water_noaa_content_{idx:03d}.jpg"
                out = out_dir / filename
                img.save(out, "JPEG", quality=93, optimize=True)
                rows.append(
                    {
                        "candidate": filename,
                        "local_path": str(out.relative_to(ROOT)),
                        "source_url": page_url,
                        "image_url": image_url,
                        "source_site": "NOAA Ocean Exploration",
                        "license_or_terms": "NOAA public domain / U.S. Government work; source page credited",
                        "width": str(img.width),
                        "height": str(img.height),
                        "query": term,
                        "title": title,
                        "alt": alt,
                    }
                )
                paths.append(out)
                print(f"[ok] {filename} <- {title[:70]}", flush=True)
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
                "alt",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    make_sheet(args.tag, paths)
    print(f"[done] collected {len(paths)} candidates in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
