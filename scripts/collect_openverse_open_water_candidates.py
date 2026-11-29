#!/usr/bin/env python3
"""Collect CC-licensed open-water candidates via Openverse."""

from __future__ import annotations

import argparse
import csv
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
USER_AGENT = "adaptive-camouflage-course-project/1.0 (Openverse CC image review)"

QUERIES = [
    "underwater open water diver",
    "blue water scuba diver",
    "open water scuba ocean",
    "underwater diver blue ocean",
    "scuba diver blue water ocean",
    "underwater water column diver",
    "underwater sunlight ocean diver",
    "deep blue underwater diver",
    "open ocean underwater diver",
    "pelagic underwater diver",
    "underwater blue water divers",
    "scuba safety stop blue water",
]

ALLOWED_LICENSES = {"by", "by-sa", "cc0", "pdm"}
BAD_TEXT = re.compile(
    r"\b("
    r"pool|aquarium|tank|beach|shore|surface|boat|ship|wreck|cave|"
    r"coral reef|reef|kelp|seaweed|seagrass|sand|sandy|rock|rocky|"
    r"illustration|render|diagram|map|poster|logo|artificial"
    r")\b",
    re.I,
)


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as res:
        return json.loads(res.read().decode("utf-8"))


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as res:
        return res.read()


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
    parser.add_argument("--tag", default="open_water_replacement_openverse")
    parser.add_argument("--max-candidates", type=int, default=140)
    parser.add_argument("--pages", type=int, default=3)
    args = parser.parse_args()

    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    paths = []
    seen_urls = set()
    idx = 1

    for query in QUERIES:
        if len(paths) >= args.max_candidates:
            break
        for page in range(1, args.pages + 1):
            if len(paths) >= args.max_candidates:
                break
            params = urllib.parse.urlencode(
                {
                    "q": query,
                    "page_size": 50,
                    "page": page,
                }
            )
            url = f"https://api.openverse.engineering/v1/images/?{params}"
            try:
                data = fetch_json(url)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] query {query!r}/{page}: {exc}", flush=True)
                break
            for item in data.get("results", []):
                if len(paths) >= args.max_candidates:
                    break
                license_code = (item.get("license") or "").lower()
                if license_code not in ALLOWED_LICENSES:
                    continue
                image_url = item.get("url") or ""
                source_url = item.get("foreign_landing_url") or item.get("foreign_landing_page_url") or ""
                title = item.get("title") or ""
                creator = item.get("creator") or ""
                provider = item.get("provider") or item.get("source") or "Openverse"
                text = " ".join([title, creator, provider, source_url, image_url])
                if not image_url.startswith("https://") or not source_url.startswith("https://"):
                    continue
                if image_url in seen_urls or BAD_TEXT.search(text):
                    continue
                seen_urls.add(image_url)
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
                filename = f"open_water_openverse_{idx:03d}.jpg"
                out = out_dir / filename
                img.save(out, "JPEG", quality=93, optimize=True)
                rows.append(
                    {
                        "candidate": filename,
                        "local_path": str(out.relative_to(ROOT)),
                        "source_url": source_url,
                        "image_url": image_url,
                        "source_site": f"Openverse/{provider}",
                        "license_or_terms": license_code,
                        "width": str(img.width),
                        "height": str(img.height),
                        "query": query,
                        "title": title,
                        "creator": creator,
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
                "creator",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    make_sheet(args.tag, paths)
    print(f"[done] collected {len(paths)} candidates in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
