"""CLI script to extract the 72-reference PDF catalog, download verified Kalanchoe photos, and build the dataset."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import sys
import time
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from bean_disease.data.inspection import compute_dhash, compute_md5
from bean_disease.utils import setup_logging, write_json
from kalanchoe_ai.catalog import (
    _http_download_bytes,
    classify_dominant_flower_color_hsv,
    extract_catalog_references,
    query_wikimedia_category_files,
    query_wikimedia_search_files,
    resolve_pexels_or_unsplash_image,
    resolve_wikimedia_batch,
    resolve_wikimedia_metadata,
)

EXCLUDED_TITLE_KEYWORDS = (
    "pollen",
    "pólen",
    "microscop",
    "seed",
    "leaf only",
    "leaves only",
    "folha",
    "botões florais",
    "botão floral",
    "bud",
    "stoma",
    "herbarium",
    "drawing",
    "illustration",
    "diagram",
    "kalanchoe pinnata",
    "kalanchoe daigremontiana",
    "kalanchoe tomentosa",
)

TEXT_COLOR_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("white", ("white", "branca", "branco", "weiß", "weiss", "blanc", "alb")),
    ("yellow", ("yellow", "amarela", "amarelo", "gelb", "jaune")),
    ("orange", ("orange", "laranja", "naranja", "apricot", "peach")),
    ("pink_magenta", ("pink", "rosa", "magenta", "lilac", "lilás", "purple", "roxo", "violet", "calancola")),
    ("red", ("red", "vermelh", "scarlet", "escarlate", "rot", "rouge", "raudon")),
]


def _infer_color_from_text(text: str) -> str | None:
    low = (text or "").lower()
    matches: list[str] = []
    for color, keywords in TEXT_COLOR_HINTS:
        if any(kw in low for kw in keywords):
            matches.append(color)
    # Only trust text hint when unambiguous (single color mentioned)
    return matches[0] if len(matches) == 1 else None


def _should_exclude_by_text(text: str) -> str | None:
    low = (text or "").lower()
    for kw in EXCLUDED_TITLE_KEYWORDS:
        if kw in low:
            return f"excluded_keyword:{kw}"
    return None


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _verify_and_save_image(
    raw_bytes: bytes,
    dest_path: Path,
    min_dim: int = 180,
) -> tuple[Image.Image, dict[str, Any]]:
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if w < min_dim or h < min_dim:
        raise ValueError(f"Image resolution too small ({w}x{h} < {min_dim}px)")

    # Resize very large originals (>1200px) to keep dataset disk footprint clean while preserving crisp detail
    if max(w, h) > 1200:
        img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        w, h = img.size

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path, format="JPEG", quality=92)
    meta = {
        "width": int(w),
        "height": int(h),
        "md5": compute_md5(dest_path),
        "dhash": compute_dhash(img),
        "file_size_bytes": int(dest_path.stat().st_size),
    }
    return img, meta


def _extract_group_key(source_platform: str, author: str, title: str, url: str) -> str:
    """Build a grouping key to prevent near-identical series/specimen photos leaking across splits."""
    clean_title = re.sub(r"[^a-z0-9]+", "_", (title or "").lower()).strip("_")
    # Group Wikimedia botanical series (e.g., "Plant 03", "Plant 06", "Bangalore foto 3/6")
    for pattern in (
        r"(sabina_bajracharya|plant_\d+)",
        r"(bangalore)",
        r"(yercaud|anna_park)",
        r"(athens|atenas)",
        r"(hampton_court)",
        r"(teresopolis)",
        r"(bucareste|bucharest)",
        r"(amelia_cui)",
    ):
        m = re.search(pattern, f"{clean_title}_{author.lower()}")
        if m:
            return f"series_{m.group(1)}"
    return f"item_{hashlib.md5((url or title).encode('utf-8')).hexdigest()[:10]}"


def build_kalanchoe_dataset(
    catalog_pdf: Path,
    out_root: Path,
    include_wikimedia_categories: bool = True,
    max_category_files_per_cat: int = 120,
    extract_only: bool = False,
) -> dict[str, Any]:
    logger = logging.getLogger("kalanchoe_ai")
    out_root.mkdir(parents=True, exist_ok=True)
    catalog_dir = out_root / "catalog"
    dataset_dir = out_root / "dataset"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    refs = extract_catalog_references(catalog_pdf)
    write_json(catalog_dir / "extracted_72_references.json", refs)
    logger.info("Extracted %d catalog references from %s", len(refs), catalog_pdf)

    if extract_only:
        return {
            "extracted_count": len(refs),
            "with_url": sum(1 for r in refs if r.get("url")),
            "by_platform": dict(Counter(r["source_platform"] for r in refs)),
            "by_section": {str(k): v for k, v in Counter(r["section_num"] for r in refs).items()},
            "sample_urls": [{"id": r["catalog_id"], "platform": r["source_platform"], "url": r["url"]} for r in refs[:15]],
        }

    records: list[dict[str, Any]] = []
    seen_md5: set[str] = set()
    seen_dhashes: list[tuple[int, str]] = []
    seen_source_urls: set[str] = set()

    def _register_candidate(
        candidate_id: str,
        origin: str,
        title: str,
        page_url: str,
        download_url: str,
        author: str,
        license_name: str,
        provisional_color: str | None,
        description: str = "",
    ) -> None:
        if page_url in seen_source_urls:
            records.append(
                {
                    "id": candidate_id,
                    "origin": origin,
                    "title": title,
                    "page_url": page_url,
                    "status": "skipped_duplicate_url",
                }
            )
            return
        seen_source_urls.add(page_url)

        excl_reason = _should_exclude_by_text(f"{title} {description}")
        if excl_reason:
            records.append(
                {
                    "id": candidate_id,
                    "origin": origin,
                    "title": title,
                    "page_url": page_url,
                    "author": author,
                    "license": license_name,
                    "status": excl_reason,
                }
            )
            return

        try:
            raw_bytes, _ = _http_download_bytes(download_url)
            tmp_file = dataset_dir / "_tmp" / f"{candidate_id}.jpg"
            img, img_meta = _verify_and_save_image(raw_bytes, tmp_file)
        except Exception as err:
            records.append(
                {
                    "id": candidate_id,
                    "origin": origin,
                    "title": title,
                    "page_url": page_url,
                    "download_url": download_url,
                    "author": author,
                    "license": license_name,
                    "status": f"download_or_decode_failed:{type(err).__name__}:{str(err)[:120]}",
                }
            )
            return

        # Deduplicate exact MD5 and near-duplicate dHash (Hamming <= 5)
        if img_meta["md5"] in seen_md5:
            tmp_file.unlink(missing_ok=True)
            records.append(
                {
                    "id": candidate_id,
                    "origin": origin,
                    "title": title,
                    "page_url": page_url,
                    "status": "skipped_duplicate_md5",
                }
            )
            return

        for existing_dh, existing_id in seen_dhashes:
            if _hamming(img_meta["dhash"], existing_dh) <= 5:
                tmp_file.unlink(missing_ok=True)
                records.append(
                    {
                        "id": candidate_id,
                        "origin": origin,
                        "title": title,
                        "page_url": page_url,
                        "status": f"skipped_near_duplicate_of:{existing_id}",
                    }
                )
                return

        hsv_info = classify_dominant_flower_color_hsv(img)
        text_color = _infer_color_from_text(f"{title} {description}")

        # Determine final verified color category
        assigned_color: str | None = None
        verification_note = ""
        if provisional_color is not None:
            assigned_color = provisional_color
            verification_note = f"catalog_section (hsv={hsv_info['suggested_color']})"
        elif text_color is not None and (hsv_info["suggested_color"] in {None, text_color}):
            assigned_color = text_color
            verification_note = f"metadata_text+hsv ({text_color})"
        elif hsv_info["suggested_color"] is not None:
            # Require stronger floral presence when relying purely on HSV
            if hsv_info["suggested_color"] == "white":
                if text_color == "white" or hsv_info["white_center_fraction"] >= 0.28:
                    assigned_color = "white"
                    verification_note = "hsv_white_verified"
            elif hsv_info["petal_fraction"] >= 0.08:
                assigned_color = hsv_info["suggested_color"]
                verification_note = f"hsv_dominant_petal (frac={hsv_info['petal_fraction']})"

        if assigned_color is None:
            tmp_file.unlink(missing_ok=True)
            records.append(
                {
                    "id": candidate_id,
                    "origin": origin,
                    "title": title,
                    "page_url": page_url,
                    "author": author,
                    "license": license_name,
                    "hsv_info": hsv_info,
                    "status": "excluded_ambiguous_or_low_flower_signal",
                }
            )
            return

        final_path = dataset_dir / assigned_color / f"{candidate_id}.jpg"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_file.replace(final_path)

        seen_md5.add(img_meta["md5"])
        seen_dhashes.append((img_meta["dhash"], candidate_id))

        records.append(
            {
                "id": candidate_id,
                "origin": origin,
                "title": title,
                "label": assigned_color,
                "path": str(final_path),
                "page_url": page_url,
                "download_url": download_url,
                "author": author or "Unknown (see source page)",
                "license": license_name or "Verify on source page",
                "width": img_meta["width"],
                "height": img_meta["height"],
                "md5": img_meta["md5"],
                "dhash": str(img_meta["dhash"]),
                "group_id": _extract_group_key(origin, author, title, page_url),
                "verification_note": verification_note,
                "hsv_petal_fraction": hsv_info["petal_fraction"],
                "status": "verified",
            }
        )

    # 1. Batch-resolve Wikimedia Commons URLs from the 72 catalog references (respecting API rate limits)
    wm_urls = [r["url"] for r in refs if r.get("url") and "commons.wikimedia.org" in r["url"]]
    logger.info("Batch-resolving %d Wikimedia Commons catalog URLs...", len(wm_urls))
    wm_meta_map = resolve_wikimedia_batch(wm_urls) if wm_urls else {}

    logger.info("Processing %d catalog PDF references...", len(refs))
    for ref in refs:
        cid = f"cat_{ref['catalog_id']:02d}"
        url = ref.get("url")
        if not url:
            records.append({"id": cid, "origin": "catalog_72", "title": ref["title"], "status": "missing_url"})
            continue

        platform = ref.get("source_platform", "")
        try:
            if "commons.wikimedia.org" in url:
                meta = wm_meta_map.get(url)
                if meta is None:
                    records.append(
                        {"id": cid, "origin": "catalog_72_wikimedia", "title": ref["title"], "page_url": url, "status": "resolve_failed:NotFoundOnWikimedia"}
                    )
                    continue
                _register_candidate(
                    candidate_id=cid,
                    origin="catalog_72_wikimedia",
                    title=ref["title"],
                    page_url=url,
                    download_url=meta["download_url"],
                    author=meta.get("author") or ref.get("source_detail", ""),
                    license_name=meta.get("license") or ref.get("source_detail", ""),
                    provisional_color=ref.get("provisional_color"),
                    description=meta.get("description", ""),
                )
                time.sleep(0.55)
            elif "unsplash.com" in url or "pexels.com" in url:
                meta = resolve_pexels_or_unsplash_image(url)
                _register_candidate(
                    candidate_id=cid,
                    origin=f"catalog_72_{platform.lower()}",
                    title=ref["title"],
                    page_url=url,
                    download_url=meta["download_url"],
                    author=ref.get("source_detail", ""),
                    license_name=meta.get("license", ""),
                    provisional_color=ref.get("provisional_color"),
                )
            else:
                records.append(
                    {"id": cid, "origin": "catalog_72", "title": ref["title"], "page_url": url, "status": "unsupported_host"}
                )
        except Exception as err:
            records.append(
                {
                    "id": cid,
                    "origin": f"catalog_72_{platform.lower()}",
                    "title": ref["title"],
                    "page_url": url,
                    "status": f"resolve_failed:{type(err).__name__}:{str(err)[:120]}",
                }
            )

    # 2. Supplement with verified original Wikimedia Commons category files referenced in PDF 2
    if include_wikimedia_categories:
        time.sleep(1.5)
        wm_categories = [
            ("Category:Kalanchoe_blossfeldiana", "wm_cat_main"),
            ("Category:Kalanchoe_blossfeldiana_(cultivars)", "wm_cat_cultivars"),
        ]
        for category, tag in wm_categories:
            logger.info("Querying Wikimedia Commons %s (limit=%d)...", category, max_category_files_per_cat)
            try:
                files = query_wikimedia_category_files(category, limit=max_category_files_per_cat)
            except Exception as err:
                logger.warning("Failed to query %s: %s", category, err)
                continue

            for idx, item in enumerate(files, start=1):
                cid = f"{tag}_{idx:03d}"
                _register_candidate(
                    candidate_id=cid,
                    origin=tag,
                    title=item.get("title", ""),
                    page_url=item.get("page_url", ""),
                    download_url=item.get("download_url", ""),
                    author=item.get("author", ""),
                    license_name=item.get("license", ""),
                    provisional_color=None,
                    description=item.get("description", ""),
                )
                time.sleep(0.55)

        # Also query Wikimedia Commons for verified white Kalanchoe blossfeldiana photos
        time.sleep(1.5)
        try:
            white_files = query_wikimedia_search_files("Kalanchoe blossfeldiana white", limit=20)
            for idx, item in enumerate(white_files, start=1):
                title_desc = f"{item.get('title', '')} {item.get('description', '')}".lower()
                if "blossfeldiana" not in title_desc and "calandiva" not in title_desc:
                    continue
                _register_candidate(
                    candidate_id=f"wm_white_{idx:02d}",
                    origin="wm_search_white",
                    title=item.get("title", ""),
                    page_url=item.get("page_url", ""),
                    download_url=item.get("download_url", ""),
                    author=item.get("author", ""),
                    license_name=item.get("license", ""),
                    provisional_color=None,
                    description=item.get("description", ""),
                )
                time.sleep(0.55)
        except Exception as err:
            logger.warning("Failed Wikimedia white search: %s", err)

    # Clean up temporary folder
    tmp_dir = dataset_dir / "_tmp"
    if tmp_dir.exists():
        for leftover in tmp_dir.glob("*"):
            leftover.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    # Save full audit log + verified metadata CSV + dataset report
    write_json(catalog_dir / "curation_audit.json", records)
    verified = [r for r in records if r.get("status") == "verified"]
    verified_df = pd.DataFrame(verified)
    if not verified_df.empty:
        verified_df.to_csv(out_root / "metadata.csv", index=False)

    status_counts = Counter(r.get("status", "unknown").split(":")[0] for r in records)
    class_counts = Counter(r["label"] for r in verified)
    origin_counts = Counter(r["origin"] for r in verified)
    catalog_72_records = [r for r in records if str(r.get("origin", "")).startswith("catalog_72")]
    catalog_72_verified = sum(1 for r in catalog_72_records if r.get("status") == "verified")

    report = {
        "catalog_pdf": str(catalog_pdf),
        "total_catalog_72_references": len(refs),
        "catalog_72_verified_downloaded": catalog_72_verified,
        "total_candidates_processed": len(records),
        "total_verified_images": len(verified),
        "class_counts": {
            cls: int(class_counts.get(cls, 0))
            for cls in ("pink_magenta", "yellow", "orange", "red", "white")
        },
        "verified_by_origin": dict(origin_counts),
        "status_breakdown": dict(status_counts),
        "dataset_dir": str(dataset_dir.resolve()),
        "metadata_csv": str((out_root / "metadata.csv").resolve()),
    }
    write_json(out_root / "dataset_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and verify the Kalanchoe blossfeldiana dataset.")
    parser.add_argument(
        "--catalog-pdf",
        type=str,
        default="data/kalanchoe/catalog/kalanchoe_72_references.pdf",
        help="Path to the 72-reference catalog PDF.",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="data/kalanchoe",
        help="Root directory for Kalanchoe catalog, dataset, and reports.",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Only extract URLs from the PDF without downloading images.",
    )
    parser.add_argument(
        "--no-wikimedia-categories",
        action="store_true",
        help="Only process the 72 PDF references without supplementing from Wikimedia categories.",
    )
    parser.add_argument(
        "--max-per-category",
        type=int,
        default=120,
        help="Max files to inspect per Wikimedia Commons category.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    setup_logging(out_root / "build_dataset.log")
    report = build_kalanchoe_dataset(
        catalog_pdf=Path(args.catalog_pdf),
        out_root=out_root,
        include_wikimedia_categories=not args.no_wikimedia_categories,
        max_category_files_per_cat=args.max_per_category,
        extract_only=args.extract_only,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
