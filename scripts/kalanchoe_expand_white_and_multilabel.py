"""Curate white and multi-color Kalanchoe blossfeldiana photos and build multi-label annotations."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from bean_disease.data.inspection import compute_dhash, compute_md5
from bean_disease.utils import setup_logging, write_json
from kalanchoe_ai.catalog import (
    _http_download_bytes,
    extract_white_catalog_references,
    query_inaturalist_kalanchoe,
    query_wikimedia_search_files,
    resolve_pexels_or_unsplash_image,
)
from kalanchoe_ai.segmentation import detect_floral_color_regions

CANONICAL_COLORS = ["pink_magenta", "yellow", "orange", "red", "white"]


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _save_verified_jpeg(raw_bytes: bytes, dest_path: Path, min_dim: int = 200) -> tuple[Image.Image, dict[str, Any]]:
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if w < min_dim or h < min_dim:
        raise ValueError(f"Resolution too small ({w}x{h} < {min_dim}px)")
    if max(w, h) > 1200:
        img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        w, h = img.size
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path, format="JPEG", quality=92)
    return img, {
        "width": int(w),
        "height": int(h),
        "md5": compute_md5(dest_path),
        "dhash": compute_dhash(img),
        "file_size_bytes": int(dest_path.stat().st_size),
    }


def expand_kalanchoe_multilabel_dataset(
    white_catalog_pdf: Path,
    kalanchoe_root: Path,
    extract_only: bool = False,
    target_new_white: int = 35,
    target_new_mixed: int = 30,
) -> dict[str, Any]:
    logger = logging.getLogger("bean_disease")
    catalog_dir = kalanchoe_root / "catalog"
    dataset_dir = kalanchoe_root / "dataset"
    meta_csv = kalanchoe_root / "metadata.csv"

    # 1. Extract and legally classify all 50 references from the white Kalanchoe catalog PDF
    white_refs = extract_white_catalog_references(white_catalog_pdf)
    write_json(catalog_dir / "extracted_50_white_references.json", white_refs)
    logger.info("Extracted %d references from %s", len(white_refs), white_catalog_pdf)

    if extract_only:
        return {
            "extracted_count": len(white_refs),
            "with_url": sum(1 for r in white_refs if r.get("url")),
            "by_policy": dict(Counter(r["license_policy"] for r in white_refs)),
            "by_platform": dict(Counter(r["source_platform"] for r in white_refs)),
            "free_entries": [
                {
                    "id": r["catalog_id"],
                    "title": r["title"],
                    "platform": r["source_platform"],
                    "labels": r["provisional_labels"],
                    "url": r["url"],
                }
                for r in white_refs
                if str(r["license_policy"]).startswith("free_open")
            ],
        }

    # Load existing verified dataset metadata so we preserve all 134 existing verified images
    existing_df = pd.read_csv(meta_csv) if meta_csv.exists() else pd.DataFrame()
    if not existing_df.empty and "labels" not in existing_df.columns:
        existing_df["labels"] = existing_df["label"].astype(str)
    existing_records = existing_df.to_dict(orient="records") if not existing_df.empty else []

    seen_md5: set[str] = {str(r["md5"]) for r in existing_records if r.get("md5")}
    seen_dhashes: list[tuple[int, str]] = [
        (int(r["dhash"]), str(r["id"]))
        for r in existing_records
        if r.get("dhash") is not None and str(r["dhash"]).isdigit()
    ]
    seen_urls: set[str] = {str(r["page_url"]) for r in existing_records if r.get("page_url")}

    audit_log: list[dict[str, Any]] = []
    added_records: list[dict[str, Any]] = []
    added_white = 0
    added_mixed = 0

    def _try_ingest(
        cand_id: str,
        origin: str,
        title: str,
        page_url: str,
        download_url: str,
        author: str,
        license_name: str,
        forced_labels: list[str] | None,
        group_id: str,
        require_white_or_mixed: bool = False,
    ) -> bool:
        nonlocal added_white, added_mixed
        if page_url in seen_urls:
            audit_log.append({"id": cand_id, "origin": origin, "url": page_url, "status": "skipped_duplicate_url"})
            return False
        seen_urls.add(page_url)

        tmp_path = dataset_dir / "_tmp_white" / f"{cand_id}.jpg"
        try:
            raw_bytes, _ = _http_download_bytes(download_url)
            img, meta = _save_verified_jpeg(raw_bytes, tmp_path)
        except Exception as err:
            audit_log.append(
                {
                    "id": cand_id,
                    "origin": origin,
                    "title": title,
                    "url": page_url,
                    "license": license_name,
                    "status": f"download_failed:{type(err).__name__}:{str(err)[:110]}",
                }
            )
            return False

        if meta["md5"] in seen_md5:
            tmp_path.unlink(missing_ok=True)
            audit_log.append({"id": cand_id, "origin": origin, "url": page_url, "status": "skipped_duplicate_md5"})
            return False

        for old_dh, old_id in seen_dhashes:
            if _hamming(meta["dhash"], old_dh) <= 5:
                tmp_path.unlink(missing_ok=True)
                audit_log.append(
                    {"id": cand_id, "origin": origin, "url": page_url, "status": f"skipped_near_duplicate:{old_id}"}
                )
                return False

        # Run multi-color floral region analysis to detect white blossoms AND multi-color arrangements
        region_info = detect_floral_color_regions(img)
        detected_colors = list(region_info["detected_colors"])

        if forced_labels:
            final_labels = sorted(set(forced_labels))
            verify_note = f"catalog_verified (regions={detected_colors})"
        else:
            if not detected_colors:
                tmp_path.unlink(missing_ok=True)
                audit_log.append(
                    {
                        "id": cand_id,
                        "origin": origin,
                        "url": page_url,
                        "status": "excluded_no_clear_floral_regions",
                    }
                )
                return False
            final_labels = sorted(set(detected_colors))
            verify_note = f"multi_region_verified ({region_info['color_fractions']})"

        is_mixed = len(final_labels) >= 2
        has_white = "white" in final_labels

        if require_white_or_mixed and not (has_white or is_mixed):
            tmp_path.unlink(missing_ok=True)
            audit_log.append(
                {
                    "id": cand_id,
                    "origin": origin,
                    "url": page_url,
                    "detected_colors": final_labels,
                    "status": "skipped_single_chromatic_quota_full",
                }
            )
            return False

        if is_mixed and added_mixed >= target_new_mixed and not has_white:
            tmp_path.unlink(missing_ok=True)
            return False
        if has_white and not is_mixed and added_white >= target_new_white:
            tmp_path.unlink(missing_ok=True)
            return False

        folder_name = "mixed_colors" if is_mixed else final_labels[0]
        final_path = dataset_dir / folder_name / f"{cand_id}.jpg"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.replace(final_path)

        seen_md5.add(meta["md5"])
        seen_dhashes.append((meta["dhash"], cand_id))
        if is_mixed:
            added_mixed += 1
        elif has_white:
            added_white += 1

        rec = {
            "id": cand_id,
            "origin": origin,
            "title": title,
            "label": folder_name,
            "labels": "|".join(final_labels),
            "path": str(final_path),
            "page_url": page_url,
            "download_url": download_url,
            "author": author or "Unknown (see source URL)",
            "license": license_name,
            "width": meta["width"],
            "height": meta["height"],
            "md5": meta["md5"],
            "dhash": str(meta["dhash"]),
            "group_id": group_id,
            "verification_note": verify_note,
            "hsv_petal_fraction": region_info.get("total_floral_fraction", 0.0),
            "status": "verified",
        }
        added_records.append(rec)
        audit_log.append({**rec, "detected_colors": final_labels})
        return True

    # 2. Audit ALL 50 white catalog references cleanly (strictly excluding watermarked stock & commercial sites)
    for ref in white_refs:
        cid = f"wcat_{ref['catalog_id']:02d}"
        policy = ref["license_policy"]
        url = ref.get("url") or ""

        if policy == "commercial_watermarked_stock":
            audit_log.append(
                {
                    "id": cid,
                    "origin": "white_catalog_50",
                    "title": ref["title"],
                    "platform": ref["source_platform"],
                    "url": url,
                    "status": "excluded_commercial_watermarked_stock",
                }
            )
            continue
        if policy == "commercial_nursery_copyright":
            audit_log.append(
                {
                    "id": cid,
                    "origin": "white_catalog_50",
                    "title": ref["title"],
                    "platform": ref["source_platform"],
                    "url": url,
                    "status": "excluded_commercial_copyright_unverified",
                }
            )
            continue

        # Free-license entries (Sections 1 & 2: Pexels, Unsplash, Vecteezy)
        try:
            resolved = resolve_pexels_or_unsplash_image(url)
            _try_ingest(
                cand_id=cid,
                origin=f"white_catalog_50_{ref['source_platform'].lower()}",
                title=ref["title"],
                page_url=url,
                download_url=resolved["download_url"],
                author=ref.get("source_detail", ""),
                license_name=resolved.get("license", "Free License"),
                forced_labels=ref["provisional_labels"],
                group_id=f"wcat_{ref['catalog_id']:02d}",
                require_white_or_mixed=False,
            )
        except Exception as err:
            audit_log.append(
                {
                    "id": cid,
                    "origin": "white_catalog_50",
                    "title": ref["title"],
                    "platform": ref["source_platform"],
                    "url": url,
                    "status": f"free_source_blocked:{type(err).__name__}:{str(err)[:110]}",
                }
            )

    # 3. Supplement legally with open-license (CC0/CC-BY/CC-BY-SA) Research-Grade Kalanchoe blossfeldiana
    #    from iNaturalist + Wikimedia Commons specifically targeting white & multi-color arrangements!
    logger.info("Querying iNaturalist Research-Grade open-license Kalanchoe blossfeldiana observations...")
    try:
        inat_items = query_inaturalist_kalanchoe(per_page=80, max_pages=3)
        logger.info("Fetched %d open-license iNaturalist candidate photos.", len(inat_items))
        for item in inat_items:
            if added_white >= target_new_white and added_mixed >= target_new_mixed:
                break
            _try_ingest(
                cand_id=item["id"],
                origin="inaturalist_research_grade",
                title=item["title"],
                page_url=item["page_url"],
                download_url=item["download_url"],
                author=item["author"],
                license_name=item["license"],
                forced_labels=None,
                group_id=f"inat_obs_{item['obs_id']}",
                require_white_or_mixed=True,
            )
            time.sleep(0.20)
    except Exception as err:
        logger.warning("iNaturalist query failed: %s", err)

    # Also query Wikimedia Commons for Calandiva white / white Kalanchoe / mixed Kalanchoe
    for query_str, tag in (
        ("Kalanchoe blossfeldiana white", "wm_white_q1"),
        ("Kalanchoe Calandiva white", "wm_white_q2"),
        ("Kalanchoe blossfeldiana pink white", "wm_mixed_q1"),
    ):
        if added_white >= target_new_white and added_mixed >= target_new_mixed:
            break
        try:
            wm_items = query_wikimedia_search_files(query_str, limit=25)
            for idx, item in enumerate(wm_items, start=1):
                low = f"{item.get('title', '')} {item.get('description', '')}".lower()
                if "blossfeldiana" not in low and "calandiva" not in low and "kalanchoe" not in low:
                    continue
                if any(bad in low for bad in ("pinnata", "daigremontiana", "tomentosa", "pollen", "microscop")):
                    continue
                _try_ingest(
                    cand_id=f"{tag}_{idx:02d}",
                    origin=tag,
                    title=item.get("title", ""),
                    page_url=item.get("page_url", ""),
                    download_url=item.get("download_url", ""),
                    author=item.get("author", ""),
                    license_name=item.get("license", "Wikimedia Commons"),
                    forced_labels=None,
                    group_id=f"wm_{hashlib.md5(item.get('page_url', '').encode()).hexdigest()[:8]}",
                    require_white_or_mixed=True,
                )
                time.sleep(0.45)
        except Exception as err:
            logger.warning("Wikimedia search '%s' failed: %s", query_str, err)

    # 4. Also audit existing 134 images for genuine multi-color arrangements (e.g., white+pink or yellow+red)
    #    Keep their original verified catalog label AND append any strongly verified secondary flower color!
    upgraded_existing = 0
    for rec in existing_records:
        p = Path(str(rec.get("path", "")))
        if not p.exists():
            continue
        base_label = str(rec.get("label", ""))
        current_labels = [c for c in str(rec.get("labels", base_label)).split("|") if c in CANONICAL_COLORS]
        if not current_labels and base_label in CANONICAL_COLORS:
            current_labels = [base_label]
        try:
            with Image.open(p) as im:
                reg = detect_floral_color_regions(im, strict_secondary=True)
            # Add a secondary color ONLY if strongly present (>= 6% of image area) so we don't inject noise
            for col, frac in reg["color_fractions"].items():
                if col in CANONICAL_COLORS and col not in current_labels and frac >= 0.06:
                    current_labels.append(col)
                    upgraded_existing += 1
        except Exception:
            pass
        rec["labels"] = "|".join(sorted(set(current_labels)))

    # Cleanup temp folder
    tmp_dir = dataset_dir / "_tmp_white"
    if tmp_dir.exists():
        for f in tmp_dir.glob("*"):
            f.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    all_records = existing_records + added_records
    all_df = pd.DataFrame(all_records)
    all_df.to_csv(meta_csv, index=False)

    # Build multi-label class distribution report
    label_presence = Counter()
    combo_counts = Counter()
    multi_label_count = 0
    for r in all_records:
        lbls = [c for c in str(r.get("labels", "")).split("|") if c in CANONICAL_COLORS]
        for c in lbls:
            label_presence[c] += 1
        combo_counts[" + ".join(sorted(lbls))] += 1
        if len(lbls) >= 2:
            multi_label_count += 1

    write_json(catalog_dir / "white_catalog_audit.json", audit_log)
    report = {
        "white_catalog_pdf": str(white_catalog_pdf),
        "white_catalog_50_entries": len(white_refs),
        "white_catalog_policy_breakdown": dict(Counter(r["license_policy"] for r in white_refs)),
        "audit_status_breakdown": dict(Counter(a["status"].split(":")[0] for a in audit_log)),
        "newly_added_verified_images": len(added_records),
        "newly_added_pure_white": added_white,
        "newly_added_mixed_colors": added_mixed,
        "existing_images_upgraded_to_multilabel": upgraded_existing,
        "total_verified_images": len(all_records),
        "total_multilabel_images": multi_label_count,
        "label_presence_counts": {c: int(label_presence.get(c, 0)) for c in CANONICAL_COLORS},
        "top_label_combinations": dict(combo_counts.most_common(15)),
        "metadata_csv": str(meta_csv.resolve()),
    }
    write_json(kalanchoe_root / "dataset_multilabel_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expand Kalanchoe dataset with white & multi-color photos.")
    parser.add_argument(
        "--white-pdf",
        type=str,
        default="data/kalanchoe/catalog/kalanchoe_50_white_references.pdf",
    )
    parser.add_argument("--out-root", type=str, default="data/kalanchoe")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--target-white", type=int, default=35)
    parser.add_argument("--target-mixed", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(Path(args.out_root) / "expand_white.log")
    rep = expand_kalanchoe_multilabel_dataset(
        white_catalog_pdf=Path(args.white_pdf),
        kalanchoe_root=Path(args.out_root),
        extract_only=args.extract_only,
        target_new_white=args.target_white,
        target_new_mixed=args.target_mixed,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
