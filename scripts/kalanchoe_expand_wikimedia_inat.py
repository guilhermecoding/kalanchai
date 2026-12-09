"""Expand underrepresented Kalanchoe blossfeldiana classes (White, Pink/Magenta, Yellow)
using strictly verified open-license (CC0 / CC-BY / CC-BY-SA) photographs from Wikimedia Commons
and iNaturalist Research-Grade observations, verified by petal-only CIELAB/HSV chromaticity.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import httpx
import numpy as np
from PIL import Image, ImageOps

from bean_disease.utils import write_json
from kalanchoe_ai.segmentation import _rgb_to_hsv, _rgb_to_lab_pixelwise, segment_flower_roi

META_CSV = ROOT / "data" / "kalanchoe" / "metadata.csv"
DATASET_DIR = ROOT / "data" / "kalanchoe" / "dataset"


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = ImageOps.exif_transpose(img).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = "".join("1" if b else "0" for b in (arr[:, 1:] > arr[:, :-1]).flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_hex(h1: str, h2: str) -> int:
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")
    except Exception:
        return 64


def inspect_petal_lab(img: Image.Image) -> dict[str, Any]:
    seg = segment_flower_roi(img)
    rgb = seg.isolated_image if seg.flower_detected else ImageOps.exif_transpose(img).convert("RGB")
    small = rgb.copy()
    small.thumbnail((160, 160), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    neutral = np.array([124.0, 116.0, 104.0], dtype=np.float32) / 255.0
    fg = np.linalg.norm(arr - neutral[None, None, :], axis=-1) > 0.06
    if int(fg.sum()) < 40:
        fg = np.ones(arr.shape[:2], dtype=bool)
    l_arr, a_arr, b_arr, c_arr = _rgb_to_lab_pixelwise(arr)
    hue, sat, val = _rgb_to_hsv(arr)
    r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    fol = ((hue >= 62.0) & (hue <= 168.0) & (sat >= 0.14)) | ((hue >= 50.0) & (hue < 65.0) & (g_ch > r_ch * 1.03))
    petals = fg & (~fol)
    if int(petals.sum()) < 30:
        petals = fg
    return {
        "flower_detected": seg.flower_detected,
        "seg_mode": seg.mode,
        "flower_area_ratio": round(float(seg.flower_area_ratio), 4),
        "L_med": round(float(np.median(l_arr[petals])), 2),
        "a_med": round(float(np.median(a_arr[petals])), 2),
        "b_med": round(float(np.median(b_arr[petals])), 2),
        "C_med": round(float(np.median(c_arr[petals])), 2),
        "white_frac": round(float(((val >= 0.70) & (sat <= 0.20))[petals].mean()), 3),
        "pink_frac": round(float((((hue >= 275.0) & (hue < 346.0)) & (sat >= 0.16))[petals].mean()), 3),
        "red_frac": round(float((((hue < 14.0) | (hue >= 346.0)) & (sat >= 0.36) & (r_ch > g_ch * 1.3))[petals].mean()), 3),
        "yellow_frac": round(float(((hue >= 36.0) & (hue < 59.0) & (sat >= 0.42) & (r_ch >= g_ch * 0.94))[petals].mean()), 3),
    }


def classify_strict_color(stats: dict[str, Any], hint: str | None = None) -> str | None:
    if not stats["flower_detected"] or stats["flower_area_ratio"] < 0.035:
        return None
    # Pure white Kalanchoe blossom
    if (
        stats["L_med"] >= 66.0
        and abs(stats["a_med"]) <= 6.5
        and stats["C_med"] <= 14.5
        and stats["white_frac"] >= 0.42
        and stats["red_frac"] < 0.06
        and stats["pink_frac"] < 0.08
        and stats["yellow_frac"] < 0.10
    ):
        return "white"
    # Pink / Magenta blossom
    if (
        stats["pink_frac"] >= 0.42
        and stats["a_med"] >= 16.0
        and stats["b_med"] <= 8.0
        and stats["red_frac"] < 0.16
    ):
        return "pink_magenta"
    # Yellow blossom
    if (
        stats["yellow_frac"] >= 0.48
        and stats["b_med"] >= 42.0
        and stats["a_med"] <= 15.0
        and stats["red_frac"] < 0.06
    ):
        return "yellow"
    return None


def main() -> None:
    with META_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    existing_md5 = {r["md5"] for r in rows if r.get("md5")}
    existing_dhash = [r["dhash"] for r in rows if r.get("dhash")]
    existing_urls = {r["page_url"] for r in rows if r.get("page_url")} | {
        r["download_url"] for r in rows if r.get("download_url")
    }

    targets = {"white": 14, "pink_magenta": 9, "yellow": 7}
    added_counts = {"white": 0, "pink_magenta": 0, "yellow": 0}
    new_rows: list[dict[str, Any]] = []
    headers = {"User-Agent": "GEPIT-KalanchoeAI-Research/1.0 (https://github.com/gepit; academic)"}

    def _try_ingest(
        client: httpx.Client,
        img_url: str,
        page_url: str,
        origin: str,
        title: str,
        author: str,
        license_str: str,
        group_id: str,
        rec_id: str,
    ) -> None:
        if img_url in existing_urls or page_url in existing_urls:
            return
        try:
            r = client.get(img_url)
            if r.status_code != 200 or len(r.content) < 15000:
                return
            md5 = hashlib.md5(r.content).hexdigest()
            if md5 in existing_md5:
                return
            with Image.open(io.BytesIO(r.content)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                w, h = rgb.size
                if min(w, h) < 280:
                    return
                dh = compute_dhash(rgb)
                if any(hamming_hex(dh, prev) <= 6 for prev in existing_dhash):
                    return
                stats = inspect_petal_lab(rgb)
                cls = classify_strict_color(stats)
                if cls is None or added_counts[cls] >= targets[cls]:
                    return

                dest = DATASET_DIR / cls / f"{rec_id}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                rgb.save(dest, format="JPEG", quality=93)

                existing_md5.add(md5)
                existing_dhash.append(dh)
                existing_urls.add(img_url)
                existing_urls.add(page_url)
                added_counts[cls] += 1
                new_rows.append(
                    {
                        "id": rec_id,
                        "origin": origin,
                        "title": title,
                        "label": cls,
                        "path": str(dest),
                        "page_url": page_url,
                        "download_url": img_url,
                        "author": author,
                        "license": license_str,
                        "width": w,
                        "height": h,
                        "md5": md5,
                        "dhash": dh,
                        "group_id": group_id,
                        "verification_note": (
                            f"Open-license Kalanchoe blossfeldiana verified petal LAB="
                            f"({stats['L_med']},{stats['a_med']},{stats['b_med']}) C={stats['C_med']}"
                        ),
                        "hsv_petal_fraction": stats["flower_area_ratio"],
                        "status": "verified",
                        "labels": cls,
                    }
                )
                print(
                    f"  [+] {cls:12s} | {dest.name:28s} | {w}x{h} | "
                    f"LAB=({stats['L_med']},{stats['a_med']},{stats['b_med']}) C={stats['C_med']} | {license_str}"
                )
        except Exception:
            return

    with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
        # Source 1: Wikimedia Commons search for White, Pink, Yellow Kalanchoe blossfeldiana / Calandiva
        wm_queries = [
            "Kalanchoe blossfeldiana white",
            "Kalanchoe Calandiva white",
            "Kalanchoe blossfeldiana pink",
            "Kalanchoe blossfeldiana yellow",
        ]
        for q_idx, q in enumerate(wm_queries):
            if all(added_counts[c] >= targets[c] for c in targets):
                break
            try:
                sr = client.get(
                    "https://commons.wikimedia.org/w/api.php",
                    params={
                        "action": "query",
                        "format": "json",
                        "generator": "search",
                        "gsrnamespace": 6,
                        "gsrsearch": q,
                        "gsrlimit": 25,
                        "prop": "imageinfo",
                        "iiprop": "url|extmetadata|size",
                        "iiurlwidth": 1024,
                    },
                )
                if sr.status_code != 200:
                    continue
                pages = (sr.json().get("query") or {}).get("pages") or {}
                for pid, pinfo in pages.items():
                    if all(added_counts[c] >= targets[c] for c in targets):
                        break
                    title = str(pinfo.get("title") or "")
                    if not title.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                        continue
                    ii_list = pinfo.get("imageinfo") or []
                    if not ii_list:
                        continue
                    ii = ii_list[0]
                    meta = ii.get("extmetadata") or {}
                    lic = str((meta.get("LicenseShortName") or {}).get("value") or "")
                    if not any(tok in lic.upper() for tok in ("CC0", "CC BY", "CC-BY", "PUBLIC DOMAIN")):
                        continue
                    img_url = str(ii.get("thumburl") or ii.get("url") or "")
                    page_url = str(ii.get("descriptionurl") or "")
                    author = str((meta.get("Artist") or {}).get("value") or "Wikimedia Contributor")[:80]
                    _try_ingest(
                        client=client,
                        img_url=img_url,
                        page_url=page_url,
                        origin="wikimedia_expansion_v5",
                        title=title,
                        author=author,
                        license_str=lic,
                        group_id=f"wm_exp_{pid}",
                        rec_id=f"wm_exp_{q_idx}_{pid}",
                    )
                    time.sleep(0.15)
            except Exception:
                continue

        # Source 2: iNaturalist Research-Grade observations (broad scan across recent & verified pages)
        for page in range(1, 9):
            if all(added_counts[c] >= targets[c] for c in targets):
                break
            try:
                resp = client.get(
                    "https://api.inaturalist.org/v1/observations",
                    params={
                        "taxon_name": "Kalanchoe blossfeldiana",
                        "quality_grade": "research",
                        "photos": "true",
                        "photo_license": "cc0,cc-by,cc-by-sa",
                        "per_page": 60,
                        "page": page,
                        "order_by": "id",
                        "order": "desc",
                    },
                )
                if resp.status_code != 200:
                    break
                obs_list = resp.json().get("results", [])
                if not obs_list:
                    break
            except Exception:
                break

            for obs in obs_list:
                if all(added_counts[c] >= targets[c] for c in targets):
                    break
                obs_id = obs.get("id")
                user_login = (obs.get("user") or {}).get("login") or "iNaturalist Contributor"
                obs_url = f"https://www.inaturalist.org/observations/{obs_id}"
                for p_idx, photo in enumerate((obs.get("photos") or [])[:1]):
                    lic = str(photo.get("license_code") or "").lower()
                    if lic not in {"cc0", "cc-by", "cc-by-sa"}:
                        continue
                    img_url = str(photo.get("url") or "").replace("square.", "large.").replace("medium.", "large.")
                    _try_ingest(
                        client=client,
                        img_url=img_url,
                        page_url=obs_url,
                        origin="inaturalist_expansion_v5",
                        title=f"Kalanchoe blossfeldiana - iNat #{obs_id}",
                        author=user_login,
                        license_str=lic.upper(),
                        group_id=f"inat_obs_{obs_id}",
                        rec_id=f"inat_v5_{obs_id}_{p_idx}",
                    )
            time.sleep(0.25)

    if new_rows:
        rows.extend(new_rows)
        with META_CSV.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})

    # Recompute final counts
    after_counts: dict[str, int] = {}
    verified_rows = [r for r in rows if r.get("status") == "verified"]
    for r in verified_rows:
        for lbl in str(r.get("labels") or r.get("label") or "").split("|"):
            if lbl:
                after_counts[lbl] = after_counts.get(lbl, 0) + 1

    out = {
        "added_total": len(new_rows),
        "added_by_class": added_counts,
        "total_verified_rows": len(verified_rows),
        "distribution_after": after_counts,
        "imbalance_ratio_max_to_min": round(max(after_counts.values()) / max(1, min(after_counts.values())), 2),
        "added_files": [r["id"] for r in new_rows],
    }
    write_json(ROOT / "outputs" / "kalanchoe" / "open_license_expansion_v5.json", out)
    print("\n=== OPEN-LICENSE EXPANSION V5 SUMMARY ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
