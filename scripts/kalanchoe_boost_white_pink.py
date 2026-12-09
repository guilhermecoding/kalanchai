"""Supplement verified open-license white and pink/magenta Kalanchoe photos from iNaturalist Research-Grade."""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.parse
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from bean_disease.data.inspection import compute_dhash, compute_md5
from bean_disease.utils import setup_logging, write_json
from kalanchoe_ai.catalog import _http_download_bytes, _http_get_json
from kalanchoe_ai.segmentation import segment_flower_roi


def _lab_flower_summary(pil_img: Image.Image) -> tuple[float, float, float, float]:
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    neutral = np.array([124.0, 116.0, 104.0], dtype=np.float32) / 255.0
    dist = np.linalg.norm(arr - neutral[None, None, :], axis=-1)
    fg = arr[dist > 0.08]
    if len(fg) < 20:
        fg = arr.reshape(-1, 3)
    lin = np.where(fg <= 0.04045, fg / 12.92, ((fg + 0.055) / 1.055) ** 2.4)
    x = (lin[:, 0] * 0.4124564 + lin[:, 1] * 0.3575761 + lin[:, 2] * 0.1804375) / 0.95047
    y = (lin[:, 0] * 0.2126729 + lin[:, 1] * 0.7151522 + lin[:, 2] * 0.0721750)
    z = (lin[:, 0] * 0.0193339 + lin[:, 1] * 0.1191920 + lin[:, 2] * 0.9503041) / 1.08883
    f = lambda t: np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    # Exclude green foliage pixels
    petal = ~((a <= -8.0) & (b >= 6.0))
    if petal.sum() < 20:
        petal = np.ones_like(L, dtype=bool)
    C = np.hypot(a[petal], b[petal])
    return float(np.median(L[petal])), float(np.median(a[petal])), float(np.median(b[petal])), float(np.median(C))


def main() -> None:
    setup_logging(ROOT / "data" / "kalanchoe" / "boost_white_pink.log")
    meta_csv = ROOT / "data" / "kalanchoe" / "metadata.csv"
    dataset_dir = ROOT / "data" / "kalanchoe" / "dataset"

    df = pd.read_csv(meta_csv)
    records = df.to_dict(orient="records")
    seen_md5 = {str(r["md5"]) for r in records if r.get("md5")}
    seen_urls = {str(r["page_url"]) for r in records if r.get("page_url")}
    seen_dhashes = [int(r["dhash"]) for r in records if str(r.get("dhash", "")).isdigit()]

    target_white = 20
    target_pink = 16
    added = {"white": 0, "pink_magenta": 0}
    new_rows = []

    for page in range(1, 7):
        if added["white"] >= target_white and added["pink_magenta"] >= target_pink:
            break
        params = urllib.parse.urlencode(
            {
                "taxon_name": "Kalanchoe blossfeldiana",
                "quality_grade": "research",
                "photos": "true",
                "photo_license": "cc0,cc-by,cc-by-sa",
                "per_page": 60,
                "page": page,
                "order_by": "created_at",
            }
        )
        data = _http_get_json(f"https://api.inaturalist.org/v1/observations?{params}", timeout=30)
        obs_list = data.get("results") or []
        if not obs_list:
            break

        for obs in obs_list:
            if added["white"] >= target_white and added["pink_magenta"] >= target_pink:
                break
            obs_id = obs.get("id")
            obs_url = obs.get("uri") or f"https://www.inaturalist.org/observations/{obs_id}"
            if obs_url in seen_urls:
                continue
            user = obs.get("user") or {}
            author = user.get("name") or user.get("login") or "iNaturalist observer"
            photos = obs.get("photos") or []
            if not photos:
                continue
            photo = photos[0]
            lic = str(photo.get("license_code") or "").lower()
            if lic not in {"cc0", "cc-by", "cc-by-sa"}:
                continue
            sq_url = str(photo.get("url") or "")
            if not sq_url:
                continue
            large_url = sq_url.replace("/square.", "/large.").replace("square.", "large.")

            try:
                raw_bytes, _ = _http_download_bytes(large_url, timeout=30)
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
                if min(img.size) < 220:
                    continue
                seg = segment_flower_roi(img)
                if not seg.flower_detected or seg.flower_area_ratio < 0.04:
                    continue
                L, a, b, C = _lab_flower_summary(seg.isolated_image)

                chosen_label = None
                # Strict high-precision CIELAB verification for pure white or pink/magenta Kalanchoe
                if added["white"] < target_white and L >= 66.0 and C <= 13.0 and abs(a) <= 4.5 and b <= 13.0:
                    chosen_label = "white"
                elif added["pink_magenta"] < target_pink and a >= 18.0 and b <= 12.0 and C >= 20.0:
                    chosen_label = "pink_magenta"
                if chosen_label is None:
                    continue

                if max(img.size) > 1200:
                    img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
                cand_id = f"inat_boost_{obs_id}"
                dest = dataset_dir / chosen_label / f"{cand_id}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                img.save(dest, format="JPEG", quality=92)
                md5 = compute_md5(dest)
                dh = compute_dhash(img)
                if md5 in seen_md5 or any((dh ^ old).bit_count() <= 5 for old in seen_dhashes):
                    dest.unlink(missing_ok=True)
                    continue

                seen_md5.add(md5)
                seen_urls.add(obs_url)
                seen_dhashes.append(dh)
                added[chosen_label] += 1
                new_rows.append(
                    {
                        "id": cand_id,
                        "origin": "inaturalist_white_pink_boost",
                        "title": f"iNaturalist Kalanchoe blossfeldiana #{obs_id}",
                        "label": chosen_label,
                        "labels": chosen_label,
                        "path": str(dest),
                        "page_url": obs_url,
                        "download_url": large_url,
                        "author": str(author),
                        "license": lic.upper(),
                        "width": int(img.size[0]),
                        "height": int(img.size[1]),
                        "md5": md5,
                        "dhash": str(dh),
                        "group_id": f"inat_obs_{obs_id}",
                        "verification_note": f"cielab_verified (L={L:.1f},a={a:.1f},b={b:.1f},C={C:.1f})",
                        "hsv_petal_fraction": round(seg.flower_area_ratio, 4),
                        "status": "verified",
                    }
                )
            except Exception:
                continue
            time.sleep(0.15)
        time.sleep(0.4)

    all_df = pd.DataFrame(records + new_rows)
    all_df.to_csv(meta_csv, index=False)

    pres = Counter()
    for s in all_df["labels"]:
        for c in str(s).split("|"):
            pres[c] += 1
    summary = {
        "added": added,
        "total_images": len(all_df),
        "label_presence": dict(pres),
    }
    write_json(ROOT / "data" / "kalanchoe" / "boost_white_pink_report.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
