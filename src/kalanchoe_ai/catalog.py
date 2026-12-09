"""Catalog PDF extraction, source verification, and Wikimedia/open-license image downloader."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pypdf import PdfReader

from bean_disease.data.inspection import compute_dhash, compute_md5
from bean_disease.utils import write_json

logger = logging.getLogger("kalanchoe_ai")

USER_AGENT = "GEPIT-KalanchoeAI/0.1 (Academic Research Project; contact: gepit-research@local)"

# Mapping from the 7 PDF catalog sections to provisional visual color categories.
# Sections 6 (Calandiva) and 7 (Macro/Botanical) contain mixed colors or non-flower subjects
# (e.g., pollen microscopy, flower buds) and require per-image visual/metadata verification!
SECTION_TO_DEFAULT_COLOR: dict[int, str | None] = {
    1: "red",
    2: "orange",
    3: "yellow",
    4: "pink_magenta",
    5: "white",
    6: None,  # Mixed double-flowered varieties — verify color per image
    7: None,  # Macro/buds/pollen/botanical records — verify species, flower presence, and color
}


def extract_catalog_references(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Extract all 72 numbered catalog entries and their embedded hyperlink URLs from the PDF."""
    reader = PdfReader(str(pdf_path))
    entries: list[dict[str, Any]] = []
    current_section_num = 0
    current_section_title = ""

    for page_idx, page in enumerate(reader.pages, start=1):
        # Extract hyperlinks sorted top-to-bottom on the page
        page_links: list[tuple[float, str]] = []
        annots = page.get("/Annots") or []
        for annot_ref in annots:
            annot = annot_ref.get_object()
            action = annot.get("/A")
            if action and "/URI" in action:
                rect = annot.get("/Rect")
                y_pos = float(rect[1]) if rect else 0.0
                page_links.append((y_pos, str(action["/URI"])))
        page_links.sort(key=lambda item: -item[0])

        # Extract text lines from pages 1-5 (numbered items 01..72)
        text = page.extract_text() or ""
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        page_items: list[dict[str, Any]] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            sec_match = re.match(r"^([1-7])\.\s+(.+)$", line)
            if sec_match:
                current_section_num = int(sec_match.group(1))
                current_section_title = sec_match.group(2).strip()
                i += 1
                continue

            item_match = re.match(r"^(\d{2})\.\s+(.+)$", line)
            if item_match and page_idx <= 5:
                item_num = int(item_match.group(1))
                title = item_match.group(2).strip()
                source_line = ""
                if i + 1 < len(lines) and not re.match(r"^(\d{2}\.|[1-7]\.|Abrir|Flor-da-Fortuna)", lines[i + 1]):
                    source_line = lines[i + 1].strip()
                    i += 2
                else:
                    i += 1
                parts = [p.strip() for p in re.split(r"•|\s{2,}", source_line) if p.strip()]
                source_platform = parts[0] if parts else ""
                source_detail = parts[1] if len(parts) > 1 else ""
                page_items.append(
                    {
                        "catalog_id": item_num,
                        "page": page_idx,
                        "section_num": current_section_num,
                        "section_title": current_section_title,
                        "title": title,
                        "source_platform": source_platform,
                        "source_detail": source_detail,
                        "provisional_color": SECTION_TO_DEFAULT_COLOR.get(current_section_num),
                        "url": None,
                    }
                )
                continue
            i += 1

        # Pair page items with hyperlinks top-to-bottom
        for item, (_, uri) in zip(page_items, page_links):
            item["url"] = uri
        entries.extend(page_items)

    entries.sort(key=lambda e: e["catalog_id"])
    return entries


def _http_get_json(url: str, timeout: int = 30, retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code in {429, 500, 502, 503, 504} and attempt + 1 < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _http_download_bytes(url: str, timeout: int = 45, retries: int = 3) -> tuple[bytes, str]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                content_type = resp.headers.get("Content-Type", "")
                return resp.read(), content_type
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code in {429, 500, 502, 503, 504} and attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _strip_html(raw: str) -> str:
    return re.sub(r"<[^>]+>", "", raw or "").strip()


def resolve_wikimedia_batch(file_urls: list[str]) -> dict[str, dict[str, Any]]:
    """Batch-query Wikimedia Commons API (up to 40 files per request) to respect rate limits."""
    title_to_url: dict[str, str] = {}
    ordered_titles: list[str] = []
    for u in file_urls:
        parsed = urllib.parse.urlparse(u)
        path = urllib.parse.unquote(parsed.path)
        match = re.search(r"(File:.+)$", path)
        if not match:
            continue
        title = match.group(1).replace("_", " ")
        title_to_url[title] = u
        ordered_titles.append(title)

    resolved: dict[str, dict[str, Any]] = {}
    chunk_size = 40
    for start in range(0, len(ordered_titles), chunk_size):
        chunk = ordered_titles[start : start + chunk_size]
        query = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 1000,
                "format": "json",
            }
        )
        data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{query}")
        norm_map = {n["to"]: n["from"] for n in data.get("query", {}).get("normalized", [])}
        for page in data.get("query", {}).get("pages", {}).values():
            if "missing" in page or not page.get("imageinfo"):
                continue
            page_title = str(page.get("title", ""))
            orig_title = norm_map.get(page_title, page_title)
            orig_url = title_to_url.get(orig_title) or title_to_url.get(page_title)
            if not orig_url:
                continue
            info = page["imageinfo"][0]
            ext = info.get("extmetadata", {})
            resolved[orig_url] = {
                "file_title": page_title,
                "original_image_url": info.get("url"),
                "download_url": info.get("thumburl") or info.get("url"),
                "mime": info.get("mime"),
                "orig_width": info.get("width"),
                "orig_height": info.get("height"),
                "author": _strip_html(ext.get("Artist", {}).get("value", "")),
                "license": _strip_html(ext.get("LicenseShortName", {}).get("value", "")),
                "license_url": _strip_html(ext.get("LicenseUrl", {}).get("value", "")),
                "description": _strip_html(ext.get("ImageDescription", {}).get("value", ""))[:300],
            }
        time.sleep(0.8)
    return resolved


def query_wikimedia_search_files(search_query: str, limit: int = 25) -> list[dict[str, Any]]:
    """Search Wikimedia Commons File namespace for verified open-license Kalanchoe photos."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {search_query}",
        "gsrnamespace": 6,
        "gsrlimit": min(50, limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1000,
        "format": "json",
    }
    data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{urllib.parse.urlencode(params)}")
    results: list[dict[str, Any]] = []
    for page in data.get("query", {}).get("pages", {}).values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime", ""))
        if not mime.startswith("image/") or "svg" in mime or "tiff" in mime:
            continue
        ext = info.get("extmetadata", {})
        results.append(
            {
                "title": page.get("title", ""),
                "page_url": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(str(page.get('title', '')).replace(' ', '_'))}",
                "original_image_url": info.get("url"),
                "download_url": info.get("thumburl") or info.get("url"),
                "mime": mime,
                "orig_width": info.get("width"),
                "orig_height": info.get("height"),
                "author": _strip_html(ext.get("Artist", {}).get("value", "")),
                "license": _strip_html(ext.get("LicenseShortName", {}).get("value", "")),
                "description": _strip_html(ext.get("ImageDescription", {}).get("value", ""))[:300],
            }
        )
    return results


def resolve_wikimedia_metadata(file_url: str) -> dict[str, Any]:
    """Query the official Wikimedia Commons API for original file URL, author, and license."""
    parsed = urllib.parse.urlparse(file_url)
    path = urllib.parse.unquote(parsed.path)
    match = re.search(r"(File:.+)$", path)
    if not match:
        raise ValueError(f"Could not parse Wikimedia File title from URL: {file_url}")
    file_title = match.group(1)

    query = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": file_title,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1200,
            "format": "json",
        }
    )
    api_url = f"https://commons.wikimedia.org/w/api.php?{query}"
    data = _http_get_json(api_url)
    pages = data.get("query", {}).get("pages", {})
    if not pages:
        raise RuntimeError(f"Empty Wikimedia API response for {file_title}")
    page = next(iter(pages.values()))
    if "missing" in page or not page.get("imageinfo"):
        raise FileNotFoundError(f"Wikimedia file not found: {file_title}")

    info = page["imageinfo"][0]
    ext = info.get("extmetadata", {})
    # Prefer 1200px thumburl when original is huge (>3000px), else original url
    download_url = info.get("thumburl") or info.get("url")
    return {
        "file_title": file_title,
        "original_image_url": info.get("url"),
        "download_url": download_url,
        "mime": info.get("mime"),
        "orig_width": info.get("width"),
        "orig_height": info.get("height"),
        "author": _strip_html(ext.get("Artist", {}).get("value", "")),
        "license": _strip_html(ext.get("LicenseShortName", {}).get("value", "")),
        "license_url": _strip_html(ext.get("LicenseUrl", {}).get("value", "")),
        "description": _strip_html(ext.get("ImageDescription", {}).get("value", ""))[:300],
    }


def query_wikimedia_category_files(
    category: str,
    limit: int = 120,
) -> list[dict[str, Any]]:
    """Fetch verified original image records from an official Wikimedia Commons category."""
    results: list[dict[str, Any]] = []
    cmcontinue: str | None = None

    while len(results) < limit:
        params: dict[str, Any] = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": min(50, limit - len(results)),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1000,
            "format": "json",
        }
        if cmcontinue:
            params["gcmcontinue"] = cmcontinue

        url = f"https://commons.wikimedia.org/w/api.php?{urllib.parse.urlencode(params)}"
        data = _http_get_json(url)
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime", ""))
            if not mime.startswith("image/") or "svg" in mime or "tiff" in mime:
                continue
            ext = info.get("extmetadata", {})
            results.append(
                {
                    "title": page.get("title", ""),
                    "page_url": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(str(page.get('title', '')).replace(' ', '_'))}",
                    "original_image_url": info.get("url"),
                    "download_url": info.get("thumburl") or info.get("url"),
                    "mime": mime,
                    "orig_width": info.get("width"),
                    "orig_height": info.get("height"),
                    "author": _strip_html(ext.get("Artist", {}).get("value", "")),
                    "license": _strip_html(ext.get("LicenseShortName", {}).get("value", "")),
                    "description": _strip_html(ext.get("ImageDescription", {}).get("value", ""))[:300],
                }
            )
        cmcontinue = data.get("continue", {}).get("gcmcontinue")
        if not cmcontinue:
            break
        time.sleep(0.25)
    return results


def resolve_pexels_or_unsplash_image(page_url: str) -> dict[str, Any]:
    """Resolve direct image URL for free-license Pexels or Unsplash photo pages."""
    # Pexels free photos expose deterministic public image CDN URLs by photo ID
    pexels_match = re.search(r"pexels\.com/photo/(?:[^/]*-)?(\d+)/?", page_url)
    if pexels_match:
        pid = pexels_match.group(1)
        cdn_url = f"https://images.pexels.com/photos/{pid}/pexels-photo-{pid}.jpeg?auto=compress&cs=tinysrgb&w=1200"
        return {
            "original_image_url": cdn_url,
            "download_url": cdn_url,
            "license": "Pexels License (Free)",
        }

    req = urllib.request.Request(
        page_url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    og_match = re.search(
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    ) or re.search(
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']',
        html,
        re.IGNORECASE,
    )
    if not og_match:
        raise RuntimeError("Could not find og:image metadata on page.")
    img_url = urllib.parse.unescape(og_match.group(1))
    return {
        "original_image_url": img_url,
        "download_url": img_url,
        "license": "Unsplash License" if "unsplash.com" in page_url else "Pexels License",
    }


def classify_dominant_flower_color_hsv(img: Image.Image) -> dict[str, Any]:
    """Analyze saturated floral pixels in HSV space to assist color-category verification.

    Ignores green foliage (hue 60-165 deg), dark background pixels, and desaturated shadows.
    Returns pixel proportions for red, orange, yellow, pink_magenta, and bright white petals.
    """
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    rgb.thumbnail((256, 256))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    val = cmax

    hue = np.zeros_like(cmax)
    mask_d = delta > 1e-6
    mask_r = mask_d & (cmax == r)
    mask_g = mask_d & (cmax == g)
    mask_b = mask_d & (cmax == b)
    hue[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    hue[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    hue[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))

    total_px = float(arr.shape[0] * arr.shape[1])

    # Non-green saturated petal pixels
    is_petal = (sat >= 0.30) & (val >= 0.25) & ~((hue >= 68.0) & (hue <= 170.0))
    petal_count = int(is_petal.sum())

    red_px = int((is_petal & ((hue < 14.0) | (hue >= 344.0))).sum())
    orange_px = int((is_petal & (hue >= 14.0) & (hue < 38.0)).sum())
    yellow_px = int((is_petal & (hue >= 38.0) & (hue < 68.0)).sum())
    pink_px = int((is_petal & (hue >= 275.0) & (hue < 344.0)).sum())

    # Bright white petal candidate pixels (high luminance, low saturation, central region)
    h_img, w_img = arr.shape[:2]
    cy0, cy1 = int(h_img * 0.15), int(h_img * 0.85)
    cx0, cx1 = int(w_img * 0.15), int(w_img * 0.85)
    center_mask = np.zeros((h_img, w_img), dtype=bool)
    center_mask[cy0:cy1, cx0:cx1] = True
    white_px = int((center_mask & (sat < 0.18) & (val > 0.78)).sum())

    color_counts = {
        "red": red_px,
        "orange": orange_px,
        "yellow": yellow_px,
        "pink_magenta": pink_px,
    }
    best_chromatic = max(color_counts, key=color_counts.get)
    best_chromatic_count = color_counts[best_chromatic]

    petal_frac = petal_count / total_px
    white_frac = white_px / float((cy1 - cy0) * (cx1 - cx0))

    if petal_frac >= 0.04 and best_chromatic_count / max(1, petal_count) >= 0.45:
        suggested = best_chromatic
    elif white_frac >= 0.18 and petal_frac < 0.05:
        suggested = "white"
    else:
        suggested = None

    return {
        "suggested_color": suggested,
        "petal_fraction": round(petal_frac, 4),
        "white_center_fraction": round(white_frac, 4),
        "chromatic_ratios": {k: round(v / max(1, petal_count), 4) for k, v in color_counts.items()},
    }


def extract_white_catalog_references(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Extract all 50 white/mixed Kalanchoe references, licenses, and hyperlinks from the PDF."""
    reader = PdfReader(str(pdf_path))
    entries: list[dict[str, Any]] = []
    current_section_num = 0
    current_section_title = ""

    # Section classification for legal/licensing compliance
    # 1: Free pure white (Pexels)
    # 2: Free mixed white+color (Pexels/Unsplash/Vecteezy)
    # 3: Commercial nurseries / botanical sites (copyrighted — audit only)
    # 4: Shutterstock watermarked previews (EXCLUDE from training)
    # 5: Dreamstime watermarked previews (EXCLUDE from training)
    # 6: Alamy & iStock watermarked previews (EXCLUDE from training)
    section_policy = {
        1: ("free_open", ["white"]),
        2: ("free_open_mixed", None),  # parse exact multi-label pair from title
        3: ("commercial_nursery_copyright", ["white"]),
        4: ("commercial_watermarked_stock", ["white"]),
        5: ("commercial_watermarked_stock", ["white"]),
        6: ("commercial_watermarked_stock", None),
    }

    for page_idx, page in enumerate(reader.pages, start=1):
        if page_idx == 1:
            continue
        page_links: list[tuple[float, str]] = []
        annots = page.get("/Annots") or []
        for annot_ref in annots:
            annot = annot_ref.get_object()
            action = annot.get("/A")
            if action and "/URI" in action:
                rect = annot.get("/Rect")
                y_pos = float(rect[1]) if rect else 0.0
                page_links.append((y_pos, str(action["/URI"])))
        page_links.sort(key=lambda item: -item[0])

        text = page.extract_text() or ""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        page_items: list[dict[str, Any]] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            sec_match = re.match(r"^([1-6])\.\s+(.+)$", line)
            if sec_match:
                current_section_num = int(sec_match.group(1))
                current_section_title = sec_match.group(2).strip()
                i += 1
                continue

            item_match = re.match(r"^(\d{2})\.\s+(.+)$", line)
            if item_match:
                item_num = int(item_match.group(1))
                title = item_match.group(2).strip()
                source_line = ""
                if i + 1 < len(lines) and not re.match(r"^(\d{2}\.|[1-6]\.|Abrir|Catálogo|Observações)", lines[i + 1]):
                    source_line = lines[i + 1].strip()
                    i += 2
                else:
                    i += 1

                parts = [p.strip() for p in re.split(r"•|\s{2,}", source_line) if p.strip()]
                platform = parts[0] if parts else ""
                detail = " • ".join(parts[1:]) if len(parts) > 1 else ""

                policy, default_labels = section_policy.get(current_section_num, ("unknown", ["white"]))
                labels = list(default_labels) if default_labels else ["white"]
                low_title = title.lower()
                if "rosa" in low_title or "pink" in low_title:
                    if "pink_magenta" not in labels:
                        labels.append("pink_magenta")
                if "laranja" in low_title or "orange" in low_title:
                    if "orange" not in labels:
                        labels.append("orange")
                if "amarel" in low_title or "yellow" in low_title:
                    if "yellow" not in labels:
                        labels.append("yellow")
                if "vermelh" in low_title or "red" in low_title:
                    if "red" not in labels:
                        labels.append("red")

                page_items.append(
                    {
                        "catalog_id": item_num,
                        "page": page_idx,
                        "section_num": current_section_num,
                        "section_title": current_section_title,
                        "title": title,
                        "source_platform": platform,
                        "source_detail": detail,
                        "license_policy": policy,
                        "provisional_labels": sorted(set(labels)),
                        "url": None,
                    }
                )
                continue
            i += 1

        for item, (_, uri) in zip(page_items, page_links):
            item["url"] = uri
        entries.extend(page_items)

    entries.sort(key=lambda e: e["catalog_id"])
    return entries


def query_inaturalist_kalanchoe(
    per_page: int = 80,
    max_pages: int = 3,
    allowed_licenses: str = "cc0,cc-by,cc-by-sa",
) -> list[dict[str, Any]]:
    """Query iNaturalist official Research-Grade API for open-license Kalanchoe blossfeldiana photos."""
    results: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode(
            {
                "taxon_name": "Kalanchoe blossfeldiana",
                "quality_grade": "research",
                "photos": "true",
                "photo_license": allowed_licenses,
                "per_page": per_page,
                "page": page,
                "order_by": "votes",
            }
        )
        url = f"https://api.inaturalist.org/v1/observations?{params}"
        data = _http_get_json(url, timeout=30)
        obs_list = data.get("results") or []
        if not obs_list:
            break
        for obs in obs_list:
            obs_id = obs.get("id")
            obs_url = obs.get("uri") or f"https://www.inaturalist.org/observations/{obs_id}"
            user = obs.get("user") or {}
            author = user.get("name") or user.get("login") or "iNaturalist observer"
            desc = str(obs.get("description") or "")[:250]
            for p_idx, photo in enumerate((obs.get("photos") or [])[:2]):
                lic = str(photo.get("license_code") or "").lower()
                if lic not in {"cc0", "cc-by", "cc-by-sa"}:
                    continue
                square_url = str(photo.get("url") or "")
                if not square_url:
                    continue
                large_url = square_url.replace("/square.", "/large.").replace("square.", "large.")
                results.append(
                    {
                        "id": f"inat_{obs_id}_{p_idx}",
                        "obs_id": str(obs_id),
                        "title": f"iNaturalist Kalanchoe blossfeldiana #{obs_id}",
                        "page_url": obs_url,
                        "download_url": large_url,
                        "author": str(author),
                        "license": lic.upper(),
                        "description": desc,
                    }
                )
        time.sleep(0.6)
    return results
