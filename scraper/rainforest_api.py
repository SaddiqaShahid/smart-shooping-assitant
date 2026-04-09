"""
Client for the Rainforest Product Data API (Amazon search and single-product lookups).

Maps JSON payloads into flat dicts compatible with :func:`database.db.insert_products`.
Loads ``RAINFOREST_API_KEY`` (and optional ``AMAZON_DOMAIN``) from the environment
or a project-root ``.env`` file.

API reference: https://www.rainforestapi.com/docs/product-data-api/parameters/search
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

logger = logging.getLogger(__name__)

RAINFOREST_URL = "https://api.rainforestapi.com/request"

DEFAULT_AMAZON_DOMAIN = "amazon.com"
DEFAULT_TIMEOUT = 60


def _parse_price_value(item: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    """
    Parse ``price`` from a Rainforest item, which may be a dict or a scalar.

    Args:
        item: Raw search or product object from the API.

    Returns:
        ``(value, currency_code)`` with ``None`` parts when parsing fails.
    """
    price = item.get("price")
    if price is None:
        return None, None
    if isinstance(price, dict):
        val = price.get("value")
        if val is not None:
            try:
                return float(val), price.get("currency") or price.get("symbol")
            except (TypeError, ValueError):
                pass
        raw = price.get("raw")
        if raw:
            try:
                cleaned = "".join(c for c in str(raw) if c.isdigit() or c == ".")
                return (float(cleaned), price.get("currency")) if cleaned else (None, None)
            except ValueError:
                return None, price.get("currency")
    try:
        return float(price), None
    except (TypeError, ValueError):
        return None, None


def _parse_rating(item: Dict[str, Any]) -> Optional[float]:
    """
    Extract a float star rating from mixed API types (number or string like ``4.5 out of 5``).

    Args:
        item: Raw API object containing optional ``rating`` key.

    Returns:
        Parsed float, or ``None`` if missing or invalid.
    """
    r = item.get("rating")
    if r is None:
        return None
    if isinstance(r, (int, float)):
        return float(r)
    try:
        return float(str(r).strip().split()[0])
    except (ValueError, IndexError):
        return None


def _parse_reviews_count(item: Dict[str, Any]) -> Optional[int]:
    """
    Read total review count from whichever field the API populated.

    Args:
        item: Raw API object.

    Returns:
        Integer count, or ``None`` if no usable field exists.
    """
    for key in ("ratings_total", "reviews_count", "num_ratings"):
        v = item.get(key)
        if v is None:
            continue
        if isinstance(v, int):
            return v
        try:
            s = str(v).replace(",", "").strip()
            return int("".join(c for c in s if c.isdigit()) or 0) or None
        except ValueError:
            continue
    return None


def _product_url(item: Dict[str, Any], amazon_domain: str) -> str:
    """
    Build a canonical product URL from ``link``, ``url``, or ``asin``.

    Args:
        item: API row with optional ``link``, ``url``, or ``asin``.
        amazon_domain: Host such as ``amazon.com`` (without scheme).

    Returns:
        Absolute ``https`` URL, or empty string if nothing is derivable.
    """
    link = item.get("link") or item.get("url") or ""
    if link:
        return link
    asin = item.get("asin")
    if asin:
        root = amazon_domain if amazon_domain.startswith("http") else f"https://www.{amazon_domain}"
        return f"{root}/dp/{asin}"
    return ""


def _image_url(item: Dict[str, Any]) -> str:
    """
    Normalize ``image`` which may be a string URL or a nested dict with ``link``.

    Args:
        item: API row.

    Returns:
        Image URL string, or empty string.
    """
    img = item.get("image")
    if isinstance(img, str):
        return img
    if isinstance(img, dict):
        return img.get("link") or img.get("url") or ""
    return ""


def parse_search_item(item: Dict[str, Any], amazon_domain: str) -> Dict[str, Any]:
    """
    Convert one Rainforest search (or merged product) row into the app's product schema.

    Args:
        item: Dict from ``search_results`` or merged product payload.
        amazon_domain: Amazon hostname for link construction.

    Returns:
        Dict with keys ``name``, ``asin``, ``price``, ``currency``, ``rating``,
        ``reviews_count``, ``url``, ``image_url``, ``brand``, ``features``,
        ``key_features``, and ``source='rainforest_amazon'``.
    """
    title = (item.get("title") or item.get("name") or "Unknown").strip()
    asin = item.get("asin") or ""
    price, currency = _parse_price_value(item)
    rating = _parse_rating(item)
    reviews = _parse_reviews_count(item)
    brand = item.get("brand") or ""
    if not brand and isinstance(item.get("manufacturer"), str):
        brand = item["manufacturer"]

    return {
        "name": title,
        "asin": asin,
        "price": price,
        "currency": currency or "USD",
        "rating": rating,
        "reviews_count": reviews,
        "category": "",
        "url": _product_url(item, amazon_domain),
        "image_url": _image_url(item),
        "brand": brand,
        "features": [],
        "key_features": [brand] if brand else [],
        "source": "rainforest_amazon",
    }


def search_products(
    query: str,
    *,
    api_key: Optional[str] = None,
    amazon_domain: Optional[str] = None,
    number_of_results: int = 20,
    timeout: int = DEFAULT_TIMEOUT,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Execute ``type=search`` against Rainforest and normalize organic results.

    Args:
        query: Amazon search keywords.
        api_key: Optional override; defaults to ``RAINFOREST_API_KEY``.
        amazon_domain: Optional override; defaults to ``AMAZON_DOMAIN`` or ``amazon.com``.
        number_of_results: Clamped between 1 and 50.
        timeout: HTTP timeout in seconds.

    Returns:
        ``(products, error)`` where ``error`` is ``None`` on success. An empty
        ``products`` list with ``error is None`` means the API succeeded but
        returned no parseable rows.
    """
    key = (api_key or os.getenv("RAINFOREST_API_KEY", "") or "").strip()
    if not key:
        return [], "RAINFOREST_API_KEY is not set."

    q = (query or "").strip()
    if not q:
        return [], "Empty search query."

    domain = (amazon_domain or os.getenv("AMAZON_DOMAIN", DEFAULT_AMAZON_DOMAIN)).strip()
    params: Dict[str, Any] = {
        "api_key": key,
        "type": "search",
        "amazon_domain": domain,
        "search_term": q,
        "number_of_results": min(max(number_of_results, 1), 50),
    }

    try:
        resp = requests.get(RAINFOREST_URL, params=params, timeout=timeout)
    except requests.RequestException as e:
        logger.exception("Rainforest request failed: %s", e)
        return [], f"Network error calling Rainforest API: {e}"

    if resp.status_code == 429:
        logger.warning("Rainforest rate limit (429)")
        return [], "Rainforest API rate limit exceeded. Please try again shortly."

    if resp.status_code >= 400:
        logger.warning("Rainforest HTTP %s: %s", resp.status_code, resp.text[:500])
        return [], f"Rainforest API error (HTTP {resp.status_code})."

    try:
        data = resp.json()
    except ValueError:
        return [], "Invalid JSON from Rainforest API."

    info = data.get("request_info") or {}
    if not info.get("success", True):
        return [], str(info.get("message") or "Rainforest request was not successful.")

    raw_results = data.get("search_results") or []
    if not raw_results and info.get("success", True):
        logger.warning(
            "Rainforest: empty search_results for term=%r domain=%r top_keys=%s",
            q,
            domain,
            list(data.keys()),
        )

    flattened: List[Dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        nested = item.get("product")
        if isinstance(nested, dict):
            merged = {**nested, **{k: v for k, v in item.items() if k != "product"}}
            flattened.append(merged)
        else:
            flattened.append(item)
    products = [parse_search_item(item, domain) for item in flattened]
    products = [p for p in products if p.get("name") and p["name"] != "Unknown"]

    if not products:
        return [], None

    return products, None


def fetch_product_by_asin(
    asin: str,
    *,
    api_key: Optional[str] = None,
    amazon_domain: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Execute ``type=product`` for a single ASIN (detail page).

    Mirrors the official GET pattern::

        params = dict(api_key=..., type='product', asin='B0...', amazon_domain='amazon.com')

    Args:
        asin: Ten-character Amazon ASIN.
        api_key: Optional override for ``RAINFOREST_API_KEY``.
        amazon_domain: Storefront host.
        timeout: HTTP timeout in seconds.

    Returns:
        ``(product_dict, None)`` on success, or ``(None, error_message)``.
        ``product_dict`` matches :func:`parse_search_item` plus feature bullets when present.
    """
    key = (api_key or os.getenv("RAINFOREST_API_KEY", "") or "").strip()
    if not key:
        return None, "RAINFOREST_API_KEY is not set."

    aid = (asin or "").strip().upper()
    if not aid or not re.match(r"^[A-Z0-9]{10}$", aid):
        return None, "Invalid or missing ASIN (expect 10-character alphanumeric)."

    domain = (amazon_domain or os.getenv("AMAZON_DOMAIN", DEFAULT_AMAZON_DOMAIN)).strip()
    params: Dict[str, Any] = {
        "api_key": key,
        "type": "product",
        "asin": aid,
        "amazon_domain": domain,
    }

    try:
        resp = requests.get(RAINFOREST_URL, params=params, timeout=timeout)
    except requests.RequestException as e:
        logger.exception("Rainforest product request failed: %s", e)
        return None, f"Network error: {e}"

    if resp.status_code == 429:
        return None, "Rainforest API rate limit exceeded."

    if resp.status_code >= 400:
        return None, f"Rainforest API error (HTTP {resp.status_code})."

    try:
        data = resp.json()
    except ValueError:
        return None, "Invalid JSON from Rainforest API."

    info = data.get("request_info") or {}
    if not info.get("success", True):
        return None, str(info.get("message") or "Request was not successful.")

    raw = data.get("product")
    if not isinstance(raw, dict):
        return None, "No product object in response."

    merged = {**raw}
    mi = raw.get("main_image")
    if mi and not merged.get("image"):
        merged["image"] = mi.get("link") if isinstance(mi, dict) else mi
    buybox = raw.get("buybox_winner")
    if isinstance(buybox, dict):
        if buybox.get("price") and not raw.get("price"):
            merged["price"] = buybox["price"]

    normalized = parse_search_item(merged, domain)
    normalized["asin"] = raw.get("asin") or aid
    bullets = raw.get("feature_bullets") or raw.get("feature_bullets_flat")
    if isinstance(bullets, list):
        normalized["features"] = [str(b) for b in bullets[:12]]
        normalized["key_features"] = normalized["features"][:5]
    return normalized, None
