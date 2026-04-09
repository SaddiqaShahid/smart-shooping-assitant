"""
Rainforest Agent — LangGraph node.

Calls the Rainforest Product Data API (Amazon search), optionally reuses a recent
SQLite cache, and bulk-inserts normalized rows for the retrieval agent.
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict

from database.db import (
    clear_rainforest_search_query,
    count_by_search_query,
    insert_products,
    max_timestamp_for_search_query,
)
from scraper.rainforest_api import search_products

logger = logging.getLogger(__name__)

# Minimum rows and maximum age to treat DB data as fresh without a new API call.
FRESH_HOURS = 1
FRESH_THRESHOLD = 8


def _normalize_search_term(state: Dict[str, Any]) -> str:
    """
    Derive the Amazon search string from workflow state.

    Prefers ``state['query']``; otherwise falls back to ``product_type`` or
    ``category`` inside ``preferences``, then ``\"general\"``.

    Args:
        state: Current LangGraph state.

    Returns:
        Non-empty search term string.
    """
    q = (state.get("query") or "").strip()
    if q:
        return q
    prefs = state.get("preferences") or {}
    return (
        (prefs.get("product_type") or prefs.get("category") or "")
        .strip()
        or "general"
    )


def _fresh_enough(normalized: str) -> bool:
    """
    Return True if enough recent Rainforest rows exist to skip a network request.

    Requires at least ``FRESH_THRESHOLD`` rows and a latest ``timestamp`` newer
    than ``FRESH_HOURS``.

    Args:
        normalized: Search term as stored in ``search_query``.

    Returns:
        Whether cache satisfies freshness rules.
    """
    if not normalized:
        return False
    if count_by_search_query(normalized) < FRESH_THRESHOLD:
        return False
    latest = max_timestamp_for_search_query(normalized)
    if not latest:
        return False
    try:
        ts = datetime.fromisoformat(latest.replace("Z", "+00:00"))
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)
        ref = datetime.utcnow()
        return (ref - ts) < timedelta(hours=FRESH_HOURS)
    except Exception:
        return False


def rainforest_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node: fetch Amazon search results and persist them.

    Sets ``scraping_category`` to the normalized term, ``scraping_source`` to one of
    ``rainforest_cache``, ``rainforest_live``, ``rainforest_empty``, or
    ``rainforest_error``, and on success fills ``rainforest_products`` (in-memory list).

    Args:
        state: Must include ``query`` and/or ``preferences`` for search derivation.

    Returns:
        Updated ``state``; may set ``error`` when the API key is missing or HTTP fails.
    """
    normalized = _normalize_search_term(state)
    state = {**state, "scraping_category": normalized}

    if _fresh_enough(normalized):
        logger.info("Using cached Rainforest data for %r", normalized)
        return {
            **state,
            "scraping_done": True,
            "scraping_source": "rainforest_cache",
            "rainforest_products": [],
        }

    products, err = search_products(normalized, number_of_results=20)
    if err:
        logger.warning("Rainforest: %s", err)
        return {
            **state,
            "scraping_done": True,
            "scraping_source": "rainforest_error",
            "rainforest_products": [],
            "error": err,
        }

    if not products:
        return {
            **state,
            "scraping_done": True,
            "scraping_source": "rainforest_empty",
            "rainforest_products": [],
        }

    clear_rainforest_search_query(normalized)
    ts = datetime.utcnow().isoformat()
    for p in products:
        p["search_query"] = normalized
        p["timestamp"] = ts
        p.setdefault("category", (state.get("preferences") or {}).get("category", ""))

    inserted = insert_products(products)
    logger.info("Rainforest stored %d products for %r", inserted, normalized)

    return {
        **state,
        "scraping_done": True,
        "scraping_source": "rainforest_live",
        "rainforest_products": products,
    }
