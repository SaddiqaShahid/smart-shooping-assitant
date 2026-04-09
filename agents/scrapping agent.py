"""
Legacy scraping LangGraph node (Daraz HTML + SQLite).

This module is **not** referenced by the default ``graph.workflow`` pipeline, which
uses :mod:`agents.rainforest_agent` instead. Kept for backward compatibility with
older assignments that imported ``scraping_agent`` from a file with this name.

Note: Imports ``daraz_scrapper`` (spelling on disk).
"""

import logging
from typing import Any, Dict

from database.db import clear_old_products, count_by_category, insert_products
from scraper.daraz_scrapper import scrape_with_fallback

logger = logging.getLogger(__name__)

# Minimum cached rows before skipping a new network scrape.
FRESHNESS_THRESHOLD = 5


def scraping_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Decide whether to scrape Daraz or reuse SQLite cache, then insert fresh rows.

    Args:
        state: Expected keys include ``preferences``, ``query``.

    Returns:
        Updated ``state`` with ``scraping_done``, ``scraping_source``, and
        ``scraping_category`` describing the action taken.
    """
    preferences: Dict = state.get("preferences", {})
    query: str = state.get("query", "")

    category = (
        preferences.get("category")
        or preferences.get("product_type")
        or query
        or "general"
    )

    existing_count = count_by_category(category)
    logger.info("DB has %d products for category=%r", existing_count, category)

    if existing_count >= FRESHNESS_THRESHOLD:
        logger.info("Using cached DB data — no scraping needed.")
        return {
            **state,
            "scraping_done": True,
            "scraping_source": "db_cache",
            "scraping_category": category,
        }

    logger.info("Scraping live data for %r...", category)
    try:
        clear_old_products(category)
        products = scrape_with_fallback(category)
        inserted = insert_products(products)
        source = "live" if any(p.get("source") == "daraz.pk" for p in products) else "fallback"
        logger.info("Inserted %d products (source=%s)", inserted, source)
    except Exception as e:
        logger.error("Scraping agent error: %s", e)
        source = "fallback"

    return {
        **state,
        "scraping_done": True,
        "scraping_source": source,
        "scraping_category": category,
    }
