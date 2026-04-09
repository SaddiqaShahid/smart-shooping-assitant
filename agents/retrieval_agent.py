"""
Retrieval Agent — LangGraph node.

Loads products that were persisted by the Rainforest pipeline from SQLite, applies
optional budget and rating filters consistent with Amazon USD pricing, and enriches
rows with ``relevance_score`` and stable ``id`` fields for the comparison step.
"""

import logging
from typing import Any, Dict, List

from database.db import count_by_search_query, query_products

logger = logging.getLogger(__name__)

# Matches ``source`` set in ``scraper.rainforest_api.parse_search_item``.
RAINFOREST_SOURCE = "rainforest_amazon"


def _relevance_score(query: str, name: str, category: str = "") -> float:
    """
    Simple token-overlap score between the user query and product title/category.

    Args:
        query: Raw or normalized user search text.
        name: Product title.
        category: Optional category string from preferences (concatenated for matching).

    Returns:
        Float in ``[0, 1]``: fraction of query tokens that appear in ``name`` or ``category``.
    """
    if not query:
        return 0.0
    q_tokens = set(query.lower().split())
    text = f"{name} {category}".lower()
    if not q_tokens:
        return 0.0
    hits = sum(1 for t in q_tokens if t in text)
    return hits / len(q_tokens)


def retrieval_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node: query SQLite and write ``retrieved_products`` on ``state``.

    Resolves the search key from ``scraping_category``, ``query``, or preferences.
    Applies ``max_price`` only when preferences indicate USD, so PKR sidebar values
    do not strip valid Amazon USD listings.

    Args:
        state: Workflow state after Rainforest; expects ``preferences`` and
            ``scraping_category`` / ``query``.

    Returns:
        Updated ``state`` including ``retrieved_products`` (at most 20 items),
        sorted by relevance then rating.
    """
    preferences: Dict[str, Any] = state.get("preferences", {})
    search_key: str = (
        state.get("scraping_category", "").strip()
        or (state.get("query") or "").strip()
        or str(preferences.get("product_type", "") or "")
        or str(preferences.get("category", "") or "")
        or ""
    )
    category: str = str(preferences.get("category", "") or "")

    budget = preferences.get("budget") or preferences.get("budget_max") or preferences.get("max_price")
    min_rating = preferences.get("min_rating")

    max_price: float | None = None
    if budget:
        try:
            budget_str = str(budget).lower().replace("k", "000").replace(",", "")
            digits = "".join(c for c in budget_str if c.isdigit() or c == ".")
            max_price = float(digits) if digits else None
        except Exception:
            pass

    pref_currency = str(preferences.get("currency") or "USD").upper()
    # Amazon list prices are USD in the default Rainforest domain; skip cap if not USD.
    apply_price_cap = max_price is not None and pref_currency == "USD"

    products: List[Dict[str, Any]] = []
    if search_key and count_by_search_query(search_key) > 0:
        products = query_products(
            search_query=search_key,
            category=None,
            max_price=max_price if apply_price_cap else None,
            min_rating=float(min_rating) if min_rating else None,
            source=RAINFOREST_SOURCE,
            limit=40,
        )
        logger.info("Retrieved %d Rainforest-backed products from DB", len(products))
    elif category:
        products = query_products(
            category=category,
            max_price=max_price if apply_price_cap else None,
            min_rating=float(min_rating) if min_rating else None,
            source=RAINFOREST_SOURCE,
            limit=40,
        )

    raw_q = (state.get("query") or search_key or "").strip()
    enriched: List[Dict[str, Any]] = []
    for p in products:
        row = dict(p)
        row["relevance_score"] = _relevance_score(raw_q, row.get("name") or "", category)
        aid = row.get("asin") or ""
        row["id"] = aid if aid else row.get("url") or row.get("name")
        if not row.get("key_features"):
            feats = list(row.get("features") or [])
            if row.get("brand"):
                feats = [row["brand"]] + feats
            row["key_features"] = feats[:5]
        enriched.append(row)
    products = enriched

    products.sort(
        key=lambda x: (x.get("relevance_score", 0), x.get("rating") or 0),
        reverse=True,
    )
    products = products[:20]

    if not products and state.get("error"):
        logger.warning("No products in DB; upstream error: %s", state.get("error"))

    return {
        **state,
        "retrieved_products": products,
    }
