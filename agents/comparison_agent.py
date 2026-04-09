"""
Comparison Agent — LangGraph node.

Ranks retrieved products using weighted scores (rating, price value, relevance)
and builds a flat list of rows suitable for tabular UI display.
"""

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def normalize(value: float, min_val: float, max_val: float) -> float:
    """
    Map ``value`` linearly into the interval ``[0, 1]`` using ``min_val`` and ``max_val``.

    When the range collapses (``min_val == max_val``), returns ``0.5`` so downstream
    weights remain stable.

    Args:
        value: Observed value (e.g. price or rating).
        min_val: Minimum observed across the current product batch.
        max_val: Maximum observed across the current product batch.

    Returns:
        Float in ``[0, 1]`` (or ``0.5`` if ``min_val == max_val``).
    """
    if max_val == min_val:
        return 0.5
    return (value - min_val) / (max_val - min_val)


def compute_comparison_scores(products: List[Dict[str, Any]], preferences: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Attach a composite ``comparison_score`` and human-readable ``comparison_breakdown`` to each product.

    Weight presets depend on ``preferences['priority']`` (e.g. ``price`` boosts price_value weight).
    Reuses ``relevance_score`` from the retrieval stage as a proxy for feature/query alignment.

    Args:
        products: Non-empty list of product dicts from retrieval.
        preferences: Structured preferences including optional ``priority`` key.

    Returns:
        New list of product dicts (copies) sorted by ``comparison_score`` descending.
        Returns an empty list if ``products`` is empty.
    """
    if not products:
        return []

    prices = [p.get("price", 0) for p in products]
    ratings = [p.get("rating", 0) for p in products]
    relevance_scores = [p.get("relevance_score", 0) for p in products]

    min_price, max_price = min(prices), max(prices)
    min_rating, max_rating = min(ratings), max(ratings)
    min_rel, max_rel = min(relevance_scores), max(relevance_scores)

    priority = preferences.get("priority", "price")

    # User-stated priority shifts emphasis between rating, price, and relevance.
    weight_map = {
        "performance": {"rating": 0.35, "price_value": 0.15, "feature": 0.35, "relevance": 0.15},
        "battery": {"rating": 0.20, "price_value": 0.20, "feature": 0.40, "relevance": 0.20},
        "camera": {"rating": 0.20, "price_value": 0.20, "feature": 0.40, "relevance": 0.20},
        "price": {"rating": 0.20, "price_value": 0.40, "feature": 0.20, "relevance": 0.20},
        "display": {"rating": 0.20, "price_value": 0.20, "feature": 0.40, "relevance": 0.20},
        "build_quality": {"rating": 0.30, "price_value": 0.10, "feature": 0.40, "relevance": 0.20},
    }
    weights = weight_map.get(
        priority, {"rating": 0.25, "price_value": 0.25, "feature": 0.30, "relevance": 0.20}
    )

    scored_products: List[Dict[str, Any]] = []
    for product in products:
        rating_score = normalize(product.get("rating", 0), min_rating, max_rating)
        # Lower shelf price is treated as better "value" within the retrieved set.
        price_score = 1.0 - normalize(product.get("price", 0), min_price, max_price)
        feature_score = normalize(product.get("relevance_score", 0), min_rel, max_rel)
        rel_score = normalize(product.get("relevance_score", 0), min_rel, max_rel)

        composite = (
            weights["rating"] * rating_score
            + weights["price_value"] * price_score
            + weights["feature"] * feature_score
            + weights["relevance"] * rel_score
        )

        product = product.copy()
        product["comparison_score"] = round(composite, 4)
        product["comparison_breakdown"] = {
            "rating_score": round(rating_score * 10, 1),
            "value_score": round(price_score * 10, 1),
            "feature_score": round(feature_score * 10, 1),
            "overall": round(composite * 10, 1),
        }
        scored_products.append(product)

    scored_products.sort(key=lambda x: x["comparison_score"], reverse=True)

    logger.info("[ComparisonAgent] Ranked %d products", len(scored_products))
    for i, p in enumerate(scored_products[:5]):
        logger.debug("  #%d %s → score=%.4f", i + 1, p["name"], p["comparison_score"])

    return scored_products


def build_comparison_table(products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert scored products into display rows (rank, formatted reviews, URLs).

    Args:
        products: Output of :func:`compute_comparison_scores`, ordered best-first.

    Returns:
        List of plain dicts safe for JSON or HTML table rendering.
    """
    table: List[Dict[str, Any]] = []
    for rank, product in enumerate(products, 1):
        key_features = product.get("key_features", [])
        feature_str = " • ".join(key_features[:3]) if key_features else "N/A"
        reviews = product.get("reviews_count")
        reviews_str = f"{reviews:,}" if isinstance(reviews, int) else (str(reviews) if reviews else "—")
        table.append(
            {
                "rank": rank,
                "name": product.get("name", ""),
                "brand": product.get("brand", ""),
                "price": product.get("price", 0),
                "currency": product.get("currency", ""),
                "rating": product.get("rating", 0),
                "reviews_count": reviews,
                "reviews_display": reviews_str,
                "key_features": feature_str,
                "score": product.get("comparison_breakdown", {}).get("overall", 0),
                "url": product.get("url", "#"),
                "image_url": product.get("image_url", ""),
                "category": product.get("category", ""),
            }
        )
    return table


def run(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node: score products and populate comparison fields on ``state``.

    Mutates and returns the same ``state`` dict. On empty input, clears comparison
    outputs and sets ``agent_status`` / ``error_message`` for downstream handling.

    Args:
        state: Must include ``retrieved_products`` and ``preferences``.

    Returns:
        The updated ``state`` with ``compared_products``, ``comparison_table``,
        and optional UI fields such as ``progress_message``.
    """
    products = state.get("retrieved_products", [])
    preferences = state.get("preferences", {})

    if not products:
        logger.warning("[ComparisonAgent] No products to compare")
        state["compared_products"] = []
        state["comparison_table"] = []
        state["agent_status"] = "error"
        state["error_message"] = "No products found to compare."
        return state

    compared = compute_comparison_scores(products, preferences)
    table = build_comparison_table(compared)

    state["compared_products"] = compared
    state["comparison_table"] = table
    state["agent_status"] = "comparison_done"
    state["avatar_state"] = "thinking"
    state["progress_message"] = "✅ Products compared and ranked. Generating final recommendations..."

    logger.info(
        "[ComparisonAgent] Comparison complete. Top: %s",
        compared[0]["name"] if compared else "N/A",
    )
    return state


# LangGraph registers this callable as the ``comparison`` node.
comparison_agent = run
