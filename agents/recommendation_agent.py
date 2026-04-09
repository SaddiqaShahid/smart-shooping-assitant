"""
Recommendation Agent — LangGraph node.

Takes ranked ``compared_products``, asks an LLM for JSON-formatted explanations
(pros, cons, verdict), merges rows back for the UI, and sets ``final_summary``.
Falls back to template text if the LLM call fails.
"""

import json
import logging
import re

from utils.openai_chat import clean_llm_json_text, openai_chat

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert shopping advisor. Given user preferences and a list of ranked products, 
generate personalized recommendations.

Return ONLY valid JSON (no markdown, no extra text) in this structure:
{
  "recommendations": [
    {
      "id": "<product_id>",
      "name": "<product_name>",
      "rank": 1,
      "headline": "<one-line compelling reason to buy>",
      "explanation": "<2-3 sentences explaining why this product matches the user's needs>",
      "pros": ["<pro1>", "<pro2>", "<pro3>"],
      "cons": ["<con1>", "<con2>"],
      "verdict": "<Best for X users / Best value / Premium pick>"
    }
  ],
  "general_advice": "<2-3 sentences of general shopping advice based on the query>",
  "trade_off_summary": "<1-2 sentences about key trade-offs the user should consider>",
  "avatar_message": "<Short, friendly 1-2 sentence message from the AI assistant summarizing top picks>"
}
"""


def call_openai_recommendations(preferences: dict, top_products: list) -> dict:
    """
    Build a prompt from preferences and top products, then parse recommendation JSON.

    Args:
        preferences: Structured user preferences from the preference agent.
        top_products: Up to five compared product dicts (already scored).

    Returns:
        Parsed dict with ``recommendations``, ``general_advice``, etc.
        On failure, returns :func:`build_fallback_recommendations`.
    """
    # Build a compact product summary for the prompt
    product_summaries = []
    for i, p in enumerate(top_products):
        product_summaries.append({
            "id": p.get("id"),
            "name": p.get("name"),
            "brand": p.get("brand"),
            "price": p.get("price"),
            "rating": p.get("rating"),
            "key_features": p.get("key_features", []),
            "comparison_score": p.get("comparison_score"),
            "pros": p.get("pros", []),
            "cons": p.get("cons", []),
        })

    user_message = f"""User preferences:
{json.dumps(preferences, indent=2)}

Top ranked products (in order):
{json.dumps(product_summaries, indent=2)}

Generate personalized recommendations explaining why each product suits this user."""

    try:
        raw_text = openai_chat(SYSTEM_PROMPT, user_message, max_tokens=1500)
        raw_text = clean_llm_json_text(raw_text)
        result = json.loads(raw_text)
        logger.info(
            "[RecommendationAgent] Generated %d recommendations",
            len(result.get("recommendations", [])),
        )
        return result

    except Exception as e:
        logger.error("[RecommendationAgent] LLM error: %s", e)
        return build_fallback_recommendations(top_products, preferences)


def build_fallback_recommendations(products: list, preferences: dict) -> dict:
    """
    Builds rule-based fallback recommendations without API call.

    Args:
        products: List of ranked products.
        preferences: User preference dict.

    Returns:
        Structured recommendation dict.
    """
    logger.warning("[RecommendationAgent] Using fallback recommendations")
    recs = []
    for i, p in enumerate(products[:5]):
        verdict_map = {0: "🥇 Best Overall Pick", 1: "🥈 Runner-Up", 2: "🥉 Budget-Friendly Option"}
        verdict = verdict_map.get(i, f"#{i+1} Recommended")

        recs.append({
            "id": p.get("id"),
            "name": p.get("name"),
            "rank": i + 1,
            "headline": f"Ranked #{i+1} based on your requirements",
            "explanation": (
                f"The {p['name']} scores well for your needs with a rating of {p.get('rating')}/5"
                + (
                    f" at {p.get('currency') or 'USD'} {p['price']:,.2f}."
                    if p.get("price") is not None
                    else "."
                )
                + f" It offers: {', '.join(str(x) for x in (p.get('key_features') or [])[:3])}."
            ),
            "pros": p.get("pros", [])[:3],
            "cons": p.get("cons", [])[:2],
            "verdict": verdict
        })

    top_name = products[0]['name'] if products else "the top option"
    return {
        "recommendations": recs,
        "general_advice": (
            f"Based on your requirements, focus on {preferences.get('priority', 'value')} "
            f"as your key decision factor. Compare the top options carefully before purchasing."
        ),
        "trade_off_summary": (
            "Higher-priced options generally offer better performance and build quality, "
            "while budget options provide good value for essential needs."
        ),
        "avatar_message": (
            f"I found {len(recs)} great options for you! {top_name} stands out as the top pick "
            f"based on your preferences."
        )
    }


def run(state: dict) -> dict:
    """
    LangGraph node: produce ``recommendations`` and summary strings on ``state``.

    Enriches each LLM recommendation with the full product row matched by ``id``
    (typically ASIN) so the Streamlit layer can show price, URL, and rating.

    Args:
        state: Must include ``compared_products`` and ``preferences``.

    Returns:
        Updated ``state``; clears recommendations and sets error fields if no products.
    """
    products = state.get("compared_products", [])
    preferences = state.get("preferences", {})

    if not products:
        logger.warning("[RecommendationAgent] No compared products available")
        state["recommendations"] = []
        state["agent_status"] = "error"
        state["error_message"] = "No products available for recommendation."
        return state

    # Select top 5 for recommendation
    top_products = products[:5]

    result = call_openai_recommendations(preferences, top_products)

    # Merge product data into recommendations for full display
    product_map = {p["id"]: p for p in products}
    enriched_recs = []
    for rec in result.get("recommendations", []):
        pid = rec.get("id")
        base_product = product_map.get(pid, {})
        enriched_recs.append({**base_product, **rec})

    state["recommendations"] = enriched_recs
    state["general_advice"] = result.get("general_advice", "")
    state["trade_off_summary"] = result.get("trade_off_summary", "")
    state["avatar_message"] = result.get("avatar_message", "Here are your top recommendations!")
    state["final_summary"] = (
        f"{state['avatar_message']}\n\n{state.get('general_advice', '')}".strip()
    )
    state["agent_status"] = "complete"
    state["avatar_state"] = "happy"
    state["progress_message"] = "✅ Recommendations ready!"

    logger.info("[RecommendationAgent] Recommendations complete")
    return state


recommendation_agent = run
