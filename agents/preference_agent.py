"""
Preference Agent — LangGraph node.

Uses an LLM (Groq preferred, OpenAI fallback) to turn free-text shopping queries into
structured JSON: budget, category, priorities, and constraints. Merges sidebar filters
from Streamlit (budget, min rating, currency) into the model output.
"""

import json
import logging
import re

from utils.openai_chat import clean_llm_json_text, openai_chat

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a shopping preference extraction assistant.
Given a user query, extract structured shopping preferences and return ONLY valid JSON (no markdown, no explanation).

Return this exact JSON structure:
{
  "budget_min": <number or null>,
  "budget_max": <number or null>,
  "currency": "USD",
  "category": "<smartphone|laptop|headphones|tablet|camera|other>",
  "preferences": ["<feature1>", "<feature2>", ...],
  "constraints": ["<constraint1>", ...],
  "use_case": "<gaming|productivity|photography|general|student|professional>",
  "brand_preference": ["<brand>"] or [],
  "priority": "<performance|battery|camera|price|display|build_quality>"
}

Rules:
- Default currency is USD (Amazon US). Use "PKR" only if the user clearly refers to rupees / PKR / lakh.
- If budget uses $ or "dollars" or "usd", set currency to "USD" and budget_max in dollars.
- If budget is "under X" or "less than X" (with $ or USD context), set budget_max = X, budget_min = 0
- If budget is "around X", set range as X * 0.8 to X * 1.2
- PKR: convert shorthand like "1 lakh" = 100000, "2 lakh" = 200000
- Infer category from context (e.g. "gaming" likely means laptop or phone)
- Extract all mentioned features as preferences
- Extract any deal-breakers as constraints
"""


def call_openai_preferences(user_query: str) -> dict:
    """
    Invoke the chat LLM with ``SYSTEM_PROMPT`` and parse JSON preferences.

    Args:
        user_query: Raw user text from the search box.

    Returns:
        Preference dictionary. On JSON or network errors, returns
        :func:`get_fallback_preferences` instead of raising.
    """
    logger.info("[PreferenceAgent] Processing query: %s", user_query)

    try:
        raw_text = openai_chat(SYSTEM_PROMPT, user_query, max_tokens=1000)
        raw_text = clean_llm_json_text(raw_text)
        preferences = json.loads(raw_text)
        logger.info("[PreferenceAgent] Extracted preferences: %s", preferences)
        return preferences

    except Exception as e:
        logger.error("[PreferenceAgent] LLM error: %s", e)
        return get_fallback_preferences(user_query)


def get_fallback_preferences(query: str) -> dict:
    """
    Rule-based fallback preference extractor when API call fails.

    Args:
        query: Raw user query string.

    Returns:
        A dict with basic extracted preferences using regex patterns.
    """
    logger.warning("[PreferenceAgent] Using fallback rule-based extraction")
    query_lower = query.lower()

    # Budget extraction (USD default; PKR when clearly indicated)
    budget_max = None
    budget_min = 0
    currency = "USD"
    if any(x in query_lower for x in ["pkr", "rs.", "rs ", "rupee", "lakh", "lac "]):
        currency = "PKR"

    usd_patterns = [
        (r"under\s+\$?\s*(\d[\d,]*)", "max"),
        (r"less\s+than\s+\$?\s*(\d[\d,]*)", "max"),
        (r"below\s+\$?\s*(\d[\d,]*)", "max"),
        (r"budget\s+(?:of\s+)?\$?\s*(\d[\d,]*)", "max"),
        (r"\$\s*(\d[\d,]*)\s*(?:usd|dollars?)?", "max"),
        (r"(\d[\d,]*)\s*(?:usd|dollars?)\b", "max"),
    ]
    pkr_patterns = [
        (r"under\s+(?:rs\.?\s*)?(\d[\d,]*)", "max"),
        (r"less\s+than\s+(?:rs\.?\s*)?(\d[\d,]*)", "max"),
        (r"below\s+(?:rs\.?\s*)?(\d[\d,]*)", "max"),
        (r"(\d+)\s*lakh", "lakh"),
        (r"budget\s+(?:of\s+)?(?:rs\.?\s*)?(\d[\d,]*)", "max"),
    ]
    patterns = pkr_patterns if currency == "PKR" else usd_patterns
    for pattern, mode in patterns:
        match = re.search(pattern, query_lower)
        if match:
            val = match.group(1).replace(",", "")
            num = int(val)
            if mode == "lakh":
                budget_max = num * 100000
                currency = "PKR"
            else:
                budget_max = num
            break

    # Category detection
    category = "other"
    if any(w in query_lower for w in ["phone", "smartphone", "mobile"]):
        category = "smartphone"
    elif any(w in query_lower for w in ["laptop", "notebook", "computer"]):
        category = "laptop"
    elif any(w in query_lower for w in ["headphone", "earphone", "earbuds"]):
        category = "headphones"

    # Feature extraction
    feature_keywords = [
        "gaming", "battery", "camera", "performance", "display", "lightweight",
        "programming", "coding", "fast charging", "5g", "waterproof", "slim",
        "amoled", "oled", "144hz", "120hz", "rtx", "gpu", "ram", "storage"
    ]
    preferences = [kw for kw in feature_keywords if kw in query_lower]

    # Use-case detection
    use_case = "general"
    if "gaming" in query_lower:
        use_case = "gaming"
    elif any(w in query_lower for w in ["programming", "coding", "developer", "work"]):
        use_case = "productivity"
    elif "student" in query_lower:
        use_case = "student"

    return {
        "budget_min": budget_min,
        "budget_max": budget_max,
        "currency": currency,
        "category": category,
        "preferences": preferences,
        "constraints": [],
        "use_case": use_case,
        "brand_preference": [],
        "priority": "performance" if "gaming" in query_lower else "price"
    }


def run(state: dict) -> dict:
    """
    LangGraph node: populate ``state['preferences']`` from the user message.

    Reads ``user_query`` or ``query``. Preserves UI-supplied ``budget``,
    ``min_rating``, ``product_type``, and ``currency`` when present under
    ``state['preferences']`` before the LLM runs.

    Args:
        state: Workflow state; must include a non-empty query in one of the keys above.

    Returns:
        Updated ``state`` with ``preferences``, ``agent_status``, and UX fields;
        or an error state if the query is blank.
    """
    user_query = (state.get("user_query") or state.get("query") or "").strip()

    if not user_query.strip():
        logger.warning("[PreferenceAgent] Empty query received")
        state["preferences"] = None
        state["agent_status"] = "error"
        state["error_message"] = "Empty query provided."
        return state

    preferences = call_openai_preferences(user_query)
    prior = state.get("preferences") or {}
    if isinstance(prior, dict):
        if prior.get("budget") is not None:
            preferences["budget"] = prior["budget"]
            preferences["budget_max"] = prior.get("budget_max") or prior["budget"]
        if prior.get("min_rating") is not None:
            preferences["min_rating"] = prior["min_rating"]
        if prior.get("product_type"):
            preferences.setdefault("product_type", prior["product_type"])
        if prior.get("currency"):
            preferences["currency"] = str(prior["currency"]).upper()

    preferences.setdefault("currency", "USD")

    state["preferences"] = preferences
    state["agent_status"] = "preferences_extracted"
    state["avatar_state"] = "thinking"
    state["progress_message"] = "✅ Preferences extracted. Finding matching products..."

    logger.info("[PreferenceAgent] State updated with preferences")
    return state


preference_agent = run
