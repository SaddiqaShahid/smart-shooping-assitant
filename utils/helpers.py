"""
Miscellaneous helpers for formatting, avatar metadata, and lightweight analytics.

These functions are optional conveniences; core pipeline logic does not depend on them.
"""

import logging

logger = logging.getLogger(__name__)


def format_price(price: int, currency: str = "PKR") -> str:
    """
    Formats a price number into a human-readable string.

    Args:
        price: Price as integer.
        currency: Currency code string.

    Returns:
        A string such as ``"PKR 1,499"`` (uses comma thousands separators).
    """
    return f"{currency} {price:,}"


def get_star_rating(rating: float) -> str:
    """
    Converts a numeric rating to a star emoji representation.

    Args:
        rating: Float rating from 0 to 5.

    Returns:
        String of star emojis.
    """
    full = int(rating)
    half = 1 if (rating - full) >= 0.5 else 0
    empty = 5 - full - half
    return "⭐" * full + "✨" * half + "☆" * empty


def get_avatar_emoji(state: str) -> str:
    """
    Returns an emoji representing the avatar's current expression state.

    Args:
        state: One of 'thinking', 'happy', 'concerned', 'confident', 'idle'.

    Returns:
        Corresponding emoji string.
    """
    emoji_map = {
        "thinking": "🤔",
        "happy": "😊",
        "concerned": "😟",
        "confident": "😎",
        "idle": "🛍️",
        "processing": "⚙️",
    }
    return emoji_map.get(state, "🤖")


def get_avatar_gif_url(state: str) -> str:
    """
    Returns a URL or local reference to an avatar image/gif for each state.
    Uses publicly available placeholder images for demonstration.

    Args:
        state: Avatar state string.

    Returns:
        URL string for the avatar image.
    """
    # These are emoji-based SVG data URIs for self-contained avatars
    avatars = {
        "idle":       "https://em-content.zobj.net/source/google/387/shopping-cart_1f6d2.png",
        "thinking":   "https://em-content.zobj.net/source/google/387/thinking-face_1f914.png",
        "happy":      "https://em-content.zobj.net/source/google/387/smiling-face-with-sunglasses_1f60e.png",
        "concerned":  "https://em-content.zobj.net/source/google/387/worried-face_1f61f.png",
        "confident":  "https://em-content.zobj.net/source/google/387/star-struck_1f929.png",
        "processing": "https://em-content.zobj.net/source/google/387/gear_2699-fe0f.png",
    }
    return avatars.get(state, avatars["idle"])


def get_badge_color(rank: int) -> str:
    """
    Returns a color code for rank badges.

    Args:
        rank: Integer rank (1-based).

    Returns:
        Hex color string.
    """
    colors = {1: "#FFD700", 2: "#C0C0C0", 3: "#CD7F32"}
    return colors.get(rank, "#6C757D")


def truncate_text(text: str, max_len: int = 80) -> str:
    """
    Truncates text to max_len characters with ellipsis.

    Args:
        text: Input string.
        max_len: Maximum character length.

    Returns:
        Truncated string.
    """
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."


def build_summary_stats(products: list) -> dict:
    """
    Computes summary statistics for a list of products.

    Args:
        products: List of product dicts.

    Returns:
        Dict with min/max/avg price and average rating.
    """
    if not products:
        return {}

    prices = [p.get("price", 0) for p in products]
    ratings = [p.get("rating", 0) for p in products]

    return {
        "count": len(products),
        "min_price": min(prices),
        "max_price": max(prices),
        "avg_price": sum(prices) // len(prices),
        "avg_rating": round(sum(ratings) / len(ratings), 1),
        "top_rated": max(products, key=lambda x: x.get("rating", 0)).get("name", ""),
        "best_value": min(products, key=lambda x: x.get("price", 0)).get("name", ""),
    }


def clean_query(query: str) -> str:
    """
    Basic query sanitization.

    Args:
        query: Raw user input.

    Returns:
        Cleaned query string.
    """
    # Cap length to reduce prompt injection surface in downstream LLM calls.
    return query.strip()[:500]


def get_category_icon(category: str) -> str:
    """
    Returns an emoji icon for a product category.

    Args:
        category: Category string.

    Returns:
        Emoji string.
    """
    icons = {
        "smartphone": "📱",
        "laptop": "💻",
        "headphones": "🎧",
        "tablet": "📟",
        "camera": "📷",
        "other": "🛒",
    }
    return icons.get(category.lower(), "🛒")
