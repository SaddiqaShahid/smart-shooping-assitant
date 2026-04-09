"""
Legacy Daraz.pk HTML scraper (optional / not used by the default Rainforest workflow).

Fetches listing pages with ``requests`` and parses product cards with BeautifulSoup.
Provides a mock-data fallback so older demos keep working if the site layout changes.
"""

import requests
from bs4 import BeautifulSoup
import time
import random
import logging
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

HEADERS_POOL = [
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    },
    {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
                      "(KHTML, like Gecko) Version/17.0 Safari/605.1.15",
        "Accept-Language": "en-GB,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    },
]


def _get_headers() -> Dict:
    """Return a random browser-like header dict to reduce simple bot blocking."""
    return random.choice(HEADERS_POOL)


def _parse_price(raw: str) -> Optional[float]:
    """
    Parse a Daraz price label (e.g. ``Rs. 12,345``) into a float.

    Args:
        raw: Raw text extracted from a listing card.

    Returns:
        Parsed amount, or ``None`` if parsing fails.
    """
    try:
        cleaned = raw.replace("Rs.", "").replace(",", "").replace(" ", "").strip()
        return float(cleaned)
    except Exception:
        return None


def _parse_rating(raw: str) -> Optional[float]:
    """
    Parse the first numeric token from a rating string.

    Args:
        raw: Text such as ``4.5 / 5``.

    Returns:
        Leading float, or ``None``.
    """
    try:
        return float(raw.strip().split()[0])
    except Exception:
        return None


def scrape_daraz(query: str, max_pages: int = 2) -> List[Dict]:
    """
    Collect product cards from Daraz catalog search result pages.

    Args:
        query: Search string passed to the site's ``q`` parameter.
        max_pages: Upper bound on paginated requests (each page sleeps briefly).

    Returns:
        List of dicts with ``name``, ``price``, ``rating``, ``category``, ``features``,
        ``url``, ``image_url``, ``source``, and ``timestamp``. May be empty if HTML
        selectors no longer match the live site.
    """
    products: List[Dict] = []
    base_url = "https://www.daraz.pk/catalog/"

    for page in range(1, max_pages + 1):
        params = {
            "q": query,
            "page": page,
        }
        try:
            resp = requests.get(
                base_url,
                params=params,
                headers=_get_headers(),
                timeout=12,
            )
            if resp.status_code != 200:
                logger.warning(f"Daraz returned status {resp.status_code} for page {page}")
                break

            soup = BeautifulSoup(resp.text, "html.parser")

            # Product cards — Daraz uses data attributes
            cards = soup.select("div[data-qa-locator='product-item']")
            if not cards:
                # Try alternate selector
                cards = soup.select(".c16H9d")

            if not cards:
                logger.info(f"No product cards found on page {page}. Stopping.")
                break

            for card in cards:
                try:
                    name_el = card.select_one(".c16H9d") or card.select_one("[title]")
                    name = name_el.get_text(strip=True) if name_el else (
                        name_el["title"] if name_el and name_el.has_attr("title") else "Unknown"
                    )

                    price_el = card.select_one(".c3gUW0") or card.select_one("span[class*='price']")
                    price_raw = price_el.get_text(strip=True) if price_el else ""
                    price = _parse_price(price_raw)

                    rating_el = card.select_one("span[class*='rating']") or card.select_one(".c8Qo1W")
                    rating_raw = rating_el.get_text(strip=True) if rating_el else ""
                    rating = _parse_rating(rating_raw)

                    link_el = card.select_one("a")
                    url = ""
                    if link_el and link_el.has_attr("href"):
                        href = link_el["href"]
                        url = href if href.startswith("http") else f"https:{href}"

                    img_el = card.select_one("img")
                    image_url = ""
                    if img_el:
                        image_url = img_el.get("src") or img_el.get("data-src") or ""

                    product = {
                        "name": name,
                        "price": price,
                        "rating": rating,
                        "category": query.lower(),
                        "features": [],
                        "url": url,
                        "image_url": image_url,
                        "source": "daraz.pk",
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                    products.append(product)

                except Exception as e:
                    logger.debug(f"Error parsing card: {e}")
                    continue

        except requests.RequestException as e:
            logger.error(f"Request failed on page {page}: {e}")
            break

        time.sleep(random.uniform(1.0, 2.5))

    logger.info(f"Scraped {len(products)} products for query='{query}'")
    return products


def scrape_with_fallback(query: str) -> List[Dict]:
    """
    Attempt :func:`scrape_daraz`, then return synthetic rows if scraping yields nothing.

    Args:
        query: Echoed into mock product titles for continuity in demos.

    Returns:
        Non-empty list suitable for insertion into the legacy SQLite path.
    """
    try:
        products = scrape_daraz(query, max_pages=2)
        if products:
            return products
    except Exception as e:
        logger.error(f"Daraz scrape failed: {e}")

    logger.warning("Falling back to mock data for query: " + query)
    return _mock_products(query)


def _mock_products(query: str) -> List[Dict]:
    """
    Build three placeholder products for offline or broken-scraper scenarios.

    Args:
        query: Used to generate readable placeholder titles.

    Returns:
        Fixed list of dicts tagged with ``source='mock'``.
    """
    base = [
        {
            "name": f"{query.title()} Pro X1",
            "price": 85000,
            "rating": 4.5,
            "category": query.lower(),
            "features": ["High Performance", "Premium Build", "Warranty Included"],
            "url": "https://www.daraz.pk",
            "image_url": "",
            "source": "mock",
            "timestamp": datetime.utcnow().isoformat(),
        },
        {
            "name": f"{query.title()} Standard Z3",
            "price": 55000,
            "rating": 4.1,
            "category": query.lower(),
            "features": ["Good Value", "Reliable", "1 Year Warranty"],
            "url": "https://www.daraz.pk",
            "image_url": "",
            "source": "mock",
            "timestamp": datetime.utcnow().isoformat(),
        },
        {
            "name": f"{query.title()} Budget B2",
            "price": 30000,
            "rating": 3.8,
            "category": query.lower(),
            "features": ["Budget Friendly", "Basic Features", "6 Month Warranty"],
            "url": "https://www.daraz.pk",
            "image_url": "",
            "source": "mock",
            "timestamp": datetime.utcnow().isoformat(),
        },
    ]
    return base