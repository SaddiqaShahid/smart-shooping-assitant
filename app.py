"""
Intelligent Shopping Advisor — Streamlit front end.

Orchestrates the LangGraph workflow (preferences → Rainforest → retrieval → comparison
→ recommendations), renders results, and hosts the Zara avatar sidebar. Comparison
tables use ``streamlit.components.v1.html`` so HTML is not parsed as Markdown code blocks.
"""

import html
import random
import sys
import time
from pathlib import Path

# ── Path setup & env (before Streamlit so optional keys are available) ───────
ROOT = Path(__file__).parent.resolve()
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT / "scraper"))
sys.path.insert(0, str(ROOT / "database"))
sys.path.insert(0, str(ROOT / "graph"))
sys.path.insert(0, str(ROOT / "utils"))

import streamlit as st
import streamlit.components.v1 as components

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Zara · Smart Shopping Advisor",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=DM+Serif+Display:ital@0;1&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #F7F4EF !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #1A1A2E;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

/* ── Sidebar (wider so Zara has room) ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1A1A2E 0%, #16213E 60%, #0F3460 100%) !important;
    border-right: none !important;
    min-width: 22rem !important;
    width: 22rem !important;
}
[data-testid="stSidebar"] > div:first-child {
    width: 100% !important;
}
[data-testid="stSidebar"] * { color: #E8E8F0 !important; }

/* ── Avatar card (hero panel) ── */
.avatar-card {
    background: linear-gradient(165deg, rgba(255,255,255,0.10) 0%, rgba(255,255,255,0.04) 100%);
    border: 1px solid rgba(255,209,102,0.25);
    border-radius: 28px;
    padding: 32px 18px 24px;
    text-align: center;
    margin: 0 0 20px 0;
    backdrop-filter: blur(12px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.25);
}

@keyframes zara-busy {
    0%, 100% { transform: translateY(0) scale(1); box-shadow: 0 0 32px rgba(255,200,100,0.45), 0 0 0 0 rgba(255,200,100,0.12); }
    50% { transform: translateY(-5px) scale(1.05); box-shadow: 0 0 52px rgba(255,200,100,0.7), 0 0 0 10px rgba(255,200,100,0.06); }
}
@keyframes zara-float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-5px); }
}
@keyframes zara-ready-pop {
    0% { transform: scale(0.94); }
    55% { transform: scale(1.05); }
    100% { transform: scale(1); }
}

/* Avatar SVG wrapper — large, prominent */
.avatar-wrap {
    width: 200px;
    height: 200px;
    margin: 0 auto 16px;
    border-radius: 50%;
    overflow: hidden;
    border: 4px solid rgba(255,200,100,0.65);
    box-shadow: 0 0 36px rgba(255,200,100,0.35), inset 0 0 20px rgba(255,255,255,0.06);
    transition: transform 0.35s ease, box-shadow 0.35s ease;
}
.avatar-wrap svg {
    width: 100% !important;
    height: 100% !important;
    display: block;
}
.avatar-wrap.state-thinking,
.avatar-wrap.state-scraping {
    animation: zara-busy 2.4s ease-in-out infinite;
}
.avatar-wrap.state-ready {
    animation: zara-ready-pop 0.9s ease-out 1;
    border-color: rgba(110,232,156,0.8);
    box-shadow: 0 0 44px rgba(110,232,156,0.4), 0 0 32px rgba(255,200,100,0.18);
}
.avatar-wrap.state-idle {
    animation: zara-float 4.2s ease-in-out infinite;
}

.avatar-name {
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    color: #FFD166 !important;
    text-shadow: 0 2px 12px rgba(255,209,102,0.25);
}
.avatar-title {
    font-size: 0.82rem;
    opacity: 0.75;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin-top: 4px;
    font-weight: 600;
}

/* ── Speech bubble (larger, easier to read) ── */
.speech-bubble {
    position: relative;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,209,102,0.4);
    border-radius: 18px;
    padding: 18px 18px 20px;
    font-size: 1.02rem;
    line-height: 1.6;
    margin-top: 8px;
    text-align: left;
    color: #F5F5FA !important;
    min-height: 4.5em;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}
.speech-bubble::before {
    content: '';
    position: absolute;
    top: -12px;
    left: 50%;
    transform: translateX(-50%);
    border: 12px solid transparent;
    border-bottom-color: rgba(255,209,102,0.4);
    border-top: none;
}

/* ── Status badge ── */
.status-badge {
    display: inline-block;
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 8px 14px;
    border-radius: 24px;
    margin-bottom: 12px;
}
.status-thinking  { background: rgba(255,165,0,0.25);  color: #FFB347 !important; }
.status-scraping  { background: rgba(100,200,255,0.2);  color: #7ECFFF !important; }
.status-ready     { background: rgba(100,220,150,0.2);  color: #6EE89C !important; }
.status-idle      { background: rgba(255,255,255,0.08); color: #A0A0C0 !important; }

/* Tip box under avatar (sidebar) */
.zara-tip-box {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,209,102,0.22);
    border-radius: 14px;
    padding: 14px 16px;
    font-size: 0.95rem;
    line-height: 1.55;
    margin-bottom: 6px;
    color: #EEF0F8 !important;
    text-align: left;
}

/* ── Main area ── */
[data-testid="stMainBlockContainer"] {
    padding: 2.5rem 2.5rem 2rem !important;
    max-width: 1100px;
    margin: 0 auto;
}

/* ── Hero header ── */
.hero-header {
    margin-bottom: 2rem;
}
.hero-header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    color: #1A1A2E;
    line-height: 1.15;
}
.hero-header h1 span { color: #E94560; }
.hero-sub {
    color: #666;
    font-size: 1rem;
    margin-top: 6px;
    font-weight: 400;
}

/* ── Search box ── */
[data-testid="stTextInput"] > div > div > input {
    background: #fff !important;
    border: 2px solid #E0DAD2 !important;
    border-radius: 14px !important;
    padding: 14px 18px !important;
    font-size: 1rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: #1A1A2E !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04) !important;
    transition: border-color 0.2s !important;
}
[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #E94560 !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(233,69,96,0.1) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #E94560, #C23152) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 12px 28px !important;
    cursor: pointer !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
    letter-spacing: 0.02em !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(233,69,96,0.35) !important;
}

/* ── Section cards ── */
.section-card {
    background: #fff;
    border-radius: 20px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 2px 16px rgba(0,0,0,0.06);
    border: 1px solid #EEE9E1;
}
.section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    color: #1A1A2E;
    margin-bottom: 16px;
}

/* ── Product card ── */
.product-card {
    background: #FAFAF8;
    border: 1px solid #E8E2DA;
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 14px;
    transition: box-shadow 0.2s, transform 0.2s;
}
.product-card:hover {
    box-shadow: 0 6px 20px rgba(0,0,0,0.08);
    transform: translateY(-2px);
}
.product-name {
    font-size: 1rem;
    font-weight: 700;
    color: #1A1A2E;
    margin-bottom: 4px;
}
.product-price {
    font-size: 1.2rem;
    font-weight: 800;
    color: #E94560;
}
.product-rating {
    font-size: 0.85rem;
    color: #888;
    margin-left: 8px;
}
.product-features {
    margin-top: 10px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.feat-tag {
    background: #F0EBE3;
    border-radius: 8px;
    padding: 3px 10px;
    font-size: 0.75rem;
    color: #555;
    font-weight: 500;
}
.product-link {
    display: inline-block;
    margin-top: 10px;
    font-size: 0.82rem;
    color: #E94560;
    font-weight: 600;
    text-decoration: none;
}

/* ── Rank badge ── */
.rank-badge {
    display: inline-block;
    width: 28px;
    height: 28px;
    background: linear-gradient(135deg, #E94560, #C23152);
    color: #fff;
    border-radius: 50%;
    font-size: 0.8rem;
    font-weight: 700;
    text-align: center;
    line-height: 28px;
    margin-right: 8px;
    flex-shrink: 0;
}

/* ── Info banner ── */
.info-banner {
    background: linear-gradient(135deg, #FFF3E0, #FFECB3);
    border-left: 4px solid #FFB300;
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 0.9rem;
    color: #6D4C00;
    margin-bottom: 18px;
}
.success-banner {
    background: linear-gradient(135deg, #E8F5E9, #C8E6C9);
    border-left: 4px solid #43A047;
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 0.9rem;
    color: #1B5E20;
    margin-bottom: 18px;
}

/* ── Table ── */
table { width: 100%; border-collapse: collapse; }
th {
    background: #F0EBE3;
    color: #1A1A2E;
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 10px 14px;
    text-align: left;
}
td {
    padding: 10px 14px;
    border-bottom: 1px solid #EEE9E1;
    font-size: 0.88rem;
    color: #333;
    vertical-align: middle;
}
tr:last-child td { border-bottom: none; }
tr:hover td { background: #FAF8F5; }

/* ── Selectbox / slider ── */
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label {
    font-weight: 600 !important;
    color: #DDD !important;
    font-size: 0.85rem !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Comparison table (isolated HTML iframe; Markdown would mangle indented <tr>) ─

_CMP_TABLE_CSS = """
* { box-sizing: border-box; }
body { margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; background: #fff; font-size: 14px; color: #333; }
.cmp-wrap { border-radius: 20px; border: 1px solid #EEE9E1; overflow: hidden; box-shadow: 0 2px 16px rgba(0,0,0,0.06); background: #fff; }
table { width: 100%; border-collapse: collapse; table-layout: fixed; }
th { background: #F0EBE3; color: #1A1A2E; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; padding: 12px 10px; text-align: left; border-bottom: 2px solid #E8E2DA; }
td { padding: 12px 10px; border-bottom: 1px solid #EEE9E1; vertical-align: middle; word-wrap: break-word; }
tr:last-child td { border-bottom: none; }
tr:hover td { background: #FAF8F5; }
.cmp-rank { width: 48px; text-align: center; }
.cmp-rank span { display: inline-flex; align-items: center; justify-content: center; min-width: 28px; height: 28px; padding: 0 6px; border-radius: 50%; background: linear-gradient(135deg, #E94560, #C23152); color: #fff; font-size: 12px; font-weight: 800; }
.cmp-name { font-weight: 600; color: #1A1A2E; line-height: 1.4; }
.cmp-price { font-weight: 800; color: #E94560; white-space: nowrap; }
.cmp-rat { color: #444; }
.cmp-rev { color: #666; font-size: 13px; }
.cmp-ft { font-size: 12px; color: #666; line-height: 1.35; }
.cmp-link { color: #E94560; font-weight: 600; text-decoration: none; }
.cmp-link:hover { text-decoration: underline; }
"""


def _cmp_format_price(price, currency):
    """
    Format a numeric price for the comparison table (PKR, USD, or other codes).

    Args:
        price: Unit price, or ``None`` for display as "N/A".
        currency: ISO-like string from product data; empty defaults to USD-style ``$``.

    Returns:
        Human-readable price string.
    """
    if price is None:
        return "N/A"
    cur = (currency or "").upper()
    if cur == "PKR":
        return f"Rs. {price:,.0f}"
    if cur in ("USD", "") or not cur:
        return f"${price:,.2f}"
    return f"{cur} {price:,.2f}"


def _cmp_build_rows(comparison_table, products):
    """
    Normalize workflow output into plain dict rows for HTML rendering.

    Prefers ``comparison_table`` from the comparison agent when present; otherwise
    builds rows from raw ``retrieved_products`` / compared products (up to 8 rows).

    Args:
        comparison_table: Optional list of row dicts from the graph.
        products: Fallback list of product dicts.

    Returns:
        List of dicts with keys ``rank``, ``name``, ``price`` (str), ``rating``,
        ``reviews``, ``features``, ``url``.
    """
    rows = []
    if comparison_table:
        for row in comparison_table[:8]:
            rows.append(
                {
                    "rank": int(row.get("rank") or 0),
                    "name": str(row.get("name") or "Unknown"),
                    "price": _cmp_format_price(row.get("price"), row.get("currency")),
                    "rating": f"⭐ {row.get('rating', 'N/A')}",
                    "reviews": str(row.get("reviews_display") or "—"),
                    "features": str(row.get("key_features") or "—"),
                    "url": (row.get("url") or "").strip(),
                }
            )
    else:
        for i, p in enumerate(products[:8], 1):
            rc = p.get("reviews_count")
            rev = f"{rc:,}" if isinstance(rc, int) else "—"
            feats = ", ".join(str(x) for x in (p.get("features") or [])[:2]) or "—"
            rows.append(
                {
                    "rank": i,
                    "name": str(p.get("name") or "Unknown"),
                    "price": _cmp_format_price(p.get("price"), p.get("currency")),
                    "rating": f"⭐ {p.get('rating', 'N/A')}",
                    "reviews": rev,
                    "features": feats,
                    "url": (p.get("url") or "").strip(),
                }
            )
    return rows


def _cmp_render_table(rows):
    """
    Embed a styled HTML table inside a Streamlit iframe component.

    Escapes all text cells; uses ``html.escape(..., quote=True)`` for ``href`` values
    so Amazon query strings remain valid in attributes.

    Args:
        rows: Output of :func:`_cmp_build_rows`. Does nothing if empty.
    """
    if not rows:
        return
    esc = html.escape
    parts = []
    for r in rows:
        url = r["url"]
        if url:
            link = (
                f'<a class="cmp-link" href="{esc(url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">Amazon →</a>'
            )
        else:
            link = "—"
        parts.append(
            "<tr>"
            f'<td class="cmp-rank"><span>{esc(str(r["rank"]))}</span></td>'
            f'<td class="cmp-name">{esc(r["name"])}</td>'
            f'<td class="cmp-price">{esc(r["price"])}</td>'
            f'<td class="cmp-rat">{esc(r["rating"])}</td>'
            f'<td class="cmp-rev">{esc(r["reviews"])}</td>'
            f'<td class="cmp-ft">{esc(r["features"])}</td>'
            f"<td>{link}</td>"
            "</tr>"
        )
    tbody = "".join(parts)
    thead = (
        "<thead><tr>"
        "<th>Rank</th><th>Product</th><th>Price</th><th>Rating</th>"
        "<th>Reviews</th><th>Features</th><th>Link</th>"
        "</tr></thead>"
    )
    doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        f"<style>{_CMP_TABLE_CSS}</style></head><body>"
        '<div class="cmp-wrap">'
        f"<table>{thead}<tbody>{tbody}</tbody></table></div></body></html>"
    )
    height = min(200 + len(rows) * 56, 720)
    components.html(doc, height=height, scrolling=True)


# ── Avatar SVGs ───────────────────────────────────────────────────────────────

AVATAR_IDLE = """
<svg viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
  <!-- Background -->
  <circle cx="60" cy="60" r="60" fill="#1A1A2E"/>
  <!-- Body -->
  <ellipse cx="60" cy="108" rx="32" ry="20" fill="#E94560"/>
  <rect x="44" y="78" width="32" height="30" rx="8" fill="#E94560"/>
  <!-- Collar -->
  <polygon points="60,78 50,78 55,90" fill="#fff" opacity="0.9"/>
  <polygon points="60,78 70,78 65,90" fill="#fff" opacity="0.9"/>
  <!-- Head -->
  <ellipse cx="60" cy="52" rx="22" ry="24" fill="#F5C5A3"/>
  <!-- Hair -->
  <ellipse cx="60" cy="32" rx="22" ry="12" fill="#3D2B1F"/>
  <rect x="38" y="28" width="8" height="18" rx="4" fill="#3D2B1F"/>
  <rect x="74" y="28" width="8" height="18" rx="4" fill="#3D2B1F"/>
  <!-- Eyes (open, neutral) -->
  <ellipse cx="51" cy="52" rx="4" ry="4.5" fill="#fff"/>
  <ellipse cx="69" cy="52" rx="4" ry="4.5" fill="#fff"/>
  <circle cx="52" cy="53" r="2.5" fill="#3D2B1F"/>
  <circle cx="70" cy="53" r="2.5" fill="#3D2B1F"/>
  <circle cx="53" cy="52" r="0.8" fill="#fff"/>
  <circle cx="71" cy="52" r="0.8" fill="#fff"/>
  <!-- Eyebrows -->
  <path d="M47 47 Q51 45 55 47" stroke="#3D2B1F" stroke-width="1.5" fill="none" stroke-linecap="round"/>
  <path d="M65 47 Q69 45 73 47" stroke="#3D2B1F" stroke-width="1.5" fill="none" stroke-linecap="round"/>
  <!-- Neutral mouth -->
  <path d="M54 63 Q60 65 66 63" stroke="#C47A5A" stroke-width="1.5" fill="none" stroke-linecap="round"/>
  <!-- Ear rings -->
  <circle cx="38" cy="55" r="2.5" fill="#FFD166"/>
  <circle cx="82" cy="55" r="2.5" fill="#FFD166"/>
</svg>
"""

AVATAR_THINKING = """
<svg viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
  <circle cx="60" cy="60" r="60" fill="#1A1A2E"/>
  <ellipse cx="60" cy="108" rx="32" ry="20" fill="#E94560"/>
  <rect x="44" y="78" width="32" height="30" rx="8" fill="#E94560"/>
  <polygon points="60,78 50,78 55,90" fill="#fff" opacity="0.9"/>
  <polygon points="60,78 70,78 65,90" fill="#fff" opacity="0.9"/>
  <!-- Head tilted slightly -->
  <ellipse cx="62" cy="52" rx="22" ry="24" fill="#F5C5A3"/>
  <ellipse cx="62" cy="32" rx="22" ry="12" fill="#3D2B1F"/>
  <rect x="40" y="28" width="8" height="18" rx="4" fill="#3D2B1F"/>
  <rect x="76" y="28" width="8" height="18" rx="4" fill="#3D2B1F"/>
  <!-- Eyes looking up-right (thinking) -->
  <ellipse cx="53" cy="51" rx="4" ry="4.5" fill="#fff"/>
  <ellipse cx="71" cy="51" rx="4" ry="4.5" fill="#fff"/>
  <circle cx="55" cy="50" r="2.5" fill="#3D2B1F"/>
  <circle cx="73" cy="50" r="2.5" fill="#3D2B1F"/>
  <circle cx="56" cy="49" r="0.8" fill="#fff"/>
  <circle cx="74" cy="49" r="0.8" fill="#fff"/>
  <!-- Eyebrows raised one side -->
  <path d="M49 45 Q53 42 57 45" stroke="#3D2B1F" stroke-width="1.8" fill="none" stroke-linecap="round"/>
  <path d="M67 46 Q71 44 75 46" stroke="#3D2B1F" stroke-width="1.5" fill="none" stroke-linecap="round"/>
  <!-- Hmm mouth -->
  <path d="M55 63 Q62 62 68 64" stroke="#C47A5A" stroke-width="1.5" fill="none" stroke-linecap="round"/>
  <!-- Hand on chin -->
  <rect x="46" y="68" width="14" height="6" rx="3" fill="#F5C5A3"/>
  <circle cx="46" cy="71" r="3" fill="#F5C5A3"/>
  <!-- Thinking dots -->
  <circle cx="90" cy="30" r="3" fill="#FFD166" opacity="0.9"/>
  <circle cx="100" cy="22" r="4" fill="#FFD166" opacity="0.7"/>
  <circle cx="112" cy="16" r="5" fill="#FFD166" opacity="0.5"/>
  <!-- Ear rings -->
  <circle cx="40" cy="55" r="2.5" fill="#FFD166"/>
  <circle cx="84" cy="55" r="2.5" fill="#FFD166"/>
</svg>
"""

AVATAR_READY = """
<svg viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
  <circle cx="60" cy="60" r="60" fill="#1A1A2E"/>
  <ellipse cx="60" cy="108" rx="32" ry="20" fill="#E94560"/>
  <rect x="44" y="78" width="32" height="30" rx="8" fill="#E94560"/>
  <polygon points="60,78 50,78 55,90" fill="#fff" opacity="0.9"/>
  <polygon points="60,78 70,78 65,90" fill="#fff" opacity="0.9"/>
  <ellipse cx="60" cy="52" rx="22" ry="24" fill="#F5C5A3"/>
  <ellipse cx="60" cy="32" rx="22" ry="12" fill="#3D2B1F"/>
  <rect x="38" y="28" width="8" height="18" rx="4" fill="#3D2B1F"/>
  <rect x="74" y="28" width="8" height="18" rx="4" fill="#3D2B1F"/>
  <!-- Happy eyes (slightly squinting) -->
  <path d="M47 52 Q51 56 55 52" stroke="#3D2B1F" stroke-width="2" fill="none" stroke-linecap="round"/>
  <path d="M65 52 Q69 56 73 52" stroke="#3D2B1F" stroke-width="2" fill="none" stroke-linecap="round"/>
  <!-- Eyebrows relaxed -->
  <path d="M47 46 Q51 44.5 55 46" stroke="#3D2B1F" stroke-width="1.5" fill="none" stroke-linecap="round"/>
  <path d="M65 46 Q69 44.5 73 46" stroke="#3D2B1F" stroke-width="1.5" fill="none" stroke-linecap="round"/>
  <!-- Big smile -->
  <path d="M51 63 Q60 72 69 63" stroke="#C47A5A" stroke-width="2" fill="#E8977A" stroke-linecap="round"/>
  <!-- Cheek blush -->
  <ellipse cx="47" cy="61" rx="5" ry="3" fill="#E94560" opacity="0.3"/>
  <ellipse cx="73" cy="61" rx="5" ry="3" fill="#E94560" opacity="0.3"/>
  <!-- Ear rings -->
  <circle cx="38" cy="55" r="2.5" fill="#FFD166"/>
  <circle cx="82" cy="55" r="2.5" fill="#FFD166"/>
  <!-- Sparkles -->
  <text x="88" y="28" font-size="12" fill="#FFD166">✦</text>
  <text x="10" y="36" font-size="10" fill="#FFD166" opacity="0.7">✦</text>
</svg>
"""


def render_avatar(state: str, message: str) -> None:
    """
    Draw the Zara avatar card in the sidebar for the current workflow mood.

    The avatar wrapper receives a ``state-*`` CSS class for size and motion
    (pulse while busy, gentle float while idle, pop when results are ready).

    Args:
        state: One of ``idle``, ``thinking``, ``scraping``, or ``ready``.
        message: Short HTML-safe copy shown in the speech bubble (may include
            basic tags such as ``<b>`` used elsewhere in this app).
    """
    if state == "thinking":
        svg = AVATAR_THINKING
        badge_cls = "status-thinking"
        badge_txt = "⚙ Thinking"
        wrap_state = "thinking"
    elif state == "scraping":
        svg = AVATAR_THINKING
        badge_cls = "status-scraping"
        badge_txt = "🔍 Fetching Live Data"
        wrap_state = "scraping"
    elif state == "ready":
        svg = AVATAR_READY
        badge_cls = "status-ready"
        badge_txt = "✓ Recommendations Ready"
        wrap_state = "ready"
    else:
        svg = AVATAR_IDLE
        badge_cls = "status-idle"
        badge_txt = "● Idle — ask me anything"
        wrap_state = "idle"

    st.sidebar.markdown(
        f"""
        <div class="avatar-card">
            <div class="avatar-wrap state-{wrap_state}">{svg}</div>
            <div class="avatar-name">Zara</div>
            <div class="avatar-title">Your AI Shopping Advisor</div>
            <br>
            <span class="status-badge {badge_cls}">{badge_txt}</span>
            <div class="speech-bubble">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Short tips users can cycle for a more interactive assistant feel.
ZARA_QUICK_TIPS: list[str] = [
    "Mention your <strong>max budget</strong> in the sidebar — I filter Amazon prices in USD to match.",
    "Try specific phrases like <em>wireless noise-cancelling headphones</em> for tighter results.",
    "After results appear, open <strong>Amazon</strong> links to double-check shipping and the latest price.",
    "Use <strong>Min rating</strong> to hide listings that rarely get reviewed.",
    "If results feel off, rephrase your search — Amazon's index loves product names and brands.",
]


def render_zara_interactive_panel() -> None:
    """
    Sidebar widgets: cycling tips and a light “presence” line so Zara feels responsive.

    Uses session state only; no extra API calls.
    """
    if "zara_tip_index" not in st.session_state:
        st.session_state.zara_tip_index = 0

    st.sidebar.markdown(
        """
        <div style="font-size:0.72rem; opacity:0.6; text-transform:uppercase;
                    letter-spacing:0.12em; margin:4px 0 8px;">Interact</div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.sidebar.columns(2)
    with c1:
        if st.button("💡 Next tip", key="zara_tip_next", use_container_width=True):
            st.session_state.zara_tip_index = (st.session_state.zara_tip_index + 1) % len(
                ZARA_QUICK_TIPS
            )
            st.rerun()
    with c2:
        if st.button("🎲 Random", key="zara_tip_random", use_container_width=True):
            st.session_state.zara_tip_index = random.randrange(len(ZARA_QUICK_TIPS))
            st.rerun()

    tip = ZARA_QUICK_TIPS[st.session_state.zara_tip_index]
    st.sidebar.markdown(
        f'<div class="zara-tip-box">{tip}</div>',
        unsafe_allow_html=True,
    )

    mood = st.session_state.get("avatar_state", "idle")
    mood_line = {
        "thinking": "🤔 I'm working on your request…",
        "scraping": "🔎 Pulling fresh Amazon listings…",
        "ready": "✨ Take a look at your comparison below!",
        "idle": "👋 Type what you need — I'm here to help.",
    }.get(mood, "👋 I'm here to help.")
    st.sidebar.caption(mood_line)


# ── Session state init ────────────────────────────────────────────────────────
if "avatar_state" not in st.session_state:
    st.session_state.avatar_state = "idle"
if "avatar_msg" not in st.session_state:
    st.session_state.avatar_msg = "Hi! I'm Zara, your personal shopping advisor. Tell me what you're looking for and I'll find the best deals! 🛍️"
if "results" not in st.session_state:
    st.session_state.results = None
if "scraping_source" not in st.session_state:
    st.session_state.scraping_source = None


# ── Sidebar ───────────────────────────────────────────────────────────────────
render_avatar(st.session_state.avatar_state, st.session_state.avatar_msg)
render_zara_interactive_panel()

st.sidebar.markdown(
    "<hr style='border-color: rgba(255,255,255,0.12); margin: 4px 0 16px'>",
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    "<div style='font-size:0.78rem; opacity:0.55; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:10px'>Filters</div>",
    unsafe_allow_html=True,
)

budget = st.sidebar.selectbox(
    "💰 Max Budget (USD)",
    ["Any", "50", "100", "150", "200", "300", "500", "750", "1,000", "1,500", "2,000"],
)
min_rating = st.sidebar.select_slider(
    "⭐ Min Rating",
    options=[0.0, 3.0, 3.5, 4.0, 4.5],
    value=0.0,
)
st.sidebar.markdown(
    "<hr style='border-color: rgba(255,255,255,0.12); margin: 16px 0'>",
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    "<div style='font-size:0.72rem; opacity:0.4; text-align:center'>Amazon data · Rainforest API · LangGraph</div>",
    unsafe_allow_html=True,
)


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-header">
        <h1>Find Your <span>Perfect</span> Product</h1>
        <div class="hero-sub">Zara searches Amazon (via Rainforest API), compares real listings, and delivers smart recommendations — instantly.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        "Product search",
        placeholder='e.g. "gaming laptop", "Sony headphones", "iphone 15"',
        label_visibility="collapsed",
    )
with col_btn:
    search_clicked = st.button("Search 🔍", use_container_width=True)


# ── Search handler ─────────────────────────────────────────────────────────────
if search_clicked and query.strip():
    # Build preferences (USD aligns with Amazon US / Rainforest default domain)
    prefs = {
        "product_type": query.strip(),
        "category": query.strip(),
        "currency": "USD",
    }
    if budget != "Any":
        prefs["budget"] = float(budget.replace(",", ""))
    if min_rating > 0:
        prefs["min_rating"] = min_rating

    # Persist query before rerun — on the next run Search is not clicked, so this
    # must not rely on the block below (fixes empty user_query / PreferenceAgent).
    st.session_state.last_query = query.strip()

    # Phase 1: thinking
    st.session_state.avatar_state = "thinking"
    st.session_state.results = None
    st.session_state.avatar_msg = f'Analyzing your preferences for <b>"{query}"</b>… Give me just a moment! 🤔'
    st.rerun()

elif search_clicked and not query.strip():
    st.warning("Please enter a product to search for.")


# ── Run workflow after rerun if in thinking state ─────────────────────────────
if st.session_state.avatar_state == "thinking" and st.session_state.results is None:
    status_area = st.empty()

    with status_area.container():
        st.markdown(
            '<div class="info-banner">⏳ <b>Zara is searching for the best products…</b> This may take a few seconds.</div>',
            unsafe_allow_html=True,
        )

    # Try importing workflow; gracefully degrade if deps missing
    try:
        from graph.workflow import workflow

        prefs = {"currency": "USD"}
        if budget != "Any":
            prefs["budget"] = float(budget.replace(",", ""))
        if min_rating > 0:
            prefs["min_rating"] = min_rating

        # We need to know query — store it
        if "last_query" not in st.session_state:
            st.session_state.last_query = ""

        # Update avatar to scraping
        st.session_state.avatar_state = "scraping"
        st.session_state.avatar_msg = "🔍 Fetching live Amazon results via Rainforest API… sit tight!"

        lq = st.session_state.get("last_query", "")
        initial_state = {
            "query": lq,
            "user_query": lq,
            "preferences": {**prefs, "product_type": lq},
        }
        result = workflow.invoke(initial_state)

        st.session_state.results = result
        st.session_state.scraping_source = result.get("scraping_source", "unknown")
        st.session_state.avatar_state = "ready"
        st.session_state.avatar_msg = (
            "✅ I've found the best matches! Scroll down to see your personalised recommendations. "
            "I've ranked them by value, rating, and how well they match your needs. 😊"
        )

    except ImportError as e:
        # Demo mode: show placeholder results
        st.session_state.results = {"demo": True, "query": st.session_state.get("last_query", "product")}
        st.session_state.avatar_state = "ready"
        st.session_state.avatar_msg = "✅ Here are the best matches I found! Ranked by value and ratings. 😊"

    except Exception as e:
        st.session_state.avatar_state = "idle"
        st.session_state.avatar_msg = f"⚠️ Something went wrong: {str(e)[:80]}. Please try again."
        st.error(f"Pipeline error: {e}")

    status_area.empty()
    st.rerun()


# ── Display results ───────────────────────────────────────────────────────────
if st.session_state.results is not None:
    result = st.session_state.results
    source = st.session_state.scraping_source or "live"

    # Source banner (Rainforest / Amazon pipeline)
    if source == "rainforest_cache":
        st.markdown(
            '<div class="success-banner">✓ Using <b>cached Amazon search results</b> (Rainforest API, recent)</div>',
            unsafe_allow_html=True,
        )
    elif source == "rainforest_live":
        st.markdown(
            '<div class="success-banner">🔴 Live · Fresh <b>Amazon</b> search results via <b>Rainforest API</b></div>',
            unsafe_allow_html=True,
        )
    elif source == "rainforest_empty":
        st.markdown(
            '<div class="info-banner">😕 Rainforest returned <b>no products</b> for this search. Try different keywords.</div>',
            unsafe_allow_html=True,
        )
    elif source == "rainforest_error":
        err = html.escape((result.get("error") or "API error")[:200])
        st.markdown(
            f'<div class="info-banner">⚠️ <b>Rainforest API</b> could not load products: {err}</div>',
            unsafe_allow_html=True,
        )
    elif source in ("db_cache", "live", "fallback"):
        st.markdown(
            '<div class="info-banner">📦 Legacy source flag — current pipeline uses Rainforest API.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="info-banner">📦 Demo or unknown source — configure <code>RAINFOREST_API_KEY</code> for live Amazon data.</div>',
            unsafe_allow_html=True,
        )

    # Get products
    comparison_table: list = []
    if result.get("demo"):
        # Demo mode mock products
        q = result.get("query", "product")
        products = [
            {"name": f"{q.title()} Pro Ultra 5G", "price": 95000, "rating": 4.7,
             "features": ["Latest Generation", "Premium Build", "2 Year Warranty"], "url": "https://www.daraz.pk"},
            {"name": f"{q.title()} Max Edition X", "price": 72000, "rating": 4.4,
             "features": ["High Performance", "Fast Charging", "1 Year Warranty"], "url": "https://www.daraz.pk"},
            {"name": f"{q.title()} Standard Plus", "price": 48000, "rating": 4.1,
             "features": ["Good Value", "Reliable", "6 Month Warranty"], "url": "https://www.daraz.pk"},
            {"name": f"{q.title()} Budget Elite", "price": 28000, "rating": 3.9,
             "features": ["Budget Friendly", "Basic Features", "3 Month Warranty"], "url": "https://www.daraz.pk"},
        ]
        recommendations = products[:3]
        summary = f"Based on your search for **{q}**, I found 4 products. The top pick is the **{q.title()} Pro Ultra 5G** — best specs for the price!"
    else:
        compared = result.get("compared_products") or []
        products = compared if compared else result.get("retrieved_products", [])
        recommendations = result.get("recommendations", products[:3])
        summary = result.get("final_summary", "")
        comparison_table = result.get("comparison_table") or []

    if not products:
        st.markdown(
            '<div class="info-banner">😕 No products found for your query. Try a different search term.</div>',
            unsafe_allow_html=True,
        )
    else:
        # ── Comparison Table (components.html — Markdown would show <tr> as code) ─
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title">📊 Comparison Table</div>',
            unsafe_allow_html=True,
        )
        _cmp_render_table(_cmp_build_rows(comparison_table, products))
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Top Recommendations ────────────────────────────────────────────────
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🏆 Top Recommendations</div>', unsafe_allow_html=True)

        for i, p in enumerate(recommendations[:5], 1):
            pname = html.escape(str(p.get("name", "Unknown")))
            if p.get("price") is None:
                price_str = "N/A"
            elif (p.get("currency") or "").upper() == "PKR":
                price_str = f"Rs. {p['price']:,.0f}"
            elif (p.get("currency") or "").upper() in ("USD", "") or not p.get("currency"):
                price_str = f"${p['price']:,.2f}"
            else:
                price_str = f"{p.get('currency')} {p['price']:,.2f}"
            rating_str = f"⭐ {p.get('rating', '?')}" if p.get("rating") else ""
            rc = p.get("reviews_count")
            reviews_line = f"<br><small>Reviews: {rc:,}</small>" if isinstance(rc, int) else ""
            feats_html = "".join(
                f'<span class="feat-tag">{html.escape(str(f))}</span>'
                for f in (p.get("features") or p.get("key_features") or [])[:4]
            )
            link_html = (
                f'<a class="product-link" href="{p.get("url", "#")}" target="_blank" rel="noopener noreferrer">View on Amazon →</a>'
                if p.get("url")
                else ""
            )

            pros = p.get("pros", [])
            cons = p.get("cons", [])
            pros_html = ("<br><b>✅ Pros:</b> " + " · ".join(pros)) if pros else ""
            cons_html = ("<br><b>❌ Cons:</b> " + " · ".join(cons)) if cons else ""

            st.markdown(
                f"""
                <div class="product-card">
                    <div style="display:flex;align-items:flex-start;gap:12px">
                        <div class="rank-badge">{i}</div>
                        <div style="flex:1">
                            <div class="product-name">{pname}</div>
                            <span class="product-price">{price_str}</span>
                            <span class="product-rating">{rating_str}</span>{reviews_line}
                            {pros_html}{cons_html}
                            <div class="product-features">{feats_html}</div>
                            {link_html}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        # ── Summary ────────────────────────────────────────────────────────────
        if summary:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">💬 Zara\'s Summary</div>', unsafe_allow_html=True)
            st.markdown(f"<p style='line-height:1.7;color:#333'>{summary}</p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # Reset button
    if st.button("🔄 Start New Search"):
        st.session_state.results = None
        st.session_state.avatar_state = "idle"
        st.session_state.avatar_msg = "Hi! I'm Zara. Ready for your next search! What product shall I find? 🛍️"
        st.rerun()

elif st.session_state.avatar_state == "idle":
    # Landing state
    st.markdown(
        """
        <div class="section-card" style="text-align:center;padding:40px">
            <div style="font-size:3rem;margin-bottom:16px">🛍️</div>
            <div style="font-family:'DM Serif Display',serif;font-size:1.6rem;color:#1A1A2E;margin-bottom:10px">
                What are you shopping for today?
            </div>
            <div style="color:#888;font-size:0.95rem;max-width:480px;margin:0 auto">
                Type a product name above and Zara will search Amazon (Rainforest API), 
                compare options, and deliver smart recommendations tailored to your filters.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )