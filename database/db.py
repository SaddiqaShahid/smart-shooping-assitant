"""
SQLite persistence for the shopping advisor.

Stores product rows (including Rainforest Amazon results), exposes filtered queries,
and applies lightweight schema migrations for new columns. The database file lives
under ``data/products.db`` relative to the project root.
"""

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "data" / "products.db"


def _get_conn() -> sqlite3.Connection:
    """
    Open a SQLite connection with dict-like rows.

    Ensures the parent directory of the database file exists before connecting.

    Returns:
        A :class:`sqlite3.Connection` with ``row_factory`` set to
        :class:`sqlite3.Row`.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _migrate_columns(conn: sqlite3.Connection) -> None:
    """
    Add missing columns to ``products`` for backward-compatible upgrades.

    Older databases may lack Rainforest-specific fields; this function issues
    ``ALTER TABLE`` only for columns that are not already present.

    Args:
        conn: An open SQLite connection (caller manages transaction scope).
    """
    cur = conn.execute("PRAGMA table_info(products)")
    existing = {row[1] for row in cur.fetchall()}
    for col, ddl in (
        ("reviews_count", "INTEGER"),
        ("brand", "TEXT"),
        ("search_query", "TEXT"),
        ("asin", "TEXT"),
        ("currency", "TEXT"),
    ):
        if col not in existing:
            conn.execute(f"ALTER TABLE products ADD COLUMN {col} {ddl}")


def init_db() -> None:
    """
    Create the ``products`` table if needed and run column migrations.

    Safe to call on every import; uses ``CREATE TABLE IF NOT EXISTS``.
    """
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                name      TEXT NOT NULL,
                price     REAL,
                rating    REAL,
                category  TEXT,
                features  TEXT,
                url       TEXT,
                image_url TEXT,
                source    TEXT,
                timestamp TEXT
            )
            """
        )
        _migrate_columns(conn)
        conn.commit()
    logger.info("Database initialised at %s", DB_PATH)


def insert_products(products: List[Dict[str, Any]]) -> int:
    """
    Insert many product dictionaries in one batch.

    Each dict may include optional keys: ``reviews_count``, ``brand``,
    ``search_query``, ``asin``, ``currency``, ``timestamp``. The ``features``
    value should be a list; it is stored as JSON text.

    Args:
        products: List of product mappings aligned with the table schema.

    Returns:
        Number of rows inserted (zero if ``products`` is empty).
    """
    if not products:
        return 0
    ts = datetime.utcnow().isoformat()
    rows = [
        (
            p.get("name", ""),
            p.get("price"),
            p.get("rating"),
            p.get("category", ""),
            json.dumps(p.get("features", [])),
            p.get("url", ""),
            p.get("image_url", ""),
            p.get("source", ""),
            p.get("timestamp", ts),
            p.get("reviews_count"),
            p.get("brand", ""),
            p.get("search_query", ""),
            p.get("asin", ""),
            p.get("currency", ""),
        )
        for p in products
    ]
    with _get_conn() as conn:
        conn.executemany(
            """
            INSERT INTO products (name, price, rating, category, features,
                                  url, image_url, source, timestamp,
                                  reviews_count, brand, search_query, asin, currency)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    logger.info("Inserted %d products", len(rows))
    return len(rows)


def clear_rainforest_search_query(normalized_query: str) -> None:
    """
    Delete existing Rainforest rows for a search term before re-inserting.

    Prevents duplicate rows when the same query is run again. Only rows with
    ``source='rainforest_amazon'`` and a matching ``search_query`` are removed.

    Args:
        normalized_query: The search string as stored in ``search_query``
            (trimmed matching is case-insensitive).
    """
    if not normalized_query:
        return
    with _get_conn() as conn:
        conn.execute(
            """
            DELETE FROM products
            WHERE LOWER(TRIM(search_query)) = LOWER(TRIM(?))
              AND source = ?
            """,
            (normalized_query, "rainforest_amazon"),
        )
        conn.commit()


def count_by_search_query(normalized_query: str) -> int:
    """
    Count how many Rainforest-backed products exist for a given search term.

    Args:
        normalized_query: Value compared against ``search_query`` (case-insensitive,
            trimmed).

    Returns:
        Number of matching rows, or ``0`` if the query string is empty.
    """
    if not normalized_query:
        return 0
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM products
            WHERE LOWER(TRIM(search_query)) = LOWER(TRIM(?))
              AND source = ?
            """,
            (normalized_query, "rainforest_amazon"),
        ).fetchone()
    return int(row["cnt"]) if row else 0


def max_timestamp_for_search_query(normalized_query: str) -> Optional[str]:
    """
    Return the newest ``timestamp`` among Rainforest rows for a search term.

    Used by the Rainforest agent to decide whether cached data is still fresh.

    Args:
        normalized_query: Search term to match (case-insensitive, trimmed).

    Returns:
        ISO timestamp string, or ``None`` if no rows or empty query.
    """
    if not normalized_query:
        return None
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT MAX(timestamp) AS latest FROM products
            WHERE LOWER(TRIM(search_query)) = LOWER(TRIM(?))
              AND source = ?
            """,
            (normalized_query, "rainforest_amazon"),
        ).fetchone()
    return row["latest"] if row and row["latest"] else None


def query_products(
    category: Optional[str] = None,
    search_query: Optional[str] = None,
    max_price: Optional[float] = None,
    min_rating: Optional[float] = None,
    source: Optional[str] = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """
    Fetch products with optional filters.

    When ``search_query`` is set, results are restricted to that Amazon search
    term only; a separate ``category`` filter is **not** combined with it, so
    preference labels like ``other`` cannot accidentally remove every row.

    Args:
        category: If ``search_query`` is omitted, filter rows whose ``category``
            contains this substring (case-insensitive).
        search_query: Exact match on normalized ``search_query`` column.
        max_price: Keep rows with null price or price ``<=`` this value.
        min_rating: Keep rows with null rating or rating ``>=`` this value.
        source: If set, require this ``source`` value (e.g. ``rainforest_amazon``).
        limit: Maximum rows to return.

    Returns:
        List of product dicts with ``features`` parsed back into a list.
    """
    sql = "SELECT * FROM products WHERE 1=1"
    params: List[Any] = []

    if search_query:
        sql += " AND LOWER(TRIM(search_query)) = LOWER(TRIM(?))"
        params.append(search_query.strip())
    elif category:
        sql += " AND LOWER(category) LIKE ?"
        params.append(f"%{category.lower()}%")
    if source:
        sql += " AND source = ?"
        params.append(source)
    if max_price is not None:
        sql += " AND (price IS NULL OR price <= ?)"
        params.append(max_price)
    if min_rating is not None:
        sql += " AND (rating IS NULL OR rating >= ?)"
        params.append(min_rating)

    sql += " ORDER BY rating DESC NULLS LAST, price ASC LIMIT ?"
    params.append(limit)

    with _get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()

    result: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["features"] = json.loads(d["features"] or "[]")
        except Exception:
            d["features"] = []
        result.append(d)

    return result


def count_by_category(category: str) -> int:
    """
    Count products whose ``category`` field contains the given substring.

    Args:
        category: Matched with ``LIKE '%category%'`` (case-insensitive).

    Returns:
        Row count, or ``0`` if the query returns nothing.
    """
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM products WHERE LOWER(category) LIKE ?",
            (f"%{category.lower()}%",),
        ).fetchone()
    return row["cnt"] if row else 0


def clear_old_products(category: str, days: int = 1) -> None:
    """
    Remove products older than ``days`` for a fuzzy category match.

    Args:
        category: Substring match against ``category`` (case-insensitive).
        days: Delete rows whose ``timestamp`` is older than this many days.
    """
    cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
    with _get_conn() as conn:
        conn.execute(
            "DELETE FROM products WHERE LOWER(category) LIKE ? AND timestamp < ?",
            (f"%{category.lower()}%", cutoff),
        )
        conn.commit()


# Run migrations once on package import so the file is always ready.
init_db()
