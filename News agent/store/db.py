"""SQLite access layer. Small, explicit functions; no ORM."""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from collectors.base import Item

log = logging.getLogger(__name__)
SCHEMA = Path(__file__).with_name("schema.sql")


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA.read_text())
    return conn


# ---------- announcements ----------

def insert_items(conn: sqlite3.Connection, items: Iterable[Item]) -> int:
    """Insert items, de-duplicating by content_hash (and id). Returns number inserted."""
    n = 0
    for it in items:
        cur = conn.execute(
            """INSERT OR IGNORE INTO announcements
               (id, symbol, source, published_at, fetched_at, headline, body, url,
                content_hash, category, live_only)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (it.id, it.symbol, it.source, it.published_at.isoformat(), it.fetched_at.isoformat(),
             it.headline, it.body, it.url, it.content_hash, it.category, int(it.live_only)),
        )
        n += cur.rowcount
    conn.commit()
    return n


def get_announcements(conn: sqlite3.Connection, symbol: str | None = None,
                      before: datetime | None = None, since: datetime | None = None,
                      include_live_only: bool = True) -> list[sqlite3.Row]:
    """Announcements filtered by time. `before` is STRICT (published_at < before)."""
    q = "SELECT * FROM announcements WHERE 1=1"
    args: list = []
    if symbol:
        q += " AND symbol = ?"; args.append(symbol)
    if before is not None:
        q += " AND published_at < ?"; args.append(_iso_utc(before))
    if since is not None:
        q += " AND published_at >= ?"; args.append(_iso_utc(since))
    if not include_live_only:
        q += " AND live_only = 0"
    q += " ORDER BY published_at"
    return conn.execute(q, args).fetchall()


def _iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("naive datetime not allowed; pass a timezone-aware value")
    return dt.astimezone(timezone.utc).isoformat()


# ---------- extractions ----------

def upsert_extraction(conn: sqlite3.Connection, item_id: str, ext: dict, flags: list[str],
                      model_version: str, prompt_version: str, blind: bool) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO extractions
           (item_id, event_type, numbers_json, sentiment, evidence_quote, model_version,
            created_at, blind, prompt_version, flags_json, raw_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (item_id, ext["event_type"], json.dumps(ext.get("numbers", {})), int(ext["sentiment"]),
         ext["evidence_quote"], model_version, utcnow_iso(), int(blind), prompt_version,
         json.dumps(flags), json.dumps(ext)),
    )
    conn.commit()


def get_extraction(conn: sqlite3.Connection, item_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM extractions WHERE item_id=? ORDER BY created_at DESC LIMIT 1", (item_id,)
    ).fetchone()


# ---------- prices ----------

def upsert_prices(conn: sqlite3.Connection, symbol: str, df: pd.DataFrame) -> int:
    rows = [
        (symbol, d.strftime("%Y-%m-%d"), float(r.open), float(r.high), float(r.low),
         float(r.close), float(r.adj_close), float(r.volume))
        for d, r in df.iterrows()
    ]
    conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    return len(rows)


def get_prices(conn: sqlite3.Connection, symbol: str, until_date: str | None = None,
               inclusive: bool = True) -> pd.DataFrame:
    q = "SELECT * FROM prices WHERE symbol=?"
    args: list = [symbol]
    if until_date:
        q += " AND date <= ?" if inclusive else " AND date < ?"
        args.append(until_date)
    q += " ORDER BY date"
    df = pd.read_sql_query(q, conn, params=args)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    return df


# ---------- LLM cache ----------

def cache_get(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT response FROM llm_cache WHERE cache_key=?", (key,)).fetchone()
    return row["response"] if row else None


def cache_put(conn: sqlite3.Connection, key: str, kind: str, model: str, response: str) -> None:
    conn.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?,?,?,?)",
                 (key, kind, model, response, utcnow_iso()))
    conn.commit()


def iter_rows(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> Iterator[sqlite3.Row]:
    yield from conn.execute(sql, args)
