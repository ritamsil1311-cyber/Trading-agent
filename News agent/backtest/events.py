"""Historical news events from BSE filings, mapped to the first tradable session.

Point-in-time rules:
* An event uses only its own `published_at` (BSE dissemination time). Filing content is never
  needed, so headlines-only data is enough and no LLM is involved (no hindsight from model training).
* The entry session is the first session whose 09:15 IST open is strictly after `published_at`.
  A filing at 08:00 IST trades that morning; one at 09:15:00 or later trades the next session.
* RSS items are live-only and are never used here.
"""
from __future__ import annotations

import re
import sqlite3
from datetime import time

import numpy as np
import pandas as pd

from collectors.base import IST
from extract.extractor import is_order_candidate

MARKET_OPEN = time(9, 15)

# Order matters: first match wins. Patterns are matched against the BSE category string (lower case).
CLASS_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("results", ("result / financial results", "integrated filing (financial)")),
    ("credit_rating", ("credit rating",)),
    ("acquisition", ("acquisition", "joint venture", "amalgamation", "scheme of arrangement",
                     "diversification", "sale of shares", "memorandum of understanding")),
    ("capital_raise", ("raising of funds", "qualified institutional placement", "preferential issue",
                       "issue of securities", "allotment of equity shares")),
    ("payout", ("dividend", "buy back", "bonus")),
    ("mgmt_change", ("change in management", "change in directorate", "resignation", "cessation",
                     "retirement", "demise", "appointment of statutory auditor")),
    ("insider_sast", ("disclosures under reg. 29", "disclosures under reg. 31",
                      "disclosures under reg. 10")),
    ("clarification", ("clarification",)),
    ("analyst_meet", ("analyst / investor meet", "earnings call transcript", "investor presentation")),
    ("monthly_update", ("monthly business updates",)),
    ("press_release", ("press release",)),
    ("board_outcome", ("outcome of board meeting",)),
]
# Housekeeping filings: excluded from every signal, including the "trending" intensity count.
ROUTINE = ("newspaper publication", "reg. 74 (5)", "loss of certificate", "closure of trading window",
           "allotment of esop", "agm", "egm", "postal ballot", "brsr", "business responsibility",
           "compliance certificate", "secretarial compliance", "pcs certificate", "annual report",
           "record date", "book closure", "board meeting / board meeting", "rescheduled",
           "code of conduct", "trading plan", "asset cover", "commercial paper", "reg. 57",
           "initial disclosure", "annual disclosure", "half yearly report", "certificate from ceo",
           "registered office", "monitoring agency", "deviation & variation", "amendments to memorandum",
           "court convened", "meeting updates", "company secretary")
RESULTS_HEADLINE = re.compile(r"\b(financial|quarterly|audited|unaudited)\s+results?\b", re.I)


def classify(category: str | None, headline: str, body: str = "") -> str:
    cat = (category or "").lower()
    if cat.startswith("result") or (("outcome" in cat or "board meeting" in cat)
                                    and RESULTS_HEADLINE.search(headline or "")):
        return "results"
    if is_order_candidate(category, headline or "", body or ""):
        return "order_win"
    for cls, pats in CLASS_RULES:
        if any(p in cat for p in pats):
            return cls
    if any(p in cat for p in ROUTINE):
        return "routine"
    if "general" in cat:
        return "general"
    return "other"


def load_events(conn: sqlite3.Connection, symbols: list[str] | None = None) -> pd.DataFrame:
    """All historical (non live-only) filings with an event class. published_at is tz-aware UTC."""
    q = ("SELECT id, symbol, published_at, category, headline, body FROM announcements "
         "WHERE live_only = 0")
    df = pd.read_sql_query(q, conn)
    if symbols is not None:
        df = df[df["symbol"].isin(symbols)]
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, format="ISO8601")
    df["cls"] = [classify(c, h, b) for c, h, b in zip(df["category"], df["headline"], df["body"])]
    return df.drop(columns=["body"]).reset_index(drop=True)


def session_opens(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """09:15 IST open of each trading date, as UTC timestamps."""
    local = pd.DatetimeIndex(dates).normalize() + pd.Timedelta(hours=9, minutes=15)
    return local.tz_localize(IST).tz_convert("UTC")


def entry_index(published_at: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Index into `dates` of the first session opening strictly after each published_at; -1 if none."""
    opens = session_opens(dates).asi8
    pub = pd.DatetimeIndex(published_at).tz_convert("UTC").asi8
    idx = np.searchsorted(opens, pub, side="right")
    return np.where(idx < len(dates), idx, -1)
