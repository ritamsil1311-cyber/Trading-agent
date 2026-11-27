"""Proves analyze(symbol, as_of) cannot see data from at/after as_of."""
import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from analyze.analyzer import analyze, bars_closed_before
from collectors.base import IST, Item
from extract.extractor import LLMResult
from store import db

AS_OF = datetime(2026, 11, 20, 11, 0, tzinfo=IST)      # Friday 11:00 IST, market open
ANSWER = {"bullish_factors": ["x"], "bearish_factors": [], "unknowns": [], "lean": "neutral",
          "confidence": "low", "possibly_priced_in": False, "priced_in_reason": "", "fundamentals_view": "unknown",
          "valuation_view": "unknown", "governance_view": "unknown", "source_ids": [1]}


class CaptureLLM:
    model = "capture"
    def __init__(self):
        self.prompts = []
    def complete(self, system, messages, schema):
        self.prompts.append(messages[0]["content"])
        return LLMResult(json.dumps(ANSWER), "capture")


def _prices(days):
    idx = pd.bdate_range(end=days, periods=40)
    return pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": range(100, 140),
                         "adj_close": range(100, 140), "volume": 1e6}, index=idx)


def _base_db():
    conn = db.connect(":memory:")
    db.insert_items(conn, [
        Item(id="past1", symbol="ABC", source="bse", published_at=AS_OF - timedelta(days=2),
             headline="Order win Rs 500 crore", url="u_past1"),
        Item(id="past2", symbol="ABC", source="rss:x", published_at=AS_OF - timedelta(minutes=1),
             headline="Analyst upgrade", url="u_past2", live_only=True),
    ])
    db.upsert_prices(conn, "ABC", _prices("2026-11-19"))
    return conn


def _add_future(conn):
    db.insert_items(conn, [
        Item(id="same_instant", symbol="ABC", source="bse", published_at=AS_OF,
             headline="FUTURE: published exactly at as_of", url="u_future0"),
        Item(id="fut", symbol="ABC", source="bse", published_at=AS_OF + timedelta(hours=3),
             headline="FUTURE: fraud allegations", url="u_future1"),
    ])
    fut = _prices("2026-12-31")
    fut = fut[fut.index >= "2026-11-20"]
    fut["close"] = fut["adj_close"] = 1.0          # a crash the analyzer must not see
    db.upsert_prices(conn, "ABC", fut)


def test_future_items_and_prices_do_not_change_the_prompt():
    llm_a, llm_b = CaptureLLM(), CaptureLLM()
    clean = _base_db()
    a = analyze(clean, llm_a, "ABC", AS_OF)
    dirty = _base_db()
    _add_future(dirty)
    b = analyze(dirty, llm_b, "ABC", AS_OF)
    assert llm_a.prompts == llm_b.prompts                     # identical model input
    assert "FUTURE" not in llm_b.prompts[0]
    assert a.price_context == b.price_context
    assert a.n_items == b.n_items == 2
    assert all("future" not in u for u in b.source_urls)


def test_todays_bar_excluded_until_close():
    df = _prices("2026-11-20")
    assert bars_closed_before(df, AS_OF).index[-1] == pd.Timestamp("2026-11-19")      # 11:00: not closed
    after_close = datetime(2026, 11, 20, 15, 31, tzinfo=IST)
    assert bars_closed_before(df, after_close).index[-1] == pd.Timestamp("2026-11-20")


def test_naive_as_of_rejected():
    import pytest
    with pytest.raises(ValueError):
        analyze(_base_db(), CaptureLLM(), "ABC", datetime(2026, 11, 20, 11, 0))
