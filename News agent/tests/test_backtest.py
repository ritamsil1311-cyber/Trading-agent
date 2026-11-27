"""News backtester: entry timing, costs, no look-ahead, and an end-to-end planted-effect check."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from backtest import engine
from backtest.events import classify, entry_index
from collectors.base import IST, Item
from store import db

DATES = pd.DatetimeIndex(["2025-03-03", "2025-03-04", "2025-03-07", "2025-03-10"])  # Mon Tue Fri Mon


def _ts(*a):
    return pd.Timestamp(datetime(*a, tzinfo=IST))


@pytest.mark.parametrize("pub, expected", [
    (_ts(2025, 3, 3, 8, 0), 0),        # pre-open Monday -> Monday open
    (_ts(2025, 3, 3, 9, 15), 1),       # exactly at the open -> too late, next session
    (_ts(2025, 3, 3, 11, 0), 1),       # intraday -> next session
    (_ts(2025, 3, 7, 16, 0), 3),       # Friday after close -> Monday
    (_ts(2025, 3, 8, 10, 0), 3),       # Saturday -> Monday
    (_ts(2025, 3, 10, 12, 0), -1),     # no later session in the data
])
def test_entry_is_first_open_strictly_after_publication(pub, expected):
    assert entry_index(pd.Series([pub]), DATES)[0] == expected


def test_classify():
    assert classify("Result / Financial Results", "Q3 results") == "results"
    assert classify("Board Meeting / Outcome of Board Meeting", "Audited Financial Results for FY25") == "results"
    assert classify("Company Update / Award of Order / Receipt of Order", "Order") == "order_win"
    assert classify("Company Update / Newspaper Publication", "Notice") == "routine"
    assert classify("Company Update / Credit Rating", "CRISIL reaffirms") == "credit_rating"


def test_round_trip_cost_delivery():
    cfg = {"notional_inr": 100000, "slippage_pct": 0.10,
           "costs": {"brokerage_pct": 0.0, "brokerage_max_inr": 20.0, "stt_pct": 0.1, "exchange_txn_pct": 0.00297,
                     "sebi_per_crore_inr": 10.0, "gst_pct": 18.0, "stamp_duty_buy_pct": 0.015}}
    assert engine.round_trip_cost_pct(cfg) == pytest.approx(0.4226, abs=1e-3)


def test_non_overlapping():
    assert engine.non_overlapping(np.array([0, 2, 5, 6, 11]), 5).tolist() == [0, 5, 11]


def test_bh_matches_definition():
    q = engine.bh_qvalues(np.array([0.01, 0.04, 0.03, 0.5]))
    assert q.tolist() == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


# ------------------------------------------------------------------ synthetic end-to-end

CFG = {
    "db_path": ":memory:", "prices": {"benchmark": "^NSEI"},
    "backtest": {"hold_days": [5], "min_events": 30, "bh_q": 0.10, "follow_sigma": 1.5, "random_seeds": 100,
                 "exclude_classes": ["routine"], "min_avg_daily_value_inr": 0, "slippage_pct": 0.10,
                 "tune_until": "2024-06-30", "notional_inr": 100000,
                 "trending": {"window": 3, "ratio": 3.0, "min_filings": 3},
                 "costs": {"brokerage_pct": 0.0, "brokerage_max_inr": 20.0, "stt_pct": 0.1,
                           "exchange_txn_pct": 0.00297, "sebi_per_crore_inr": 10.0, "gst_pct": 18.0,
                           "stamp_duty_buy_pct": 0.015}},
}


def _world(effect_pct: float, seed: int = 0):
    """12 stocks, random-walk prices; a credit-rating filing every ~25 sessions, published pre-open.
    After each filing the stock gains effect_pct spread evenly over the next 5 sessions."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", "2025-12-31")
    conn = db.connect(":memory:")
    nifty = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, len(dates))))
    db.upsert_prices(conn, "^NSEI", pd.DataFrame({"open": nifty, "high": nifty, "low": nifty, "close": nifty,
                                                   "adj_close": nifty, "volume": 1e6}, index=dates))
    items = []
    for k in range(12):
        sym = f"S{k}"
        ret = rng.normal(0, 0.012, len(dates)) + np.diff(np.log(nifty), prepend=np.log(nifty[0]))
        ev_idx = np.arange(70 + k, len(dates) - 10, 25)
        for i in ev_idx:
            ret[i:i + 5] += np.log1p(effect_pct / 100) / 5
            items.append(Item(id=f"{sym}-{i}", symbol=sym, source="bse",
                              published_at=datetime.combine(dates[i].date(), datetime.min.time(), IST)
                              + timedelta(hours=8), headline=f"Credit rating {i}",
                              category="Company Update / Credit Rating"))
        close = 100 * np.exp(np.cumsum(ret))
        open_ = np.r_[close[0], close[:-1]]  # open = previous close, so the effect starts at the entry open
        db.upsert_prices(conn, sym, pd.DataFrame({"open": open_, "high": close, "low": close, "close": close,
                                                  "adj_close": close, "volume": 1e6}, index=dates))
    db.insert_items(conn, items)
    return conn, [f"S{k}" for k in range(12)]


def test_planted_effect_is_validated():
    conn, syms = _world(effect_pct=3.0)
    res, meta = engine.run(conn, syms, CFG)
    row = res[(res.signal == "credit_rating") & (res.n_hold == 5)].iloc[0]
    assert row.side == "long" and row.verdict == "VALIDATED"
    assert row.excess_h == pytest.approx(3.0, abs=1.0)


def test_no_effect_is_not_validated():
    conn, syms = _world(effect_pct=0.0, seed=1)
    res, _ = engine.run(conn, syms, CFG)
    assert not (res.verdict == "VALIDATED").any()


def test_future_filings_do_not_change_past_signals():
    conn, syms = _world(effect_pct=0.0, seed=2)
    bt = CFG["backtest"]
    panels = engine.build_panel(conn, syms, "^NSEI", 0)
    from backtest.events import load_events
    before = engine.build_signals(load_events(conn, syms), panels, bt)
    cutoff = panels["S0"].dates[400]
    db.insert_items(conn, [Item(id=f"late{j}", symbol="S0", source="bse",
                                published_at=datetime.combine(cutoff.date(), datetime.min.time(), IST)
                                + timedelta(hours=11, minutes=j), headline=f"Order {j}",
                                category="Company Update / Acquisition") for j in range(6)])
    after = {s.name: s for s in engine.build_signals(load_events(conn, syms), panels, bt)}
    for b in before:
        a = after[b.name]
        old, new = b.entries.get("S0", np.array([])), a.entries.get("S0", np.array([]))
        assert old[old <= 400].tolist() == new[new <= 400].tolist(), b.name
