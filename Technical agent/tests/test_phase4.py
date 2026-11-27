import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tech import audit, calibration, data, journal, research, scanner, strategies as S
from tests.test_phase2 import daily_bars

ROOT = Path(__file__).parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def _bars(rows, start="2026-01-01"):
    idx = pd.bdate_range(start, periods=len(rows), tz=data.IST)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1000.0)


# ---------- statistics ----------

def test_block_bootstrap_detects_positive_and_null():
    rng = np.random.default_rng(0)
    months = np.repeat([f"2020-{m:02d}" for m in range(1, 13)] * 3, 20)
    lo, hi, p = research.block_bootstrap(rng.normal(0.3, 1, len(months)), months)
    assert lo > 0 and p < 0.01
    lo, hi, p = research.block_bootstrap(rng.normal(0.0, 1, len(months)), months)
    assert lo < 0 < hi and 0.05 < p < 0.95


def test_holm_adjustment():
    adj = research.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


# ---------- strategies ----------

def _frame(rows):
    f = S.frame(_bars(rows))
    f["atr"] = 1.0
    f["sma5"] = 1e9            # never triggers mean exit unless set
    return f


def test_simulate_target_exit_and_costs():
    rows = [(100, 100, 100, 100)] + [(100, 101.2, 99.5, 101), (101, 102.5, 100.5, 102)] + [(102, 102, 101.5, 102)] * 20
    f = _frame(rows)
    v = S.Variant("D_pullback", {"k": 1.0}, 1.0, horizon=10)
    r = S.simulate(f, 0, v, cost_pct=0.0)
    assert r["reason"] == "target" and r["t1"] and r["t2"] and r["r"] == pytest.approx(2.0)
    r2 = S.simulate(f, 0, v, cost_pct=0.5)
    assert r2["r"] == pytest.approx(2.0 - 0.5)            # 0.5% of 100 = 0.5 = 0.5R when risk is 1


def test_simulate_same_bar_stop_first_and_expiry():
    f = _frame([(100, 100, 100, 100), (100, 103, 98, 100)] + [(100, 100.2, 99.8, 100)] * 20)
    r = S.simulate(f, 0, S.Variant("D_pullback", {"k": 1.0}, 1.0, horizon=10), 0.0)
    assert r["reason"] == "stop" and not r["t1"] and r["r"] == pytest.approx(-1.0)
    f2 = _frame([(100, 100, 100, 100)] + [(100, 100.3, 99.7, 100)] * 20)
    r2 = S.simulate(f2, 0, S.Variant("D_pullback", {"k": 1.0}, 1.0, horizon=10), 0.0)
    assert r2["reason"] == "expiry" and r2["bars"] == 10


def test_simulate_mean_exit_uses_next_open():
    f = _frame([(100, 100, 100, 100), (100, 100.5, 99.5, 100.4), (100.6, 101, 100, 100.8)] + [(100, 100, 100, 100)] * 20)
    f["sma5"] = 100.2
    r = S.simulate(f, 0, S.Variant("E_mean_rev", {"rsi2": 10}, 3.0, horizon=10, exit_mode="mean"), 0.0)
    assert r["reason"] == "signal" and r["exit"] == pytest.approx(100.6)


@pytest.mark.parametrize("fam", ["A_trend", "B_breakout", "C_retest", "D_pullback", "E_mean_rev", "F_momentum"])
def test_signals_have_no_lookahead(fam):
    df = daily_bars(900, seed=4)
    v = next(x for x in S.grid() if x.family == fam and x.canonical)
    full = S.signals(S.frame(df), v)
    t = 700
    part = S.signals(S.frame(df.iloc[: t + 1]), v)
    assert (full[: t + 1] == part).all()


def test_trades_do_not_overlap():
    df = daily_bars(1500, seed=8)
    f = S.frame(df)
    v = next(x for x in S.grid() if x.family == "D_pullback" and x.canonical)
    tr = S.run_variant(f, v, 0.3, "X")
    assert len(tr) > 5
    for a, b in zip(tr[:-1], tr[1:]):
        assert b["pos"] > a["exit_pos"]


# ---------- audit ----------

def test_audit_flags_duplicates_violations_and_gaps():
    df = _bars([(100, 101, 99, 100)] * 10)
    df.iloc[3, df.columns.get_loc("high")] = 98            # high below open/close
    df = pd.concat([df, df.iloc[[5]]])                     # duplicate date
    cal = pd.DatetimeIndex(pd.bdate_range("2026-01-01", periods=12, tz=data.IST).normalize())
    r = audit.ticker_checks("X", df.sort_index(), cal, None)
    assert r["dup_dates"] == 1 and r["ohlc_violations"] >= 1 and r["missing_sessions"] == 0
    r2 = audit.ticker_checks("Y", df.iloc[:5].drop(df.index[2]), cal, None)
    assert r2["missing_sessions"] == 1


def test_survivorship_measure():
    idx = pd.bdate_range("2020-01-01", periods=800, tz=data.IST)
    ix = pd.DataFrame({"close": np.linspace(100, 110, 800)}, idx)
    winners = {f"W{i}": pd.DataFrame({"close": np.linspace(100, 200, 800)}, idx) for i in range(3)}
    r = audit.survivorship(winners, ix, list(winners), [2])[0]
    assert r["bias_cagr_pp"] > 10 and r["ew_cagr_pct"] > r["index_cagr_pct"]


# ---------- portfolio / validation ----------

def _trades(n, mean_r, start="2015-01-01", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"date": dates, "ticker": [f"T{i % 40}" for i in range(n)], "r": rng.normal(mean_r, 1.0, n),
                         "bars": 10, "risk_pct": 3.0, "sector": [f"S{i % 6}" for i in range(n)], "ret_pct": 0.0,
                         "t1": rng.random(n) < .4, "t2": rng.random(n) < .3, "t3": rng.random(n) < .1,
                         "reason": rng.choice(["stop", "target", "expiry"], n), "mfe_r": 1.0, "mae_r": 1.0,
                         "regime": rng.choice([1, 3, 7], n), "bench_regime": 1})


def test_portfolio_respects_position_limit():
    t = _trades(10, 0.1)
    t["date"] = pd.Timestamp("2020-01-01")
    p = research.portfolio(t, CFG, max_pos=3, max_per_sector=5)
    assert p["trades_taken"] == 3 and p["skipped_for_limits"] == 7


def test_noise_strategy_is_not_validated():
    tr = _trades(3000, 0.0)
    tr["family"], tr["variant"], tr["canonical"] = "A_trend", "A_trend[x]", True
    tr["year"] = pd.to_datetime(tr["date"]).dt.year
    val = research.validate(tr, {}, CFG)
    assert not val["families"]["A_trend"]["validated"]


# ---------- calibration ----------

def test_calibration_split_is_ordered_with_embargo():
    d = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=2000)})
    a, v, t = calibration.split(d)
    assert a.date.max() + pd.Timedelta(days=29) < v.date.min() and v.date.max() + pd.Timedelta(days=29) < t.date.min()


# ---------- scanner / journal ----------

def test_scanner_returns_no_trade_without_validated_family():
    bars = {"A.NS": daily_bars(600, 1), "^NSEI": daily_bars(600, 2)}
    bars["A.NS"]["volume"] = 1e7
    val = {"families": {"A_trend": {"validated": False, "canonical": "x"}}}
    s = scanner.scan(bars, pd.DataFrame(), val, val, CFG, 500000)
    assert s["decision"] == "NO TRADE" and s["candidates"] == []


def test_scanner_needs_both_universes():
    v500 = {"families": {"A_trend": {"validated": True, "canonical": "x"}}}
    v50 = {"families": {"A_trend": {"canonical_stats": {"exp_r": -0.01}}}}
    assert scanner.validated_families(v500, v50) == {}


def test_journal_no_trade_scan_row_and_dashboard(tmp_path):
    cfg = json.loads(json.dumps(CFG))
    cfg["journal"]["db"] = "j.db"
    conn = journal.connect(cfg, tmp_path)
    ids = journal.record_scan(conn, {"candidates": [], "reason": "none", "validated_families": [], "as_of": "2026-11-26"}, cfg)
    row = conn.execute("SELECT * FROM recs WHERE id=?", (ids[0],)).fetchone()
    assert row["status"] == "no_trade" and row["decision"] == "NO TRADE" and row["mode"] == "paper"
    assert journal.update(conn, cfg, tmp_path, fetch=lambda *a: pd.DataFrame())["checked"] == 0
    d = journal.dashboard(conn)
    assert d["closed"] == 0 and not d["enough"]


def test_grid_walk_forward_uses_only_past_and_exposes_decay():
    from tech import meanrev
    rows = []
    for y in range(2015, 2025):
        for i in range(60):
            d = pd.Timestamp(f"{y}-03-01") + pd.Timedelta(days=i)
            # combo A is great before 2020 and terrible after; combo B is flat
            rows.append({"date": d, "signal": "A", "filter": "f", "hold": 5, "r": 0.5 if y < 2020 else -0.5, "ticker": "X"})
            rows.append({"date": d, "signal": "B", "filter": "f", "hold": 5, "r": 0.0, "ticker": "X"})
    wf = meanrev.grid_walk_forward(pd.DataFrame(rows))
    by = {p["year"]: p for p in wf["picks"]}
    assert by[2020]["chosen"].startswith("A") and by[2020]["oos"] == pytest.approx(-0.5)   # picked on the past, punished OOS
    assert wf["oos_exp_r"] < 0.5


def test_bootstrap_p_has_no_resolution_floor():
    rng = np.random.default_rng(1)
    months = np.repeat([f"m{i}" for i in range(120)], 10)
    _, _, p = research.block_bootstrap(rng.normal(0.5, 1, len(months)), months, n_boot=500)
    assert 0 < p < 1 / 501                         # far below 1/n_boot, but not exactly zero


def test_forward_test_rows_are_tracked_not_actionable(tmp_path):
    cfg = json.loads(json.dumps(CFG))
    cfg["journal"]["db"] = "j.db"
    conn = journal.connect(cfg, tmp_path)
    row = {"ticker": "X.NS", "strategy": "E2_mr_extension_forward_test", "regime": 7, "aggressive": 100.0, "conservative": 99.0,
           "stop": 94.0, "targets": [106.0, 112.0, 118.0], "p_t1": .19, "p_t2": .01, "p_t3": 0, "p_stop": .05, "exp_r": .17, "n": 512}
    ids = journal.record_forward(conn, [row], "2026-11-26", cfg)
    again = journal.record_forward(conn, [row], "2026-11-26", cfg)
    r = conn.execute("SELECT * FROM recs").fetchone()
    assert len(ids) == 1 and again == [] and r["actionable"] == 0 and r["decision"] == "FORWARD TEST" and r["status"] == "pending"
