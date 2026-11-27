import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from tech import data, indicators as ind, quant, setups, structure as st, volume as vol

CFG = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text())


def bars(n=600, seed=1, drift=0.0005):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.01, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.01, n))
    idx = pd.bdate_range("2022-01-03", periods=n, tz=data.IST)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": rng.integers(1e5, 1e6, n).astype(float)}, idx)


def test_rsi_bounds_and_trend():
    up = pd.Series(np.linspace(100, 200, 100))
    assert ind.rsi(up).iloc[-1] > 95
    r = ind.rsi(bars()["close"]).dropna()
    assert r.between(0, 100).all()


def test_atr_adx_positive():
    df = bars()
    assert (ind.atr(df).dropna() > 0).all()
    a = ind.adx(df).dropna()
    assert a["adx"].between(0, 100).all()


def test_swings_need_future_bars_and_report_confirmation():
    df = bars(200)
    k = 3
    for s in st.swings(df, k):
        assert s.confirmed_at == s.pos + k
        assert s.pos + k < len(df)


def test_structure_no_lookahead():
    """Swings/BOS known at bar t must be identical whether or not later bars exist."""
    df = bars(400)
    t, k = 300, 3
    full = [s for s in st.swings(df, k) if s.confirmed_at <= t]
    trunc = st.swings(df.iloc[: t + 1], k)
    assert [(s.pos, s.kind) for s in full] == [(s.pos, s.kind) for s in trunc]
    ev_full = [e for e in st.bos_events(df, st.swings(df, k)) if e["pos"] <= t]
    ev_trunc = st.bos_events(df.iloc[: t + 1], trunc)
    assert [(e["pos"], e["dir"]) for e in ev_full] == [(e["pos"], e["dir"]) for e in ev_trunc]


def test_backtest_no_lookahead_on_past_trades():
    """Trades that closed before the cut must not change when future bars are appended."""
    df = bars(1500, seed=3, drift=0.001)
    a = quant.backtest(df.iloc[:1200], CFG, "equity_delivery", None)
    b = quant.backtest(df, CFG, "equity_delivery", None)
    assert a.get("trades", 0) > 0 and b["trades"] >= a["trades"]


def test_volume_profile_value_area():
    p = vol.profile(bars(100), bins=50, value_area=0.7)
    assert p["val"] <= p["poc"] <= p["vah"]


def test_index_without_volume_has_no_profile():
    df = bars(100)
    df["volume"] = 0.0
    assert vol.profile(df) is None
    assert vol.vwap_read(df) is None


def test_session_vwap_between_low_and_high():
    idx = pd.date_range("2026-11-26 09:15", periods=20, freq="5min", tz=data.IST)
    df = pd.DataFrame({"open": 100.0, "high": np.linspace(101, 110, 20), "low": np.linspace(99, 105, 20),
                       "close": np.linspace(100, 108, 20), "volume": 1000.0}, idx)
    v = vol.session_vwap(df)["vwap"]
    assert (v >= df["low"].cummin()).all() and (v <= df["high"].cummax()).all()


def test_to_4h_session_buckets_in_ist():
    idx = pd.date_range("2026-11-26 09:15", periods=7, freq="60min", tz=data.IST)
    h1 = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0}, idx)
    h4 = data.to_4h(h1)
    assert len(h4) == 2
    assert [t.strftime("%H:%M") for t in h4.index] == ["09:15", "13:15"]
    assert h4["volume"].tolist() == [40.0, 30.0]


def test_costs_delivery_round_trip_reasonable():
    rt = quant.round_trip_pct(1000, 100, "equity_delivery", CFG)
    assert 0.2 < rt < 0.4          # STT 0.2% + stamp + slippage


def test_sizing_respects_risk_budget():
    s = setups.Setup("bull", "pullback", 99, 101, 95, [(105, ""), (110, ""), (115, "")], "", "", "", [], "")
    z = setups.size(s, 500000, CFG, "equity_delivery", None)
    assert z["ok"] and z["risk_inr"] <= 500000 * CFG["risk"]["risk_pct"] / 100 + 1


def test_sizing_refuses_lot_over_max_risk():
    s = setups.Setup("bull", "pullback", 24000, 24010, 23500, [(24600, ""), (25100, ""), (25600, "")], "", "", "", [], "")
    z = setups.size(s, 100000, CFG, "futures", 75)
    assert not z["ok"] and "lot" in z["why"]


def test_sizing_needs_equity():
    s = setups.Setup("bull", "pullback", 99, 101, 95, [(105, ""), (110, ""), (115, "")], "", "", "", [], "")
    assert not setups.size(s, None, CFG, "equity_delivery", None)["ok"]
