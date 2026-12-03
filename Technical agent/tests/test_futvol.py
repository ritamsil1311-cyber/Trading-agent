"""Index volume from futures + order-flow proxy (tech/futvol.py). No network."""
from datetime import date

from types import SimpleNamespace

import pandas as pd
import pytest

from tech import data as D, futvol as F, replay as R, setups, volume as vol


def _bars(day: str, vols: list[float], start: str = "09:15", close=None) -> pd.DataFrame:
    idx = pd.date_range(f"{day} {start}", periods=len(vols), freq="5min", tz="Asia/Kolkata")
    c = close if close is not None else [100.0] * len(vols)
    return pd.DataFrame({"open": c, "high": [x + 1 for x in c], "low": [x - 1 for x in c], "close": c,
                         "volume": vols}, index=idx)


def test_intraday_volume_rescales_pre_expiry_days_to_bhavcopy_total():
    # lot 65: shares -> contracts. 2026-11-20 is before the last expiry (11-24): live contract only had 10+30 contracts
    # but the bhavcopy says 400 traded in all expiries -> scaled x10, shape kept. 12-01: after expiry, no bhavcopy -> as is.
    a = pd.concat([_bars("2026-11-20", [650, 1950]), _bars("2026-12-01", [650, 650])])
    v = F.intraday_volume([(65, a)], {date(2026, 11, 20): 400.0}, date(2026, 11, 24))
    assert v.tolist() == pytest.approx([100, 300, 10, 10])


def test_intraday_volume_zero_for_pre_expiry_day_without_bhavcopy():
    a = _bars("2026-11-20", [650, 650])
    assert F.intraday_volume([(65, a)], {}, date(2026, 11, 24)).tolist() == [0, 0]


def test_intraday_volume_sums_contracts_and_15m_buckets():
    a, b = _bars("2026-12-01", [650, 650, 650]), _bars("2026-12-01", [130, 0, 0])
    v = F.intraday_volume([(65, a), (65, b)], {}, date(2026, 11, 24))
    assert v.tolist() == [12, 10, 10]
    idx15 = pd.DatetimeIndex([pd.Timestamp("2026-12-01 09:15", tz="Asia/Kolkata")])
    out = F._to_index(pd.DataFrame({"close": [1.0], "volume": [0.0]}, index=idx15), v, 15)
    assert out["volume"].tolist() == [32] and out.attrs["volume"] == "futures"


def _ctx_of(x: float, y: float, z: float):
    return {"order_flow": {"session_clv": x, "last30m_clv": y, "three_session_clv": z}}


@pytest.mark.parametrize("of,bull,bear", [((0.3, 0.2, 0.15), 10, 0), ((0.05, -0.2, 0.0), 0, 3),
                                          ((0.1, 0.1, -0.1), 7, 3)])
def test_order_flow_rule(of, bull, bear):
    got = {}
    for side in ("bull", "bear"):
        got[side] = _of_points(side, _ctx_of(*of))
    assert (got["bull"], got["bear"]) == (bull, bear)


def _of_points(side, ctx_part):
    # minimal ctx: every other part sees "no data"; order_flow reads only ctx["order_flow"]
    s = SimpleNamespace(entry=100.0, targets=[(110.0, "liquidity")], entry_sources=[], stop=95.0, rr=[2.0, 3.0, 4.0])
    q = {"atr": 1.0, "rsi": 50.0, "macd": {"hist": 0.0}, "macd_hist_rising": False, "adx": 10.0, "pdi": 0.0, "mdi": 0.0}
    ctx = {"price": 100.0, "quant": q, "structs": {}, "ma": {}, "profiles": {}, "avwap": {}, "deriv": {}, **ctx_part}
    w = {"market_structure": 15, "mtf_alignment": 15, "volume_profile": 10, "vwap": 10, "liquidity": 10,
         "order_flow": 10, "derivatives": 10, "quant": 10, "risk_reward": 10}
    sc = setups.score(side, s, ctx, w)
    c = sc["components"]["order_flow"]
    assert c["available"]
    return c["pts"]


def test_order_flow_unavailable_without_bars():
    assert vol.order_flow_proxy(None) is None
    assert vol.order_flow_proxy(_bars("2026-12-01", [0] * 10)) is None


def test_order_flow_proxy_sign():
    up = _bars("2026-12-01", [10] * 8, close=[100.0] * 8)
    up["low"] = up["close"] - 2     # closes near the high -> buying pressure
    of = vol.order_flow_proxy(up)
    assert of["session_clv"] > 0.3 and of["last30m_clv"] > 0.3


def test_replay_never_uses_live_futures_volume():
    class S:
        now = pd.Timestamp("2022-01-03 08:45", tz="Asia/Kolkata").to_pydatetime()
        cur_lot = 50
        def fetch(self, *a):
            return None
    with R.patched(S(), 0.005):
        md = D.MarketData(D.Instrument("NIFTY", "^NSEI", "index", "NIFTY"))
        assert D.futures_volume(md, {"upstox": {"futures_volume": {"enabled": True}}}) is None
        assert md.futures_5m is None and md.notes == []


def test_apply_skips_stocks_and_never_raises(monkeypatch):
    md = D.MarketData(D.Instrument("RELIANCE", "RELIANCE.NS", "stock", "RELIANCE"))
    F.apply(md, {}, D.ROOT)
    assert md.futures_5m is None
    from tech import upstox as U
    monkeypatch.setattr(U, "use", lambda f: True)
    monkeypatch.setattr(U, "futures", lambda s: (_ for _ in ()).throw(RuntimeError("boom")))
    md = D.MarketData(D.Instrument("NIFTY", "^NSEI", "index", "NIFTY"))
    F.apply(md, {}, D.ROOT)
    assert md.futures_5m is None and "unavailable" in md.notes[-1]
