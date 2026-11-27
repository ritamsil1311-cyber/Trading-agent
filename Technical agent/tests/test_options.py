import copy
import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from tech import options as O, signal_schema as SS, signals
from tests.test_signals import CLOSED, _run, fire  # noqa: F401  (fixture re-export)

ROOT = Path(__file__).parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
IST = O.IST
NOW = datetime(2026, 11, 26, 18, 0, tzinfo=IST)


def chain(spot=1000.0, step=10.0, n=12, expiry="08-Dec-2026", iv=20.0, oi=50_000, vol=10_000, spread=0.004,
          ts="2026-11-26T15:30:00+05:30", blank_ask_at=None):
    exp = O.parse_expiry(expiry)
    T = O.years_to(exp, NOW)
    strikes = {}
    atm = round(spot / step) * step
    for i in range(-n, n + 1):
        k = atm + i * step
        legs = {}
        for side in ("CE", "PE"):
            px = O.bs_greeks(spot, k, T, iv, side, CFG["options"]["risk_free_rate"])["bs_price"]
            px = max(px, 0.5)
            ask = None if blank_ask_at == (k, side) else round(px * (1 + spread / 2), 2)
            legs[side] = {"bid": round(px * (1 - spread / 2), 2), "ask": ask, "ltp": round(px * 1.3, 2), "oi": oi,
                          "chg_oi": 0, "iv": iv, "volume": vol, "bid_qty": 1, "ask_qty": 1}
        strikes[k] = legs
    return {"symbol": "TST", "expiry": expiry, "expiries": ["01-Dec-2026", expiry, "29-Dec-2026"], "spot": spot,
            "timestamp": ts, "strikes": strikes}


def underlying(direction="BUY", style="SWING", ref=1000.0, atr=20.0):
    p = signals.build_plan(instrument="TST", itype="EQUITY", direction=direction, style=style, strategy="T", timeframe="1D",
                           ref_price=ref, atr=atr, stop_atr=1.5, trigger="next open in range", segment="equity_delivery",
                           lot=None, capital=1_000_000, cfg=CFG)
    p.pop("_sizing_ok")
    p["entry"].update(level_status="PLANNED", trigger_confirmed=False)
    p.update(signal_id="TA-TST-X", status="ACTIVE", holding_period="5 sessions", validation={}, confirmation_required=[],
             invalidation_conditions=["x"], expiry="2026-11-27T10:00:00+05:30", eligibility="RESEARCH_ONLY",
             execution_eligible=False, execution_blockers=[], reasoning=[], evidence={}, claude_review=None,
             confidence={"score": None, "basis": "x"},
             data={"last_bar": "2026-11-26T00:00:00+05:30", "timeframe": "1D", "age_minutes": 1.0, "fresh": True, "price_source": "x"})
    return p


def fetcher(ch):
    return lambda sym, exp: (ch if exp in (None, ch["expiry"]) else dict(ch, expiry=exp))


def run(direction="BUY", ch=None, capital=1_000_000, lot=50, now=NOW, tmp=None):
    cfg = copy.deepcopy(CFG)
    cfg["options"]["snapshot_db"] = str(tmp / "o.db") if tmp else "data/test_options.db"
    return signals.option_signal(underlying(direction), fetcher(ch or chain()), "swing", lot, capital, now, cfg, tmp or ROOT)


def test_bullish_buys_ce_and_bearish_buys_pe(tmp_path):
    ce, _ = run("BUY", tmp=tmp_path)
    pe, _ = run("SELL", tmp=tmp_path)
    assert ce["option"]["option_type"] == "CE" and ce["option"]["view"] == "BULLISH" and ce["direction"] == "BUY"
    assert pe["option"]["option_type"] == "PE" and pe["option"]["view"] == "BEARISH" and pe["direction"] == "BUY"


def test_stop_and_targets_consistent_for_ce_and_pe(tmp_path):
    for d in ("BUY", "SELL"):
        s, why = run(d, tmp=tmp_path)
        assert s, why
        ask = s["entry"]["maximum"]
        tg = [t["price"] for t in s["targets"]]
        assert s["stop_loss"]["price"] < ask < tg[0] < tg[1] < tg[2]        # premium: bought for both CE and PE
        o = s["option"]
        if o["option_type"] == "CE":
            assert o["stop"]["underlying"] < o["targets_underlying"][0] < o["targets_underlying"][2]
        else:
            assert o["stop"]["underlying"] > o["targets_underlying"][0] > o["targets_underlying"][2]
        assert SS.plan_problems(s, s["risk"]["risk_budget"]) == []


def test_lot_size_and_defined_max_loss(tmp_path):
    s, _ = run("BUY", capital=5_000_000, lot=50, tmp=tmp_path)
    r, o = s["risk"], s["option"]
    assert r["lot_size"] == 50 and r["quantity"] % 50 == 0 and r["lots"] >= 1
    per_lot = o["entry_premium"] * 50 + o["costs_per_lot"]["total"]
    assert o["max_loss_per_lot"] == pytest.approx(per_lot, abs=0.02)
    assert r["lots"] == int(r["risk_budget"] // per_lot)
    assert r["maximum_loss"] == pytest.approx(r["quantity"] * o["entry_premium"] + r["estimated_costs"], abs=0.02)
    assert r["maximum_loss"] <= r["risk_budget"]


def test_zero_lots_when_one_lot_exceeds_budget(tmp_path):
    s, _ = run("BUY", capital=100_000, lot=5000, tmp=tmp_path)
    assert s["risk"]["lots"] == 0 and s["risk"]["quantity"] is None and "0 lots" in s["option"]["sizing_note"]


def test_entry_is_ask_never_ltp_and_blank_ask_rejected(tmp_path):
    s, _ = run("BUY", tmp=tmp_path)
    assert s["entry"]["maximum"] == s["option"]["quote"]["ask"] != s["option"]["quote"]["ltp"]
    ch = chain()
    atm = O.atm_strike(ch)
    ks = list(ch["strikes"])
    for k in (atm, ks[ks.index(atm) - 1]):                        # blank the ask on ATM and 1-ITM calls
        ch["strikes"][k]["CE"]["ask"] = None
    s2, why = run("BUY", ch=ch, tmp=tmp_path)
    assert s2 is None and "bid/ask missing" in why


def test_parse_leg_never_fills_missing_quotes_from_ltp():
    leg = O._leg({"buyPrice1": 0, "sellPrice1": None, "lastPrice": 101.5, "openInterest": 10, "totalTradedVolume": 5})
    assert leg["bid"] is None and leg["ask"] is None and leg["ltp"] == 101.5
    assert O.spread_pct(leg) is None and "bid/ask missing" in O.illiquid(leg, CFG)


def test_stale_chain_during_market_hours_is_rejected(tmp_path):
    ch = chain(ts="2026-11-26T09:20:00+05:30")
    s, why = run("BUY", ch=ch, now=datetime(2026, 11, 26, 13, 0, tzinfo=IST), tmp=tmp_path)
    assert s is None and "data FAIL" in why


def test_wide_spread_and_low_oi_rejected(tmp_path):
    s, why = run("BUY", ch=chain(spread=0.2), tmp=tmp_path)
    assert s is None and "spread" in why
    s2, why2 = run("BUY", ch=chain(oi=10), tmp=tmp_path)
    assert s2 is None and "OI" in why2


def test_expiry_skips_short_dated_for_swing():
    e, log = O.choose_expiry(["01-Dec-2026", "08-Dec-2026"], "swing", NOW, CFG)
    assert e == "08-Dec-2026" and "skip expiry 01-Dec-2026" in log[0]


def test_greeks_and_parity():
    S_, K, T, r = 1000, 1000, 30 / 365, CFG["options"]["risk_free_rate"]
    c, p = O.bs_greeks(S_, K, T, 20, "CE", r), O.bs_greeks(S_, K, T, 20, "PE", r)
    assert 0 < c["delta"] < 1 and -1 < p["delta"] < 0 and c["theta_per_day"] < 0 and c["vega_per_iv_pt"] > 0
    import math
    assert c["bs_price"] - p["bs_price"] == pytest.approx(S_ - K * math.exp(-r * T), abs=0.05)


def test_max_pain_and_walls():
    ch = chain(n=3)
    ks = list(ch["strikes"])
    ch["strikes"][ks[-1]]["CE"]["oi"] = 10 ** 7
    ch["strikes"][ks[0]]["PE"]["oi"] = 10 ** 7
    w = O.walls(ch)
    assert w["call_wall"] == ks[-1] and w["put_wall"] == ks[0]
    assert ks[0] <= O.max_pain(ch) <= ks[-1]


def test_stress_costs_exceed_base():
    b = O.cost_per_lot(100, 50, 1.0, CFG)
    s = O.cost_per_lot(100, 50, 1.0, CFG, stress=True)
    assert s["total"] > b["total"] and b["slippage"] >= 0.5 * 50 * 2 - 1e-6        # at least half the spread per side


def test_v10_consumers_still_validate_equity_output(fire):
    import jsonschema
    rep, _ = _run(CLOSED)
    assert rep["schema_version"] == "1.0"
    jsonschema.Draft202012Validator(SS.json_schema("1.0")).validate(rep)


def test_v11_option_report_validates(fire, tmp_path, monkeypatch):
    monkeypatch.setattr(signals.lotmod, "load", lambda root, ua: {"lots": {"TEST": 50}, "near_month": "T", "source": "fixture"})
    cfg = copy.deepcopy(CFG)
    cfg["options"]["snapshot_db"] = str(tmp_path / "o.db")
    from tests.test_signals import _bars, _val
    ch = chain(spot=float(_bars()["TEST.NS"]["close"].iloc[-1]), step=5.0)
    rep, code = signals.generate("nifty50", "swing", cfg, ROOT, capital=5_000_000, now=CLOSED, bars=_bars(), val_ctx=_val(),
                                 deep_k=0, instrument="option", chain_fetch=fetcher(ch))
    assert code == 0 and rep["schema_version"] == "1.1" and not SS.validate_report(rep)
    opts = [s for s in rep["signals"] if s["instrument_type"] == "OPTION"]
    assert opts and all(s["eligibility"] == "RESEARCH_ONLY" and not s["execution_eligible"] for s in opts)
    assert all(not s["option"]["option_layer_validated"] for s in opts)
    json.dumps(rep, allow_nan=False)


def test_snapshot_roundtrip(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["options"]["snapshot_db"] = str(tmp_path / "o.db")
    c = O.snapshot_db(tmp_path, cfg)
    n = O.store_snapshot(c, chain(n=2))
    assert n == 10 and O.snapshot_days(c, "TST") == 1
    assert O.iv_rank(c, "TST", 20.0, 20)["iv_rank"] is None          # not enough history yet
