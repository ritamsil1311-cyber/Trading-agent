import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tech import data, signal_schema as SS, signals, strategies as S
from tests.test_phase2 import daily_bars

ROOT = Path(__file__).parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
IST = data.IST


def _val(validated=True):
    fam = {"validated": validated, "canonical": "x",
           "canonical_stats": {"n": 500, "exp_r": 0.2, "exp_r_ci": (0.05, 0.35), "avg_bars": 12},
           "checks": {"1_holm_p<0.05": validated, "2_walk_forward_oos_positive": validated, "4_recent_2y_positive": validated}}
    v500 = {"families": {f: copy.deepcopy(fam) for f in ("A_trend", "B_breakout", "C_retest", "D_pullback", "E_mean_rev", "F_momentum")}}
    v50 = {"families": {f: {"canonical_stats": {"exp_r": 0.1 if validated else -0.1}} for f in v500["families"]}}
    return {"val500": v500, "val50": v50, "mr_eval": None}


def _bars(last_day="2026-11-26"):
    d = daily_bars(700, seed=3, start="2024-03-01")
    d.index = pd.bdate_range(end=last_day, periods=len(d), tz=IST)
    d["volume"] = 5e6
    b = daily_bars(700, seed=9, start="2024-03-01")
    b.index = d.index
    return {"TEST.NS": d, "^NSEI": b}


@pytest.fixture
def fire(monkeypatch):
    """Force: trend family fires on the last bar; breakout is 'forming' (near miss); nothing else."""
    real = S.signals

    def fake(f, v):
        out = np.zeros(len(f), dtype=bool)
        if v.family == "A_trend":
            out[-1] = True
        return out
    monkeypatch.setattr(S, "signals", fake)
    monkeypatch.setattr(signals, "_near_miss", lambda v, f: "daily close above 123.45" if v.family == "B_breakout" else None)
    monkeypatch.setattr(signals.lotmod, "load", lambda root, ua: {"lots": {}, "near_month": "TEST", "source": "fixture"})
    yield real


def _run(now, validated=True, capital=1_000_000, last_day="2026-11-26"):
    return signals.generate("nifty50", "swing", CFG, ROOT, capital=capital, now=now, bars=_bars(last_day),
                            val_ctx=_val(validated), deep_k=0)


CLOSED = datetime(2026, 11, 26, 18, 0, tzinfo=IST)          # Thursday evening


def test_report_validates_against_schema(fire):
    rep, code = _run(CLOSED)
    assert code == 0 and not SS.validate_report(rep)
    json.dumps(rep, allow_nan=False)                           # strict JSON, no NaN


def test_actionable_and_conditional_classes(fire):
    rep, _ = _run(CLOSED)
    by = {s["strategy"]: s for s in rep["signals"]}
    assert by["TREND_FOLLOWING"]["eligibility"] == "ACTIONABLE"
    assert by["BREAKOUT"]["eligibility"] == "CONDITIONAL"
    assert "daily close above 123.45" in " ".join(by["BREAKOUT"]["confirmation_required"])
    assert rep["overall_decision"] == "SIGNALS_AVAILABLE"
    # market closed: nothing is executable, levels are PLANNED
    for s in rep["signals"]:
        assert s["execution_eligible"] is False and s["entry"]["level_status"] == "PLANNED"
        assert any("market closed" in b for b in s["execution_blockers"])


def test_unvalidated_is_research_only_and_no_trade(fire):
    rep, _ = _run(CLOSED, validated=False)
    assert rep["overall_decision"] == "NO_TRADE" and rep["no_trade_reason"]
    assert all(s["eligibility"] == "RESEARCH_ONLY" for s in rep["signals"])
    assert not any(s["strategy"] == "BREAKOUT" for s in rep["signals"])   # forming setups of unvalidated families dropped


def test_conditional_is_never_execution_eligible_even_when_open(fire):
    now = datetime(2026, 11, 26, 11, 0, tzinfo=IST)
    rep, _ = _run(now)
    cond = [s for s in rep["signals"] if s["eligibility"] == "CONDITIONAL"]
    assert cond and all(not s["execution_eligible"] for s in cond)


def test_execution_eligible_only_when_trigger_confirmed_live(fire):
    now = datetime(2026, 11, 26, 11, 0, tzinfo=IST)            # market open, today's partial bar is in the daily series
    bars = _bars()
    prev_close = bars["TEST.NS"]["close"].iloc[-2]
    bars["TEST.NS"].iloc[-1, :4] = [prev_close, prev_close * 1.001, prev_close * 0.999, prev_close]  # opens inside the range
    rep, _ = signals.generate("nifty50", "swing", CFG, ROOT, capital=1_000_000, now=now, bars=bars, val_ctx=_val(), deep_k=0)
    act = [s for s in rep["signals"] if s["eligibility"] == "ACTIONABLE"][0]
    assert act["entry"]["trigger_confirmed"] and act["entry"]["level_status"] == "EXECUTABLE"
    assert act["execution_eligible"] is True and act["execution_blockers"] == []


def test_gap_outside_range_is_not_eligible(fire):
    now = datetime(2026, 11, 26, 11, 0, tzinfo=IST)
    bars = _bars()
    pc = bars["TEST.NS"]["close"].iloc[-2]
    bars["TEST.NS"].iloc[-1, :4] = [pc * 1.08, pc * 1.09, pc * 1.07, pc * 1.08]
    rep, _ = signals.generate("nifty50", "swing", CFG, ROOT, capital=1_000_000, now=now, bars=bars, val_ctx=_val(), deep_k=0)
    act = [s for s in rep["signals"] if s["strategy"] == "TREND_FOLLOWING"][0]
    assert not act["execution_eligible"] and any("INVALIDATED" in x for x in act["invalidation_conditions"])


def test_no_capital_means_no_actionable(fire):
    rep, _ = _run(CLOSED, capital=None)
    assert not any(s["eligibility"] == "ACTIONABLE" for s in rep["signals"])
    assert any("risk sizing failed" in r["reason"] for r in rep["rejected_candidates"])


def test_expired_signal(fire):
    later = datetime(2026, 11, 27, 18, 0, tzinfo=IST)          # after the next-session 10:00 expiry
    rep, _ = signals.generate("nifty50", "swing", CFG, ROOT, capital=1_000_000, now=later, bars=_bars("2026-11-26"),
                              val_ctx=_val(), deep_k=0)
    # data for 26 Nov is stale on the evening of 27 Nov -> rejected; signals that remain cannot be eligible
    assert all(not s["execution_eligible"] for s in rep["signals"])
    assert any("stale" in r["reason"] for r in rep["rejected_candidates"]) or rep["data_quality"]["status"] != "PASS"


def test_stale_benchmark_fails_with_exit_code_2(fire):
    rep, code = signals.generate("nifty50", "swing", CFG, ROOT, capital=1_000_000, now=datetime(2026, 12, 10, 18, 0, tzinfo=IST),
                                 bars=_bars("2026-11-26"), val_ctx=_val(), deep_k=0)
    assert code == 2 and rep["data_quality"]["status"] == "FAIL"


# ---------------- plan logic ----------------

def _plan(direction="BUY", capital=1_000_000, lot=None, itype="EQUITY"):
    return signals.build_plan(instrument="X", itype=itype, direction=direction, style="SWING", strategy="T", timeframe="1D",
                              ref_price=100.0, atr=2.0, stop_atr=1.5, trigger="t", segment="equity_delivery", lot=lot,
                              capital=capital, cfg=CFG)


def _full(plan):
    p = dict(plan)
    p.pop("_sizing_ok", None)
    p["entry"] = dict(p["entry"], level_status="PLANNED", trigger_confirmed=False)
    return p


def test_buy_and_sell_direction_logic():
    b, s = _full(_plan("BUY")), _full(_plan("SELL"))
    assert b["stop_loss"]["price"] < b["entry"]["minimum"] and b["entry"]["maximum"] < b["targets"][0]["price"] < b["targets"][2]["price"]
    assert s["stop_loss"]["price"] > s["entry"]["maximum"] and s["entry"]["minimum"] > s["targets"][0]["price"] > s["targets"][2]["price"]
    assert SS.plan_problems(b, b["risk"]["risk_budget"]) == [] and SS.plan_problems(s, s["risk"]["risk_budget"]) == []


def test_plan_problems_catch_inverted_stop_and_targets():
    b = _full(_plan("BUY"))
    bad = copy.deepcopy(b)
    bad["stop_loss"]["price"] = b["entry"]["maximum"] + 1
    assert any("stop" in x for x in SS.plan_problems(bad, None))
    bad2 = copy.deepcopy(b)
    bad2["targets"][0]["price"], bad2["targets"][1]["price"] = bad2["targets"][1]["price"], bad2["targets"][0]["price"]
    assert any("targets" in x for x in SS.plan_problems(bad2, None))


def test_sizing_respects_risk_and_includes_costs():
    p = _full(_plan("BUY", capital=1_000_000))
    r = p["risk"]
    budget = 1_000_000 * CFG["risk"]["risk_pct"] / 100
    assert r["maximum_loss"] <= budget
    assert r["maximum_loss"] == pytest.approx(r["quantity"] * r["risk_per_unit"] + r["estimated_costs"], abs=0.02)
    assert r["estimated_costs"] > 0 and r["cost_per_unit"] > 0


def test_lot_size_rounding_and_rejection():
    p = _full(_plan("SELL", capital=1_000_000, lot=50, itype="STOCK_FUTURE"))
    assert p["risk"]["quantity"] % 50 == 0 and p["risk"]["lots"] >= 1
    p2 = _full(_plan("SELL", capital=50_000, lot=500, itype="STOCK_FUTURE"))
    assert p2["risk"]["quantity"] is None and any("one lot" in n for n in p2["risk"]["notes"])


def test_tampered_maximum_loss_is_caught():
    p = _full(_plan("BUY"))
    p["risk"]["maximum_loss"] = p["risk"]["quantity"] * p["risk"]["risk_per_unit"]      # costs left out
    assert any("maximum_loss" in x for x in SS.plan_problems(p, None))


def test_schema_rejects_naive_timestamp_and_bad_enum(fire):
    rep, _ = _run(CLOSED)
    r = copy.deepcopy(rep)
    r["generated_at"] = "2026-11-26T18:00:00"
    assert SS.validate_report(r)
    r2 = copy.deepcopy(rep)
    r2["signals"][0]["eligibility"] = "MAYBE"
    assert SS.validate_report(r2)


def test_signal_ids_are_stable(fire):
    a, _ = _run(CLOSED)
    b, _ = _run(CLOSED)
    assert [s["signal_id"] for s in a["signals"]] == [s["signal_id"] for s in b["signals"]]


def test_no_order_execution_code_anywhere():
    src = "\n".join(p.read_text() for p in (ROOT / "tech").glob("*.py"))
    for word in ("place_order", "kiteconnect", "smartapi", "breeze_connect", "dhanhq", "order_place"):
        assert word not in src.lower()


def test_claude_can_only_add_caution(fire, tmp_path):
    from tech import signal_claude
    rep, _ = _run(CLOSED)
    sigs = rep["signals"]
    act = [s for s in sigs if s["eligibility"] == "ACTIONABLE"][0]
    res = {"accepted": True, "result": {"market_summary": "", "reviews": [
        {"signal_id": act["signal_id"], "verdict": "CAUTION", "reasons": [], "conflicting_evidence": [], "bullish_case": "", "bearish_case": ""}]}}
    signal_claude._apply(sigs, res)
    assert act["eligibility"] == "CONDITIONAL"
    cond = [s for s in sigs if s["strategy"] == "BREAKOUT"][0]
    res2 = {"accepted": True, "result": {"market_summary": "", "reviews": [
        {"signal_id": cond["signal_id"], "verdict": "KEEP", "reasons": [], "conflicting_evidence": [], "bullish_case": "", "bearish_case": ""}]}}
    signal_claude._apply(sigs, res2)
    assert cond["eligibility"] == "CONDITIONAL"                 # KEEP never upgrades


@pytest.mark.parametrize("now,expected", [
    (datetime(2026, 11, 28, 12, 0, tzinfo=IST), "2026-11-27"),   # Saturday -> Friday
    (datetime(2026, 11, 30, 8, 0, tzinfo=IST), "2026-11-27"),    # Monday pre-open -> Friday
    (datetime(2026, 11, 30, 9, 30, tzinfo=IST), "2026-11-30"),   # Monday in session -> today
    (datetime(2026, 11, 26, 18, 0, tzinfo=IST), "2026-11-26"),   # after close -> today
])
def test_expected_session(now, expected):
    assert str(signals.expected_session(now, CFG).date()) == expected


def test_one_session_behind_is_degraded_not_pass(fire):
    rep, code = signals.generate("nifty50", "swing", CFG, ROOT, capital=1_000_000, now=datetime(2026, 11, 27, 18, 0, tzinfo=IST),
                                 bars=_bars("2026-11-26"), val_ctx=_val(), deep_k=0)
    assert rep["data_quality"]["status"] == "DEGRADED" and code == 0
    assert all(not s["execution_eligible"] for s in rep["signals"])
