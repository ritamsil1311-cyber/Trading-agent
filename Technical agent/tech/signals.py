"""Phase 5: machine-readable trade signal generation. Signal planning only: no execution, no portfolio, no UI.

Eligibility (never upgraded by a technical score):
  ACTIONABLE     strategy family passed Phase 4 validation AND the setup fired on the last completed bar AND the plan
                 is logically consistent AND risk sizing passed with explicitly configured capital
  CONDITIONAL    validated family, setup forming, needs the stated confirmation first
  RESEARCH_ONLY  setup fired, but the strategy is not validated (or never tested: intraday, BTST/STBT, shorts, indices)
  REJECTED       inconsistent plan, stale data, sizing impossible, illiquid
execution_eligible is true only for ACTIONABLE + trigger confirmed on live data + data PASS + not expired + risk OK.
With the market closed every level is PLANNED and nothing is execution-eligible.
"""
from __future__ import annotations

import hashlib
import logging
import math
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tech import data as mdata
from tech import lots as lotmod
from tech import quant, signal_schema as SS, strategies as S

log = logging.getLogger(__name__)
IST = mdata.IST
NAMES = {"A_trend": "TREND_FOLLOWING", "B_breakout": "BREAKOUT", "C_retest": "BREAKOUT_RETEST", "D_pullback": "PULLBACK",
         "E_mean_rev": "MEAN_REVERSION_RSI2", "F_momentum": "MOMENTUM", "E2_mr_extension": "MEAN_REVERSION_EXTENSION",
         "A_trend_short": "TREND_FOLLOWING_SHORT", "B_breakdown_short": "BREAKDOWN_SHORT", "C_retest_short": "BREAKDOWN_RETEST_SHORT",
         "D_pullback_short": "PULLBACK_SHORT", "E_mean_rev_short": "MEAN_REVERSION_RSI2_SHORT", "F_momentum_short": "MOMENTUM_SHORT"}
INDEX_MAP = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "FINNIFTY": "NIFTY_FIN_SERVICE.NS"}
DISCLAIMER = ("Signal-planning output only. This agent never places orders. Only signals with execution_eligible=true may be "
              "considered by a downstream system, which remains responsible for its own checks. Historical statistics are "
              "not guarantees.")


# ---------------- time helpers ----------------

def next_session(d: datetime) -> datetime:
    """Next weekday (exchange holidays are NOT known to this agent; flagged in data_quality)."""
    n = d + timedelta(days=1)
    while n.weekday() >= 5:
        n += timedelta(days=1)
    return n


def at(d: datetime, hhmm: str) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime.combine(d.date(), time(h, m), tzinfo=IST)


def expected_session(now: datetime, cfg: dict) -> datetime:
    """The latest session whose daily bar should exist now: today once the market has opened, else the previous weekday."""
    d = now
    opened = now.timetz().replace(tzinfo=None) >= time.fromisoformat(cfg["session"]["open"])
    if d.weekday() >= 5 or not opened:
        d = d - timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
    return d


def sessions_between(a, b) -> int:
    """Weekday sessions after date a up to and including date b."""
    return max(0, len(pd.bdate_range(a, b)) - 1)


def market_open(now: datetime, cfg: dict) -> bool:
    return mdata.market_status(now, cfg).startswith("open")


def entry_session(now: datetime, cfg: dict) -> datetime:
    """The session in which a plan made now can be entered."""
    if market_open(now, cfg):
        return now
    if now.weekday() < 5 and now.timetz().replace(tzinfo=None) < time.fromisoformat(cfg["session"]["open"]):
        return now
    return next_session(now)


# ---------------- plan construction ----------------

def signal_id(*parts) -> str:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8]
    return "TA-" + "-".join(str(p) for p in parts[:4]).upper().replace(" ", "_") + "-" + h


def costs_per_unit(price: float, segment: str, cfg: dict) -> float:
    return quant.round_trip_pct(price, 1000 if price < 5000 else 10, segment, cfg) / 100 * price


def size(rpu: float, cpu: float, ref: float, capital: float | None, cfg: dict, lot: int | None) -> dict:
    notes = []
    if not capital:
        return {"quantity": None, "lots": None, "maximum_loss": None, "estimated_costs": None, "capital_required": None,
                "risk_budget": None, "ok": False, "notes": ["capital not configured (signals.capital_inr or --capital): no quantity, risk validation impossible"]}
    budget = capital * min(cfg["risk"]["risk_pct"], cfg["risk"]["max_risk_pct"]) / 100
    q = int(budget // (rpu + cpu))
    lots_n = None
    if lot:
        lots_n = q // lot
        q = lots_n * lot
        if q == 0:
            notes.append(f"one lot ({lot}) would lose {lot * (rpu + cpu):,.0f} > risk budget {budget:,.0f}")
    if q == 0:
        return {"quantity": None, "lots": lots_n, "maximum_loss": None, "estimated_costs": None, "capital_required": None,
                "risk_budget": budget, "ok": False, "notes": notes or ["stop too wide for the risk budget"]}
    if lot:
        notes.append("capital_required is futures notional; exchange margin is not computed")
    return {"quantity": q, "lots": lots_n, "maximum_loss": round(q * (rpu + cpu), 2), "estimated_costs": round(q * cpu, 2),
            "capital_required": round(q * ref, 2), "risk_budget": round(budget, 2), "ok": True, "notes": notes}


def build_plan(*, instrument: str, itype: str, direction: str, style: str, strategy: str, timeframe: str,
               ref_price: float, atr: float, stop_atr: float, r_mults=(1.0, 2.0, 3.0), entry_band_atr: float = 0.3,
               entry_type: str = "RANGE", entry_min: float | None = None, entry_max: float | None = None,
               trigger: str, segment: str, lot: int | None, capital: float | None, cfg: dict) -> dict:
    """Entry range, stop, targets, R:R and sizing from Python-calculated levels only."""
    buy = direction == "BUY"
    lo = entry_min if entry_min is not None else ref_price - entry_band_atr * atr
    hi = entry_max if entry_max is not None else ref_price + entry_band_atr * atr
    worst = hi if buy else lo
    stop = (ref_price - stop_atr * atr) if buy else (ref_price + stop_atr * atr)
    if buy and stop >= lo:
        stop = lo - 0.1 * atr
    if not buy and stop <= hi:
        stop = hi + 0.1 * atr
    rpu = abs(worst - stop)
    tg = [worst + (m * rpu if buy else -m * rpu) for m in r_mults]
    cpu = costs_per_unit(worst, segment, cfg)
    z = size(rpu, cpu, worst, capital, cfg, lot)
    r2 = lambda x: round(float(x), 2)
    return {
        "instrument": instrument, "exchange": "NSE", "instrument_type": itype, "direction": direction,
        "trading_style": style, "strategy": strategy, "timeframe": timeframe,
        "entry": {"type": entry_type, "minimum": r2(lo), "maximum": r2(hi), "trigger": trigger},
        "stop_loss": {"price": r2(stop), "basis": f"{stop_atr} x ATR({timeframe}) from the reference price (strategy template)"},
        "targets": [{"level": i, "price": r2(t)} for i, t in enumerate(tg, 1)],
        "risk": {"risk_per_unit": r2(rpu), "quantity": z["quantity"], "lot_size": lot, "lots": z["lots"],
                 "maximum_loss": z["maximum_loss"], "estimated_costs": z["estimated_costs"], "cost_per_unit": r2(cpu),
                 "capital_required": z["capital_required"], "risk_budget": z["risk_budget"],
                 "reward_risk": {f"target_{i}": round(abs(t - worst) / rpu, 2) for i, t in enumerate(tg, 1)},
                 "notes": z["notes"] + [f"risk_per_unit measured from the worst entry ({r2(worst)})",
                                        f"costs: {segment} model incl. slippage (config costs.*)"]},
        "_sizing_ok": z["ok"],
    }


# ---------------- validation lookup ----------------

def validation_block(fam: str | None, ctx: dict, applies: bool) -> dict:
    """From Phase 4 results. applies=False when the tested domain doesn't match (indices, shorts, intraday, BTST)."""
    none = {"strategy_validated": False, "historical_sample_size": 0, "walk_forward_status": "INSUFFICIENT",
            "out_of_sample_status": "INSUFFICIENT", "multiple_testing_status": "INSUFFICIENT", "expected_net_r": None,
            "expected_net_r_ci": None, "source": "no historical test for this strategy/style/instrument"}
    if not fam or not applies:
        return none
    if fam == "E2_mr_extension":
        ev = ctx.get("mr_eval")
        if not ev:
            return none
        st, ch = ev["stats"], ev["checks"]
        return {"strategy_validated": bool(ev["validated"]), "historical_sample_size": int(st["n"]),
                "walk_forward_status": "PASS" if ch["2_grid_walk_forward_oos_positive"] else "FAIL",
                "out_of_sample_status": "PASS" if ch["4_recent_2y_positive"] else "FAIL",
                "multiple_testing_status": "PASS" if ch["1_holm_p<0.05"] else "FAIL",
                "expected_net_r": round(st["exp_r"], 4), "expected_net_r_ci": [round(x, 4) for x in st["exp_r_ci"]],
                "source": "Phase 4 mean-reversion grid, Nifty 500, daily, long-only, delivery costs"}
    short = fam.endswith("_short")
    v500 = ctx.get("val500_short" if short else "val500")
    v50d = ctx.get("val50_short" if short else "val50")
    if not v500 or not v50d:
        return none
    v = v500["families"].get(fam)
    if not v:
        return none
    cs, ch = v["canonical_stats"], v["checks"]
    v50 = v50d["families"].get(fam, {}).get("canonical_stats", {})
    validated = bool(v["validated"] and v50.get("exp_r", -1) > 0)
    return {"strategy_validated": validated, "historical_sample_size": int(cs["n"]),
            "walk_forward_status": "PASS" if ch["2_walk_forward_oos_positive"] else "FAIL",
            "out_of_sample_status": "PASS" if ch["4_recent_2y_positive"] else "FAIL",
            "multiple_testing_status": "PASS" if ch["1_holm_p<0.05"] else "FAIL",
            "expected_net_r": round(cs["exp_r"], 4), "expected_net_r_ci": [round(x, 4) for x in cs["exp_r_ci"]],
            "source": ("P10.4 bearish mirror, F&O names of Nifty 500 (cross-checked on Nifty 50), daily, futures costs" if short else
                       "Phase 4 canonical variant, Nifty 500 (cross-checked on Nifty 50), daily, long-only, delivery costs")}


# ---------------- candidate screens ----------------

def _last_age_minutes(ts: pd.Timestamp, now: datetime, daily: bool, cfg: dict) -> float:
    if daily:
        close_t = at(ts.to_pydatetime(), cfg["session"]["close"])
        return max(0.0, (now - close_t).total_seconds() / 60)
    return max(0.0, (now - ts.to_pydatetime()).total_seconds() / 60)


def swing_candidates(t: str, df: pd.DataFrame, ctx: dict, lot: int | None, itype_long: str, capital, cfg) -> list[dict]:
    f = S.frame(df).join(ctx["bench_ctx"].reindex(df.index), how="left")
    out, last = [], f.iloc[-1]
    a = float(last["atr"])
    if not np.isfinite(a) or a <= 0:
        return out
    name = t.replace(".NS", "")
    for v in [x for x in S.grid() if x.canonical]:
        fired = bool(S.signals(f, v)[-1])
        near = None if fired else _near_miss(v, f)
        if not fired and not near:
            continue
        out.append({"t": t, "fam": v.family, "variant": v, "fired": fired, "near": near, "dir": "BUY", "f": f,
                    "itype": itype_long, "lot": lot if itype_long != "EQUITY" else None})
    # pre-registered mean-reversion extension rule (forward-test rule from Phase 4)
    if bool(last["ext20"] < -2.5 and last["close"] > last["ema200"] and last.get("bench_above200", 0) == 1):
        out.append({"t": t, "fam": "E2_mr_extension", "variant": S.Variant("E2_mr_extension", {}, 3.0, horizon=10, exit_mode="mean"),
                    "fired": True, "near": None, "dir": "BUY", "f": f, "itype": itype_long, "lot": None})
    elif bool(-2.5 <= last["ext20"] < -2.0 and last["close"] > last["ema200"] and last.get("bench_above200", 0) == 1):
        out.append({"t": t, "fam": "E2_mr_extension", "variant": S.Variant("E2_mr_extension", {}, 3.0, horizon=10, exit_mode="mean"),
                    "fired": False, "near": f"daily close more than 2.5 ATR below EMA20 (below {last['ema20'] - 2.5 * a:.2f})",
                    "dir": "BUY", "f": f, "itype": itype_long, "lot": None})
    # bearish mirrors (P10.4), F&O names / indices only; validated (or not) by the same framework
    if lot:
        itype = "INDEX_FUTURE" if t in INDEX_MAP.values() else "STOCK_FUTURE"
        for v in [x for x in S.grid_short() if x.canonical]:
            if bool(S.signals_short(f, v)[-1]):
                out.append({"t": t, "fam": v.family, "variant": v, "fired": True, "near": None, "dir": "SELL", "f": f,
                            "itype": itype, "lot": lot})
    _ = name
    return out


def _near_miss(v: S.Variant, f: pd.DataFrame) -> str | None:
    """A forming setup for the CONDITIONAL class (used only when the family is validated)."""
    x, c = f.iloc[-1], f["close"].iloc[-1]
    a = x["atr"]
    if v.family == "A_trend":
        fast, slow = x[f"ema{v.params['fast']}"], x[f"ema{v.params['slow']}"]
        if fast < slow and slow - fast <= 0.2 * a and c > x["ema200"]:
            return f"EMA{v.params['fast']} closes above EMA{v.params['slow']} while close stays above EMA200"
    if v.family == "B_breakout":
        lvl = x[f"hh{v.params['n']}"]
        if 0 < lvl - c <= 0.5 * a:
            return f"daily close above {lvl:.2f} (prior {v.params['n']}-day high) on volume >= {v.params['vol']}x 20-day average"
    if v.family == "D_pullback":
        if x["ema20"] > x["ema50"] and c > x["ema50"] and x["adx"] > 20 and x["pdi"] > x["mdi"] and v.params["k"] * a < abs(c - x["ema20"]) <= 1.5 * a:
            return f"daily close within {v.params['k']} ATR of EMA20 ({x['ema20']:.2f}) with the uptrend intact"
    return None


def intraday_candidates(t: str, name: str, daily: pd.DataFrame, m15: pd.DataFrame, now: datetime, cfg: dict,
                        lot: int | None, is_index: bool) -> list[dict]:
    """Prior-day-high/low breakout plans for the next (or current) session. Never historically validated."""
    if m15.empty or len(daily) < 60:
        return []
    f = S.frame(daily)
    last = f.iloc[-1]
    a_d = float(last["atr"])
    sess = m15[m15.index.date == m15.index[-1].date()]
    pdh, pdl, close = float(sess["high"].max()), float(sess["low"].min()), float(sess["close"].iloc[-1])
    out = []
    up = last["ema20"] > last["ema50"] and close > last["ema50"]
    dn = last["ema20"] < last["ema50"] and close < last["ema50"]
    if up and pdh - close <= 0.6 * a_d:
        out.append({"dir": "BUY", "level": pdh, "trend": "daily EMA20 > EMA50"})
    if dn and close - pdl <= 0.6 * a_d:
        out.append({"dir": "SELL", "level": pdl, "trend": "daily EMA20 < EMA50"})
    for o in out:
        o.update(t=t, name=name, atr=a_d, close=close, sess_date=str(sess.index[-1].date()), last_bar=m15.index[-1],
                 itype="INDEX_FUTURE" if is_index else "EQUITY", lot=lot if is_index else None)
    return out


def btst_candidates(t: str, daily: pd.DataFrame, m15: pd.DataFrame, lot: int | None, is_index: bool) -> list[dict]:
    """Strong-close (BTST) / weak-close (STBT) pattern on the last session. Never historically validated."""
    if m15.empty or len(daily) < 60:
        return []
    f = S.frame(daily)
    x = f.iloc[-1]
    rng = x["high"] - x["low"]
    if rng <= 0:
        return []
    pos = (x["close"] - x["low"]) / rng
    day_ret = x["close"] / f["close"].iloc[-2] - 1
    sess = m15[m15.index.date == m15.index[-1].date()]
    vw = None
    if sess["volume"].sum() > 0:
        tp = (sess["high"] + sess["low"] + sess["close"]) / 3
        vw = float((tp * sess["volume"]).sum() / sess["volume"].sum())
    out = []
    rv = x["rel_vol"] if np.isfinite(x["rel_vol"]) else 1.0
    if pos >= 0.85 and day_ret > 0.01 and (rv >= 1.5 or is_index) and (vw is None or x["close"] > vw):
        out.append({"dir": "BUY", "style": "BTST", "pos": pos, "ret": day_ret, "vwap": vw})
    if lot and pos <= 0.15 and day_ret < -0.01 and (rv >= 1.5 or is_index) and (vw is None or x["close"] < vw):
        out.append({"dir": "SELL", "style": "STBT", "pos": pos, "ret": day_ret, "vwap": vw})
    for o in out:
        o.update(t=t, atr=float(x["atr"]), close=float(x["close"]), rel_vol=float(rv), last_bar=daily.index[-1],
                 itype="INDEX_FUTURE" if is_index else ("EQUITY" if o["dir"] == "BUY" else "STOCK_FUTURE"), lot=lot if (is_index or o["dir"] == "SELL") else None)
    return out


def _intraday_trigger(m15: pd.DataFrame | None, lvl: float, buy: bool, lo: float, hi: float, now: datetime) -> bool:
    """Live check: a completed 15m bar after 09:45 closed beyond the level on >= 1.5x volume, and price is still in range."""
    if m15 is None or m15.empty:
        return False
    today = m15[m15.index.date == now.date()]
    done = today[today.index + pd.Timedelta(minutes=15) <= now]
    if len(done) < 3:
        return False
    vol_avg = m15["volume"].tail(21).iloc[:-1].mean()
    for ts, b in done.iterrows():
        if ts.hour * 60 + ts.minute < 9 * 60 + 45:
            continue
        beyond = b["close"] > lvl if buy else b["close"] < lvl
        if beyond and (vol_avg <= 0 or b["volume"] >= 1.5 * vol_avg):
            last = float(done["close"].iloc[-1])
            return lo <= last <= hi
    return False


# ---------------- assembly ----------------

def classify(validated: bool, fired: bool, sizing_ok: bool, problems: list[str], stale: bool) -> tuple[str, list[str]]:
    if problems:
        return "REJECTED", ["plan failed logic checks: " + "; ".join(problems)]
    if stale:
        return "REJECTED", ["data is stale for this instrument"]
    if not validated:
        return "RESEARCH_ONLY", ["strategy not validated (Phase 4 rules); a technical score cannot upgrade it"]
    if not fired:
        return "CONDITIONAL", ["setup forming; confirmation required before it becomes actionable"]
    if not sizing_ok:
        return "REJECTED", ["validated setup, but risk sizing failed"]
    return "ACTIONABLE", []


def execution_check(sig: dict, dq_status: str, now: datetime, market_is_open: bool) -> list[str]:
    b = []
    if sig["eligibility"] != "ACTIONABLE":
        b.append(f"eligibility is {sig['eligibility']}")
    if not market_is_open:
        b.append("market closed: entry levels are PLANNED, not executable")
    if not sig["entry"]["trigger_confirmed"]:
        b.append("entry trigger not yet confirmed on live data")
    if dq_status != "PASS":
        b.append(f"data quality {dq_status}")
    if datetime.fromisoformat(sig["expiry"]) <= now:
        b.append("signal expired")
    if sig["risk"]["quantity"] is None or sig["risk"]["maximum_loss"] is None:
        b.append("risk validation incomplete (no quantity)")
    if sig["status"] != "ACTIVE":
        b.append(f"status {sig['status']}")
    return b


def _evidence_common(t: str, ctx: dict, f: pd.DataFrame | None) -> dict:
    m = ctx.get("market")
    ev = {}
    if f is not None:
        x = f.iloc[-1]
        ev["indicators_1d"] = {k: (round(float(x[k]), 3) if np.isfinite(x[k]) else None)
                               for k in ("close", "atr", "rsi14", "rsi2", "adx", "pdi", "mdi", "ema20", "ema50", "ema200", "rel_vol", "ext20", "z20")}
        ev["regime_1d"] = int(x["regime"])
    if m:
        rs = m["rs"]
        row = rs[rs.ticker == t]
        if len(row):
            r = row.iloc[0]
            ev["relative_strength"] = {k: (round(float(r[k]), 2) if r[k] == r[k] else None) for k in
                                       ("rs_nifty_20", "rs_nifty_60", "rs_nifty_120", "rs_sector_60", "composite_rs",
                                        "vol_adj_mom_120", "trend_consistency_120", "max_dd_252_pct") if k in r}
            sec = r["sector"]
            st = m["sector_table"]
            srow = st[st.sector == sec]
            if len(srow):
                s0 = srow.iloc[0]
                ev["sector"] = {"name": sec, "quadrant": s0["quadrant"], "rs_vs_ew_60": round(float(s0["rs_ew_60"]), 2),
                                "pct_above_50": round(float(s0["pct_above_50"]), 1)}
    return ev


def _deep(t: str, direction: str, cfg: dict, root: Path) -> dict:
    """Phase 1-2 multi-timeframe evidence (structure, VWAP, volume profile, options) for the top candidates."""
    from tech import engine
    sym = next((k for k, v in INDEX_MAP.items() if v == t), t.replace(".NS", ""))
    try:
        ctx = engine.run(sym, cfg, root, None, with_derivs=True, with_backtest=False)
    except Exception as e:
        return {"error": f"deep evidence failed: {e}"}
    if ctx.get("fatal"):
        return {"error": ctx["fatal"]}
    side = "bull" if direction == "BUY" else "bear"
    sd = ctx["sides"][side]
    sc = sd["score"]
    ev = {"technical_score": round(sc["total"], 1), "score_evidence_available": sc["available_max"],
          "score_components": {k: v["pts"] for k, v in sc["components"].items()},
          "mtf": {tf: {"swing": s.trend, "ema": ctx["ma"].get(tf),
                       "last_break": (f"{s.last_event['type']} {s.last_event['dir']} @{s.last_event['level']:.2f}" if s.last_event else None)}
                  for tf, s in ctx["structs"].items()},
          "regime": int(ctx["regime"][0]), "confirmation_state": sd["confirm_status"]}
    if ctx.get("vwap"):
        v = ctx["vwap"]
        ev["session_vwap"] = {"vwap": round(v["vwap"], 2), "side": v["side"], "dev_sd": round(v["dev_sd"], 2)}
    av = ctx["avwap"]
    ev["anchored_vwap"] = {"from_swing_low": round(av["from_low"], 2) if av["from_low"] else None,
                           "from_swing_high": round(av["from_high"], 2) if av["from_high"] else None}
    p = ctx["profiles"].get("composite")
    if p:
        ev["volume_profile_20s"] = {"poc": round(p["poc"], 2), "vah": round(p["vah"], 2), "val": round(p["val"], 2)}
    ch = (ctx["deriv"] or {}).get("chain")
    if ch:
        ev["options"] = {"expiry": ch["expiry"], "pcr_oi": round(ch["pcr_oi"], 3), "atm_iv": ch["atm_iv"],
                         "call_wall": ch["call_walls"][0][0] if ch["call_walls"] else None,
                         "put_wall": ch["put_walls"][0][0] if ch["put_walls"] else None}
    if ctx["sides"][side]["setup"]:
        sd_obj = ctx["sides"][side]["setup"]
        ev["structure_levels"] = {"phase1_entry_zone": [round(sd_obj.entry_lo, 2), round(sd_obj.entry_hi, 2)],
                                  "phase1_stop": round(sd_obj.stop, 2)}
    return ev


def option_signal(s: dict, chain_fetch, style: str, lot: int | None, capital, now: datetime, cfg: dict, root: Path) -> tuple[dict | None, str | None]:
    """Option leg for one underlying signal. Returns (signal, None) or (None, rejection reason).
    chain_fetch(symbol, expiry|None) -> chain dict (injectable for tests)."""
    from tech import options as O
    otype = "CE" if s["direction"] == "BUY" else "PE"
    base = chain_fetch(s["instrument"], None)
    if not base:
        return None, "no NSE option chain"
    fr = O.freshness(base, now, cfg)
    if fr["status"] == "FAIL":
        return None, f"option chain data FAIL: {fr['reason']}"
    exp, log = O.choose_expiry(base.get("expiries") or [base["expiry"]], style, now, cfg)
    if not exp:
        return None, "; ".join(log)
    chain = base if exp == base["expiry"] else chain_fetch(s["instrument"], exp)
    if not chain:
        return None, f"no chain for expiry {exp}"
    conn = O.snapshot_db(root, cfg)
    try:
        if chain.get("timestamp"):
            O.store_snapshot(conn, chain)                    # every fetch adds to the snapshot history
        atm = O.atm_strike(chain)
        atm_leg = chain["strikes"][atm].get(otype) or {}
        ivr = O.iv_rank(conn, s["instrument"], atm_leg.get("iv"), cfg["options"]["iv_rank_min_days"])
        days = O.snapshot_days(conn, s["instrument"])
    finally:
        conn.close()
    res = O.plan(s, chain, otype, style, lot, capital, now, cfg, ivr, log)
    if not res["ok"]:
        return None, f"{otype}: {res.get('reason')} ({'; '.join(res['selection_log'][-3:])})"
    o = res["option"]
    ask = o["entry_premium"]
    stop_p = o["stop"]["premium_estimate"]
    if stop_p >= ask:
        stop_p = round(ask * 0.5, 2)
    tgs = o["premium_estimates_at_targets"]
    if not (ask < tgs[0] < tgs[1] < tgs[2]):
        return None, f"{otype}: premium target estimates not increasing (delta too small)"
    rpu = round(ask - stop_p, 2)
    lots = o["lots"]
    q = o["quantity"] if lots else None
    est_costs = round(lots * o["costs_per_lot"]["total"], 2) if lots else None
    max_loss = round(q * ask + est_costs, 2) if q else None
    sig = {k: v for k, v in s.items() if k not in ("option",)}
    sig.update(
        signal_id=s["signal_id"] + f"-{o['strike']:g}{otype}", instrument_type="OPTION", direction="BUY",
        strategy=s["strategy"] + f"_{otype}",
        entry={"type": "LIMIT", "minimum": ask, "maximum": ask,
               "trigger": f"only after the UNDERLYING trigger is met ({s['entry']['trigger']}); buy {o['strike']:g} {otype} at the ask, "
                          f"re-check the live ask before any order", "level_status": s["entry"]["level_status"],
               "trigger_confirmed": s["entry"]["trigger_confirmed"]},
        stop_loss={"price": stop_p, "basis": f"exit when the underlying closes beyond {o['stop']['underlying']}; premium level is a "
                                             "delta-gamma estimate (worst case: the whole premium)"},
        targets=[{"level": i, "price": t} for i, t in enumerate(tgs, 1)],
        risk={"risk_per_unit": rpu, "quantity": q, "lot_size": o["lot_size"], "lots": lots, "maximum_loss": max_loss,
              "estimated_costs": est_costs, "cost_per_unit": round(o["costs_per_lot"]["total"] / o["lot_size"], 4),
              "capital_required": round(q * ask, 2) if q else None, "risk_budget": o["risk_budget"],
              "reward_risk": {f"target_{i}": round((t - ask) / rpu, 2) for i, t in enumerate(tgs, 1)},
              "notes": ["defined risk: maximum_loss = full premium x quantity + costs",
                        f"stress (spread x2, costs x1.5): max loss per lot {o['stress']['max_loss_per_lot']:,.0f}"]
                       + ([o["sizing_note"]] if o.get("sizing_note") else [])},
        holding_period=s["holding_period"] + f"; option time stop {o['time_stop']}",
        invalidation_conditions=s["invalidation_conditions"] + [f"time stop {o['time_stop']}", "ask quote missing or spread above limit at entry"],
        expiry=min(s["expiry"], o["time_stop"]),
        reasoning=s["reasoning"] + ["option layer has no historical test (no free option-chain history): RESEARCH_ONLY",
                                    f"{days} snapshot days stored (need {cfg['options']['min_snapshot_days_for_options']} before any option backtest)"],
        option={**{k: v for k, v in o.items() if k not in ("stop",)}, "stop": {**o["stop"], "premium_estimate": stop_p},
                "underlying_signal_id": s["signal_id"], "snapshot_days": days, "option_layer_validated": False},
        eligibility="RESEARCH_ONLY", claude_review=None)
    sig["data"] = dict(s["data"], price_source=f"NSE option chain {chain['timestamp']} (bid/ask) + Yahoo underlying")
    probs = SS.plan_problems(sig, o["risk_budget"])
    if probs:
        return None, f"{otype} plan failed logic checks: {'; '.join(probs)}"
    return sig, None


def generate(universe: str, style: str, cfg: dict, root: Path, capital: float | None = None, now: datetime | None = None,
             bars: dict | None = None, intraday: dict | None = None, val_ctx: dict | None = None, deep_k: int = 6,
             top_n: int = 15, use_claude: bool = False, claude_client=None, instrument: str = "equity",
             chain_fetch=None) -> tuple[dict, int]:
    """Returns (report, exit_code). Injectable bars/intraday/val_ctx/now for tests and fixtures."""
    from tech import history, market, phase4, universe as U
    now = now or datetime.now(IST)
    capital = capital if capital is not None else cfg.get("signals", {}).get("capital_inr")
    is_open = market_open(now, cfg)
    sources, missing, stale = [], ["order flow (bid/ask, delta, depth): not available in free data",
                                   "futures open interest/basis (NSE endpoint returns nothing)",
                                   "exchange holiday calendar (next-session times assume weekdays)"], []
    lot_info = lotmod.load(root, cfg["derivatives"]["user_agent"])
    lot_of = lot_info["lots"]
    sources.append({"name": "NSE F&O lot sizes", "url": lot_info["source"], "near_month": lot_info["near_month"]})

    # ---- data
    if bars is None:
        if universe == "indices":
            bars = {v: history.daily(v, cfg, root) for v in INDEX_MAP.values()}
            ind_map = {}
        else:
            bars, ind_map, _secs, _note, _m = phase4.load(universe, cfg, root)
        sources.append({"name": "Yahoo Finance daily OHLCV (auto-adjusted)", "via": "yfinance, cached data/cache/daily"})
    else:
        ind_map = {t: "X" for t in bars}
        sources.append({"name": "INJECTED DATA (test fixture), not market data"})
    bench = bars.get("^NSEI")
    if bench is None or bench.empty:
        bench = history.daily("^NSEI", cfg, root) if not intraday else None
    if bench is None or bench.empty:
        rep = _report(now, is_open, universe, style, "FAIL", sources, stale, missing + ["benchmark ^NSEI"], {}, None, [], [],
                      "benchmark data unavailable")
        return rep, 2
    latest = bench.index[-1]
    exp_day = expected_session(now, cfg)
    behind = sessions_between(latest.date(), exp_day.date())
    bench_fresh = behind <= 3
    if behind >= 1:
        stale.append(f"^NSEI last bar {latest.date()}, expected {exp_day.date()} ({behind} session(s) behind; holidays unknown)")
    names = [t for t in bars if t != "^NSEI" and not t.startswith("^CRS")] if universe != "indices" else list(INDEX_MAP.values())
    liquid_min = cfg.get("scanner", {}).get("min_traded_value_inr", 2e8)
    have = [t for t in names if t in bars and len(bars[t]) > 260]
    cov = len(have) / max(1, len(names)) * 100
    for t in have:
        if bars[t].index[-1].date() < exp_day.date():
            stale.append(f"{t} last bar {bars[t].index[-1].date()}")

    # ---- validation context (Phase 4 results, cached)
    if val_ctx is None:
        r50 = phase4.research_universe("nifty50", cfg, root)
        r500 = phase4.research_universe("nifty500", cfg, root)
        mr = None
        try:
            from tech import meanrev
            g50 = phase4._cache(root, "mr_grid50", [r50["last"], "v2"], lambda: meanrev.summarise_grid(
                meanrev.signal_grid(r50["bars"], cfg, r50["industry"], r50["sectors"])))
            raw = phase4._cache(root, "mr_raw500", [r500["last"], "v2"], lambda: meanrev.signal_grid(
                r500["bars"], cfg, r500["industry"], r500["sectors"]))
            mr = meanrev.evaluate_primary(raw, meanrev.summarise_grid(raw), g50, cfg, r500["industry"])
        except Exception as e:
            missing.append(f"mean-reversion validation unavailable: {e}")
        s500, s50 = phase4.research_universe_short("nifty500", cfg, root), phase4.research_universe_short("nifty50", cfg, root)
        val_ctx = {"val500": r500["val"], "val50": r50["val"], "mr_eval": mr, "val500_short": s500["val"], "val50_short": s50["val"]}
        sources.append({"name": "Phase 4 validation results", "as_of": r500["last"]})
    ctx = dict(val_ctx)
    from tech import research
    ctx["bench_ctx"] = research.context_frame(bench, None)

    # ---- market context (breadth / sectors / RS)
    mctx = None
    if universe != "indices" and ind_map and len(ind_map) > 20 and "X" not in set(ind_map.values()):
        try:
            snap = market.snapshot(bars, ind_map, cfg)
            ctx["market"] = snap
            b = snap["breadth"].iloc[-1]
            rg = snap["regime"].iloc[-1]
            mctx = {"as_of": snap["as_of"], "coverage": snap["coverage"],
                    "breadth": {k: (round(float(b[k]), 2) if b[k] == b[k] else None) for k in
                                ("advancers", "decliners", "ad_ratio", "pct_above_20", "pct_above_50", "pct_above_200",
                                 "new_52w_highs", "new_52w_lows", "breadth_roc_10d", "ew_minus_cap_20d_pct")},
                    "regime": {"id": int(rg["regime"]), "name": rg["regime_name"], "confidence_pct": round(float(rg["regime_confidence"]), 0),
                               "trend_strengthening": bool(rg["trend_strengthening"]), "breadth_deteriorating": bool(rg["breadth_deteriorating"]),
                               "vol_expanding": bool(rg["vol_expanding"]), "detection_delay_median_sessions": snap["delay"]["median_delay_sessions"]},
                    "sector_leadership": snap["leadership"]}
        except Exception as e:
            missing.append(f"market context failed: {e}")

    # ---- candidates
    cands = []
    entry_day = entry_session(now, cfg)
    live_bar = {}
    if style == "swing":
        for t in have:
            df = bars[t]
            if is_open and df.index[-1].date() == now.date():
                live_bar[t] = df.iloc[-1]             # today's unfinished bar: used only to confirm the trigger
                df = df.iloc[:-1]
            if universe != "indices" and float((df["close"] * df["volume"]).tail(20).median()) < liquid_min:
                continue
            sym = next((k for k, v in INDEX_MAP.items() if v == t), t.replace(".NS", ""))
            lot = lot_of.get(sym)
            itype = "INDEX_FUTURE" if universe == "indices" else "EQUITY"
            for c in swing_candidates(t, df, ctx, lot, itype, capital, cfg):
                cands.append(c)
    else:
        if intraday is None:
            pool = have
            if universe != "indices":
                tv = {t: float((bars[t]["close"] * bars[t]["volume"]).tail(20).median()) for t in have}
                pool = [t for t, v in sorted(tv.items(), key=lambda x: -x[1]) if v >= liquid_min][:cfg.get("signals", {}).get("intraday_universe_cap", 60)]
            intraday = {t: mdata.fetch(t, "15m") for t in pool}
            sources.append({"name": "Yahoo Finance 15m bars (may be delayed)", "instruments": len(intraday)})
        for t, m15 in intraday.items():
            if m15 is None or m15.empty:
                missing.append(f"{t}: no 15m data")
                continue
            sym = next((k for k, v in INDEX_MAP.items() if v == t), t.replace(".NS", ""))
            is_idx = t in INDEX_MAP.values()
            if is_open and (now - m15.index[-1].to_pydatetime()).total_seconds() / 60 > cfg["stale_after_minutes"]:
                stale.append(f"{t} 15m last bar {m15.index[-1]}")
            if style == "intraday":
                cands += [dict(c, kind="intraday") for c in intraday_candidates(t, sym, bars[t], m15, now, cfg, lot_of.get(sym), is_idx)]
            else:
                cands += [dict(c, kind="btst") for c in btst_candidates(t, bars[t], m15, lot_of.get(sym), is_idx)]

    # ---- build plans
    sigs, rejected = [], []
    for c in cands:
        t = c["t"]
        sym = next((k for k, v in INDEX_MAP.items() if v == t), t.replace(".NS", ""))
        if style == "swing":
            f = c["f"]
            x = f.iloc[-1]
            fam, v = c["fam"], c["variant"]
            applies = universe != "indices" and fam in NAMES
            val = validation_block(fam if fam in NAMES else None, ctx, applies)
            seg = "futures" if c["itype"] != "EQUITY" else "equity_delivery"
            strat = NAMES.get(fam, fam)
            trig = ("next session open inside the entry range (the backtest enters at the next open); skip if it gaps outside"
                    if c["fired"] else f"confirmation: {c['near']}; then next session open inside the range")
            plan = build_plan(instrument=sym, itype=c["itype"], direction=c["dir"], style="SWING", strategy=strat, timeframe="1D",
                              ref_price=float(x["close"]), atr=float(x["atr"]), stop_atr=v.stop_atr, trigger=trig, segment=seg,
                              lot=c["lot"], capital=capital, cfg=cfg)
            # pre-open plan: valid for the opening window of the next session; live session: valid while price stays in range
            exp = at(entry_day, "15:15") if (is_open and t in live_bar) else at(entry_day, "10:00")
            avg = ctx.get("val500", {}).get("families", {}).get(fam, {}).get("canonical_stats", {}).get("avg_bars")
            hold = f"~{avg:.0f} sessions historically (time exit at {v.horizon})" if avg else f"up to {v.horizon} sessions"
            if fam == "E2_mr_extension":
                hold = "~5 sessions; exit on a daily close above SMA5 (next open) or after 10 sessions"
            last_bar, tf_age = f.index[-1], _last_age_minutes(f.index[-1], now, True, cfg)
            inval = [f"daily close beyond the stop ({plan['stop_loss']['price']})", "next open gaps outside the entry range",
                     "signal expiry passes without entry"]
            evidence = _evidence_common(t, ctx, f)
            fired = c["fired"]
            lb = live_bar.get(t)
            trig_ok = bool(lb is not None and fired and plan["entry"]["minimum"] <= lb["open"] <= plan["entry"]["maximum"]
                           and plan["entry"]["minimum"] <= lb["close"] <= plan["entry"]["maximum"]
                           and (lb["low"] > plan["stop_loss"]["price"] if c["dir"] == "BUY" else lb["high"] < plan["stop_loss"]["price"]))
            if trig_ok:
                plan["entry"]["trigger"] = (f"confirmed: today's open {lb['open']:.2f} and last price {lb['close']:.2f} are inside the "
                                            "range; valid only while price stays inside it, until expiry")
            if lb is not None and fired and not (plan["entry"]["minimum"] <= lb["open"] <= plan["entry"]["maximum"]):
                inval.append(f"INVALIDATED today: opened at {lb['open']:.2f}, outside the entry range")
        else:
            trig_ok = False
            a = c["atr"]
            fam = None
            val = validation_block(None, ctx, False)
            if c.get("kind") == "intraday":
                lvl = c["level"]
                buy = c["dir"] == "BUY"
                lo, hi = (lvl, lvl + 0.1 * a) if buy else (lvl - 0.1 * a, lvl)
                ref = hi if buy else lo
                strat = "PDH_BREAKOUT" if buy else "PDL_BREAKDOWN"
                trig = (f"15-minute close {'above' if buy else 'below'} {lvl:.2f} after 09:45 IST with volume >= 1.5x the 20-bar average")
                seg = "futures" if c["itype"] == "INDEX_FUTURE" else "equity_intraday"
                plan = build_plan(instrument=sym, itype=c["itype"], direction=c["dir"], style="INTRADAY", strategy=strat,
                                  timeframe="15m", ref_price=ref, atr=a, stop_atr=0.5, entry_type="STOP_TRIGGER",
                                  entry_min=lo, entry_max=hi, trigger=trig, segment=seg, lot=c["lot"], capital=capital, cfg=cfg)
                exp = at(entry_day, "14:30")
                hold = "intraday; square off by 15:15 IST"
                inval = [f"price trades back {'below' if buy else 'above'} {lvl:.2f} after the trigger",
                         f"stop {plan['stop_loss']['price']} touched", "no trigger by 14:30 IST"]
                evidence = {"prior_session": c["sess_date"], "prior_session_extreme": round(lvl, 2), "trend_filter": c["trend"],
                            "daily_atr": round(a, 2)}
                last_bar = c["last_bar"]
                trig_ok = _intraday_trigger(intraday.get(t), lvl, buy, lo, hi, now) if is_open else False
            else:
                buy = c["dir"] == "BUY"
                strat = "BTST_STRONG_CLOSE" if buy else "STBT_WEAK_CLOSE"
                trig = ("at 15:15-15:25 IST, price inside the range and the session still closes in the top 15% of its range "
                        "above VWAP" if buy else "at 15:15-15:25 IST, price inside the range and the session closes in the bottom "
                        "15% of its range below VWAP")
                seg = "futures" if c["itype"] != "EQUITY" else "equity_delivery"
                plan = build_plan(instrument=sym, itype=c["itype"], direction=c["dir"], style=c["style"], strategy=strat,
                                  timeframe="1D", ref_price=c["close"], atr=a, stop_atr=0.6, r_mults=(0.5, 1.0, 1.5),
                                  entry_band_atr=0.2, trigger=trig, segment=seg, lot=c["lot"], capital=capital, cfg=cfg)
                exp = at(entry_day, "15:25")
                hold = "overnight; exit next session by 10:30 IST"
                inval = ["the closing-strength condition fails at entry time", f"stop {plan['stop_loss']['price']} touched"]
                evidence = {"close_location_in_range": round(c["pos"], 3), "day_return_pct": round(c["ret"] * 100, 2),
                            "rel_volume": round(c["rel_vol"], 2), "session_vwap": round(c["vwap"], 2) if c["vwap"] else None}
                if buy and c["itype"] == "EQUITY":
                    plan["risk"]["notes"].append("BTST in cash: shares bought today are not delivered before the next-day sale (T+1); short-delivery risk")
                last_bar = c["last_bar"]
            tf_age = _last_age_minutes(pd.Timestamp(last_bar), now, c.get("kind") != "intraday", cfg)
            fired = trig_ok                   # intraday/BTST plans fire only on a live trigger
            evidence.update(_evidence_common(t, ctx, None))
        level_status = "EXECUTABLE" if is_open and fired else "PLANNED"
        plan["entry"]["level_status"] = level_status
        plan["entry"]["trigger_confirmed"] = bool(trig_ok)     # observed on live bars; a fill is never observed here
        is_stale = any(s.startswith(t) for s in stale)
        sig = dict(plan)
        sizing_ok = sig.pop("_sizing_ok")
        sig.update(signal_id=signal_id(sym, sig["trading_style"], sig["strategy"], sig["direction"], str(pd.Timestamp(last_bar).date())),
                   status="EXPIRED" if exp <= now else "ACTIVE", holding_period=hold, validation=val,
                   confirmation_required=[sig["entry"]["trigger"]],
                   invalidation_conditions=inval, expiry=exp.isoformat(),
                   data={"last_bar": pd.Timestamp(last_bar).isoformat(), "timeframe": sig["timeframe"], "age_minutes": round(tf_age, 1),
                         "fresh": not is_stale, "price_source": "Yahoo Finance via yfinance (cached); planned levels from the last completed bar"},
                   evidence=evidence, claude_review=None)
        problems = SS.plan_problems(sig, sig["risk"]["risk_budget"])
        elig, why = classify(val["strategy_validated"], fired, sizing_ok, problems, is_stale)
        if elig == "CONDITIONAL" and style != "swing":
            elig = "RESEARCH_ONLY"
        if style == "swing" and not c["fired"] and not val["strategy_validated"]:
            continue                                         # forming setups of unvalidated families are noise
        sig["eligibility"] = elig
        sig["confidence"] = {"score": None, "basis": "Phase 1 evidence score (0-100) for the top candidates only; an evidence "
                             "weight, not a probability"}
        sig["reasoning"] = _reasons(sig, val, why, mctx)
        if elig == "REJECTED":
            rejected.append({"instrument": sym, "strategy": sig["strategy"], "direction": sig["direction"],
                             "trading_style": sig["trading_style"], "reason": "; ".join(why)})
            continue
        sigs.append(sig)

    # ---- rank, deep evidence for top candidates
    order = {"ACTIONABLE": 0, "CONDITIONAL": 1, "RESEARCH_ONLY": 2}
    sigs.sort(key=lambda s: (order[s["eligibility"]], -(s["validation"]["expected_net_r"] or -9),
                             -(s["evidence"].get("relative_strength", {}).get("composite_rs") or 0)))
    dropped = sigs[top_n:]
    sigs = sigs[:top_n]
    for s in dropped:
        rejected.append({"instrument": s["instrument"], "strategy": s["strategy"], "direction": s["direction"],
                         "trading_style": s["trading_style"], "reason": f"ranked below the top {top_n} ({s['eligibility']})"})
    injected = any(x.get("name", "").startswith("INJECTED") for x in sources)
    if deep_k and not injected:
        for s in sigs[:deep_k]:
            t = INDEX_MAP.get(s["instrument"], s["instrument"] + ".NS")
            d = _deep(t, s["direction"], cfg, root)
            s["evidence"]["multi_timeframe"] = d
            if "technical_score" in d:
                s["confidence"]["score"] = int(round(d["technical_score"]))
                s["confidence"]["basis"] = (f"Phase 1 evidence score {d['technical_score']}/100 with evidence available for "
                                            f"{d['score_evidence_available']} points (order flow unavailable); an evidence weight, not a probability")

    # ---- options layer (P10): CE for bullish views, PE for bearish views; buy-only; always RESEARCH_ONLY for now
    if instrument in ("option", "both"):
        from tech import options as O
        if chain_fetch is None:
            nse = __import__("tech.derivatives", fromlist=["NSE"]).NSE(cfg["derivatives"]["user_agent"], cfg["derivatives"]["timeout_s"])
            cache = {}

            def chain_fetch(sym, exp):
                key = (sym, exp)
                if key not in cache:
                    cache[key] = O.fetch_chain(nse, sym, sym in INDEX_MAP, exp)
                return cache[key]
            sources.append({"name": "NSE option chain (public, delayed)", "url": "https://www.nseindia.com/option-chain"})
        opt_sigs = []
        for s_ in sigs:
            lot = lot_of.get(s_["instrument"])
            if not lot:
                rejected.append({"instrument": s_["instrument"], "strategy": s_["strategy"] + "_OPT", "direction": s_["direction"],
                                 "trading_style": s_["trading_style"], "reason": "not in NSE F&O list: no options"})
                continue
            o_sig, why = option_signal(s_, chain_fetch, style, lot, capital, now, cfg, root)
            if o_sig:
                opt_sigs.append(o_sig)
            else:
                rejected.append({"instrument": s_["instrument"], "strategy": s_["strategy"] + ("_CE" if s_["direction"] == "BUY" else "_PE"),
                                 "direction": "BUY", "trading_style": s_["trading_style"], "reason": why})
        sigs = opt_sigs if instrument == "option" else sigs + opt_sigs
        missing.append("historical option chains (no free source): option layer is forward-test only")

    # ---- data quality
    dq = "PASS"
    if not bench_fresh or cov < 80:
        dq = "FAIL"
    elif behind >= 1 or cov < 95 or len(stale) > 0.05 * max(1, len(have)) or (style != "swing" and is_open and any("15m" in s for s in stale)):
        dq = "DEGRADED"
    for s in sigs:
        s["execution_blockers"] = execution_check(s, dq, now, is_open)
        s["execution_eligible"] = not s["execution_blockers"]

    if use_claude and any(s["eligibility"] in ("ACTIONABLE", "CONDITIONAL") for s in sigs):
        from tech import signal_claude
        signal_claude.review(sigs, mctx, cfg, root, client=claude_client)
        for s in sigs:
            s["execution_blockers"] = execution_check(s, dq, now, is_open)
            s["execution_eligible"] = not s["execution_blockers"]

    act = [s for s in sigs if s["eligibility"] in ("ACTIONABLE", "CONDITIONAL")]
    reason = None
    if not act:
        reason = ("no validated strategy produced a setup; the signals listed are RESEARCH_ONLY and must not be executed"
                  if sigs else "no qualifying setup")
    rep = _report(now, is_open, universe, style, dq, sources, stale, missing,
                  {"instruments_expected": len(names), "with_history": len(have), "pct": round(cov, 1)},
                  mctx, sigs, rejected, reason)
    rep["overall_decision"] = "SIGNALS_AVAILABLE" if act else "NO_TRADE"
    if instrument != "equity":
        rep["schema_version"] = "1.1"
        rep["request"]["instrument"] = instrument
    probs = SS.validate_report(rep)
    if probs:
        return {"error": "output failed schema validation", "problems": probs}, 3
    return rep, (2 if dq == "FAIL" else 0)


def _reasons(sig, val, why, mctx) -> list[str]:
    r = list(why)
    if val["historical_sample_size"]:
        r.append(f"historical: n={val['historical_sample_size']}, expected net R {val['expected_net_r']} "
                 f"CI {val['expected_net_r_ci']}, walk-forward {val['walk_forward_status']}, recent {val['out_of_sample_status']}, "
                 f"multiple-testing {val['multiple_testing_status']}")
    else:
        r.append("no historical test exists for this strategy/style/instrument")
    rs = sig["evidence"].get("relative_strength")
    if rs:
        r.append(f"RS vs Nifty 60d {rs.get('rs_nifty_60')}%, composite RS percentile {rs.get('composite_rs')}")
    sec = sig["evidence"].get("sector")
    if sec:
        r.append(f"sector {sec['name']}: {sec['quadrant']} (RS vs equal-weight 60d {sec['rs_vs_ew_60']}%)")
    if mctx:
        r.append(f"market: regime {mctx['regime']['name']}, {mctx['breadth']['pct_above_50']}% of stocks above 50 DMA")
    return r


def _report(now, is_open, universe, style, dq, sources, stale, missing, coverage, mctx, sigs, rejected, reason) -> dict:
    return {"schema_version": SS.SCHEMA_VERSION, "agent": "technical_agent", "generated_at": now.isoformat(),
            "market_status": "OPEN" if is_open else "CLOSED", "mode": "paper_signal_only",
            "request": {"universe": universe, "style": style},
            "overall_decision": "NO_TRADE", "data_quality": {"status": dq, "sources": sources, "stale_data": stale[:50],
                                                             "missing_data": missing, "coverage": coverage},
            "market_context": mctx, "signals": sigs, "rejected_candidates": rejected[:100], "no_trade_reason": reason,
            "disclaimer": DISCLAIMER}
