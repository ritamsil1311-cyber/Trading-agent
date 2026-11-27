"""Deliverables 7-8: market-wide scanner over the liquid NSE universe.

A stock can only be a candidate if a strategy family that PASSED validation (research.validate, all checks,
and positive on both the Nifty 50 and Nifty 500 universes) fires on today's bar. A high technical score alone
never qualifies anything. If no family is validated, the scanner returns NO TRADE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tech import probability, research, setups, strategies as S


def _variant(name: str) -> S.Variant:
    return next(v for v in S.grid() if v.name == name)


def liquid(bars: dict[str, pd.DataFrame], min_tv: float) -> list[str]:
    out = []
    for t, df in bars.items():
        if t.startswith("^") or len(df) < 300:
            continue
        tv = float((df["close"] * df["volume"]).tail(20).median())
        if tv >= min_tv:
            out.append(t)
    return out


def validated_families(val500: dict, val50: dict) -> dict[str, dict]:
    ok = {}
    for fam, v in val500["families"].items():
        if fam == "G_rs_rotation" or not v.get("validated"):
            continue
        cs50 = val50["families"].get(fam, {}).get("canonical_stats", {})
        if cs50.get("exp_r", -1) > 0:
            ok[fam] = v
    return ok


def candidate(t: str, f: pd.DataFrame, fam: str, v: dict, tr: pd.DataFrame, equity: float | None, cfg: dict) -> dict:
    var = _variant(v["canonical"])
    last = f.iloc[-1]
    hist = tr[(tr.family == fam) & tr.canonical]
    reg = int(last["regime"])
    h_reg = hist[hist.regime == reg]
    use = h_reg if len(h_reg) >= cfg["probability"]["min_samples"] else hist
    st = research.stats(use)
    a = float(last["atr"])
    agg = float(last["close"])
    cons = agg - 0.25 * a
    risk = var.stop_atr * a
    stop = agg - risk
    tg = [agg + m * risk for m in var.r_mults]
    s = setups.Setup("bull", fam, cons, agg, stop, [(x, f"{m:.0f}R") for x, m in zip(tg, var.r_mults)], "", "", "", [], "",
                     [m for m in var.r_mults])
    z = setups.size(s, equity, cfg, "equity_delivery", None)
    dc_pts, notes = 100, []
    if len(f) < 1250:
        dc_pts -= 20; notes.append("< 5y history")
    if len(h_reg) < cfg["probability"]["min_samples"]:
        dc_pts -= 20; notes.append(f"regime-specific sample {len(h_reg)} < {cfg['probability']['min_samples']}: used all regimes")
    dc_pts -= 15; notes.append("survivorship-biased universe (no point-in-time membership)")
    level = "High" if dc_pts >= 75 else "Medium" if dc_pts >= 50 else "Low"
    inval = {"A_trend": "close below stop, or EMA fast crosses back below EMA slow",
             "B_breakout": "close back below the breakout level, or below stop",
             "C_retest": "close below the breakout level - 0.5 ATR, or below stop",
             "D_pullback": "close below EMA50 or below stop",
             "E_mean_rev": "close below stop; exit on close above SMA5",
             "F_momentum": "close below stop; time exit after 21 sessions"}.get(fam, "close below stop")
    qualifies = bool(st.get("exp_r", -1) > 0 and st.get("exp_r_ci", (-1, 0))[0] > 0 and st["n"] >= cfg["probability"]["min_samples"]
                     and level != "Low" and z.get("ok"))
    return {"ticker": t, "strategy": fam, "variant": var.name, "entry_zone": (cons, agg), "aggressive": agg, "conservative": cons,
            "stop": stop, "targets": tg, "qty": z.get("qty"), "capital": z.get("notional"), "max_risk_inr": z.get("risk_inr"),
            "sizing": z, "exp_r": st.get("exp_r"), "exp_r_ci": st.get("exp_r_ci"), "n": st["n"], "regime": reg,
            "regime_specific": len(h_reg) >= cfg["probability"]["min_samples"],
            "p_t1": st.get("p_t1"), "ci_t1": st.get("ci_t1"), "p_t2": st.get("p_t2"), "ci_t2": st.get("ci_t2"),
            "p_t3": st.get("p_t3"), "ci_t3": st.get("ci_t3"), "p_stop": st.get("p_exit_stop"), "ci_stop": st.get("ci_exit_stop"),
            "p_expiry": st.get("p_exit_expiry"), "hold_bars": st.get("avg_bars"), "data_confidence": level, "dc_notes": notes,
            "invalidation": inval, "rs63": float(last.get("ret63", np.nan)), "rel_vol": float(last["rel_vol"]),
            "adx": float(last["adx"]), "qualifies": qualifies}


def scan(bars: dict[str, pd.DataFrame], tr500: pd.DataFrame, val500: dict, val50: dict, cfg: dict, equity: float | None,
         top: int = 10) -> dict:
    min_tv = cfg.get("scanner", {}).get("min_traded_value_inr", 2e8)
    uni = liquid(bars, min_tv)
    fams = validated_families(val500, val50)
    out = {"universe": len(uni), "min_traded_value_inr": min_tv, "validated_families": list(fams),
           "as_of": str(max(bars[t].index[-1] for t in uni).date()) if uni else None}
    # informational: which unvalidated families fire today (never recommended)
    fired = {}
    frames = {t: S.frame(bars[t]) for t in uni}
    for v in [x for x in S.grid() if x.canonical]:
        fired[v.family] = int(sum(bool(S.signals(f, v)[-1]) for f in frames.values()))
    out["signals_today_all_families"] = fired
    if not fams:
        out["decision"] = "NO TRADE"
        out["reason"] = "no strategy family has a demonstrated, validated edge"
        out["candidates"] = []
        return out
    cands = []
    for fam, v in fams.items():
        var = _variant(v["canonical"])
        for t, f in frames.items():
            if S.signals(f, var)[-1]:
                cands.append(candidate(t, f, fam, v, tr500, equity, cfg))
    q = pd.DataFrame([c for c in cands if c["qualifies"]])
    if q.empty:
        out.update(decision="NO TRADE", reason="validated families fired, but no candidate met every qualification", candidates=[],
                   rejected=len(cands))
        return out
    zs = lambda s: (s - s.mean()) / (s.std() or 1)
    q["rank_score"] = (0.4 * zs(q["exp_r_ci"].map(lambda x: x[0])) + 0.2 * zs(q["rs63"].fillna(0)) + 0.15 * zs(q["adx"])
                       + 0.1 * zs(q["rel_vol"]) + 0.15 * q["regime_specific"].astype(float))
    q = q.sort_values("rank_score", ascending=False).head(top)
    out.update(decision="CANDIDATES", candidates=q.to_dict("records"), rejected=len(cands) - len(q))
    return out


MR_VARIANT = S.Variant("E2_mr_extension", {"ext": -2.5, "filter": "stock&nifty>EMA200"}, 3.0, horizon=10, exit_mode="mean")


def scan_mr(bars: dict[str, pd.DataFrame], ev: dict, cfg: dict, equity: float | None) -> list[dict]:
    """Candidates for the mean-reversion extension rule. Only called when ev['validated'] is True."""
    bench = S.frame(bars["^NSEI"])
    if not bool(bench["close"].iloc[-1] > bench["ema200"].iloc[-1]):
        return []
    hist = ev["trades"]
    out = []
    for t in liquid(bars, cfg.get("scanner", {}).get("min_traded_value_inr", 2e8)):
        f = S.frame(bars[t])
        last = f.iloc[-1]
        if not (last["ext20"] < -2.5 and last["close"] > last["ema200"]):
            continue
        reg = int(last["regime"])
        h_reg = hist[hist.regime == reg]
        use = h_reg if len(h_reg) >= cfg["probability"]["min_samples"] else hist
        st = research.stats(use)
        a, agg = float(last["atr"]), float(last["close"])
        risk = MR_VARIANT.stop_atr * a
        stop = agg - risk
        tg = [agg + m * risk for m in MR_VARIANT.r_mults]
        s = setups.Setup("bull", "E2_mr_extension", agg - 0.25 * a, agg, stop, [(x, "") for x in tg], "", "", "", [], "", [1, 2, 3])
        z = setups.size(s, equity, cfg, "equity_delivery", None)
        level = "Medium"          # survivorship-exposed by construction (buying dips in today's survivors)
        out.append({"ticker": t, "strategy": "E2_mr_extension", "variant": MR_VARIANT.name, "entry_zone": (agg - 0.25 * a, agg),
                    "aggressive": agg, "conservative": agg - 0.25 * a, "stop": stop, "targets": tg, "qty": z.get("qty"),
                    "capital": z.get("notional"), "max_risk_inr": z.get("risk_inr"), "sizing": z, "exp_r": st.get("exp_r"),
                    "exp_r_ci": st.get("exp_r_ci"), "n": st["n"], "regime": reg,
                    "regime_specific": len(h_reg) >= cfg["probability"]["min_samples"],
                    "p_t1": st.get("p_t1"), "ci_t1": st.get("ci_t1"), "p_t2": st.get("p_t2"), "ci_t2": st.get("ci_t2"),
                    "p_t3": st.get("p_t3"), "ci_t3": st.get("ci_t3"), "p_stop": st.get("p_exit_stop"), "ci_stop": st.get("ci_exit_stop"),
                    "p_expiry": st.get("p_exit_expiry"), "hold_bars": st.get("avg_bars"), "data_confidence": level,
                    "dc_notes": ["rule found by a grid search (validated selection-aware)", "survivorship-exposed: dips in delisted names are missing"],
                    "invalidation": "close below stop; primary exit on a close above SMA5 (next open), else after 10 sessions",
                    "rs63": float(last["ret63"]), "rel_vol": float(last["rel_vol"]), "adx": float(last["adx"]),
                    "qualifies": bool(st.get("exp_r", -1) > 0 and st.get("exp_r_ci", (-1, 0))[0] > 0 and z.get("ok"))})
    return [c for c in out if c["qualifies"]]


def forward_test_mr(bars: dict[str, pd.DataFrame], ev: dict, cfg: dict) -> list[dict]:
    """Pre-registered forward test of the fixed mean-reversion rule (NOT recommendations): today's firings,
    with the historical probabilities attached so the journal can later compare predicted vs actual."""
    ev = dict(ev, validated=True)
    cands = []
    bench = S.frame(bars["^NSEI"])
    if not bool(bench["close"].iloc[-1] > bench["ema200"].iloc[-1]):
        return []
    cands.extend(_mr_all(bars, ev, cfg))
    return cands


def _mr_all(bars, ev, cfg):
    """Same as scan_mr but without the qualification filter (sizing needs no equity for a forward test)."""
    hist = ev["trades"]
    st_all = research.stats(hist)
    out = []
    for t in liquid(bars, cfg.get("scanner", {}).get("min_traded_value_inr", 2e8)):
        f = S.frame(bars[t])
        last = f.iloc[-1]
        if not (last["ext20"] < -2.5 and last["close"] > last["ema200"]):
            continue
        a, e = float(last["atr"]), float(last["close"])
        risk = MR_VARIANT.stop_atr * a
        out.append({"ticker": t, "strategy": "E2_mr_extension_forward_test", "regime": int(last["regime"]), "aggressive": e,
                    "conservative": e - 0.25 * a, "stop": e - risk, "targets": [e + m * risk for m in MR_VARIANT.r_mults],
                    "p_t1": st_all.get("p_t1"), "p_t2": st_all.get("p_t2"), "p_t3": st_all.get("p_t3"),
                    "p_stop": st_all.get("p_exit_stop"), "exp_r": st_all.get("exp_r"), "n": st_all["n"]})
    return out
