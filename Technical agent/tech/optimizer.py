"""Module 5: trade optimisation and the Python final decision (Claude can only downgrade it)."""
from __future__ import annotations

import copy

from tech import setups

ORDER = {"NO TRADE": 0, "WAIT FOR CONFIRMATION": 1, "BUY": 2, "STRONG BUY": 3, "SELL": 2, "STRONG SELL": 3}


def _with_entry(s: setups.Setup, px: float) -> setups.Setup:
    x = copy.copy(s)
    x.entry_lo = x.entry_hi = px
    x.rr = [abs(t - px) / abs(px - s.stop) for t, _ in s.targets] if abs(px - s.stop) > 0 else [0, 0, 0]
    return x


def data_confidence(ctx: dict, side_d: dict, prob: dict, wf: dict | None) -> dict:
    pts, notes = 0.0, []
    avail = side_d["score"]["available_max"]
    pts += 40 * avail / 100
    if avail < 100:
        notes.append(f"score evidence covers {avail}/100 points")
    n, need = prob.get("n", 0), prob.get("min_samples", 30)
    pts += 25 * min(1.0, n / (2 * need))
    if n < need:
        notes.append(f"only {n} analogs (< {need})")
    if wf and wf.get("skill") is not None:
        pts += 15 if wf.get("validated") else 0
        if not wf.get("validated"):
            notes.append(f"analog method skill {wf['skill']:+.3f} below the {wf.get('min_skill')} needed out-of-sample")
    else:
        notes.append("walk-forward validation not available")
    fr = ctx["fresh"]
    if not fr["stale"]:
        pts += 10
    else:
        notes.append("intraday data stale")
    if ctx["deriv"].get("available"):
        pts += 10
    else:
        notes.append("no derivatives data")
    lvl = "High" if pts >= 75 else "Medium" if pts >= 50 else "Low"
    return {"points": round(pts), "level": lvl, "notes": notes}


def optimise(side: str, ctx: dict, prob: dict, wf: dict | None, ml_out: dict | None, cfg: dict) -> dict:
    sd = ctx["sides"][side]
    s: setups.Setup = sd["setup"]
    sign = 1 if side == "bull" else -1
    aggressive = s.entry_hi if side == "bull" else s.entry_lo      # nearest to current price
    conservative = s.entry_lo if side == "bull" else s.entry_hi    # deeper into the zone
    if s.style == "breakout":
        aggressive, conservative = (s.entry_lo, s.entry_hi) if side == "bull" else (s.entry_hi, s.entry_lo)
    lot = ctx["inst"].lot if "futures" in sd["segment"] else None
    seg = sd["sizing"].get("segment") or ("futures" if lot else "equity_delivery")
    entries = {}
    for name, px in (("aggressive", aggressive), ("conservative", conservative)):
        x = _with_entry(s, px)
        z = setups.size(x, ctx["equity"], cfg, seg, lot)
        entries[name] = {"price": px, "rr": x.rr, "sizing": z,
                         "capital_required": z.get("notional") if z.get("ok") else None}
    exp_r = prob.get("exp_r")
    hold = prob.get("avg_bars_t2") or prob.get("avg_bars_t1")
    reasons = []
    qualified = True
    if not prob.get("sufficient"):
        qualified = False
        reasons.append(f"insufficient comparable history ({prob.get('n', 0)} < {prob.get('min_samples')})")
    elif exp_r is None or exp_r <= 0:
        qualified = False
        reasons.append(f"historical expected R {exp_r:+.2f} after costs is not positive" if exp_r is not None
                       else "expected R unavailable")
    ml_note = None
    if ml_out:
        t = ml_out["targets"].get("target_vs_stop", {})
        if t.get("prediction") is not None and t.get("selected") != "baseline" and t.get("holds_on_test"):
            base = t["baseline"]["p"]
            if t["prediction"] < 0.8 * base:
                ml_note = f"ML ({t['selected']}) P(T2 before stop) {t['prediction']:.2f} well below base rate {base:.2f}"
                reasons.append(ml_note)
    return {"side": side, "style": s.style, "sign": sign, "entries": entries, "confirmation": s.confirmation,
            "stop": s.stop, "targets": s.targets, "exp_r": exp_r, "exp_r_ci": prob.get("exp_r_ci"),
            "p_t1": prob.get("p_t1"), "p_t2": prob.get("p_t2"), "p_t3": prob.get("p_t3"), "p_stop": prob.get("p_stop_first"),
            "holding_bars": hold, "holding_text": f"~{hold:.0f} sessions (analog average to target)" if hold else s.holding,
            "qualified": qualified, "reasons": reasons, "ml_note": ml_note,
            "confidence": data_confidence(ctx, sd, prob, wf)}


def python_decision(ctx: dict, opt: dict, wf: dict | None) -> tuple[str, list[str]]:
    base, why = ctx["decision"]
    why = list(why)
    if not opt["qualified"]:
        return "NO TRADE", why + opt["reasons"]
    if base in ("BUY", "STRONG BUY", "SELL", "STRONG SELL"):
        if not wf or not wf.get("validated"):
            return "WAIT FOR CONFIRMATION", why + ["historical probabilities not validated out-of-sample (walk-forward skill below threshold)"]
        if opt["ml_note"]:
            return "WAIT FOR CONFIRMATION", why + [opt["ml_note"]]
    if base == "NO TRADE":
        return base, why
    return base, why + [f"historical expected R {opt['exp_r']:+.2f} (n sufficient)"]


def combine(py: str, py_side: str, claude: dict | None) -> tuple[str, str]:
    """Claude may only lower the decision. Opposite direction => WAIT."""
    if not claude or not claude.get("accepted"):
        return py, "Claude assessment unavailable or rejected; Python decision stands"
    c = claude["result"]["decision"]
    c_map = {"BUY": "BUY", "SELL": "SELL", "WAIT": "WAIT FOR CONFIRMATION", "NO TRADE": "NO TRADE"}[c]
    py_dir = "bull" if "BUY" in py else "bear" if "SELL" in py else None
    c_dir = "bull" if c == "BUY" else "bear" if c == "SELL" else None
    if py_dir and c_dir and py_dir != c_dir:
        return "WAIT FOR CONFIRMATION", "Claude points the opposite way to Python: WAIT"
    if ORDER[c_map] < ORDER[py]:
        return c_map, f"Claude downgraded {py} -> {c_map}"
    if ORDER[c_map] > ORDER[py]:
        return py, f"Claude suggested {c_map}; upgrades are not allowed, Python decision {py} stands"
    return py, "Claude agrees with the Python decision"
