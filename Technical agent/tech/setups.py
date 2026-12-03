"""Trade scenarios, the 100-point scoring model, position sizing, and the final decision."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from tech import quant

SIGN = {"bull": 1, "bear": -1}
TF_ORDER = ["1mo", "1wk", "1d", "4h", "1h", "15m", "5m"]


@dataclass
class Setup:
    side: str
    style: str                               # pullback | breakout | range-edge
    entry_lo: float
    entry_hi: float
    stop: float
    targets: list[tuple[float, str]]         # (price, source)
    confirmation: str
    invalidation: str
    holding: str
    entry_sources: list[str]
    stop_source: str
    rr: list[float] = field(default_factory=list)
    support: list[str] = field(default_factory=list)
    against: list[str] = field(default_factory=list)

    @property
    def entry(self) -> float:
        return (self.entry_lo + self.entry_hi) / 2

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)


# ---------- scenario construction ----------

def _levels_for(side: str, ctx: dict) -> tuple[list[tuple[float, str]], list[tuple[float, str]]]:
    """(entry-side levels, target-side levels). For bull: supports below / resistances above."""
    s = ctx["structs"]
    price = ctx["price"]
    below, above = [], []
    for tf in ("1d", "4h", "1h"):
        st = s.get(tf)
        if not st or not st.atr:
            continue
        for x in st.supports:
            below.append((x["price"], f"{tf} support ({x['touches']} touches)"))
        for x in st.resistances:
            above.append((x["price"], f"{tf} resistance ({x['touches']} touches)"))
        for f in st.fvgs:
            if f["dir"] == "bull" and f["high"] < price:
                below.append((f["high"], f"{tf} bullish FVG {f['low']:.1f}-{f['high']:.1f}"))
            if f["dir"] == "bear" and f["low"] > price:
                above.append((f["low"], f"{tf} bearish FVG {f['low']:.1f}-{f['high']:.1f}"))
        for ob in st.order_blocks:
            if ob["dir"] == "bull" and ob["high"] < price:
                below.append((ob["high"], f"{tf} bullish order-block candidate"))
            if ob["dir"] == "bear" and ob["low"] > price:
                above.append((ob["low"], f"{tf} bearish order-block candidate"))
        for eh in st.equal_highs:
            above.append((eh, f"{tf} equal highs (buy-side liquidity)"))
        for el in st.equal_lows:
            below.append((el, f"{tf} equal lows (sell-side liquidity)"))
    for tf in ("1wk",):
        st = s.get(tf)
        if st and st.atr:
            above += [(x["price"], f"weekly resistance") for x in st.resistances[:2]]
            below += [(x["price"], f"weekly support") for x in st.supports[:2]]
    for name in ("composite", "session"):
        p = ctx["profiles"].get(name)
        if p:
            for key in ("poc", "vah", "val"):
                (below if p[key] < price else above).append((p[key], f"{name} {key.upper()}"))
    vw = ctx.get("vwap")
    if vw:
        (below if vw["vwap"] < price else above).append((vw["vwap"], "session VWAP"))
    e20 = ctx["quant"]["ema"][20]
    (below if e20 < price else above).append((e20, "daily EMA20"))
    if side == "bull":
        return sorted(below, key=lambda x: -x[0]), sorted(above, key=lambda x: x[0])
    return sorted(above, key=lambda x: x[0]), sorted(below, key=lambda x: -x[0])


def _swing_stop(side: str, ctx: dict, beyond: float) -> tuple[float | None, str]:
    """Nearest confirmed 1h/4h swing beyond the entry zone."""
    best = None
    for tf in ("1h", "4h", "1d"):
        st = ctx["structs"].get(tf)
        if not st:
            continue
        kind = "low" if side == "bull" else "high"
        pts = [x.price for x in st.swings if x.kind == kind and (x.price < beyond if side == "bull" else x.price > beyond)]
        if pts:
            p = max(pts[-6:]) if side == "bull" else min(pts[-6:])
            if best is None or (side == "bull" and p > best[0]) or (side == "bear" and p < best[0]):
                best = (p, f"{tf} swing {kind}")
    return best if best else (None, "")


def build(side: str, ctx: dict) -> Setup:
    sg = SIGN[side]
    price, A = ctx["price"], ctx["quant"]["atr"]
    a_h = (ctx["structs"].get("1h").atr if ctx["structs"].get("1h") and ctx["structs"]["1h"].atr else A / 3)
    entry_lv, target_lv = _levels_for(side, ctx)
    near = [lv for lv in entry_lv if 0 <= sg * (price - lv[0]) <= 1.5 * A]
    reg = ctx["regime"][0]

    if near:
        lvl = near[0][0]
        cluster = [lv for lv in near if abs(lv[0] - lvl) <= 0.3 * A]
        srcs = [lv[1] for lv in cluster]
        if sg * (price - lvl) <= 0.3 * A:
            lo, hi = sorted((lvl, price))
            style = "pullback (price at zone)"
        else:
            lo, hi = sorted((lvl, lvl + sg * 0.2 * A))
            style = "pullback (limit at zone)"
        if reg in (3, 6):
            style = "range-edge"
    else:
        res = [lv for lv in target_lv if sg * (lv[0] - price) > 0]
        trigger = (res[0][0] if res else price) + sg * 0.1 * A
        lo, hi = sorted((trigger, trigger + sg * 0.2 * A))
        srcs = [f"breakout beyond {res[0][1]}" if res else "breakout of current price"]
        style = "breakout"

    far_edge = lo if side == "bull" else hi
    sw, sw_src = _swing_stop(side, ctx, far_edge)
    if sw is not None and abs(far_edge - sw) <= 2.5 * A:
        stop, stop_src = sw - sg * 0.2 * A, f"beyond {sw_src} {sw:.2f} (+0.2 ATR buffer)"
    else:
        stop, stop_src = far_edge - sg * 1.0 * A, "1.0 daily ATR beyond zone (no nearby swing)"
    if abs(far_edge - stop) < 0.5 * a_h:
        stop = far_edge - sg * 0.5 * a_h
        stop_src += "; widened to 0.5 x 1h ATR minimum"

    entry = (lo + hi) / 2
    risk = abs(entry - stop)
    tgt_pool = sorted({round(p, 2): s for p, s in target_lv if sg * (p - entry) > 0}.items(), key=lambda x: sg * x[0])
    targets: list[tuple[float, str]] = []
    for mult in (1.0, 2.0, 3.0):
        floor_px = entry + sg * mult * risk
        prev = targets[-1][0] if targets else entry
        cand = [(p, s) for p, s in tgt_pool if sg * (p - floor_px) >= 0 and sg * (p - prev) > 0.25 * A]
        if cand and sg * (cand[0][0] - floor_px) <= 1.0 * A:
            targets.append(cand[0])
        else:
            targets.append((floor_px, f"{mult:.0f}R projection (no structural level)"))
    rr = [abs(t[0] - entry) / risk for t in targets]

    stop_atr = risk / A
    holding = ("intraday to 2 sessions" if stop_atr < 0.5 else "2-10 sessions" if stop_atr < 1.5 else "2-6 weeks")
    word = "above" if side == "bull" else "below"
    opp = "below" if side == "bull" else "above"
    bos = f"a 15m {'bullish' if side == 'bull' else 'bearish'} BOS out of the zone"
    if ctx.get("vwap"):
        conf = (f"15m close {word} session VWAP with {bos}, volume >= 1.2x 20-bar average" if style != "breakout"
                else f"15m close {word} {hi if side == 'bull' else lo:.2f} with volume >= 1.5x 20-bar average, then hold on retest")
    else:   # no intraday volume (indices on Yahoo): price-only confirmation
        conf = (f"{bos}, then a 15m close {word} the prior 15m swing" if style != "breakout"
                else f"15m close {word} {hi if side == 'bull' else lo:.2f}, then hold on retest (no volume data to confirm)")
    return Setup(side, style, lo, hi, stop, targets, conf,
                 f"close {opp} {stop:.2f} on 1h, or {'daily structure turns down' if side == 'bull' else 'daily structure turns up'}",
                 holding, srcs, stop_src, rr)


# ---------- scoring ----------

def _tf_vote(tf: str, side: str, ctx: dict) -> float | None:
    st = ctx["structs"].get(tf)
    ma = ctx["ma"].get(tf)
    if st is None or st.trend == "unknown" and ma in (None, "unknown"):
        return None
    want = "up" if side == "bull" else "down"
    anti = "down" if side == "bull" else "up"
    votes = [v for v in (st.trend, ma) if v not in (None, "unknown")]
    if not votes:
        return None
    if all(v == want for v in votes):
        return 1.0
    if any(v == anti for v in votes):
        return 0.0
    return 0.5 if want in votes else 0.25


def score(side: str, setup: Setup, ctx: dict, weights: dict, parts: list[str] | None = None) -> dict:
    """parts=None: the original 9 parts out of 100 (old path). parts=[...]: a FIXED set of parts for the whole run;
    the rest are dropped from both total and maximum, so achievable_max is a constant, never per-day."""
    if parts is not None and (bad := [x for x in parts if x not in weights]):
        raise ValueError(f"unknown score parts: {bad}")
    sg = SIGN[side]
    want = "up" if side == "bull" else "down"
    price = ctx["price"]
    A = ctx["quant"]["atr"]
    comp: dict[str, dict] = {}

    def put(name: str, pts: float, why: list[str], available: bool = True):
        comp[name] = {"pts": round(min(pts, weights[name]), 1) if available else 0.0, "max": weights[name],
                      "available": available, "why": why}

    # market structure
    s, why = 0.0, []
    for tf, w in (("1d", 5), ("4h", 4)):
        st = ctx["structs"].get(tf)
        if st and st.trend == want:
            s += w
            why.append(f"{tf} swings {want}")
    for tf, w in (("4h", 3), ("1h", 3)):
        e = ctx["structs"].get(tf) and ctx["structs"][tf].last_event
        if e and e["dir"] == side and e["bars_ago"] <= 30:
            s += w
            why.append(f"{tf} {e['type']} {side} {e['bars_ago']} bars ago @ {e['level']:.2f}")
    have = any(ctx["structs"].get(tf) for tf in ("1d", "4h", "1h"))
    put("market_structure", s, why or ["no structural support for this side"] if have
        else ["unavailable: no 1d/4h/1h structure"], have)

    # multi-timeframe alignment (missing timeframes score 0, not redistributed)
    votes = {tf: _tf_vote(tf, side, ctx) for tf in TF_ORDER}
    got = sum(v for v in votes.values() if v is not None)
    put("mtf_alignment", 15 * got / len(TF_ORDER),
        [", ".join(f"{tf}:{'-' if v is None else f'{v:.2g}'}" for tf, v in votes.items())],
        any(v is not None for v in votes.values()))
    comp["mtf_alignment"]["missing_tfs"] = [tf for tf, v in votes.items() if v is None]

    # volume profile
    p = ctx["profiles"].get("composite")
    if p:
        s, why = 0.0, []
        if sg * (price - p["poc"]) > 0:
            s += 3; why.append(f"price {'above' if side == 'bull' else 'below'} composite POC {p['poc']:.2f}")
        if ctx.get("accepted_outside") == side:
            s += 3; why.append("3 x 15m closes accepted outside value in this direction")
        elif any(abs(setup.entry - p[k]) <= 0.3 * A for k in ("val", "poc", "vah")):
            s += 3; why.append("entry zone sits on a value-area edge/POC")
        vb = ctx.get("vol_beh") or {}
        r = vb.get("up_down_vol_ratio")
        if r and ((side == "bull" and r > 1.1) or (side == "bear" and r < 0.9)):
            s += 2; why.append(f"up/down-day volume ratio {r:.2f}")
        t1 = setup.targets[0][0]
        if any(min(setup.entry, t1) < x < max(setup.entry, t1) for x in p["lvn"]):
            s += 2; why.append("low-volume node between entry and T1 (thin area)")
        put("volume_profile", s, why or ["no volume-profile support"])
    else:
        put("volume_profile", 0, ["unavailable: no usable volume (index volume from Yahoo is zero)"], False)

    # VWAP
    vw = ctx.get("vwap")
    if vw:
        s, why = 0.0, []
        if (vw["side"] == "above") == (side == "bull"):
            s += 4; why.append(f"price {vw['side']} session VWAP {vw['vwap']:.2f}")
        if abs(vw["dev_sd"]) < 2:
            s += 2; why.append(f"not extended ({vw['dev_sd']:+.1f}σ)")
        lc = vw.get("last_cross")
        if lc and ((lc["type"] == "reclaim") == (side == "bull")) and (lc["vol_ratio"] or 0) >= 1.2:
            s += 2; why.append(f"VWAP {lc['type']} on {lc['vol_ratio']:.1f}x volume")
        av = ctx["avwap"].get("from_low" if side == "bull" else "from_high")
        if av and sg * (price - av) > 0:
            s += 2; why.append(f"price {'above' if side == 'bull' else 'below'} anchored VWAP {av:.2f}")
        put("vwap", s, why or ["VWAP does not favour this side"])
    else:
        put("vwap", 0, ["unavailable: no intraday volume"], False)

    # liquidity
    s, why = 0.0, []
    for tf in ("1h", "15m"):
        sw = ctx["structs"].get(tf) and ctx["structs"][tf].sweep
        if sw and sw["side"] == side:
            s += 4; why.append(f"{tf} {sw['dir']} at {sw['level']:.2f}, {sw['bars_ago']} bars ago"); break
    z = ctx["structs"].get("4h") and ctx["structs"]["4h"].zone
    if z == ("discount" if side == "bull" else "premium"):
        s += 3; why.append(f"4h dealing range: {z}")
    elif z == "equilibrium":
        s += 1; why.append("4h dealing range: equilibrium")
    if any("FVG" in x or "order-block" in x for x in setup.entry_sources):
        s += 2; why.append("entry overlaps FVG / order-block candidate")
    if any("liquidity" in t[1] for t in setup.targets):
        s += 1; why.append("target at resting liquidity (equal highs/lows)")
    have = bool(why) or any(ctx["structs"].get(tf) for tf in ("1h", "15m", "4h"))
    put("liquidity", s, why or ["no liquidity evidence for this side"] if have
        else ["unavailable: no 1h/15m/4h structure"], have)

    # order flow: PROXY only (close-location x volume on front-month futures 5m bars). Fixed rule set 2026-12-03,
    # before any outcome was looked at: agree with the side and |value| >= 0.10 -> session 4, last 30 min 3, 3 sessions 3.
    of = ctx.get("order_flow")
    if of:
        s, why = 0.0, []
        for k, pts, lab in (("session_clv", 4, "last session"), ("last30m_clv", 3, "last 30 min"),
                            ("three_session_clv", 3, "last 3 sessions")):
            x = of.get(k)
            if x is not None and sg * x >= 0.10:
                s += pts; why.append(f"{lab} futures pressure {x:+.2f} ({'buying' if x > 0 else 'selling'})")
        put("order_flow", s, (why or ["futures pressure does not favour this side"])
            + ["proxy: close-location x volume on futures bars, not bid/ask order flow"])
    else:
        put("order_flow", 0, ["unavailable: no futures/volume bars for the close-location x volume proxy"], False)

    # derivatives
    d = ctx.get("deriv") or {}
    if d.get("available"):
        s, why = 0.0, []
        f = d.get("futures") or {}
        b = f.get("buildup")
        if b in (("long buildup", "short covering") if side == "bull" else ("short buildup", "long unwinding")):
            s += 4 if b in ("long buildup", "short buildup") else 2.5
            why.append(f"futures {b} (OI chg {f.get('chg_oi')})")
        ch = d.get("chain")
        if ch:
            pcr = ch["pcr_oi"]
            if (side == "bull" and 1.0 <= pcr <= 1.5) or (side == "bear" and 0.5 <= pcr <= 0.8):
                s += 2; why.append(f"PCR(OI) {pcr:.2f} in the {side} range (not at contrarian extreme)")
            pw = ch["put_writing"][0][1] if ch["put_writing"] else 0
            cw = ch["call_writing"][0][1] if ch["call_writing"] else 0
            if (side == "bull" and pw > cw > -1) or (side == "bear" and cw > pw > -1):
                s += 2; why.append(f"fresh {'put' if side == 'bull' else 'call'} writing exceeds opposite side")
            walls = ch["call_walls"] if side == "bull" else ch["put_walls"]
            t1 = setup.targets[0][0]
            if walls and not any(min(setup.entry, t1) < k < max(setup.entry, t1) for k, _ in walls[:1]):
                s += 2; why.append("largest opposing OI wall is beyond T1")
        put("derivatives", s, why or ["derivatives data does not favour this side"])
    else:
        put("derivatives", 0, ["unavailable: " + "; ".join(d.get("missing", ["not fetched"]))[:200]], False)

    # quant
    q = ctx["quant"]
    s, why = 0.0, []
    if (side == "bull" and 50 <= q["rsi"] <= 70) or (side == "bear" and 30 <= q["rsi"] <= 50):
        s += 2; why.append(f"RSI {q['rsi']:.0f}")
    if sg * q["macd"]["hist"] > 0 and (q["macd_hist_rising"] == (side == "bull")):
        s += 2; why.append("MACD histogram aligned and strengthening")
    if q["adx"] > 20 and sg * (q["pdi"] - q["mdi"]) > 0:
        s += 2; why.append(f"ADX {q['adx']:.0f} with DI aligned")
    rs = q.get("rs_bench_63d")
    if rs is not None and sg * rs > 0:
        s += 2; why.append(f"63d RS vs benchmark {rs:+.1f}%")
    divs = ctx.get("divergence") or {}
    bad = [tf for tf, v in divs.items() if v and v.startswith("bearish" if side == "bull" else "bullish")]
    if not bad:
        s += 2; why.append("no opposing RSI divergence on 1d/4h")
    else:
        why.append(f"opposing divergence on {', '.join(bad)}")
    put("quant", s, why)

    # risk/reward to T2
    r2 = setup.rr[1]
    s = 10 if r2 >= 3 else 8 if r2 >= 2.5 else 6 if r2 >= 2 else 3 if r2 >= 1.5 else 0
    put("risk_reward", s, [f"R:R T1 {setup.rr[0]:.1f}, T2 {r2:.1f}, T3 {setup.rr[2]:.1f}"])

    for name, c in comp.items():
        c["scored"] = parts is None or name in parts
    used = {n: c for n, c in comp.items() if c["scored"]}
    total = sum(c["pts"] for c in used.values())
    avail_max = sum(c["max"] for c in used.values() if c["available"])
    out = {"components": comp, "total": round(total, 1), "available_max": avail_max,
           "pct_of_available": round(total / avail_max * 100, 1) if avail_max else 0.0,
           "unavailable": [n for n, c in used.items() if not c["available"]],
           "dropped": [n for n, c in comp.items() if not c["scored"]],
           "missing_tfs": comp["mtf_alignment"]["missing_tfs"]}
    if parts is not None:
        out["achievable_max"] = ach = sum(weights[n] for n in parts)    # constant for the whole run
        out["raw_total"] = out["total"]
        out["total"] = round(total / ach * 100, 1)                     # scaled 0-100: what decide/lean/confidence read
    return out


RAW_GAP = 10.0          # old "both sides similar" gap and lean margin, in raw points


def scale_factor(cfg: dict) -> float:
    """100 / achievable_max in scaled mode, 1 in raw mode (old path)."""
    sc = cfg["scoring"]
    if sc.get("mode", "raw") != "scaled":
        return 1.0
    return 100.0 / sum(sc["weights"][p] for p in sc["scaled_parts"])


def thresholds(cfg: dict) -> dict:
    """Every score threshold in one place. Raw: 55/70/85 and gap 10 (old path). Scaled: the pre-registered
    percentile bands from config (scoring.scaled.bands) and gap 10 x 100/achievable_max."""
    sc = cfg["scoring"]
    if sc.get("mode", "raw") != "scaled":
        return {**sc["bands"], "gap": RAW_GAP, "mode": "raw"}
    b = (sc.get("scaled") or {}).get("bands")
    if not b or any(b.get(k) is None for k in ("weak", "good", "strong")):
        raise ValueError("scoring.mode is scaled but scoring.scaled.bands are not set (run tier1.tune_thresholds)")
    return {"weak": b["weak"], "good": b["good"], "strong": b["strong"], "gap": RAW_GAP * scale_factor(cfg),
            "mode": "scaled"}


def band(total: float, bands: dict) -> str:
    return ("Strong setup" if total >= bands["strong"] else "Good setup" if total >= bands["good"]
            else "Weak setup" if total >= bands["weak"] else "Avoid trade")


# ---------- risk ----------

def segment_for(side: str, setup: Setup, inst_kind: str, has_fno: bool) -> tuple[str, str]:
    if inst_kind == "index":
        return "futures", "index futures (cash index is not tradable)"
    if side == "bear":
        if has_fno:
            return "futures", "stock futures (cash shorts cannot be carried overnight in India)"
        return "equity_intraday", "intraday cash short only (no F&O data found; cannot hold overnight)"
    if setup.holding.startswith("intraday"):
        return "equity_intraday", "cash intraday"
    return "equity_delivery", "cash delivery"


def size(setup: Setup, equity: float | None, cfg: dict, segment: str, lot: int | None) -> dict:
    r = cfg["risk"]
    if not equity:
        return {"ok": False, "why": "account equity not given (--equity or risk.equity_inr): position not sized"}
    risk_inr = equity * r["risk_pct"] / 100
    per_unit = setup.risk
    if per_unit <= 0:
        return {"ok": False, "why": "zero stop distance"}
    cost_unit = quant.round_trip_pct(setup.entry, 1000, segment, cfg) / 100 * setup.entry
    qty = int(risk_inr // (per_unit + cost_unit))
    out = {"risk_inr_budget": risk_inr, "per_unit_risk": per_unit, "per_unit_costs": cost_unit, "segment": segment}
    if lot:
        lots = qty // lot
        one_lot_risk = lot * (per_unit + cost_unit)
        out.update(lot=lot, lots=lots, one_lot_risk_pct=one_lot_risk / equity * 100)
        if lots == 0:
            if one_lot_risk / equity * 100 <= r["max_risk_pct"]:
                lots = 1
                out["note"] = f"1 lot risks {one_lot_risk / equity * 100:.2f}% (above default {r['risk_pct']}%, within max {r['max_risk_pct']}%)"
            else:
                out.update(ok=False, why=f"1 lot risks {one_lot_risk / equity * 100:.2f}% of equity > max {r['max_risk_pct']}%: too large for this account")
                return out
        qty = lots * lot
        out["lots"] = lots
    if qty <= 0:
        out.update(ok=False, why="stop too wide for the risk budget: quantity rounds to 0")
        return out
    actual = qty * (per_unit + cost_unit)
    out.update(ok=True, qty=qty, notional=qty * setup.entry, risk_inr=actual, risk_pct=actual / equity * 100,
               costs_inr=qty * cost_unit, daily_loss_limit_inr=equity * r["daily_loss_limit_pct"] / 100)
    return out


# ---------- decision ----------

def decide(ctx: dict, bull: dict, bear: dict, cfg: dict) -> tuple[str, list[str]]:
    why: list[str] = []
    bands = thresholds(cfg)
    if ctx["fresh"]["stale"] and ctx["fresh"]["market"].startswith("open"):
        return "NO TRADE", ["intraday data is stale during market hours"]
    best, other = (bull, bear) if bull["score"]["total"] >= bear["score"]["total"] else (bear, bull)
    side, sc = best["setup"].side, best["score"]["total"]
    why.append(f"best side: {side} at {sc:.0f}/100 ({band(sc, bands)}); other side {other['score']['total']:.0f}")
    if sc < bands["weak"]:
        return "NO TRADE", why + [f"score below {bands['weak']:g}"]
    if best["setup"].rr[1] < cfg["risk"]["min_rr_t2"]:
        return "NO TRADE", why + [f"R:R to T2 {best['setup'].rr[1]:.1f} < {cfg['risk']['min_rr_t2']}"]
    if other["score"]["total"] >= bands["weak"] and sc - other["score"]["total"] < bands["gap"]:
        return "WAIT FOR CONFIRMATION", why + ["both sides score similarly: conflicting evidence"]
    reg = ctx["regime"][0]
    if reg == 7:
        why.append("event-driven/uncertain regime")
        return "WAIT FOR CONFIRMATION", why
    if reg in (3, 6) and best["setup"].style == "breakout":
        return "WAIT FOR CONFIRMATION", why + ["breakout setup in a range/mean-reverting regime"]
    if (side == "bull" and reg == 2) or (side == "bear" and reg == 1):
        why.append("counter-trend to the daily regime")
        return "WAIT FOR CONFIRMATION", why
    if sc < bands["good"]:
        return "WAIT FOR CONFIRMATION", why + ["weak setup: needs more confluence"]
    if not best["sizing"].get("ok"):
        return "WAIT FOR CONFIRMATION", why + [f"cannot size position: {best['sizing'].get('why')}"]
    if not best["confirmed"]:
        return "WAIT FOR CONFIRMATION", why + ["entry confirmation not yet present: " + best["confirm_status"]]
    word = "BUY" if side == "bull" else "SELL"
    return ("STRONG " + word if sc >= bands["strong"] else word), why + ["confirmation present at entry zone"]


def confirmation_state(side: str, setup: Setup, ctx: dict) -> tuple[bool, str]:
    price = ctx["price"]
    parts = []
    in_zone = setup.entry_lo - 0.05 * ctx["quant"]["atr"] <= price <= setup.entry_hi + 0.05 * ctx["quant"]["atr"]
    parts.append(f"price {'in' if in_zone else 'not in'} entry zone")
    vw = ctx.get("vwap")
    # VWAP needs volume; for indices (no Yahoo volume) the check is skipped and said so.
    vw_ok = (not vw) or ((vw["side"] == "above") == (side == "bull"))
    parts.append(f"session VWAP {'unavailable (check skipped)' if not vw else 'aligned' if vw_ok else 'not aligned'}")
    st15 = ctx["structs"].get("15m")
    ev = st15.last_event if st15 else None
    bos_ok = bool(ev) and ev["dir"] == side and ev["bars_ago"] <= 8
    parts.append(f"15m {'recent ' + ev['type'] + ' ' + ev['dir'] if ev and bos_ok else 'no recent aligned BOS'}")
    if math.isnan(price):
        return False, "no price"
    return in_zone and vw_ok and bos_ok, "; ".join(parts)
