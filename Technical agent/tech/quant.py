"""Statistics, regime classification, transaction costs, and a no-look-ahead daily backtest."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tech import indicators as ind
from tech import structure as st

REGIMES = {1: "Strong bullish trend", 2: "Strong bearish trend", 3: "Sideways/consolidation",
           4: "High-volatility breakout", 5: "Low-volatility compression", 6: "Mean-reverting market",
           7: "Uncertain or event-driven market"}


# ---------- statistics ----------

def variance_ratio(close: pd.Series, q: int = 5, n: int = 250) -> float | None:
    r = np.log(close).diff().dropna().tail(n)
    if len(r) < 60:
        return None
    rq = np.log(close).diff(q).dropna().tail(n)
    v1 = r.var()
    return float(rq.var() / (q * v1)) if v1 > 0 else None


def hurst(close: pd.Series, n: int = 500) -> float | None:
    x = np.log(close.dropna().tail(n).to_numpy())
    if len(x) < 100:
        return None
    lags = range(2, 40)
    tau = [np.std(x[lag:] - x[:-lag]) for lag in lags]
    return float(np.polyfit(np.log(list(lags)), np.log(tau), 1)[0])


def stats(daily: pd.DataFrame, bench: pd.DataFrame | None, sector: pd.DataFrame | None) -> dict:
    c = daily["close"]
    r = c.pct_change().dropna()
    out = {
        "rsi": float(ind.rsi(c).iloc[-1]),
        "macd": ind.macd(c).iloc[-1].to_dict(),
        "macd_hist_rising": bool(ind.macd(c)["hist"].diff().iloc[-1] > 0),
        "atr": float(ind.atr(daily).iloc[-1]),
        "atr_pct_of_price": float(ind.atr(daily).iloc[-1] / c.iloc[-1] * 100),
        "atr_pctile_1y": ind.percentile_rank(ind.atr(daily) / c),
        **{k: float(v) for k, v in ind.adx(daily).iloc[-1].items()},
        "bb": {k: float(v) for k, v in ind.bollinger(c).iloc[-1].items()},
        "bb_bw_pctile_1y": ind.percentile_rank(ind.bollinger(c)["bandwidth"]),
        "ema": {n: float(ind.ema(c, n).iloc[-1]) for n in (20, 50, 200)},
        "hv20": float(r.tail(20).std() * math.sqrt(252) * 100),
        "hv60": float(r.tail(60).std() * math.sqrt(252) * 100),
        "ret": {k: float(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100 for k, n in (("5d", 5), ("20d", 20), ("63d", 63), ("252d", 252)) if len(c) > n},
        "dist": {"mean_d": float(r.tail(252).mean() * 100), "sd_d": float(r.tail(252).std() * 100),
                 "skew": float(r.tail(252).skew()), "kurt": float(r.tail(252).kurt())},
        "zscore_20": float((c.iloc[-1] - c.tail(20).mean()) / c.tail(20).std()),
        "autocorr_1": float(r.tail(250).autocorr(1)),
        "variance_ratio_5": variance_ratio(c),
        "hurst": hurst(c),
    }
    for name, other in (("bench", bench), ("sector", sector)):
        if other is None or other.empty:
            continue
        o = other["close"].reindex(c.index, method="ffill") if not other.index.equals(c.index) else other["close"]
        jr = pd.concat([r, o.pct_change()], axis=1, sort=True).dropna().tail(60)
        if len(jr) > 30:
            out[f"corr_{name}_60d"] = float(jr.iloc[:, 0].corr(jr.iloc[:, 1]))
            out[f"beta_{name}_60d"] = float(jr.iloc[:, 0].cov(jr.iloc[:, 1]) / jr.iloc[:, 1].var())
        if len(o.dropna()) > 63:
            out[f"rs_{name}_63d"] = float((c.iloc[-1] / c.iloc[-64]) / (o.iloc[-1] / o.iloc[-64]) - 1) * 100
    return out


# ---------- regime ----------

def regime(q: dict, daily: pd.DataFrame, cfg: dict, event: str | None) -> tuple[int, list[str]]:
    rc = cfg["regime"]
    why = []
    c = float(daily["close"].iloc[-1])
    e = q["ema"]
    hi20, lo20 = float(daily["high"].iloc[-21:-1].max()), float(daily["low"].iloc[-21:-1].min())
    if event:
        return 7, [event]
    if q["atr_pctile_1y"] is not None and q["atr_pctile_1y"] >= rc["expansion_atr_pct"] and (c > hi20 or c < lo20):
        return 4, [f"ATR in {q['atr_pctile_1y']:.0f}th pctile and close outside 20-day range"]
    if q["adx"] >= rc["adx_trend"] and e[20] > e[50] and c > e[50] and c > e[200] and q["pdi"] > q["mdi"]:
        return 1, [f"ADX {q['adx']:.0f}, EMA20>EMA50, close above EMA50 and EMA200, +DI>-DI"
                   + ("" if e[50] > e[200] else " (EMA50 still below EMA200: young trend)")]
    if q["adx"] >= rc["adx_trend"] and e[20] < e[50] and c < e[50] and c < e[200] and q["mdi"] > q["pdi"]:
        return 2, [f"ADX {q['adx']:.0f}, EMA20<EMA50, close below EMA50 and EMA200, -DI>+DI"
                   + ("" if e[50] < e[200] else " (EMA50 still above EMA200: young trend)")]
    if q["bb_bw_pctile_1y"] is not None and q["bb_bw_pctile_1y"] <= rc["compression_bw_pct"]:
        return 5, [f"Bollinger bandwidth in {q['bb_bw_pctile_1y']:.0f}th pctile (1y)"]
    vr = q["variance_ratio_5"]
    if q["adx"] < rc["adx_chop"] and vr is not None and vr < 0.85:
        return 6, [f"ADX {q['adx']:.0f} and variance ratio {vr:.2f} < 0.85 (returns mean-revert)"]
    if q["adx"] < rc["adx_chop"]:
        return 3, [f"ADX {q['adx']:.0f} < {rc['adx_chop']}"]
    why.append(f"ADX {q['adx']:.0f} between chop and trend thresholds or EMAs not stacked")
    return 7, why


# ---------- costs ----------

def cost_per_side(notional: float, side: str, segment: str, cfg: dict) -> float:
    """INR cost for one side (buy|sell) of a trade, including slippage."""
    c = cfg["costs"]
    s = c[segment]
    brok = s["brokerage_inr"]
    stt = notional * (s["stt_buy_pct"] if side == "buy" else s["stt_sell_pct"]) / 100
    exch = notional * s["exch_pct"] / 100
    sebi = notional * c["sebi_per_crore_inr"] / 1e7
    gst = (brok + exch + sebi) * c["gst_pct"] / 100
    stamp = notional * s["stamp_buy_pct"] / 100 if side == "buy" else 0.0
    slip = notional * c["slippage_pct"] / 100
    return brok + stt + exch + sebi + gst + stamp + slip


def round_trip_pct(price: float, qty: int, segment: str, cfg: dict) -> float:
    n = price * qty
    return (cost_per_side(n, "buy", segment, cfg) + cost_per_side(n, "sell", segment, cfg)) / n * 100


# ---------- backtest ----------

def backtest(daily: pd.DataFrame, cfg: dict, segment_long: str, segment_short: str | None, k: int = 3) -> dict:
    """Daily trend-pullback rule, evaluated with information available at each close only.

    Long signal at close t: EMA20>EMA50, close>EMA50, ADX>20 with +DI>-DI, confirmed swing structure up,
    close within `pullback_atr` ATR of EMA20. Short is the mirror (only if segment_short is given).
    Enter next open. Stop = entry -/+ atr_stop*ATR, target = target_r * risk, time stop max_hold_bars.
    If a bar hits both stop and target, the stop is assumed first (conservative).
    Costs: config cost model on a 1-lakh notional, both sides.
    """
    b = cfg["backtest"]
    d = daily.tail(252 * b["years"] + 260).copy()
    if len(d) < 300:
        return {"error": f"only {len(d)} daily bars"}
    c, o, h, l = d["close"], d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy()
    e20, e50 = ind.ema(c, 20).to_numpy(), ind.ema(c, 50).to_numpy()
    a = ind.atr(d).to_numpy()
    dx = ind.adx(d)
    adx_, pdi, mdi = dx["adx"].to_numpy(), dx["pdi"].to_numpy(), dx["mdi"].to_numpy()
    cl = c.to_numpy()
    sw = st.swings(d, k)
    trend = np.array(["unknown"] * len(d), dtype=object)
    for t in range(len(d)):
        known = [s for s in sw if s.confirmed_at <= t][-6:]
        trend[t] = st.trend_from_swings(known)

    trades, t, n = [], 260, len(d)
    daily_r = np.zeros(n)
    while t < n - 2:
        sig = None
        if not np.isnan(adx_[t]) and adx_[t] > 20 and abs(cl[t] - e20[t]) <= b["pullback_atr"] * a[t]:
            if e20[t] > e50[t] and cl[t] > e50[t] and pdi[t] > mdi[t] and trend[t] == "up":
                sig = 1
            elif segment_short and e20[t] < e50[t] and cl[t] < e50[t] and mdi[t] > pdi[t] and trend[t] == "down":
                sig = -1
        if sig is None:
            t += 1
            continue
        ei = t + 1
        entry, risk = o[ei], b["atr_stop"] * a[t]
        stop, tgt = entry - sig * risk, entry + sig * b["target_r"] * risk
        exit_px, xi, why = None, None, None
        prev = entry
        for j in range(ei, min(ei + b["max_hold_bars"], n)):
            hit_stop = l[j] <= stop if sig > 0 else h[j] >= stop
            hit_tgt = h[j] >= tgt if sig > 0 else l[j] <= tgt
            if hit_stop:
                px = min(o[j], stop) if sig > 0 else max(o[j], stop)   # gap through stop fills at open
                exit_px, xi, why = px, j, "stop"
            elif hit_tgt:
                px = max(o[j], tgt) if sig > 0 else min(o[j], tgt)
                exit_px, xi, why = px, j, "target"
            elif j == min(ei + b["max_hold_bars"], n) - 1:
                exit_px, xi, why = cl[j], j, "time"
            mark = exit_px if exit_px is not None else cl[j]
            daily_r[j] += sig * (mark - prev) / risk
            prev = mark
            if exit_px is not None:
                break
        seg = segment_long if sig > 0 else segment_short
        qty = max(1, int(100000 / entry))
        cost_inr = cost_per_side(entry * qty, "buy" if sig > 0 else "sell", seg, cfg) + \
            cost_per_side(exit_px * qty, "sell" if sig > 0 else "buy", seg, cfg)
        cost_r = cost_inr / qty / risk
        daily_r[xi] -= cost_r
        gross_r = sig * (exit_px - entry) / risk
        trades.append({"entry_date": d.index[ei], "dir": sig, "entry": entry, "exit": exit_px, "why": why,
                       "r": gross_r - cost_r, "ret_pct": (sig * (exit_px - entry) / entry * 100) - cost_inr / (entry * qty) * 100,
                       "bars": xi - ei + 1})
        t = xi + 1

    if not trades:
        return {"trades": 0, "note": "rule produced no trades in the window"}
    tr = pd.DataFrame(trades)
    rp = cfg["risk"]["risk_pct"] / 100
    eq_ret = pd.Series(daily_r[260:] * rp, index=d.index[260:])
    equity = 1 + eq_ret.cumsum()                      # fixed-fraction-of-start risk, non-compounding
    dd = (equity / equity.cummax() - 1).min()
    dr = equity.pct_change().fillna(eq_ret.iloc[0] if len(eq_ret) else 0)
    downside = dr[dr < 0].std()
    wins, losses = tr[tr.r > 0], tr[tr.r <= 0]
    years = (d.index[-1] - d.index[260]).days / 365.25
    bh = cl[-1] / cl[260] - 1
    return {
        "trades": len(tr), "period": (d.index[260].date(), d.index[-1].date()), "years": years,
        "win_rate": len(wins) / len(tr) * 100, "avg_win_r": wins.r.mean() if len(wins) else 0.0,
        "avg_loss_r": losses.r.mean() if len(losses) else 0.0, "expectancy_r": tr.r.mean(),
        "avg_win_pct": wins.ret_pct.mean() if len(wins) else 0.0, "avg_loss_pct": losses.ret_pct.mean() if len(losses) else 0.0,
        "profit_factor": wins.r.sum() / -losses.r.sum() if len(losses) and losses.r.sum() < 0 else float("inf"),
        "max_dd_pct": dd * 100, "total_return_pct": (equity.iloc[-1] - 1) * 100,
        "sharpe": dr.mean() / dr.std() * math.sqrt(252) if dr.std() > 0 else None,
        "sortino": dr.mean() / downside * math.sqrt(252) if downside and downside > 0 else None,
        "buy_hold_pct": bh * 100, "exits": tr.why.value_counts().to_dict(), "longs": int((tr.dir > 0).sum()),
        "shorts": int((tr.dir < 0).sum()), "risk_pct": cfg["risk"]["risk_pct"],
        "avg_bars": tr.bars.mean(),
    }
