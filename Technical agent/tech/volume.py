"""Volume profile and VWAP from OHLCV bars.

Approximation: bar data has no price-by-price volume, so each bar's volume is spread evenly
across its high-low range. Real exchange volume-at-price would be more precise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def profile(df: pd.DataFrame, bins: int = 60, value_area: float = 0.70) -> dict | None:
    if df.empty or df["volume"].sum() <= 0:
        return None
    lo, hi = float(df["low"].min()), float(df["high"].max())
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    vol = np.zeros(bins)
    for l, h, v in zip(df["low"].to_numpy(), df["high"].to_numpy(), df["volume"].to_numpy()):
        if v <= 0:
            continue
        a = max(0, int(np.searchsorted(edges, l, side="right")) - 1)
        b = min(bins - 1, int(np.searchsorted(edges, h, side="right")) - 1)
        vol[a:b + 1] += v / (b - a + 1)
    poc = int(vol.argmax())
    total, inside = vol.sum(), vol[poc]
    a = b = poc
    while inside < value_area * total and (a > 0 or b < bins - 1):
        up = vol[b + 1] if b < bins - 1 else -1
        dn = vol[a - 1] if a > 0 else -1
        if up >= dn:
            b += 1
            inside += up
        else:
            a -= 1
            inside += dn
    sm = pd.Series(vol).rolling(3, center=True, min_periods=1).mean().to_numpy()
    mean, sd = sm.mean(), sm.std()
    hvn = [float(mids[i]) for i in range(1, bins - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > mean + 0.5 * sd]
    lvn = [float(mids[i]) for i in range(1, bins - 1) if sm[i] <= sm[i - 1] and sm[i] <= sm[i + 1] and sm[i] < mean - 0.5 * sd]
    return {"poc": float(mids[poc]), "vah": float(edges[b + 1]), "val": float(edges[a]),
            "hvn": hvn, "lvn": lvn, "from": df.index[0], "to": df.index[-1]}


def position_vs_profile(price: float, p: dict | None) -> str | None:
    if not p:
        return None
    if price > p["vah"]:
        return "above value (acceptance above VAH needed for continuation)"
    if price < p["val"]:
        return "below value (acceptance below VAL needed for continuation)"
    return "inside value area (rotational; expect mean reversion toward POC)"


def session_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Per-session VWAP with 1σ/2σ volume-weighted bands. df: intraday bars."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = pd.Series(df.index.date, index=df.index)
    v = df["volume"]
    cv = v.groupby(day).cumsum()
    vwap = (tp * v).groupby(day).cumsum() / cv.replace(0, np.nan)
    var = ((tp ** 2) * v).groupby(day).cumsum() / cv.replace(0, np.nan) - vwap ** 2
    sd = np.sqrt(var.clip(lower=0))
    return pd.DataFrame({"vwap": vwap, "sd": sd})


def anchored_vwap(df: pd.DataFrame, anchor_pos: int) -> float | None:
    seg = df.iloc[anchor_pos:]
    if seg.empty or seg["volume"].sum() <= 0:
        return None
    tp = (seg["high"] + seg["low"] + seg["close"]) / 3
    return float((tp * seg["volume"]).sum() / seg["volume"].sum())


def vwap_read(intraday: pd.DataFrame) -> dict | None:
    """Latest session: price vs VWAP, σ deviation, reclaim/rejection events, volume on crosses."""
    if intraday.empty or intraday["volume"].sum() <= 0:
        return None
    d = intraday.index[-1].date()
    s = intraday[intraday.index.date == d]
    if len(s) < 3 or s["volume"].sum() <= 0:
        return None
    vw = session_vwap(s)
    price = float(s["close"].iloc[-1])
    v, sd = float(vw["vwap"].iloc[-1]), float(vw["sd"].iloc[-1])
    above = (s["close"] > vw["vwap"]).astype(int)
    crosses = above.diff().fillna(0)
    avg_vol = float(s["volume"].mean())
    last_cross = None
    if (crosses != 0).any():
        t = crosses[crosses != 0].index[-1]
        last_cross = {"type": "reclaim" if crosses[t] > 0 else "rejection/loss",
                      "time": t, "vol_ratio": float(s.loc[t, "volume"] / avg_vol) if avg_vol else None}
    # retest: touched VWAP in last 3 bars and closed on the same side as now
    tail = s.tail(3)
    touched = ((tail["low"] <= vw["vwap"].tail(3)) & (tail["high"] >= vw["vwap"].tail(3))).any()
    return {"session": d, "price": price, "vwap": v, "dev_sd": (price - v) / sd if sd > 0 else 0.0,
            "side": "above" if price > v else "below", "crosses": int((crosses != 0).sum()),
            "last_cross": last_cross, "retest_recent": bool(touched),
            "pct_bars_above": float(above.mean() * 100)}


def volume_behaviour(daily: pd.DataFrame, n: int = 20) -> dict | None:
    """Up-day vs down-day volume, and today's volume vs average."""
    d = daily.tail(n + 1)
    if len(d) < n or d["volume"].sum() <= 0:
        return None
    r = d["close"].diff()
    up_v = d.loc[r > 0, "volume"].mean()
    dn_v = d.loc[r < 0, "volume"].mean()
    avg = d["volume"].iloc[:-1].mean()
    return {"up_down_vol_ratio": float(up_v / dn_v) if dn_v and dn_v > 0 else None,
            "last_vs_avg": float(d["volume"].iloc[-1] / avg) if avg else None}


def clv_pressure(df: pd.DataFrame, n: int = 20) -> float | None:
    """Close-location-value x volume, summed / total volume over n bars. -1..1.
    A bar-shape proxy only. It is NOT order flow (no bid/ask, no aggressor side)."""
    d = df.tail(n)
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    clv = ((d["close"] - d["low"]) - (d["high"] - d["close"])) / rng
    if d["volume"].sum() <= 0:
        return None
    return float((clv.fillna(0) * d["volume"]).sum() / d["volume"].sum())


def order_flow_proxy(fut5: pd.DataFrame | None) -> dict | None:
    """Close-location x volume on futures 5m bars: last session, its last 30 min (6 bars), last 3 sessions. -1..1 each.
    A bar-shape PROXY for buying/selling pressure; real order flow (aggressor side, depth) is not available."""
    if fut5 is None or fut5.empty or fut5["volume"].sum() <= 0:
        return None
    days = sorted(set(fut5.index.date))
    s = fut5[fut5.index.date == days[-1]]
    s3 = fut5[pd.Index(fut5.index.date).isin(days[-3:])]
    if len(s) < 6:
        return None
    return {"session": days[-1], "contract": fut5.attrs.get("contract"), "session_clv": clv_pressure(s, len(s)),
            "last30m_clv": clv_pressure(s, 6), "three_session_clv": clv_pressure(s3, len(s3))}
