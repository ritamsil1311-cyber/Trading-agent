"""Point-in-time daily features: row t uses bars <= t only.

Intraday history is only ~60 days on Yahoo, so historical matching runs on DAILY features.
Session VWAP and volume profile therefore use daily proxies:
  vwap_dev = (close - 20-day rolling VWAP) / ATR
  vp_pos   = (close - 60-day volume-weighted POC) / ATR
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tech import indicators as ind
from tech import structure as st

FEATURES = ["trend", "structure", "rsi", "macd", "adx", "di", "atr_pct", "atr_pctile", "rel_vol", "vp_pos",
            "vwap_dev", "rs", "regime", "hv", "dist_sup", "dist_res", "z20", "ret5", "ret20", "bb_pctile"]
REGIME_IDS = [1, 2, 3, 4, 5, 6, 7]


def past_pctile(s: pd.Series, window: int = 252) -> pd.Series:
    """Percentile of today's value within the trailing window (today included, no future)."""
    return s.rolling(window, min_periods=60).apply(lambda w: (w[:-1] < w[-1]).mean() * 100, raw=True)


def rolling_poc(df: pd.DataFrame, window: int = 60, bins: int = 30) -> pd.Series:
    tp = ((df["high"] + df["low"] + df["close"]) / 3).to_numpy()
    v = df["volume"].to_numpy()
    out = np.full(len(df), np.nan)
    for t in range(window - 1, len(df)):
        p, w = tp[t - window + 1:t + 1], v[t - window + 1:t + 1]
        if w.sum() <= 0:
            continue
        h, e = np.histogram(p, bins=bins, weights=w)
        i = int(h.argmax())
        out[t] = (e[i] + e[i + 1]) / 2
    return pd.Series(out, index=df.index)


def structure_series(df: pd.DataFrame, k: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Swing trend (+1/-1/0) and distance to nearest confirmed swing low below / high above, per bar."""
    sw = sorted(st.swings(df, k), key=lambda s: s.confirmed_at)
    n, c = len(df), df["close"].to_numpy()
    trend, sup, res = np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)
    known: list = []
    j = 0
    for t in range(n):
        while j < len(sw) and sw[j].confirmed_at <= t:
            known.append(sw[j])
            j += 1
        if not known:
            continue
        tr = st.trend_from_swings(known[-8:])
        trend[t] = 1 if tr == "up" else -1 if tr == "down" else 0
        recent = known[-40:]
        lows = [s.price for s in recent if s.kind == "low" and s.price < c[t]]
        highs = [s.price for s in recent if s.kind == "high" and s.price > c[t]]
        if lows:
            sup[t] = c[t] - max(lows)
        if highs:
            res[t] = min(highs) - c[t]
    return trend, sup, res


def regime_series(df: pd.DataFrame, atr_p: pd.Series, bw_p: pd.Series, cfg: dict) -> pd.Series:
    """Vectorised copy of quant.regime() (without the earnings-event rule)."""
    rc = cfg["regime"]
    c = df["close"]
    e20, e50, e200 = ind.ema(c, 20), ind.ema(c, 50), ind.ema(c, 200)
    dx = ind.adx(df)
    hi20 = df["high"].shift(1).rolling(20).max()
    lo20 = df["low"].shift(1).rolling(20).min()
    lr = np.log(c).diff()
    vr = (np.log(c).diff(5).rolling(250, min_periods=60).var() / (5 * lr.rolling(250, min_periods=60).var()))
    r = pd.Series(7, index=df.index)
    cond = [
        (atr_p >= rc["expansion_atr_pct"]) & ((c > hi20) | (c < lo20)),
        (dx["adx"] >= rc["adx_trend"]) & (e20 > e50) & (c > e50) & (c > e200) & (dx["pdi"] > dx["mdi"]),
        (dx["adx"] >= rc["adx_trend"]) & (e20 < e50) & (c < e50) & (c < e200) & (dx["mdi"] > dx["pdi"]),
        bw_p <= rc["compression_bw_pct"],
        (dx["adx"] < rc["adx_chop"]) & (vr < 0.85),
        dx["adx"] < rc["adx_chop"],
    ]
    vals = [4, 1, 2, 5, 6, 3]
    out = np.select([x.fillna(False).to_numpy() for x in cond], vals, default=7)
    return pd.Series(out, index=df.index)


def build(df: pd.DataFrame, bench: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    c = df["close"]
    a = ind.atr(df)
    e20, e50 = ind.ema(c, 20), ind.ema(c, 50)
    m = ind.macd(c)
    dx = ind.adx(df)
    bb = ind.bollinger(c)
    vol = df["volume"].astype(float)
    has_vol = vol.tail(250).sum() > 0
    trend_s, sup, res = structure_series(df, cfg["structure"]["swing_k"]["1d"])
    atr_p = past_pctile(a / c)
    bw_p = past_pctile(bb["bandwidth"])
    tp = (df["high"] + df["low"] + c) / 3
    if has_vol:
        vwap20 = (tp * vol).rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)
        poc = rolling_poc(df)
        rel_vol = vol / vol.rolling(20).mean().replace(0, np.nan)
    else:
        vwap20 = poc = pd.Series(np.nan, index=df.index)
        rel_vol = pd.Series(np.nan, index=df.index)
    rs = pd.Series(np.nan, index=df.index)
    if bench is not None and not bench.empty:
        b = bench["close"].reindex(df.index).ffill()
        rs = (c / c.shift(63) - b / b.shift(63)) * 100
    f = pd.DataFrame({
        "trend": np.where((e20 > e50) & (c > e50), 1, np.where((e20 < e50) & (c < e50), -1, 0)),
        "structure": trend_s,
        "rsi": ind.rsi(c),
        "macd": m["hist"] / a,
        "adx": dx["adx"],
        "di": dx["pdi"] - dx["mdi"],
        "atr_pct": a / c * 100,
        "atr_pctile": atr_p,
        "rel_vol": rel_vol,
        "vp_pos": (c - poc) / a,
        "vwap_dev": (c - vwap20) / a,
        "rs": rs,
        "regime": regime_series(df, atr_p, bw_p, cfg),
        "hv": c.pct_change().rolling(20).std() * np.sqrt(252) * 100,
        "dist_sup": (pd.Series(sup, index=df.index) / a).clip(upper=10),
        "dist_res": (pd.Series(res, index=df.index) / a).clip(upper=10),
        "z20": (c - c.rolling(20).mean()) / c.rolling(20).std(),
        "ret5": c.pct_change(5) * 100,
        "ret20": c.pct_change(20) * 100,
        "bb_pctile": bw_p,
    }, index=df.index)
    f["atr"] = a
    f["close"] = c
    f["pos"] = np.arange(len(df))
    # neutral fills where a feature can't exist (no volume / no benchmark / no swing on one side)
    f["rel_vol"] = f["rel_vol"].fillna(1.0)
    f[["vp_pos", "vwap_dev", "rs"]] = f[["vp_pos", "vwap_dev", "rs"]].fillna(0.0)
    f[["dist_sup", "dist_res"]] = f[["dist_sup", "dist_res"]].fillna(10.0)
    return f.iloc[260:]                       # warm-up for EMA200 / percentiles
