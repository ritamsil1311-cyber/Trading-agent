"""Deliverable 3: independent strategy families (long-only on cash equities; shorts need F&O and are not tested).

Every rule is fixed in advance and decided at bar t's CLOSE using bars <= t; entry is bar t+1's OPEN.
One position per ticker per variant at a time (no overlapping trades), so trades are closer to independent.

Families and their pre-registered CANONICAL variant (the one judged; the others are for sensitivity only):
  A trend      : EMA fast crosses above EMA slow while close > EMA200            canonical (20, 50)
  B breakout   : close > highest high of prior N bars, volume >= v x 20d avg     canonical N=55, v=1.5
  C retest     : within 10 bars of a breakout, low comes back to the level (+0.25 ATR), close holds above  N=20
  D pullback   : EMA20>EMA50, close>EMA50, ADX>20, +DI>-DI, close within k ATR of EMA20   canonical k=1.0
  E mean_rev   : RSI(2) < x while close > EMA200; exit on close > SMA5 or time  canonical x=10
  F momentum   : first bar of month, L-day return > 0, close within 5% of 252d high, 21d return > 0   L=126
  G rs_rotation: monthly portfolio of the top N by L-day return minus Nifty     canonical N=10, L=126  (research.py)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tech import indicators as ind


@dataclass
class Variant:
    family: str
    params: dict
    stop_atr: float
    r_mults: tuple = (1.0, 2.0, 3.0)
    horizon: int = 20
    exit_mode: str = "target"          # target (exit at T2) | mean (close > SMA5) | time (hold to horizon)
    canonical: bool = False

    @property
    def name(self) -> str:
        p = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.family}[{p};stop={self.stop_atr};H={self.horizon};{self.exit_mode}]"


def grid() -> list[Variant]:
    V = []
    for fs in [(20, 50), (10, 30), (50, 100)]:
        for s in (1.5, 2.0, 3.0):
            V.append(Variant("A_trend", {"fast": fs[0], "slow": fs[1]}, s, horizon=40, canonical=(fs == (20, 50) and s == 2.0)))
    for n in (20, 55, 100):
        for v in (1.0, 1.5):
            for s in (1.0, 1.5, 2.0):
                V.append(Variant("B_breakout", {"n": n, "vol": v}, s, canonical=(n == 55 and v == 1.5 and s == 1.5)))
    for n in (20, 55):
        for s in (1.0, 1.5, 2.0):
            V.append(Variant("C_retest", {"n": n}, s, canonical=(n == 20 and s == 1.5)))
    for k in (0.5, 1.0):
        for s in (1.0, 1.5, 2.0):
            V.append(Variant("D_pullback", {"k": k}, s, canonical=(k == 1.0 and s == 1.5)))
    for x in (5, 10, 20):
        for h in (5, 10):
            V.append(Variant("E_mean_rev", {"rsi2": x}, 3.0, horizon=h, exit_mode="mean", canonical=(x == 10 and h == 10)))
    for L in (63, 126, 252):
        for s in (2.0, 3.0):
            V.append(Variant("F_momentum", {"L": L}, s, horizon=21, exit_mode="time", canonical=(L == 126 and s == 2.0)))
    return V


def frame(df: pd.DataFrame) -> pd.DataFrame:
    """Fast point-in-time indicator frame used by all families."""
    c = df["close"]
    a = ind.atr(df)
    dx = ind.adx(df)
    bb = ind.bollinger(c)
    vol = df["volume"].astype(float)
    f = pd.DataFrame({
        "close": c, "open": df["open"], "high": df["high"], "low": df["low"], "atr": a,
        "ema10": ind.ema(c, 10), "ema20": ind.ema(c, 20), "ema30": ind.ema(c, 30), "ema50": ind.ema(c, 50),
        "ema100": ind.ema(c, 100), "ema200": ind.ema(c, 200), "sma5": ind.sma(c, 5), "sma20": ind.sma(c, 20),
        "rsi2": ind.rsi(c, 2), "rsi14": ind.rsi(c, 14), "adx": dx["adx"], "pdi": dx["pdi"], "mdi": dx["mdi"],
        "pct_b": bb["pct_b"], "z20": (c - c.rolling(20).mean()) / c.rolling(20).std(),
        "ext20": (c - ind.ema(c, 20)) / a,
        "rel_vol": vol / vol.rolling(20).mean().replace(0, np.nan),
        "hi252": df["high"].rolling(252).max(),
        "ret21": c.pct_change(21), "ret63": c.pct_change(63), "ret126": c.pct_change(126), "ret252": c.pct_change(252),
        "atr_rank": (a / c).rolling(252, min_periods=60).rank(pct=True) * 100,
        "bw_rank": bb["bandwidth"].rolling(252, min_periods=60).rank(pct=True) * 100,
        "traded_value": (c * vol).rolling(20).median(),
    }, index=df.index)
    for n in (20, 55, 100):
        f[f"hh{n}"] = df["high"].shift(1).rolling(n).max()
    f["regime"] = regime_fast(f)
    f["month_start"] = pd.Series(df.index.month, index=df.index).diff().fillna(0).ne(0)
    return f


def regime_fast(f: pd.DataFrame) -> pd.Series:
    """Same rules as quant.regime/features.regime_series (variance-ratio rule omitted), using rolling ranks."""
    c = f["close"]
    hi20, lo20 = f["high"].shift(1).rolling(20).max(), f["low"].shift(1).rolling(20).min()
    cond = [(f["atr_rank"] >= 80) & ((c > hi20) | (c < lo20)),
            (f["adx"] >= 25) & (f["ema20"] > f["ema50"]) & (c > f["ema50"]) & (c > f["ema200"]) & (f["pdi"] > f["mdi"]),
            (f["adx"] >= 25) & (f["ema20"] < f["ema50"]) & (c < f["ema50"]) & (c < f["ema200"]) & (f["mdi"] > f["pdi"]),
            f["bw_rank"] <= 20, f["adx"] < 20]
    return pd.Series(np.select([x.fillna(False).to_numpy() for x in cond], [4, 1, 2, 5, 3], default=7), index=f.index)


def signals(f: pd.DataFrame, v: Variant) -> np.ndarray:
    """Boolean entry signal at each bar's close (no overlap handling here)."""
    c, p = f["close"], v.params
    if v.family == "A_trend":
        fast, slow = f[f"ema{p['fast']}"], f[f"ema{p['slow']}"]
        s = (fast > slow) & (fast.shift(1) <= slow.shift(1)) & (c > f["ema200"])
    elif v.family == "B_breakout":
        s = (c > f[f"hh{p['n']}"]) & (f["rel_vol"] >= p["vol"])
    elif v.family == "C_retest":
        lvl = f[f"hh{p['n']}"]
        brk = (c > lvl) & (f["rel_vol"] >= 1.2)
        s = pd.Series(False, index=f.index)
        b_idx = np.flatnonzero(brk.to_numpy())
        lo, cl, at = f["low"].to_numpy(), c.to_numpy(), f["atr"].to_numpy()
        lv = lvl.to_numpy()
        arr = np.zeros(len(f), dtype=bool)
        for i in b_idx:
            level = lv[i]
            for j in range(i + 2, min(i + 11, len(f))):
                if cl[j] < level - 0.5 * at[j]:
                    break                                   # failed breakout: no retest trade
                if lo[j] <= level + 0.25 * at[j] and cl[j] > level:
                    arr[j] = True
                    break
        return arr & f["atr"].notna().to_numpy()
    elif v.family == "D_pullback":
        s = ((f["ema20"] > f["ema50"]) & (c > f["ema50"]) & (f["adx"] > 20) & (f["pdi"] > f["mdi"])
             & ((c - f["ema20"]).abs() <= p["k"] * f["atr"]))
    elif v.family == "E_mean_rev":
        s = (f["rsi2"] < p["rsi2"]) & (c > f["ema200"])
    elif v.family == "F_momentum":
        s = f["month_start"] & (f[f"ret{p['L']}"] > 0) & (c >= 0.95 * f["hi252"]) & (f["ret21"] > 0)
    else:
        raise ValueError(v.family)
    return (s.fillna(False) & f["atr"].notna() & f["ema200"].notna()).to_numpy()


def simulate(f: pd.DataFrame, t: int, v: Variant, cost_pct: float) -> dict | None:
    """One long trade decided at close t, entered at open t+1. Same-bar stop+target => stop first.
    Path probabilities: t1/t2/t3 touched before the stop within the horizon. Exit (realised R):
      target mode: T2, stop, or time;  mean mode: close > SMA5 (exit next open), stop, or time;  time mode: stop or time."""
    n = len(f)
    if t + 1 + v.horizon > n:
        return None
    o, h, l, c = (f[x].to_numpy() for x in ("open", "high", "low", "close"))
    sma5 = f["sma5"].to_numpy()
    e = o[t + 1]
    risk = v.stop_atr * f["atr"].iloc[t]
    if not np.isfinite(risk) or risk <= 0:
        return None
    stop = e - risk
    tg = [e + m * risk for m in v.r_mults]
    seg = slice(t + 1, t + 1 + v.horizon)
    hh, ll, oo, cc = h[seg], l[seg], o[seg], c[seg]
    stop_hit = ll <= stop
    si = int(np.argmax(stop_hit)) if stop_hit.any() else v.horizon
    res = {}
    for k, tp in enumerate(tg, 1):
        th = hh >= tp
        ti = int(np.argmax(th)) if th.any() else v.horizon
        res[f"t{k}"] = bool(ti < v.horizon and ti < si)
        res[f"bars_t{k}"] = ti + 1 if res[f"t{k}"] else np.nan
    exit_i, exit_px, reason = v.horizon - 1, cc[-1], "expiry"
    if v.exit_mode == "target" and res["t2"]:
        ti = int(res["bars_t2"]) - 1
        exit_i, exit_px, reason = ti, max(oo[ti], tg[1]), "target"
    if v.exit_mode == "mean":
        for j in range(v.horizon - 1):
            if j >= si:
                break
            if cc[j] > sma5[t + 1 + j]:
                exit_i, exit_px, reason = j + 1, oo[j + 1], "signal"
                break
    if si < v.horizon and si <= exit_i:
        exit_i, exit_px, reason = si, min(oo[si], stop), "stop"
    fav = (hh[:exit_i + 1] - e).max() / risk
    adv = (e - ll[:exit_i + 1]).max() / risk
    r = (exit_px - e) / risk - cost_pct / 100 * e / risk
    res.update(entry=e, exit=exit_px, reason=reason, bars=exit_i + 1, mfe_r=fav, mae_r=adv, r=r,
               ret_pct=(exit_px / e - 1) * 100 - cost_pct, risk_pct=risk / e * 100, exit_pos=t + 1 + exit_i)
    return res


def run_variant(f: pd.DataFrame, v: Variant, cost_pct: float, ticker: str) -> list[dict]:
    sig = signals(f, v)
    out, t, n = [], 0, len(f)
    idx = np.flatnonzero(sig)
    busy_until = -1
    for t in idx:
        if t <= busy_until or t < 252:
            continue
        r = simulate(f, int(t), v, cost_pct)
        if r is None:
            continue
        r.update(ticker=ticker, pos=int(t), date=f.index[t], regime=int(f["regime"].iloc[t]),
                 family=v.family, variant=v.name, canonical=v.canonical)
        out.append(r)
        busy_until = r["exit_pos"]
    return out


# ---------------- bearish mirrors (P10.4): same rules flipped, never assumed to share the bullish edge ----------------

SHORT_FAMILIES = {"A_trend": "A_trend_short", "B_breakout": "B_breakdown_short", "C_retest": "C_retest_short",
                  "D_pullback": "D_pullback_short", "E_mean_rev": "E_mean_rev_short", "F_momentum": "F_momentum_short"}


def grid_short() -> list[Variant]:
    out = []
    for v in grid():
        out.append(Variant(SHORT_FAMILIES[v.family], dict(v.params), v.stop_atr, v.r_mults, v.horizon, v.exit_mode, v.canonical))
    return out


def frame_short_extras(f: pd.DataFrame) -> pd.DataFrame:
    for n in (20, 55, 100):
        if f"ll{n}" not in f:
            f[f"ll{n}"] = f["low"].shift(1).rolling(n).min()
    if "lo252" not in f:
        f["lo252"] = f["low"].rolling(252).min()
    return f


def signals_short(f: pd.DataFrame, v: Variant) -> np.ndarray:
    f = frame_short_extras(f)
    c, p = f["close"], v.params
    fam = v.family
    if fam == "A_trend_short":
        fast, slow = f[f"ema{p['fast']}"], f[f"ema{p['slow']}"]
        s = (fast < slow) & (fast.shift(1) >= slow.shift(1)) & (c < f["ema200"])
    elif fam == "B_breakdown_short":
        s = (c < f[f"ll{p['n']}"]) & (f["rel_vol"] >= p["vol"])
    elif fam == "C_retest_short":
        lvl = f[f"ll{p['n']}"]
        brk = (c < lvl) & (f["rel_vol"] >= 1.2)
        hi, cl, at = f["high"].to_numpy(), c.to_numpy(), f["atr"].to_numpy()
        lv = lvl.to_numpy()
        arr = np.zeros(len(f), dtype=bool)
        for i in np.flatnonzero(brk.to_numpy()):
            level = lv[i]
            for j in range(i + 2, min(i + 11, len(f))):
                if cl[j] > level + 0.5 * at[j]:
                    break
                if hi[j] >= level - 0.25 * at[j] and cl[j] < level:
                    arr[j] = True
                    break
        return arr & f["atr"].notna().to_numpy()
    elif fam == "D_pullback_short":
        s = ((f["ema20"] < f["ema50"]) & (c < f["ema50"]) & (f["adx"] > 20) & (f["mdi"] > f["pdi"])
             & ((c - f["ema20"]).abs() <= p["k"] * f["atr"]))
    elif fam == "E_mean_rev_short":
        s = (f["rsi2"] > 100 - p["rsi2"]) & (c < f["ema200"])
    elif fam == "F_momentum_short":
        s = f["month_start"] & (f[f"ret{p['L']}"] < 0) & (c <= 1.05 * f["lo252"]) & (f["ret21"] < 0)
    else:
        raise ValueError(fam)
    return (s.fillna(False) & f["atr"].notna() & f["ema200"].notna()).to_numpy()


def simulate_short(f: pd.DataFrame, t: int, v: Variant, cost_pct: float) -> dict | None:
    """Mirror of simulate(): short at open t+1, stop above, targets below; same-bar stop+target => stop first;
    mean mode exits on a close BELOW SMA5."""
    n = len(f)
    if t + 1 + v.horizon > n:
        return None
    o, h, l, c = (f[x].to_numpy() for x in ("open", "high", "low", "close"))
    sma5 = f["sma5"].to_numpy()
    e = o[t + 1]
    risk = v.stop_atr * f["atr"].iloc[t]
    if not np.isfinite(risk) or risk <= 0:
        return None
    stop = e + risk
    tg = [e - m * risk for m in v.r_mults]
    seg = slice(t + 1, t + 1 + v.horizon)
    hh, ll, oo, cc = h[seg], l[seg], o[seg], c[seg]
    stop_hit = hh >= stop
    si = int(np.argmax(stop_hit)) if stop_hit.any() else v.horizon
    res = {}
    for k, tp in enumerate(tg, 1):
        th = ll <= tp
        ti = int(np.argmax(th)) if th.any() else v.horizon
        res[f"t{k}"] = bool(ti < v.horizon and ti < si)
        res[f"bars_t{k}"] = ti + 1 if res[f"t{k}"] else np.nan
    exit_i, exit_px, reason = v.horizon - 1, cc[-1], "expiry"
    if v.exit_mode == "target" and res["t2"]:
        ti = int(res["bars_t2"]) - 1
        exit_i, exit_px, reason = ti, min(oo[ti], tg[1]), "target"
    if v.exit_mode == "mean":
        for j in range(v.horizon - 1):
            if j >= si:
                break
            if cc[j] < sma5[t + 1 + j]:
                exit_i, exit_px, reason = j + 1, oo[j + 1], "signal"
                break
    if si < v.horizon and si <= exit_i:
        exit_i, exit_px, reason = si, max(oo[si], stop), "stop"
    fav = (e - ll[:exit_i + 1]).max() / risk
    adv = (hh[:exit_i + 1] - e).max() / risk
    r = (e - exit_px) / risk - cost_pct / 100 * e / risk
    res.update(entry=e, exit=exit_px, reason=reason, bars=exit_i + 1, mfe_r=fav, mae_r=adv, r=r,
               ret_pct=(e / exit_px - 1) * 100 - cost_pct, risk_pct=risk / e * 100, exit_pos=t + 1 + exit_i)
    return res


def run_variant_short(f: pd.DataFrame, v: Variant, cost_pct: float, ticker: str) -> list[dict]:
    sig = signals_short(f, v)
    out, busy = [], -1
    for t in np.flatnonzero(sig):
        if t <= busy or t < 252:
            continue
        r = simulate_short(f, int(t), v, cost_pct)
        if r is None:
            continue
        r.update(ticker=ticker, pos=int(t), date=f.index[t], regime=int(f["regime"].iloc[t]),
                 family=v.family, variant=v.name, canonical=v.canonical)
        out.append(r)
        busy = r["exit_pos"]
    return out
