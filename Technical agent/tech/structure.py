"""Market structure and liquidity from price alone.

Everything here is a description of observable price behaviour. "Order block", "liquidity" and
"sweep" are pattern labels; they are NOT evidence of actual institutional orders.

No look-ahead: a swing at bar i needs k bars on each side, so it is only *known* at bar i+k
(`confirmed_at`). Callers replaying history must filter on confirmed_at.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tech import indicators as ind


@dataclass
class Swing:
    pos: int
    price: float
    kind: str            # high | low
    confirmed_at: int


@dataclass
class Structure:
    trend: str                       # up | down | range | unknown
    swings: list[Swing]
    last_event: dict | None          # {type: BOS|CHoCH, dir: bull|bear, level, pos, bars_ago}
    events: list[dict]
    supports: list[dict]             # sorted nearest first: {price, touches, kind}
    resistances: list[dict]
    equal_highs: list[float]
    equal_lows: list[float]
    sweep: dict | None
    fvgs: list[dict]
    order_blocks: list[dict]
    range_low: float | None
    range_high: float | None
    zone: str | None                 # premium | discount | equilibrium
    atr: float | None
    notes: list[str] = field(default_factory=list)


def swings(df: pd.DataFrame, k: int) -> list[Swing]:
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    out: list[Swing] = []
    n = len(df)
    for i in range(k, n - k):
        win_h, win_l = h[i - k:i + k + 1], l[i - k:i + k + 1]
        if h[i] == win_h.max() and (win_h == h[i]).sum() == 1:
            out.append(Swing(i, float(h[i]), "high", i + k))
        if l[i] == win_l.min() and (win_l == l[i]).sum() == 1:
            out.append(Swing(i, float(l[i]), "low", i + k))
    return out


def trend_from_swings(sw: list[Swing]) -> str:
    hs = [s for s in sw if s.kind == "high"][-2:]
    ls = [s for s in sw if s.kind == "low"][-2:]
    if len(hs) < 2 or len(ls) < 2:
        return "unknown"
    hh, hl = hs[1].price > hs[0].price, ls[1].price > ls[0].price
    lh, ll = hs[1].price < hs[0].price, ls[1].price < ls[0].price
    if hh and hl:
        return "up"
    if lh and ll:
        return "down"
    return "range"


def bos_events(df: pd.DataFrame, sw: list[Swing]) -> list[dict]:
    """Close beyond the most recent confirmed swing. Same direction as prior break = BOS, flip = CHoCH."""
    close = df["close"].to_numpy()
    events: list[dict] = []
    last_hi = last_lo = None
    broken_hi = broken_lo = None
    state = None
    by_confirm = sorted(sw, key=lambda s: s.confirmed_at)
    j = 0
    for t in range(len(df)):
        while j < len(by_confirm) and by_confirm[j].confirmed_at <= t:
            s = by_confirm[j]
            if s.kind == "high":
                last_hi = s
            else:
                last_lo = s
            j += 1
        if last_hi is not None and close[t] > last_hi.price and broken_hi is not last_hi:
            events.append({"type": "BOS" if state in (None, "bull") else "CHoCH", "dir": "bull",
                           "level": last_hi.price, "pos": t, "swing_pos": last_hi.pos})
            broken_hi, state = last_hi, "bull"
        if last_lo is not None and close[t] < last_lo.price and broken_lo is not last_lo:
            events.append({"type": "BOS" if state in (None, "bear") else "CHoCH", "dir": "bear",
                           "level": last_lo.price, "pos": t, "swing_pos": last_lo.pos})
            broken_lo, state = last_lo, "bear"
    for e in events:
        e["bars_ago"] = len(df) - 1 - e["pos"]
    return events


def levels(sw: list[Swing], atr: float, merge_atr: float, recent: int = 40) -> list[dict]:
    """Cluster the most recent swings; a cluster spans at most merge_atr*ATR from its first price."""
    pts = sorted(sw[-recent:], key=lambda s: s.price)
    clusters: list[list[Swing]] = []
    for s in pts:
        if clusters and s.price - clusters[-1][0].price <= merge_atr * atr:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    return [{"price": float(np.mean([s.price for s in c])), "touches": len(c),
             "last_pos": max(s.pos for s in c)} for c in clusters]


def equal_levels(sw: list[Swing], kind: str, atr: float, tol_atr: float, recent: int = 8) -> list[float]:
    pts = [s for s in sw if s.kind == kind][-recent:]
    out = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if abs(pts[i].price - pts[j].price) <= tol_atr * atr:
                out.append(round((pts[i].price + pts[j].price) / 2, 2))
    return sorted(set(out))


def last_sweep(df: pd.DataFrame, sw: list[Swing], lookback: int) -> dict | None:
    """Wick beyond a prior confirmed swing that closed back inside, within the last `lookback` bars."""
    n = len(df)
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    for t in range(n - 1, max(n - 1 - lookback, 0), -1):
        prior = [s for s in sw if s.confirmed_at < t]
        ph = [s for s in prior if s.kind == "high"][-3:]
        pl = [s for s in prior if s.kind == "low"][-3:]
        for s in ph:
            if h[t] > s.price and c[t] < s.price:
                return {"dir": "buy-side swept (bearish)", "side": "bear", "level": s.price, "bars_ago": n - 1 - t}
        for s in pl:
            if l[t] < s.price and c[t] > s.price:
                return {"dir": "sell-side swept (bullish)", "side": "bull", "level": s.price, "bars_ago": n - 1 - t}
    return None


def fair_value_gaps(df: pd.DataFrame, max_keep: int = 4, scan: int = 150) -> list[dict]:
    """3-candle gaps not yet filled by later price."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    out = []
    for i in range(max(2, n - scan), n):
        later = slice(i + 1, n)
        if l[i] > h[i - 2]:                      # bullish gap: [high 2 bars back, current low]
            lo, hi = h[i - 2], l[i]
            min_after = l[later].min() if i + 1 < n else np.inf
            if min_after > lo:                   # not fully filled; keep the unfilled part
                out.append({"dir": "bull", "low": float(lo), "high": float(min(hi, min_after)),
                            "pos": i, "bars_ago": n - 1 - i})
        if h[i] < l[i - 2]:                      # bearish gap: [current high, low 2 bars back]
            lo, hi = h[i], l[i - 2]
            max_after = h[later].max() if i + 1 < n else -np.inf
            if max_after < hi:
                out.append({"dir": "bear", "low": float(max(lo, max_after)), "high": float(hi),
                            "pos": i, "bars_ago": n - 1 - i})
    return out[-max_keep:]


def order_blocks(df: pd.DataFrame, events: list[dict], max_keep: int = 3) -> list[dict]:
    """Last opposite-colour candle before the impulse that produced a BOS/CHoCH, if price hasn't closed through it."""
    o, c, h, l = (df[x].to_numpy() for x in ("open", "close", "high", "low"))
    n = len(df)
    out = []
    for e in events[-12:]:
        start, end = e["swing_pos"], e["pos"]
        rng = range(end, max(start - 10, 0) - 1, -1)
        for t in rng:
            if e["dir"] == "bull" and c[t] < o[t]:
                ob = {"dir": "bull", "low": float(l[t]), "high": float(h[t]), "pos": t}
                if c[end:].min() >= ob["low"]:
                    out.append(ob)
                break
            if e["dir"] == "bear" and c[t] > o[t]:
                ob = {"dir": "bear", "low": float(l[t]), "high": float(h[t]), "pos": t}
                if c[end:].max() <= ob["high"]:
                    out.append(ob)
                break
    for ob in out:
        ob["bars_ago"] = n - 1 - ob["pos"]
    return out[-max_keep:]


def analyse(df: pd.DataFrame, k: int, merge_atr: float = 0.5, equal_atr: float = 0.15,
            sweep_lookback: int = 10) -> Structure:
    if len(df) < 4 * k + 15:
        return Structure("unknown", [], None, [], [], [], [], [], None, [], [], None, None, None, None,
                         [f"only {len(df)} bars"])
    a = float(ind.atr(df).iloc[-1])
    sw = swings(df, k)
    ev = bos_events(df, sw)
    price = float(df["close"].iloc[-1])
    lv = levels(sw, a, merge_atr)
    sup = sorted([x for x in lv if x["price"] < price], key=lambda x: price - x["price"])
    res = sorted([x for x in lv if x["price"] > price], key=lambda x: x["price"] - price)
    # dealing range: last confirmed swing high & low
    hs = [s for s in sw if s.kind == "high"]
    ls = [s for s in sw if s.kind == "low"]
    rh = max(hs[-1].price, price) if hs else None
    rl = min(ls[-1].price, price) if ls else None
    zone = None
    if rh is not None and rl is not None and rh > rl:
        f = (price - rl) / (rh - rl)
        zone = "premium" if f > 0.55 else "discount" if f < 0.45 else "equilibrium"
    return Structure(
        trend=trend_from_swings(sw), swings=sw, last_event=ev[-1] if ev else None, events=ev,
        supports=sup[:4], resistances=res[:4],
        equal_highs=[x for x in equal_levels(sw, "high", a, equal_atr) if x > price],
        equal_lows=[x for x in equal_levels(sw, "low", a, equal_atr) if x < price],
        sweep=last_sweep(df, sw, sweep_lookback), fvgs=fair_value_gaps(df), order_blocks=order_blocks(df, ev),
        range_low=rl, range_high=rh, zone=zone, atr=a)


def ma_trend(df: pd.DataFrame) -> str:
    """EMA20/EMA50 stack and slope; independent second opinion to swing structure."""
    if len(df) < 60:
        return "unknown"
    c = df["close"]
    e20, e50 = ind.ema(c, 20), ind.ema(c, 50)
    up = e20.iloc[-1] > e50.iloc[-1] and c.iloc[-1] > e50.iloc[-1] and e20.iloc[-1] > e20.iloc[-5]
    dn = e20.iloc[-1] < e50.iloc[-1] and c.iloc[-1] < e50.iloc[-1] and e20.iloc[-1] < e20.iloc[-5]
    return "up" if up else "down" if dn else "range"
