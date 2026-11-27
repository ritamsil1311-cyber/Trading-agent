"""Forward outcomes of a setup template from historical bars. Used ONLY as labels/targets,
never as features. Entry = next bar's open (decision at bar t's close, so no same-bar fill).

Conservative conventions: if a bar touches both stop and target, the stop counts first;
a gap through the stop fills at the open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def first_touch(df: pd.DataFrame, positions: np.ndarray, side: int, stop_atr: float, r_mults: list[float],
                horizon: int, atr: np.ndarray, cost_pct: float = 0.0) -> pd.DataFrame:
    """For each decision bar position t (in df), simulate entry at open[t+1].

    Returns per row: resolved, t1/t2/t3 hit before stop, stop_first, bars_t1/t2/t3, mfe_r, mae_r, r (exit at last
    target in r_mults[1] (T2), stop, or time exit at horizon close; net of round-trip cost)."""
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    n = len(df)
    positions = np.asarray(positions, dtype=int)
    ok = positions + horizon < n                        # bars t+1 .. t+horizon must exist
    rows = []
    for t, valid in zip(positions, ok):
        if not valid or np.isnan(atr[t]) or atr[t] <= 0:
            rows.append({"resolved": False})
            continue
        e = o[t + 1]
        risk = stop_atr * atr[t]
        stop = e - side * risk
        tg = [e + side * m * risk for m in r_mults]
        hh, ll, oo, cc = h[t + 1:t + 1 + horizon], l[t + 1:t + 1 + horizon], o[t + 1:t + 1 + horizon], c[t + 1:t + 1 + horizon]
        fav = (hh - e) if side > 0 else (e - ll)
        adv = (e - ll) if side > 0 else (hh - e)
        stop_hit = (ll <= stop) if side > 0 else (hh >= stop)
        si = int(np.argmax(stop_hit)) if stop_hit.any() else horizon
        res = {"resolved": True, "stop_first": False}
        for k, tp in enumerate(tg, 1):
            th = (hh >= tp) if side > 0 else (ll <= tp)
            ti = int(np.argmax(th)) if th.any() else horizon
            hit = ti < horizon and ti < si          # same bar => stop first
            res[f"t{k}"] = bool(hit)
            res[f"bars_t{k}"] = ti + 1 if hit else np.nan
        res["stop_first"] = bool(si < horizon and not res["t1"])
        end = min(si, horizon - 1)
        # management rule for R: exit at T2, else stop, else time
        t2i = res["bars_t2"] - 1 if res["t2"] else None
        if t2i is not None:
            exit_px = max(oo[int(t2i)], tg[1]) if side > 0 else min(oo[int(t2i)], tg[1])
            end = int(t2i)
        elif si < horizon:
            exit_px = min(oo[si], stop) if side > 0 else max(oo[si], stop)
        else:
            exit_px = cc[-1]
        res["mfe_r"] = float(fav[:end + 1].max() / risk)
        res["mae_r"] = float(adv[:end + 1].max() / risk)
        res["r"] = float(side * (exit_px - e) / risk - cost_pct / 100 * e / risk)
        res["bars_held"] = end + 1
        rows.append(res)
    out = pd.DataFrame(rows, index=positions)
    return out


def label_fixed(df: pd.DataFrame, side: np.ndarray, up_atr: float, dn_atr: float, horizon: int, atr: np.ndarray) -> np.ndarray:
    """Vectorised: 1 if price moves up_atr*ATR in `side` direction before dn_atr*ATR against, within horizon
    (from close[t]); NaN if unresolved (not enough future bars)."""
    h, l, c = (df[x].to_numpy(dtype=float) for x in ("high", "low", "close"))
    n = len(df)
    H = np.full((horizon, n), np.nan)
    L = np.full((horizon, n), np.nan)
    for j in range(1, horizon + 1):
        H[j - 1, :n - j] = h[j:]
        L[j - 1, :n - j] = l[j:]
    tgt_long = c + up_atr * atr
    stp_long = c - dn_atr * atr
    tgt_short = c - up_atr * atr
    stp_short = c + dn_atr * atr
    hit_t = np.where(side > 0, H >= tgt_long, L <= tgt_short)
    hit_s = np.where(side > 0, L <= stp_long, H >= stp_short)
    big = horizon + 1
    ti = np.where(hit_t.any(0), hit_t.argmax(0), big)
    si = np.where(hit_s.any(0), hit_s.argmax(0), big)
    y = ((ti < si) & (ti < big)).astype(float)
    y[n - horizon:] = np.nan
    return y
