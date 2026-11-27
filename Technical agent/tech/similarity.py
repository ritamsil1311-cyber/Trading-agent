"""Module 1: find historical setups similar to today's.

Rules that keep it honest:
- Candidates must have resolved before the query date: decision date + max_hold bars < query date.
- Scaling (median/IQR) is fitted on the candidate set only (all in the past).
- Analogs from the same instrument closer than min_spacing bars count as one episode (the nearest is kept).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tech import features as feat

SIM_COLS = ["trend", "structure", "rsi", "macd", "adx", "atr_pct", "rel_vol", "vp_pos", "vwap_dev", "rs",
            "regime", "hv", "dist_sup", "dist_res"]


@dataclass
class Pool:
    bars: dict[str, pd.DataFrame]          # ticker -> daily OHLCV
    feats: dict[str, pd.DataFrame]         # ticker -> features (index = date)

    def table(self) -> pd.DataFrame:
        parts = []
        for t, f in self.feats.items():
            x = f.copy()
            x["ticker"] = t
            x["date"] = x.index
            parts.append(x.reset_index(drop=True))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def build_pool(bars: dict[str, pd.DataFrame], bench: pd.DataFrame | None, cfg: dict) -> Pool:
    feats = {t: feat.build(df, None if t == "^NSEI" else bench, cfg) for t, df in bars.items()}
    return Pool(bars, {t: f for t, f in feats.items() if len(f) > 50})


def _weights(cfg: dict) -> np.ndarray:
    w = cfg["similarity"]["weights"]
    mapping = {"trend": "trend", "structure": "structure", "rsi": "rsi", "macd": "macd", "adx": "adx",
               "atr_pct": "atr_pct", "rel_vol": "rel_vol", "vp_pos": "vp_pos", "vwap_dev": "vwap_dev", "rs": "rs",
               "regime": "regime", "hv": "hv", "dist_sup": "dist_sup", "dist_res": "dist_res"}
    return np.array([w[mapping[c]] for c in SIM_COLS], dtype=float)


def find(table: pd.DataFrame, query: pd.Series, query_date: pd.Timestamp, side: int, cfg: dict,
         k: int | None = None, cutoff_bars_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Nearest analogs to `query`. `cutoff_bars_date`: latest decision date allowed (resolved before query)."""
    sc = cfg["similarity"]
    k = k or sc["k"]
    cand = table[table["date"] <= cutoff_bars_date] if cutoff_bars_date is not None else table[table["date"] < query_date]
    cand = cand.dropna(subset=SIM_COLS)
    if cand.empty:
        return cand
    # direction filter: analog's EMA trend must not oppose the proposed side
    same = cand[(np.sign(cand["trend"]) == np.sign(side)) | (cand["trend"] == 0)] if side else cand
    if len(same) >= 5 * k:
        cand = same
    X = cand[[c for c in SIM_COLS if c != "regime"]].to_numpy(dtype=float)
    q = query[[c for c in SIM_COLS if c != "regime"]].to_numpy(dtype=float)
    med = np.median(X, axis=0)
    iqr = np.subtract(*np.percentile(X, [75, 25], axis=0))
    iqr[iqr == 0] = 1.0
    w = _weights(cfg)
    w_num = np.delete(w, SIM_COLS.index("regime"))
    d2 = (((X - q) / iqr) ** 2 * w_num).sum(axis=1)
    d2 += w[SIM_COLS.index("regime")] * (cand["regime"].to_numpy() != query["regime"]).astype(float)
    cand = cand.assign(dist=np.sqrt(d2)).sort_values("dist")
    chosen, last_pos = [], {}
    for idx, r in cand.iterrows():
        prev = last_pos.get(r["ticker"], [])
        if any(abs(r["pos"] - p) < sc["min_spacing_bars"] for p in prev):
            continue
        chosen.append(idx)
        last_pos.setdefault(r["ticker"], []).append(r["pos"])
        if len(chosen) >= k:
            break
    return cand.loc[chosen]


def resolved_cutoff(dates: pd.DatetimeIndex, horizon: int) -> pd.Timestamp:
    """Latest decision date whose horizon window ended before the last bar (today)."""
    return dates[-(horizon + 2)] if len(dates) > horizon + 2 else dates[0]
