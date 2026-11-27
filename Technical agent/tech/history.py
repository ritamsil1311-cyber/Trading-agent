"""Pooled daily history for analog search and ML, cached on disk (pickle) to avoid re-downloading.

Survivorship bias: the pool is TODAY's Nifty 50 list, so names that left the index are missing.
Every report that uses the pool says so.
"""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import pandas as pd

from tech import data

log = logging.getLogger(__name__)
INDEX_POOL = ["^NSEI", "^NSEBANK", "NIFTY_FIN_SERVICE.NS"]


def pool_tickers(inst: data.Instrument, cfg: dict, root: Path) -> list[str]:
    if cfg["history"]["pool"] == "self":
        return [inst.yf]
    if inst.kind == "index":
        return list(dict.fromkeys([inst.yf] + INDEX_POOL))
    syms = []
    p = root / "symbols" / "nifty50.csv"
    if p.exists():
        syms = [f"{r['Symbol'].strip()}.NS" for r in csv.DictReader(p.open())]
    return list(dict.fromkeys([inst.yf] + syms))


def daily(ticker: str, cfg: dict, root: Path, fetch=None) -> pd.DataFrame:
    """Daily bars from cache if fresh, else download. `fetch` is injectable for tests."""
    d = root / cfg["history"]["cache_dir"]
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{ticker.replace('^', '_')}.pkl"
    if f.exists() and (time.time() - f.stat().st_mtime) / 3600 < cfg["history"]["cache_max_age_hours"]:
        return pd.read_pickle(f)
    df = (fetch or data.fetch)(ticker, "1d")
    if not df.empty:
        df.to_pickle(f)
    elif f.exists():                      # download failed: fall back to stale cache, flagged by caller via dates
        log.warning("using stale cache for %s", ticker)
        return pd.read_pickle(f)
    return df


def load_pool(tickers: list[str], cfg: dict, root: Path, fetch=None) -> dict[str, pd.DataFrame]:
    years = cfg["history"]["years"]
    out = {}
    for t in tickers:
        df = daily(t, cfg, root, fetch)
        if len(df) >= 300:
            out[t] = df[df.index >= df.index[-1] - pd.DateOffset(years=years)]
    return out
