"""yfinance: daily cross-check/fallback and recent intraday.

Yahoo intraday limits: 5m ~60 days, 1h ~730 days (bars are START-labelled, 09:15-anchored for NSE). Each fetch is
MERGED into data/ingest/intraday/yf_<name>_<interval>.parquet, so running the fetch regularly accumulates history
past those windows. Index volume on Yahoo is usually 0.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pandas as pd

from .session import IST

log = logging.getLogger(__name__)
PERIOD = {"5m": "60d", "15m": "60d", "1h": "730d", "1d": "max"}


def _dl(ticker: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = yf.download(ticker, period=PERIOD[interval], interval="60m" if interval == "1h" else interval,
                         auto_adjust=False, progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)[["Open", "High", "Low", "Close", "Volume"]]
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)
    return df.dropna(subset=["Close"])


def daily(ticker: str) -> pd.DataFrame:
    df = _dl(ticker, "1d")
    if not df.empty:
        df.index = df.index.tz_localize(None).normalize()
    return df


def intraday(name: str, ticker: str, interval: str, store: Path) -> tuple[pd.DataFrame, dict]:
    store.mkdir(parents=True, exist_ok=True)
    f = store / f"yf_{name}_{interval}.parquet"
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    fetched_at = pd.Timestamp.now(tz=IST)
    new = _dl(ticker, interval)
    if not new.empty:                       # a bar still forming at fetch time is never stored
        step = pd.Timedelta(minutes={"5m": 5, "15m": 15, "1h": 60}[interval])
        close = new.index.normalize() + pd.Timedelta(hours=15, minutes=30)
        end = (new.index + step).where(new.index + step <= close, close)
        new = new[end <= fetched_at - pd.Timedelta(minutes=5)]      # 5-min margin for Yahoo feed delay
    both = pd.concat([old, new]) if not old.empty else new
    if not both.empty:
        both = both[~both.index.duplicated(keep="last")].sort_index()
        both.to_parquet(f)
    info = {"file": str(f), "rows": len(both), "new_rows": len(new),
            "from": str(both.index.min()) if len(both) else None, "to": str(both.index.max()) if len(both) else None}
    return both, info
