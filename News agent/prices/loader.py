"""Daily OHLCV via yfinance, cached in SQLite.

We store yfinance's raw OHLC plus Adj Close. Returns in the backtest use OHLC scaled by
(adj_close / close) for that day, so splits/dividends don't create fake jumps.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import date, timedelta

import pandas as pd

from store import db

log = logging.getLogger(__name__)


def yf_ticker(symbol: str, suffix: str) -> str:
    return symbol if symbol.startswith("^") or symbol.endswith("=X") else f"{symbol}{suffix}"


def download(symbol: str, start: date, end: date, suffix: str = ".NS") -> pd.DataFrame:
    import yfinance as yf
    t = yf_ticker(symbol, suffix)
    df = yf.download(t, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                     auto_adjust=False, actions=False, progress=False, threads=False)
    if df is None or df.empty:
        log.warning("yfinance returned no rows for %s", t)
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):   # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                            "Adj Close": "adj_close", "Volume": "volume"})
    df = df[["open", "high", "low", "close", "adj_close", "volume"]].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def load(conn: sqlite3.Connection, symbol: str, start: date, end: date, suffix: str = ".NS") -> int:
    df = download(symbol, start, end, suffix)
    if df.empty:
        return 0
    n = db.upsert_prices(conn, symbol, df)
    log.info("prices %s: %d rows %s..%s", symbol, n, df.index[0].date(), df.index[-1].date())
    return n


def adjusted(df: pd.DataFrame) -> pd.DataFrame:
    """Scale OHLC by adj_close/close so all columns are on the adjusted basis."""
    out = df.copy()
    f = (out["adj_close"] / out["close"]).fillna(1.0)
    for c in ("open", "high", "low", "close"):
        out[c] = out[c] * f
    return out
