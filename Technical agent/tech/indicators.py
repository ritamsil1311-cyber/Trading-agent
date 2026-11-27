"""Standard indicators (Wilder smoothing where the original definition uses it)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder(-d.clip(upper=0), n)
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(up.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.DataFrame:
    m = ema(close, fast) - ema(close, slow)
    s = ema(m, sig)
    return pd.DataFrame({"macd": m, "signal": s, "hist": m - s})


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = wilder(true_range(df), n)
    pdi = 100 * wilder(pd.Series(plus_dm, index=df.index), n) / tr
    mdi = 100 * wilder(pd.Series(minus_dm, index=df.index), n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pd.DataFrame({"adx": wilder(dx, n), "pdi": pdi, "mdi": mdi})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    up, lo = mid + k * sd, mid - k * sd
    return pd.DataFrame({"mid": mid, "upper": up, "lower": lo,
                         "pct_b": (close - lo) / (up - lo), "bandwidth": (up - lo) / mid})


def percentile_rank(s: pd.Series, window: int = 252) -> float | None:
    """Where the latest value sits in its trailing window, 0-100."""
    w = s.dropna().tail(window)
    if len(w) < 20:
        return None
    return float((w < w.iloc[-1]).mean() * 100)


def divergence(close: pd.Series, osc: pd.Series, swing_highs: list, swing_lows: list) -> str | None:
    """Regular divergence on the last two confirmed swings. swings: list of (position, price)."""
    if len(swing_highs) >= 2:
        (p1, h1), (p2, h2) = swing_highs[-2], swing_highs[-1]
        if h2 > h1 and osc.iloc[p2] < osc.iloc[p1]:
            return "bearish (price higher high, oscillator lower high)"
    if len(swing_lows) >= 2:
        (p1, l1), (p2, l2) = swing_lows[-2], swing_lows[-1]
        if l2 < l1 and osc.iloc[p2] > osc.iloc[p1]:
            return "bullish (price lower low, oscillator higher low)"
    return None
