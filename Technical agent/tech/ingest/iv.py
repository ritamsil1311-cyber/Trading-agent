"""Black-Scholes-Merton (continuous dividend yield) and implied volatility by scipy.optimize.brentq.

IV is returned in annualised PERCENT (NSE convention, same as the live chain). NaN means "not solvable", with the
reason available from iv_reason(): price at/below no-arbitrage lower bound, above upper bound, expired, bad input.
Time to expiry is measured to 15:30 IST on the expiry date, in calendar days / 365.
"""
from __future__ import annotations

from math import erf, exp, log, sqrt, isfinite

import numpy as np
import pandas as pd
from scipy.optimize import brentq

SQRT2 = sqrt(2.0)
SIG_LO, SIG_HI = 1e-4, 5.0


def _N(x: float) -> float:
    return 0.5 * (1.0 + erf(x / SQRT2))


def bs_price(S: float, K: float, T: float, r: float, q: float, sigma: float, cp: str) -> float:
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if cp == "CE" else max(0.0, K - S)
    st = sigma * sqrt(T)
    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / st
    d2 = d1 - st
    if cp == "CE":
        return S * exp(-q * T) * _N(d1) - K * exp(-r * T) * _N(d2)
    return K * exp(-r * T) * _N(-d2) - S * exp(-q * T) * _N(-d1)


def bounds(S: float, K: float, T: float, r: float, q: float, cp: str) -> tuple[float, float]:
    fs, fk = S * exp(-q * T), K * exp(-r * T)
    return (max(0.0, fs - fk), fs) if cp == "CE" else (max(0.0, fk - fs), fk)


def iv_reason(price, S, K, T, r, q, cp) -> str | None:
    vals = (price, S, K, T)
    if any(v is None or not isfinite(float(v)) for v in vals) or cp not in ("CE", "PE"):
        return "bad_input"
    if T <= 0:
        return "expired"
    if price <= 0 or S <= 0 or K <= 0:
        return "bad_input"
    lo, hi = bounds(S, K, T, r, q, cp)
    if price <= lo + 1e-9:
        return "below_intrinsic"
    if price >= hi:
        return "above_upper_bound"
    if bs_price(S, K, T, r, q, SIG_HI, cp) < price:
        return "iv_above_500pct"
    if bs_price(S, K, T, r, q, SIG_LO, cp) > price:
        return "iv_below_0.01pct"
    return None


def implied_vol(price, S, K, T, r, q, cp) -> float:
    if iv_reason(price, S, K, T, r, q, cp) is not None:
        return float("nan")
    f = lambda s: bs_price(S, K, T, r, q, s, cp) - price  # noqa: E731
    return 100.0 * brentq(f, SIG_LO, SIG_HI, xtol=1e-7, maxiter=200)


def years_to_expiry(ts_end: pd.Series, expiry: pd.Series) -> np.ndarray:
    """ts_end: tz-aware IST timestamps (bar close); expiry: dates. Expiry instant = 15:30 IST on the expiry date."""
    exp_ts = pd.to_datetime(expiry).dt.tz_localize(None).dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    t = pd.to_datetime(ts_end)
    t = t.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None) if t.dt.tz is not None else t
    return ((exp_ts - t).dt.total_seconds() / (365.0 * 86400)).to_numpy()


def iv_frame(price, spot, strike, T, cp, r: float, q: float) -> tuple[np.ndarray, list]:
    """Vectorised driver (row loop over brentq). Returns (iv_pct, reasons)."""
    P, S, K, TT, C = (np.asarray(x, dtype=object if i == 4 else float) for i, x in enumerate((price, spot, strike, T, cp)))
    out = np.full(len(P), np.nan)
    why: list = [None] * len(P)
    for i in range(len(P)):
        rsn = iv_reason(P[i], S[i], K[i], TT[i], r, q, C[i])
        if rsn is None:
            p, s, k, t, c = float(P[i]), float(S[i]), float(K[i]), float(TT[i]), C[i]
            out[i] = 100.0 * brentq(lambda v: bs_price(s, k, t, r, q, v, c) - p, SIG_LO, SIG_HI, xtol=1e-7, maxiter=200)
        why[i] = rsn
    return out, why
