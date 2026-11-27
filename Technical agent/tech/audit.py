"""Deliverables 1-2: historical data audit and survivorship-bias assessment.

Checks per ticker: duplicates, NaNs, OHLC consistency, zero volume, stale prices, sessions missing vs the
Nifty calendar, extra sessions, extreme unexplained moves, split-date continuity (adjusted series should
not jump on a split day), timestamp alignment. Plus a point-in-time leakage spot check on features and a
cross-source check against the News agent's independently stored prices.

Survivorship: free sources don't give historical index membership. We measure the bias directly:
equal-weight buy-and-hold of TODAY's members vs the actual index over the same window. The index includes
names that later left it; today's members are, by construction, the ones that survived and grew.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from tech import features as feat

log = logging.getLogger(__name__)


def ticker_checks(t: str, df: pd.DataFrame, cal: pd.DatetimeIndex, splits: pd.Series | None) -> dict:
    out = {"ticker": t, "bars": len(df)}
    if df.empty:
        out["error"] = "no data"
        return out
    idx = df.index
    out["first"], out["last"] = idx[0].date(), idx[-1].date()
    out["dup_dates"] = int(idx.normalize().duplicated().sum())
    out["nan_rows"] = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    bad = (df["high"] < df[["open", "close"]].max(axis=1) - 1e-6) | (df["low"] > df[["open", "close"]].min(axis=1) + 1e-6) | (df["low"] <= 0)
    out["ohlc_violations"] = int(bad.sum())
    out["zero_volume"] = int((df["volume"] <= 0).sum())
    same = (df["close"].diff() == 0).astype(int)
    runs = same.groupby((same == 0).cumsum()).sum()
    out["stale_runs_5d"] = int((runs >= 5).sum())
    d = pd.DatetimeIndex(idx.normalize())
    c = cal[(cal >= d[0]) & (cal <= d[-1])]
    out["missing_sessions"] = int(len(c.difference(d)))
    out["extra_sessions"] = int(len(d.difference(cal)))
    r = df["close"].pct_change()
    out["moves_gt_20pct"] = int((r.abs() > 0.20).sum())
    out["worst_day_pct"] = float(r.min() * 100) if len(r.dropna()) else None
    out["times_not_midnight"] = int((idx.hour != 0).sum() + (idx.minute != 0).sum())
    if splits is not None and len(splits):
        jumps = []
        for sd, ratio in splits.items():
            sd = pd.Timestamp(sd).tz_convert(idx.tz).normalize() if pd.Timestamp(sd).tzinfo else pd.Timestamp(sd).tz_localize(idx.tz)
            if sd in d:
                i = d.get_loc(sd)
                if i > 0:
                    jumps.append(abs(df["close"].iloc[i] / df["close"].iloc[i - 1] - 1))
        out["splits"] = len(splits)
        out["split_day_max_move_pct"] = float(max(jumps) * 100) if jumps else None
    return out


def splits_for(tickers: list[str], root: Path) -> dict[str, pd.Series]:
    """Split history from Yahoo (cached). Used only to check that the ADJUSTED series has no split-day jump."""
    cdir = root / "data" / "cache" / "actions"
    cdir.mkdir(parents=True, exist_ok=True)
    out = {}
    import yfinance as yf
    for t in tickers:
        f = cdir / f"{t.replace('^', '_')}.pkl"
        if f.exists():
            out[t] = pd.read_pickle(f)
            continue
        try:
            s = yf.Ticker(t).splits
        except Exception:
            s = pd.Series(dtype=float)
        s.to_pickle(f)
        out[t] = s
    return out


def leakage_spot_check(bars: dict[str, pd.DataFrame], cfg: dict, n_tickers: int = 3, seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    keys = [k for k in bars if len(bars[k]) > 900]
    picks = list(rng.choice(keys, size=min(n_tickers, len(keys)), replace=False))
    worst, checks = 0.0, 0
    for t in picks:
        df = bars[t].tail(1300)
        full = feat.build(df, None, cfg)
        for cut in rng.integers(700, len(df) - 5, size=2):
            part = feat.build(df.iloc[: cut + 1], None, cfg)
            a = full.loc[df.index[cut], feat.FEATURES].to_numpy(float)
            b = part.iloc[-1][feat.FEATURES].to_numpy(float)
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
            checks += 1
    return {"tickers": picks, "checks": checks, "max_abs_diff": worst, "pass": worst < 1e-8}


def cross_source(bars: dict[str, pd.DataFrame], news_db: Path) -> dict | None:
    """Compare against prices the News agent stored (raw OHLC + adj_close from a separate download)."""
    if not news_db.exists():
        return None
    with sqlite3.connect(f"file:{news_db}?mode=ro", uri=True) as c:
        try:
            p = pd.read_sql_query("SELECT symbol, date, close, adj_close FROM prices", c)
        except Exception:
            return None
    if p.empty:
        return None
    diffs = []
    for sym, g in p.groupby("symbol"):
        t = f"{sym}.NS" if not sym.startswith("^") else sym
        if t not in bars:
            continue
        ours = bars[t]["close"].copy()
        ours.index = ours.index.strftime("%Y-%m-%d")
        g = g.set_index("date")
        j = g.join(ours.rename("ours"), how="inner")
        if len(j) < 20:
            continue
        # our series is fully adjusted; compare relative daily returns (level differs by the adjustment factor)
        r1, r2 = j["adj_close"].pct_change(), j["ours"].pct_change()
        diffs.append({"symbol": sym, "days": len(j), "ret_mae_bp": float((r1 - r2).abs().mean() * 1e4),
                      "ret_max_bp": float((r1 - r2).abs().max() * 1e4)})
    return {"symbols": len(diffs), "rows": diffs} if diffs else None


def survivorship(bars: dict[str, pd.DataFrame], index_df: pd.DataFrame, members: list[str], years: list[int]) -> list[dict]:
    """Equal-weight buy & hold of today's members (only those with full history) vs the index."""
    out = []
    end = index_df.index[-1]
    for y in years:
        start = end - pd.DateOffset(years=y)
        idx = index_df[index_df.index >= start]["close"]
        if len(idx) < 50:
            continue
        rets, full, late = [], 0, 0
        for t in members:
            df = bars.get(t)
            if df is None or df.empty:
                continue
            if df.index[0] > start + pd.Timedelta(days=10):
                late += 1                       # listed / data starts later: excluded (another bias)
                continue
            s = df[df.index >= start]["close"]
            rets.append(s.iloc[-1] / s.iloc[0] - 1)
            full += 1
        if not rets:
            continue
        ew = float(np.mean(rets))
        ix = float(idx.iloc[-1] / idx.iloc[0] - 1)
        cagr = lambda x: (1 + x) ** (1 / y) - 1
        out.append({"years": y, "members_used": full, "excluded_late_listing": late,
                    "ew_members_total_pct": ew * 100, "index_total_pct": ix * 100,
                    "ew_cagr_pct": cagr(ew) * 100, "index_cagr_pct": cagr(ix) * 100,
                    "bias_cagr_pp": (cagr(ew) - cagr(ix)) * 100,
                    "median_member_total_pct": float(np.median(rets)) * 100})
    return out


def run(bars: dict[str, pd.DataFrame], cfg: dict, root: Path, with_splits: bool = True) -> dict:
    cal = pd.DatetimeIndex(bars["^NSEI"].index.normalize()) if "^NSEI" in bars else None
    tick = [t for t in bars if not t.startswith("^")]
    sp = splits_for(tick, root) if with_splits else {}
    rows = [ticker_checks(t, bars[t], cal, sp.get(t)) for t in tick]
    df = pd.DataFrame(rows)
    summary = {
        "tickers": len(df), "total_bars": int(df["bars"].sum()),
        "with_dup_dates": int((df["dup_dates"] > 0).sum()), "with_nan_rows": int((df["nan_rows"] > 0).sum()),
        "with_ohlc_violations": int((df["ohlc_violations"] > 0).sum()), "ohlc_violation_rows": int(df["ohlc_violations"].sum()),
        "with_zero_volume_days": int((df["zero_volume"] > 0).sum()), "zero_volume_days": int(df["zero_volume"].sum()),
        "with_stale_runs": int((df["stale_runs_5d"] > 0).sum()),
        "missing_sessions_total": int(df["missing_sessions"].sum()),
        "tickers_missing_gt5_sessions": int((df["missing_sessions"] > 5).sum()),
        "extra_sessions_total": int(df["extra_sessions"].sum()),
        "with_moves_gt20pct": int((df["moves_gt_20pct"] > 0).sum()), "moves_gt20pct_total": int(df["moves_gt_20pct"].sum()),
        "timestamp_misaligned_rows": int(df["times_not_midnight"].sum()),
        "short_history_lt_5y": int((df["bars"] < 1200).sum()),
    }
    if "splits" in df:
        s = df.dropna(subset=["split_day_max_move_pct"])
        summary["tickers_with_splits_in_window"] = int(len(s))
        summary["split_days_moving_gt_15pct"] = int((s["split_day_max_move_pct"] > 15).sum())
    return {"summary": summary, "rows": df}
