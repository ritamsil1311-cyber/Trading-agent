"""NSE session alignment.

Bins are anchored at 09:15 IST every day (TradingView/NSE convention), left-closed and labelled by bar START:
  5m  09:15, 09:20 ... 15:25          15m 09:15 ... 15:15
  1h  09:15, 10:15 ... 14:15, 15:15 (15:15-15:30 is a 15-minute bar)
  4h  09:15-13:15, 13:15-15:30
Any base frequency whose bins nest inside the target works (1m -> all, 5m -> 15m/1h/4h, 1h -> 4h).
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
OPEN_MIN = 9 * 60 + 15
CLOSE_MIN = 15 * 60 + 30
TF_MIN = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240}
OHLCV_AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum", "OI": "last"}


def to_ist(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive timestamps are taken to be IST wall-clock (all Indian vendor CSVs are)."""
    return idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)


def minute_of_day(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(idx.hour * 60 + idx.minute)


def normalise_labels(df: pd.DataFrame, label: str = "auto", step_min: int = 1) -> tuple[pd.DataFrame, dict]:
    """Re-index source bars to bar START and keep only 09:15 <= start < 15:30.

    label: 'start' | 'end' | 'auto'. 'auto' decides per day from the data: a print stamped 15:30 and none at 09:15
    means END-labelled (e.g. 09:16 = the 09:15-09:16 bar); one at 09:15 and none at 15:30 means START-labelled.
    Days with both/neither use the majority of decided days in this frame. Nothing is assumed silently: the counts
    are returned in `info`.
    """
    if df.empty:
        return df, {"rows_in": 0}
    df = df.copy()
    df.index = to_ist(pd.DatetimeIndex(df.index))
    df = df[~df.index.duplicated(keep="first")].sort_index()
    info = {"rows_in": int(len(df))}
    df.index, ci = shift_to_start(pd.DatetimeIndex(df.index), label, step_min)
    info.update(ci)
    df = df[~df.index.duplicated(keep="first")]
    df, si = session_filter(df)
    info.update(si)
    return df, info


def conventions(idx: pd.DatetimeIndex) -> tuple[pd.Series, dict]:
    """Per-day label convention from the timestamps present (see normalise_labels)."""
    u = pd.DatetimeIndex(idx.unique())
    mod, day = minute_of_day(u), u.normalize()
    g = pd.DataFrame({"d": day, "o": mod == OPEN_MIN, "c": mod == CLOSE_MIN}).groupby("d")[["o", "c"]].any()
    end, start = g["c"] & ~g["o"], g["o"] & ~g["c"]
    majority = "end" if end.sum() >= start.sum() else "start"
    conv = pd.Series(np.where(end, "end", np.where(start, "start", majority)), index=g.index)
    return conv, {"days_end_labelled": int(end.sum()), "days_start_labelled": int(start.sum()),
                  "days_ambiguous": int((~end & ~start).sum()), "ambiguous_resolved_as": majority}


def shift_to_start(idx: pd.DatetimeIndex, label: str, step_min: int = 1) -> tuple[pd.DatetimeIndex, dict]:
    idx = to_ist(idx)
    if label == "auto":
        conv, info = conventions(idx)
        shift = conv.reindex(idx.normalize()).to_numpy() == "end"
    elif label in ("start", "end"):
        shift, info = np.full(len(idx), label == "end"), {"convention": label}
    else:
        raise ValueError(f"label must be start|end|auto, got {label!r}")
    return idx - pd.to_timedelta(np.where(shift, step_min, 0), unit="min"), info


def session_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    info = {}
    m = minute_of_day(df.index)
    keep = (m >= OPEN_MIN) & (m < CLOSE_MIN)
    info["rows_outside_session_dropped"] = int((~keep).sum())        # pre-open 09:08 prints, post-close prints
    df = df[keep]
    first = pd.Series(minute_of_day(df.index), index=df.index.normalize()).groupby(level=0).min()
    info["days"] = int(len(first))
    info["days_first_bar_after_0920"] = int((first > OPEN_MIN + 5).sum())   # e.g. pre-2010 09:55 opens, late feeds
    return df, info


def bin_starts(idx: pd.DatetimeIndex, n_min: int) -> pd.DatetimeIndex:
    m = minute_of_day(idx) - OPEN_MIN
    if (m < 0).any() or (m >= CLOSE_MIN - OPEN_MIN).any():
        raise ValueError("bars outside 09:15-15:30: call normalise_labels first")
    return idx.normalize() + pd.to_timedelta(OPEN_MIN + (m // n_min) * n_min, unit="min")


def bar_end(starts: pd.DatetimeIndex, n_min: int) -> pd.DatetimeIndex:
    close = starts.normalize() + pd.Timedelta(minutes=CLOSE_MIN)
    end = starts + pd.Timedelta(minutes=n_min)
    return end.where(end <= close, close)


def check_base(idx: pd.DatetimeIndex, base_min: int, tf: str) -> None:
    n = TF_MIN[tf]
    if n % base_min:
        raise ValueError(f"{base_min}m bars cannot build {tf} with a 09:15 anchor")
    off = (minute_of_day(idx) - OPEN_MIN) % base_min
    if (off != 0).any():
        raise ValueError(f"bars are not on a {base_min}m grid anchored at 09:15")


def resample(df: pd.DataFrame, tf: str, base_min: int = 1, by: list[str] | None = None) -> pd.DataFrame:
    """OHLCV(+OI) resample to `tf` with 09:15-anchored bins. `by` groups (e.g. contract keys) are kept as columns.
    Adds Bar_End and Bars_In (number of base bars that were present)."""
    n = TF_MIN[tf]
    if df.empty:
        return df
    check_base(df.index, base_min, tf)
    agg = {c: a for c, a in OHLCV_AGG.items() if c in df.columns}
    work = df.copy()
    work.index.name = None
    work["Timestamp"] = bin_starts(df.index, n)
    keys = (by or []) + ["Timestamp"]
    g = work.groupby(keys, sort=True, observed=True)
    out = g.agg(agg)
    out["Bars_In"] = g.size()
    out = out.reset_index().set_index("Timestamp")
    out["Bar_End"] = bar_end(pd.DatetimeIndex(out.index), n)
    return out


def merge_prev_day(bars: pd.DataFrame, daily: pd.DataFrame, cols: list[str], prefix: str) -> pd.DataFrame:
    """Attach daily values from the most recent trading day STRICTLY BEFORE each bar's date (t-1 close).
    `daily` is indexed by date. Adds `{prefix}asof_date` so staleness (e.g. a missing day -> t-2) is visible."""
    left = pd.DataFrame({"_d": pd.DatetimeIndex(bars.index).tz_localize(None).normalize()})
    left["_pos"] = np.arange(len(left))
    right = daily[cols].copy()
    right.index = pd.DatetimeIndex(right.index).tz_localize(None).normalize() if pd.DatetimeIndex(right.index).tz is not None \
        else pd.DatetimeIndex(right.index).normalize()
    right = right[~right.index.duplicated(keep="last")].sort_index()
    right = right.rename(columns={c: prefix + c for c in cols})
    right[prefix + "asof_date"] = right.index
    right = right.reset_index(drop=True)
    right["_d"] = pd.DatetimeIndex(right[prefix + "asof_date"])
    m = pd.merge_asof(left.sort_values("_d"), right.sort_values("_d"), on="_d",
                      direction="backward", allow_exact_matches=False).sort_values("_pos")
    out = bars.copy()
    for c in [prefix + c for c in cols] + [prefix + "asof_date"]:
        out[c] = m[c].to_numpy()
    return out
