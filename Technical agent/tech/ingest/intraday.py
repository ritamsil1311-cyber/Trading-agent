"""Free 1-minute archives.

aeron7/nifty-banknifty-intraday-data (MIT, ~3 GB, 2007 - Feb 2023): files are `SYMBOL.txt` rows of
  SYMBOL,YYYYMMDD,HH:MM,Open,High,Low,Close[,Volume,OI]
spread over inconsistent layouts (Upto_2011/<SYM>/, YYYY/MON/, YYYY/MON/DDMON/DDMON/, ...) and some duplicate
`SYMBOL[Conflict].txt` files. Bars are END-labelled (09:16 ... 15:30 = 375 bars) with a 09:08 pre-open print and
post-close prints; session.normalise_labels(label='auto') detects this per day. `_F1` = front-month future (OI in
shares; matches the bhavcopy front-month OI). Only the needed files are fetched (git sparse checkout).

Generic loader (Zenodo / Kaggle / any 1-min CSV): column names are matched case-insensitively; when it cannot find
a timestamp and OHLC it raises instead of guessing.
"""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .session import normalise_labels

log = logging.getLogger(__name__)
REPO = "https://github.com/aeron7/nifty-banknifty-intraday-data.git"


def sparse_fetch(repo_dir: Path, symbols: list[str], with_options: bool = False) -> str:
    """Clone without blobs, then check out only `symbols` (+ their [Conflict] copies, + NIFTY option CSVs)."""
    repo_dir = Path(repo_dir)
    if not (repo_dir / ".git").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", REPO, str(repo_dir)], check=True)
    pats = []
    for s in symbols:
        pats += [f"{s}.txt", f"{s}\\[Conflict\\].txt"]
    if with_options:
        pats += ["**/NSE_OPT_1MIN_*/NIFTY[0-9]*.csv"]
    subprocess.run(["git", "-C", str(repo_dir), "sparse-checkout", "init", "--no-cone"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "sparse-checkout", "set", "--no-cone", *pats], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "checkout", "-q", "main"], check=True)
    return subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _read_txt(f: Path) -> pd.DataFrame:
    df = pd.read_csv(f, header=None, dtype={1: str, 2: str}, on_bad_lines="skip", engine="c")
    n = df.shape[1]
    names = ["Symbol", "D", "T", "Open", "High", "Low", "Close", "Volume", "OI"][:n]
    if n < 7:
        return pd.DataFrame()
    df.columns = names + [f"x{i}" for i in range(n - len(names))]
    ts = pd.to_datetime(df["D"].str.strip() + " " + df["T"].str.strip(), format="%Y%m%d %H:%M", errors="coerce")
    df = df.assign(ts=ts).dropna(subset=["ts"]).set_index("ts")
    for c in ("Volume", "OI"):
        if c not in df.columns:
            df[c] = np.nan
    return df[["Symbol", "Open", "High", "Low", "Close", "Volume", "OI"]]


def load_aeron7(repo_dir: Path, symbol: str) -> tuple[pd.DataFrame, dict]:
    """All files named SYMBOL.txt / SYMBOL[Conflict].txt anywhere in the repo -> START-labelled 1-min bars."""
    repo_dir = Path(repo_dir)
    files = [p for p in repo_dir.rglob("*.txt") if p.name in (f"{symbol}.txt", f"{symbol}[Conflict].txt")]
    frames = []
    for f in files:
        d = _read_txt(f)
        if d.empty:
            continue
        d["_prio"] = 1 if "[Conflict]" in f.name else 0
        frames.append(d)
    if not frames:
        return pd.DataFrame(), {"symbol": symbol, "files": 0}
    df = pd.concat(frames)
    df = df.sort_values("_prio", kind="stable")
    dup = df.index.duplicated(keep=False)
    mism = 0
    if dup.any():
        g = df[dup].groupby(level=0)["Close"].nunique()
        mism = int((g > 1).sum())
    df = df[~df.index.duplicated(keep="first")].sort_index()
    sym_other = int((df["Symbol"].astype(str).str.strip() != symbol).sum())
    out, info = normalise_labels(df.drop(columns=["_prio", "Symbol"]), "auto", 1)
    info.update(symbol=symbol, files=len(files), conflict_files=sum("[Conflict]" in f.name for f in files),
                duplicate_minutes_with_different_close=mism, rows_with_other_symbol_field=sym_other,
                first=str(out.index.min()) if len(out) else None, last=str(out.index.max()) if len(out) else None)
    return out, info


def _key(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


ALIASES = {
    "datetime": {"datetime", "timestamp", "date_time", "datetimeist", "time_stamp"},
    "date": {"date", "tradedate", "trddate"},
    "time": {"time", "tradetime"},
    "open": {"open", "o", "openprice", "opnpric"}, "high": {"high", "h", "highprice", "hghpric"},
    "low": {"low", "l", "lowprice", "lwpric"}, "close": {"close", "c", "closeprice", "ltp", "clspric"},
    "volume": {"volume", "vol", "v", "tradedqty", "ttltradgvol"},
    "oi": {"oi", "openinterest", "openint", "opnintrst"},
}


def map_columns(cols) -> dict:
    keys = {_key(c): c for c in cols}
    found = {}
    for std, al in ALIASES.items():
        for a in al:
            if _key(a) in keys:
                found[std] = keys[_key(a)]
                break
    return found


def timestamps(df: pd.DataFrame, m: dict) -> pd.Series:
    if "datetime" in m:
        return pd.to_datetime(df[m["datetime"]], errors="coerce", dayfirst=False)
    if "date" in m and "time" in m:
        return pd.to_datetime(df[m["date"]].astype(str).str.strip() + " " + df[m["time"]].astype(str).str.strip(),
                              errors="coerce")
    raise ValueError("no timestamp column (need Datetime/Timestamp, or Date + Time)")


def load_generic_1m(path: Path, label: str = "auto", tz_naive_is_ist: bool = True) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, low_memory=False)
    m = map_columns(df.columns)
    miss = [k for k in ("open", "high", "low", "close") if k not in m]
    if miss:
        raise ValueError(f"{path.name}: cannot find columns {miss} in {list(df.columns)}")
    ts = timestamps(df, m)
    out = pd.DataFrame({"Open": df[m["open"]], "High": df[m["high"]], "Low": df[m["low"]], "Close": df[m["close"]],
                        "Volume": df[m["volume"]] if "volume" in m else np.nan,
                        "OI": df[m["oi"]] if "oi" in m else np.nan}).apply(pd.to_numeric, errors="coerce")
    out.index = pd.DatetimeIndex(ts)
    bad = int(out.index.isna().sum())
    out = out[out.index.notna()]
    if not tz_naive_is_ist and out.index.tz is None:
        raise ValueError(f"{path.name}: naive timestamps and tz_naive_is_ist=False")
    res, info = normalise_labels(out, label, 1)
    info.update(file=str(path), unparseable_timestamps=bad, columns=m)
    return res, info
