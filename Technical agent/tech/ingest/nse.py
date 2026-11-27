"""NSE official free data: index & India VIX daily (nselib) and F&O bhavcopy (NSE archives).

nselib.index_data silently TRUNCATES long ranges (a 2-year request returned 140 rows), so requests are chunked and
each chunk's returned span is checked. The F&O bhavcopy is read straight from NSE's public archive in both formats:
  legacy  .../content/historical/DERIVATIVES/{YYYY}/{MON}/fo{DD}{MON}{YYYY}bhav.csv.zip   (until July 2024)
  UDiFF   .../content/fo/BhavCopy_NSE_FO_0_0_0_{YYYYMMDD}_F_0000.csv.zip                 (from July 2024)
the other format is tried if the expected one is missing. Units are kept as NSE publishes them:
Volume = contracts, OI = shares. Legacy files have no underlying price (IV then uses the official index close).
"""
from __future__ import annotations

import io
import logging
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/130 Safari/537.36", "Accept": "*/*", "Referer": "https://www.nseindia.com/"}
LEGACY = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{y}/{mon}/fo{d}{mon}{y}bhav.csv.zip"
UDIFF = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
UDIFF_FROM = date(2024, 7, 8)
FO_COLS = ["Date", "Instrument", "Symbol", "Expiry", "Strike", "Option_Type", "Open", "High", "Low", "Close",
           "Settle", "Volume", "OI", "Chg_OI", "Underlying", "Format"]


# ----------------------------------------------------------------------------------------- index / VIX daily
def _chunks(start: date, end: date, days: int):
    s = start
    while s <= end:
        e = min(s + timedelta(days=days - 1), end)
        yield s, e
        s = e + timedelta(days=1)


def _nse_daily(fn, kw: dict, start: date, end: date, chunk_days: int, label: str) -> tuple[pd.DataFrame, list[str]]:
    frames, notes = [], []
    for s, e in _chunks(start, end, chunk_days):
        for attempt in range(3):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    x = fn(**kw, from_date=s.strftime("%d-%m-%Y"), to_date=e.strftime("%d-%m-%Y"))
                break
            except Exception as ex:  # network / NSE throttling
                x = None
                if attempt == 2:
                    notes.append(f"{label} {s}..{e}: fetch failed ({type(ex).__name__})")
                time.sleep(1.5 * (attempt + 1))
        if x is None or len(x) == 0:
            continue
        x = x.copy()
        x["Date"] = pd.to_datetime(x["TIMESTAMP"], format="%d-%b-%Y", errors="coerce")
        lo, hi = x["Date"].min().date(), x["Date"].max().date()
        if (lo - s).days > 6 or (e - hi).days > 6:        # NSE holidays are never a whole week
            notes.append(f"{label} {s}..{e}: returned only {lo}..{hi} ({len(x)} rows) - possible truncation")
        frames.append(x)
        time.sleep(0.3)
    if not frames:
        return pd.DataFrame(), notes + [f"{label}: no data"]
    df = pd.concat(frames).dropna(subset=["Date"]).drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    return df, notes


def index_daily(index_name: str, start: date, end: date, chunk_days: int = 60) -> tuple[pd.DataFrame, list[str]]:
    from nselib import capital_market as cm
    raw, notes = _nse_daily(cm.index_data, {"index": index_name}, start, end, chunk_days, index_name)
    if raw.empty:
        return raw, notes
    out = pd.DataFrame({"Open": raw["OPEN_INDEX_VAL"], "High": raw["HIGH_INDEX_VAL"], "Low": raw["LOW_INDEX_VAL"],
                        "Close": raw["CLOSE_INDEX_VAL"], "Volume": raw.get("TRADED_QTY")}).apply(pd.to_numeric, errors="coerce")
    return out, notes


def vix_daily(start: date, end: date, chunk_days: int = 180) -> tuple[pd.DataFrame, list[str]]:
    from nselib import capital_market as cm
    raw, notes = _nse_daily(cm.india_vix_data, {}, start, end, chunk_days, "INDIA VIX")
    if raw.empty:
        return raw, notes
    out = pd.DataFrame({"Open": raw["OPEN_INDEX_VAL"], "High": raw["HIGH_INDEX_VAL"], "Low": raw["LOW_INDEX_VAL"],
                        "Close": raw["CLOSE_INDEX_VAL"]}).apply(pd.to_numeric, errors="coerce")
    return out, notes


# ----------------------------------------------------------------------------------------- F&O bhavcopy
def _url(d: date, fmt: str) -> str:
    if fmt == "legacy":
        mon = d.strftime("%b").upper()
        return LEGACY.format(y=d.year, mon=mon, d=d.strftime("%d"))
    return UDIFF.format(ymd=d.strftime("%Y%m%d"))


def _get(url: str, timeout: int = 30) -> bytes | None:
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200 and r.content[:2] == b"PK":
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1.0 * (attempt + 1))
    return None


def _legacy_date(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    out = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    two = out.isna()
    out[two] = pd.to_datetime(s[two], format="%d-%b-%y", errors="coerce")      # e.g. 31-May-12 (May 2012 files)
    return out


def parse_bhavcopy(raw_csv: bytes | str, symbols: tuple[str, ...]) -> pd.DataFrame:
    """Either format -> FO_COLS rows for index futures/options on `symbols`."""
    df = pd.read_csv(io.BytesIO(raw_csv) if isinstance(raw_csv, bytes) else io.StringIO(raw_csv), low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"OPTIONTYPE": "OPTION_TYP"})                       # Feb 2008 variant
    if "INSTRUMENT" in df.columns:                                            # legacy
        df = df[df["INSTRUMENT"].isin(["FUTIDX", "OPTIDX"]) & df["SYMBOL"].str.strip().isin(symbols)]
        out = pd.DataFrame({
            "Date": _legacy_date(df["TIMESTAMP"]),
            "Instrument": np.where(df["INSTRUMENT"] == "FUTIDX", "FUT", "OPT"),
            "Symbol": df["SYMBOL"].str.strip(),
            "Expiry": _legacy_date(df["EXPIRY_DT"]),
            "Strike": pd.to_numeric(df["STRIKE_PR"], errors="coerce"),
            "Option_Type": df["OPTION_TYP"].str.strip().where(df["INSTRUMENT"] == "OPTIDX"),
            "Open": df["OPEN"], "High": df["HIGH"], "Low": df["LOW"], "Close": df["CLOSE"], "Settle": df["SETTLE_PR"],
            "Volume": df["CONTRACTS"], "OI": df["OPEN_INT"], "Chg_OI": df["CHG_IN_OI"], "Underlying": np.nan,
            "Format": "legacy"})
    elif "TckrSymb" in df.columns:                                            # UDiFF
        df = df[df["FinInstrmTp"].isin(["IDF", "IDO"]) & df["TckrSymb"].str.strip().isin(symbols)]
        out = pd.DataFrame({
            "Date": pd.to_datetime(df["TradDt"]),
            "Instrument": np.where(df["FinInstrmTp"] == "IDF", "FUT", "OPT"),
            "Symbol": df["TckrSymb"].str.strip(),
            "Expiry": pd.to_datetime(df["XpryDt"]),
            "Strike": pd.to_numeric(df["StrkPric"], errors="coerce"),
            "Option_Type": df["OptnTp"].astype("string").str.strip().where(df["FinInstrmTp"] == "IDO"),
            "Open": df["OpnPric"], "High": df["HghPric"], "Low": df["LwPric"], "Close": df["ClsPric"],
            "Settle": df["SttlmPric"], "Volume": df["TtlTradgVol"], "OI": df["OpnIntrst"], "Chg_OI": df["ChngInOpnIntrst"],
            "Underlying": pd.to_numeric(df["UndrlygPric"], errors="coerce"), "Format": "udiff"})
    else:
        raise ValueError(f"unrecognised bhavcopy columns: {list(df.columns)[:8]}")
    out.loc[out["Instrument"] == "FUT", "Strike"] = np.nan
    for c in ("Open", "High", "Low", "Close", "Settle", "Volume", "OI", "Chg_OI"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out[FO_COLS].reset_index(drop=True)


def fetch_bhavcopy_day(d: date, cache: Path, symbols: tuple[str, ...]) -> tuple[date, str]:
    """Download + parse one day into cache/fo_YYYYMMDD.parquet. Returns (date, status)."""
    f = cache / f"fo_{d:%Y%m%d}.parquet"
    if f.exists():
        return d, "cached"
    order = ["udiff", "legacy"] if d >= UDIFF_FROM else ["legacy", "udiff"]
    for fmt in order:
        blob = _get(_url(d, fmt))
        if blob is None:
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
                rows = parse_bhavcopy(z.read(name), symbols)
        except Exception as e:                      # keep going; the day is reported, never silently skipped
            (cache / "errors").mkdir(exist_ok=True)
            (cache / "errors" / f"fo_{d:%Y%m%d}.{fmt}.zip").write_bytes(blob)
            return d, f"parse_error:{fmt}:{type(e).__name__}:{e}"[:200]
        rows.to_parquet(f, index=False)
        return d, f"ok:{fmt}:{len(rows)}"
    return d, "missing"


def fetch_bhavcopy(days: list[date], cache: Path, symbols: tuple[str, ...], workers: int = 4) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    status: dict[str, list] = {"ok": [], "cached": [], "missing": [], "parse_error": []}
    with ThreadPoolExecutor(workers) as ex:
        for i, (d, st) in enumerate(ex.map(lambda x: fetch_bhavcopy_day(x, cache, symbols), days)):
            k = st.split(":")[0]
            status[k].append(d if k != "parse_error" else (str(d), st))
            if i % 250 == 0:
                log.info("bhavcopy %s %s (%d/%d)", d, st, i + 1, len(days))
    return status


def load_bhavcopy(cache: Path, start: date | None = None, end: date | None = None) -> pd.DataFrame:
    files = sorted(cache.glob("fo_*.parquet"))
    if start or end:
        files = [f for f in files if (start is None or f.stem[3:] >= f"{start:%Y%m%d}") and (end is None or f.stem[3:] <= f"{end:%Y%m%d}")]
    if not files:
        return pd.DataFrame(columns=FO_COLS)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def derivs_daily(fo: pd.DataFrame, symbol: str = "NIFTY") -> pd.DataFrame:
    """Per trading day: front-month futures close/OI (nearest expiry >= date), PCR over all active strikes/expiries
    (OI > 0), near-expiry PCR, and the listed expiries (option + futures)."""
    x = fo[fo["Symbol"] == symbol]
    fut = x[(x["Instrument"] == "FUT") & (x["Expiry"] >= x["Date"])].sort_values(["Date", "Expiry"])
    front = fut.groupby("Date").first()
    opt = x[(x["Instrument"] == "OPT") & (x["OI"] > 0)]
    oi = opt.pivot_table(index="Date", columns="Option_Type", values="OI", aggfunc="sum")
    near_exp = opt.groupby("Date")["Expiry"].min()
    nr = opt[opt["Expiry"].to_numpy() == near_exp.reindex(opt["Date"]).to_numpy()]
    oin = nr.pivot_table(index="Date", columns="Option_Type", values="OI", aggfunc="sum")
    out = pd.DataFrame({"Futures_Close": front["Close"], "Futures_OI": front["OI"], "Futures_Expiry": front["Expiry"]})
    out["PCR"] = oi.get("PE") / oi.get("CE")
    out["PCR_near"] = oin.get("PE") / oin.get("CE")
    out["Near_Expiry"] = near_exp
    out["Opt_Expiries"] = x[x["Instrument"] == "OPT"].groupby("Date")["Expiry"].agg(lambda s: ",".join(sorted({f"{v:%Y-%m-%d}" for v in s})))
    out["Fut_Expiries"] = fut.groupby("Date")["Expiry"].agg(lambda s: ",".join(sorted({f"{v:%Y-%m-%d}" for v in s})))
    return out.sort_index()
