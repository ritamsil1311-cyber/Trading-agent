"""Expired NIFTY options CSVs -> one long schema:
  Timestamp(bar START, IST), Expiry, Strike, Option_Type, Open, High, Low, Close, Volume, OI, Source

Accepted inputs
  * Kaggle 2024 style: Date/Time, Strike, Expiry, Option_Type, Open, High, Low, Close, Volume, OI
  * Shoonya / broker exports: a trading-symbol column such as NIFTY25JAN24C21000 (ddMONyy + C/P + strike)
  * NSE symbols: monthly NIFTY19DEC10000CE, weekly NIFTY2411821000CE (YY + month code 1-9/O/N/D + DD)
  * aeron7 NSE_OPT_1MIN_* files: headerless `YYYYMMDD,HH:MM,O,H,L,C,Vol,OI`, contract only in the file name
A monthly symbol carries no day: its expiry is resolved from the expiry calendar passed in (bhavcopy futures
expiries, else the rule calendar). Rows whose contract cannot be resolved are rejected and counted, never guessed.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .intraday import _key, map_columns, timestamps
from .session import session_filter, shift_to_start

MONTHS = "JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"
MON_NUM = {m: i + 1 for i, m in enumerate(MONTHS.split("|"))}
WEEK_CODE = {**{str(i): i for i in range(1, 10)}, "O": 10, "N": 11, "D": 12}
RE_MONTHLY = re.compile(rf"^(?P<u>[A-Z&-]+?)(?P<yy>\d{{2}})(?P<mon>{MONTHS})(?P<k>\d+(?:\.\d+)?)(?P<t>CE|PE)$")
RE_WEEKLY = re.compile(r"^(?P<u>[A-Z&-]+?)(?P<yy>\d{2})(?P<m>[1-9OND])(?P<dd>\d{2})(?P<k>\d+(?:\.\d+)?)(?P<t>CE|PE)$")
RE_SHOONYA = re.compile(rf"^(?P<u>[A-Z&-]+?)(?P<dd>\d{{2}})(?P<mon>{MONTHS})(?P<yy>\d{{2}})(?P<t>[CP])(?P<k>\d+(?:\.\d+)?)$")
OPT_ALIASES = {
    "strike": {"strike", "strikeprice", "strkpric", "strikepr", "strike_price"},
    "expiry": {"expiry", "expirydate", "expdate", "xprydt", "expirydt", "expiry_date"},
    "type": {"optiontype", "optiontyp", "optntp", "cepe", "right", "type", "option_type"},
    "symbol": {"symbol", "ticker", "tradingsymbol", "tsym", "contract", "instrument", "name"},
}


def parse_contract(sym: str, monthly_expiry) -> dict | None:
    """-> {underlying, expiry(date), strike, type, kind} or None. `monthly_expiry(year, month)` -> date | None."""
    s = re.sub(r"\.(csv|txt)$", "", str(sym).strip().upper())
    m = RE_MONTHLY.match(s)
    if m:
        y, mo = 2000 + int(m["yy"]), MON_NUM[m["mon"]]
        exp = monthly_expiry(y, mo)
        return None if exp is None else {"underlying": m["u"], "expiry": exp, "strike": float(m["k"]), "type": m["t"], "kind": "monthly"}
    m = RE_SHOONYA.match(s)
    if m:
        try:
            exp = date(2000 + int(m["yy"]), MON_NUM[m["mon"]], int(m["dd"]))
        except ValueError:
            return None
        return {"underlying": m["u"], "expiry": exp, "strike": float(m["k"]), "type": m["t"] + "E", "kind": "dated"}
    m = RE_WEEKLY.match(s)
    if m:
        try:
            exp = date(2000 + int(m["yy"]), WEEK_CODE[m["m"]], int(m["dd"]))
        except ValueError:
            return None
        return {"underlying": m["u"], "expiry": exp, "strike": float(m["k"]), "type": m["t"], "kind": "weekly"}
    return None


def _opt_map(cols) -> dict:
    keys = {_key(c): c for c in cols}
    out = {}
    for std, al in OPT_ALIASES.items():
        for a in al:
            if _key(a) in keys:
                out[std] = keys[_key(a)]
                break
    return out


def _headerless(path: Path) -> bool:
    first = path.open().readline().split(",")
    return bool(first) and re.fullmatch(r"\d{8}", first[0].strip() or "") is not None


def load_option_file(path: Path, underlying: str, monthly_expiry, label: str = "auto",
                     source: str = "csv") -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    info = {"file": path.name, "rejected_rows": 0, "reason": None}
    if _headerless(path):                                    # aeron7 NSE_OPT_1MIN_*: contract in the file name
        df = pd.read_csv(path, header=None, dtype={0: str, 1: str})
        df = df.iloc[:, :8]
        df.columns = ["D", "T", "Open", "High", "Low", "Close", "Volume", "OI"][:df.shape[1]]
        c = parse_contract(path.stem, monthly_expiry)
        if c is None or c["underlying"] != underlying:
            info["reason"] = "contract not parseable / other underlying"
            return pd.DataFrame(), info
        ts = pd.to_datetime(df["D"] + " " + df["T"], format="%Y%m%d %H:%M", errors="coerce")
        df = df.assign(Expiry=pd.Timestamp(c["expiry"]), Strike=c["strike"], Option_Type=c["type"])
    else:
        df = pd.read_csv(path, low_memory=False)
        m, om = map_columns(df.columns), _opt_map(df.columns)
        ts = timestamps(df, m)
        for k, std in (("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close"), ("volume", "Volume"), ("oi", "OI")):
            df[std] = df[m[k]] if k in m else np.nan
        if {"strike", "expiry", "type"} <= om.keys():
            df["Strike"] = pd.to_numeric(df[om["strike"]], errors="coerce")
            df["Expiry"] = pd.to_datetime(df[om["expiry"]], errors="coerce", dayfirst=True)
            t = df[om["type"]].astype(str).str.strip().str.upper().replace({"CALL": "CE", "PUT": "PE", "C": "CE", "P": "PE"})
            df["Option_Type"] = t.where(t.isin(["CE", "PE"]))
            if "symbol" in om:
                df = df[df[om["symbol"]].astype(str).str.upper().str.startswith(underlying)]
        elif "symbol" in om:
            parsed = {s: parse_contract(s, monthly_expiry) for s in df[om["symbol"]].astype(str).unique()}
            cs = df[om["symbol"]].astype(str).map(parsed)
            ok = cs.map(lambda c: c is not None and c["underlying"] == underlying)
            info["rejected_rows"] += int((~ok).sum())
            df, cs, ts = df[ok], cs[ok], ts[ok]
            df["Expiry"] = pd.to_datetime(cs.map(lambda c: c["expiry"]))
            df["Strike"] = cs.map(lambda c: c["strike"]).astype(float)
            df["Option_Type"] = cs.map(lambda c: c["type"])
        else:
            raise ValueError(f"{path.name}: need Strike+Expiry+Option_Type columns or a contract symbol column; "
                             f"got {list(df.columns)}")
    out = df[["Expiry", "Strike", "Option_Type", "Open", "High", "Low", "Close", "Volume", "OI"]].copy()
    out.index = pd.DatetimeIndex(ts)
    bad = out.index.isna() | out["Expiry"].isna() | out["Strike"].isna() | out["Option_Type"].isna()
    info["rejected_rows"] += int(bad.sum())
    out = out[~bad]
    for c in ("Open", "High", "Low", "Close", "Volume", "OI"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    # label convention decided ONCE per file from all contracts' timestamps (illiquid strikes alone are ambiguous)
    out.index, li = shift_to_start(pd.DatetimeIndex(out.index), label, 1)
    out = out.reset_index(names="ts").drop_duplicates(["ts", "Expiry", "Strike", "Option_Type"]).set_index("ts")
    res, si = session_filter(out)
    res = res.sort_index()
    res["Source"] = source
    info.update(rows=len(res), contracts=int(res.groupby(["Expiry", "Strike", "Option_Type"]).ngroups), **li, **si)
    return res, info


def load_option_sources(paths: list[Path], underlying: str, monthly_expiry, label: str, source: str) -> tuple[pd.DataFrame, list]:
    frames, infos = [], []
    for p in paths:
        try:
            d, i = load_option_file(p, underlying, monthly_expiry, label, source)
        except (ValueError, pd.errors.ParserError) as e:
            d, i = pd.DataFrame(), {"file": Path(p).name, "error": str(e)}
        if len(d):
            frames.append(d)
        infos.append(i)
    return (pd.concat(frames) if frames else pd.DataFrame()), infos
