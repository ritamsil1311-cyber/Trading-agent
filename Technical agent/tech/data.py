"""Market data: multi-timeframe OHLCV from yfinance, with timestamps and freshness checks.

yfinance limits: 60m history ~730 days, 15m/5m ~60 days. NSE intraday from Yahoo can be delayed,
and index volume (^NSEI etc.) is often zero, which disables volume-based analysis for indices.
"""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parent.parent

# our timeframe -> (yfinance interval, period)
FETCH = {"1mo": ("1mo", "max"), "1wk": ("1wk", "10y"), "1d": ("1d", "10y"),
         "1h": ("60m", "730d"), "15m": ("15m", "60d"), "5m": ("5m", "60d")}
TIMEFRAMES = ["1mo", "1wk", "1d", "4h", "1h", "15m", "5m"]


@dataclass
class Instrument:
    name: str            # what the user typed, upper-case
    yf: str              # yfinance ticker
    kind: str            # index | stock
    nse: str             # NSE symbol for derivatives
    lot: int | None = None
    industry: str | None = None
    company: str | None = None


@dataclass
class MarketData:
    inst: Instrument
    bars: dict[str, pd.DataFrame] = field(default_factory=dict)
    fetched_at: datetime | None = None
    notes: list[str] = field(default_factory=list)
    futures_5m: pd.DataFrame | None = None     # index only: front-month futures 5m bars (volume in contracts, oi)

    def last_ts(self, tf: str) -> datetime | None:
        df = self.bars.get(tf)
        return None if df is None or df.empty else df.index[-1].to_pydatetime()

    def has_volume(self, tf: str) -> bool:
        df = self.bars.get(tf)
        return df is not None and not df.empty and float(df["volume"].tail(50).sum()) > 0


def resolve(symbol: str, cfg: dict) -> Instrument:
    s = symbol.upper().replace(".NS", "")
    aliases = {"NIFTY50": "NIFTY", "NIFTY 50": "NIFTY", "BANK NIFTY": "BANKNIFTY", "NIFTYBANK": "BANKNIFTY",
               "FINNIFTY": "FINNIFTY", "NIFTYFIN": "FINNIFTY", "NIFTY FINANCIAL SERVICES": "FINNIFTY"}
    s = aliases.get(s, s)
    if s in cfg["instruments"]:
        i = cfg["instruments"][s]
        return Instrument(s, i["yf"], i["kind"], i["nse"], i.get("lot"), "Index", s)
    ind = comp = None
    p = ROOT / "symbols" / "nifty50.csv"
    if p.exists():
        for row in csv.DictReader(p.open()):
            if row["Symbol"].strip().upper() == s:
                ind, comp = row["Industry"].strip(), row["Company Name"].strip()
    return Instrument(s, f"{s}.NS", "stock", s, None, ind, comp)


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)
    df.index = idx
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch(ticker: str, tf: str) -> pd.DataFrame:
    """Intraday (1h/15m/5m) from Upstox when a valid token is configured, else yfinance. Daily and longer
    bars always come from yfinance (long, split-adjusted history). df.attrs["source"] says which was used."""
    if tf in ("1h", "15m", "5m"):
        from tech import upstox
        if upstox.use("intraday_bars"):
            try:
                up = upstox.candles(ticker, tf)
            except Exception as e:  # never let the optional source break analysis
                log.warning("Upstox %s %s failed: %s", ticker, tf, e)
                up = None
            if up is not None and not up.empty:
                df = _norm(up)
                df.attrs["source"] = "upstox"
                return df
    import yfinance as yf
    interval, period = FETCH[tf]
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True, actions=False)
    except Exception as e:  # network / Yahoo errors: report, don't crash
        log.warning("yfinance %s %s failed: %s", ticker, tf, e)
        return _norm(None)
    df = _norm(df)
    df.attrs["source"] = "yfinance"
    return df


def to_4h(h1: pd.DataFrame, session_open: str = "09:15") -> pd.DataFrame:
    """Session-aligned 4h bars from 60m bars: 09:15-13:15 and 13:15-close."""
    if h1.empty:
        return h1
    hh, mm = map(int, session_open.split(":"))
    mins = (h1.index.hour * 60 + h1.index.minute) - (hh * 60 + mm)
    bucket = pd.Series((mins // 240).astype(int), index=h1.index)
    key = [h1.index.date, bucket.values]
    g = h1.groupby(key)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    first_ts = pd.Series(h1.index, index=h1.index).groupby(key).first()
    out.index = pd.DatetimeIndex(first_ts.array).tz_convert(IST)
    return out.sort_index()


def load(inst: Instrument, cfg: dict) -> MarketData:
    md = MarketData(inst, fetched_at=datetime.now(IST))
    for tf in ["1mo", "1wk", "1d", "1h", "15m", "5m"]:
        md.bars[tf] = fetch(inst.yf, tf)
        if md.bars[tf].empty:
            md.notes.append(f"{tf}: no data returned by yfinance for {inst.yf}")
    md.bars["4h"] = to_4h(md.bars["1h"], cfg["session"]["open"])
    futures_volume(md, cfg)
    return md


def futures_volume(md: MarketData, cfg: dict) -> None:
    """Index volume from its futures (tech/futvol.py). Replay swaps this for a no-op."""
    from tech import futvol
    futvol.apply(md, cfg, ROOT)


def market_status(now: datetime, cfg: dict) -> str:
    o = time.fromisoformat(cfg["session"]["open"])
    c = time.fromisoformat(cfg["session"]["close"])
    if now.weekday() >= 5:
        return "closed (weekend)"
    t = now.timetz().replace(tzinfo=None)
    if t < o:
        return "pre-open / closed"
    if t > c:
        return "closed (post-session)"
    return "open (exchange holidays not checked)"


def freshness(md: MarketData, cfg: dict) -> dict:
    """Age of the newest bar per timeframe and whether intraday data looks stale."""
    now = md.fetched_at or datetime.now(IST)
    status = market_status(now, cfg)
    out = {"now": now, "market": status, "per_tf": {}, "stale": False, "warnings": []}
    for tf in TIMEFRAMES:
        ts = md.last_ts(tf)
        out["per_tf"][tf] = ts
    last5 = md.last_ts("5m") or md.last_ts("15m")
    if last5 is None:
        out["warnings"].append("no intraday bars: intraday VWAP/volume profile/entry confirmation unavailable")
        out["stale"] = True
    elif status.startswith("open"):
        age = (now - last5).total_seconds() / 60
        if age > cfg["stale_after_minutes"]:
            out["stale"] = True
            out["warnings"].append(f"market open but newest intraday bar is {age:.0f} min old")
    else:
        out["warnings"].append(f"market {status}: prices are from the last session close, not live")
    return out


def last_session(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.index[-1].date()
    return df[df.index.date == d]


def last_n_sessions(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if df.empty:
        return df
    days = sorted(set(df.index.date))[-n:]
    return df[pd.Index(df.index.date).isin(days)]
