"""Upstox API: READ-ONLY market data (option chains with live bid/ask, intraday candles, LTP).

Nothing here places, modifies or cancels orders, and nothing reads the account; those Upstox APIs need a
registered static IP and are out of scope (README: no broker/execution code).

Credentials: UPSTOX_ACCESS_TOKEN in the environment, Technical agent/.env or Trader/.env. An "extended"
token (Upstox developer apps -> Generate) is read-only and valid ~1 year; a normal token expires daily ~03:30 IST.
Every caller falls back to the free sources (NSE chain, yfinance) when Upstox is disabled, the token is
missing/expired/rejected, or a call returns nothing.

Units are converted to match the NSE chain the rest of the code was built on:
  OI, change in OI and volume -> CONTRACTS (Upstox reports shares; divided by the contract lot size).
  IV is % (Upstox's own IV calc, which can differ slightly from NSE's). Bid/ask quantities stay in shares.
"""
from __future__ import annotations

import base64
import gzip
import json
import logging
import os
import threading
import time as _time
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import yaml

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parent.parent
BASE = "https://api.upstox.com"
MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
NSE_FMT = "%d-%b-%Y"

# our names / yfinance tickers -> Upstox index instrument keys
INDEX_KEYS = {"NIFTY": "NSE_INDEX|Nifty 50", "BANKNIFTY": "NSE_INDEX|Nifty Bank", "FINNIFTY": "NSE_INDEX|Nifty Fin Service",
              "MIDCPNIFTY": "NSE_INDEX|NIFTY MID SELECT", "INDIAVIX": "NSE_INDEX|India VIX"}
YF_INDEX = {"^NSEI": "NSE_INDEX|Nifty 50", "^NSEBANK": "NSE_INDEX|Nifty Bank", "^INDIAVIX": "NSE_INDEX|India VIX",
            "NIFTY_FIN_SERVICE.NS": "NSE_INDEX|Nifty Fin Service", "^CNXIT": "NSE_INDEX|Nifty IT",
            "^CNXAUTO": "NSE_INDEX|Nifty Auto", "^CNXPHARMA": "NSE_INDEX|Nifty Pharma", "^CNXFMCG": "NSE_INDEX|Nifty FMCG",
            "^CNXMETAL": "NSE_INDEX|Nifty Metal", "^CNXENERGY": "NSE_INDEX|Nifty Energy",
            "^CNXREALTY": "NSE_INDEX|Nifty Realty", "^CNXINFRA": "NSE_INDEX|Nifty Infra"}
# our timeframe -> (unit, interval, CALENDAR days of history, max days per request). yfinance's "60d"/"730d"
# periods are trading days (~88 / ~1065 calendar days); matched so indicators see the same history length.
CANDLES = {"5m": ("minutes", 5, 88, 28), "15m": ("minutes", 15, 88, 28), "1h": ("hours", 1, 1065, 88)}

_cfg: dict | None = None
_token: str | None = None
_dead: str | None = None          # set after a 401/403 so the rest of the run falls back at once
_lock = threading.Lock()
_last = [0.0]
_contracts: dict[str, list[dict]] = {}
_master: dict | None = None


# ---------------- config / token ----------------

def cfg() -> dict:
    global _cfg
    if _cfg is None:
        try:
            with open(ROOT / "config.yaml") as fh:
                _cfg = (yaml.safe_load(fh) or {}).get("upstox") or {}
        except OSError:
            _cfg = {}
    return _cfg


def token() -> str | None:
    global _token
    if _token is None:
        t = os.environ.get("UPSTOX_ACCESS_TOKEN")
        if not t:
            from dotenv import dotenv_values
            for p in (ROOT / ".env", ROOT.parent / ".env"):
                if p.exists():
                    t = dotenv_values(p).get("UPSTOX_ACCESS_TOKEN")
                    if t:
                        break
        _token = (t or "").strip().strip('"').strip("'")
    return _token or None


def claims(tok: str | None = None) -> dict:
    """Unverified JWT payload: exp/iat/isExtended. Only used to know when the token expires."""
    tok = tok or token()
    try:
        p = tok.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))
    except Exception:
        return {}


def expires_at() -> datetime | None:
    e = claims().get("exp")
    return datetime.fromtimestamp(e, IST) if e else None


def status() -> tuple[bool, str]:
    if not cfg().get("enabled", True):
        return False, "disabled in config.yaml (upstox.enabled)"
    if not token():
        return False, "UPSTOX_ACCESS_TOKEN not found in environment, Technical agent/.env or Trader/.env"
    exp = expires_at()
    if exp and exp <= datetime.now(IST) + timedelta(minutes=5):
        return False, f"token expired {exp:%Y-%m-%d %H:%M} IST: generate a new one in Upstox developer apps"
    if _dead:
        return False, _dead
    return True, "ok"


def use(feature: str) -> bool:
    """feature: option_chain | intraday_bars | futures_volume."""
    return status()[0] and bool(cfg().get(feature, True))


# ---------------- HTTP ----------------

def _throttle() -> None:
    gap = 60.0 / max(1, int(cfg().get("max_requests_per_min", 400)))
    with _lock:
        wait = _last[0] + gap - _time.monotonic()
        if wait > 0:
            _time.sleep(wait)
        _last[0] = _time.monotonic()


def get(path: str, params: dict | None = None) -> tuple[dict | None, datetime | None]:
    """GET -> (json, server time in IST). None on any failure; a rejected token disables Upstox for this run."""
    global _dead
    ok, why = status()
    if not ok:
        return None, None
    _throttle()
    try:
        r = httpx.get(BASE + path, params=params, timeout=float(cfg().get("timeout_s", 20)),
                      headers={"Authorization": f"Bearer {token()}", "Accept": "application/json"})
    except httpx.HTTPError as e:
        log.info("Upstox %s failed: %s", path, e)
        return None, None
    if r.status_code in (401, 403):
        try:
            msg = "; ".join(x.get("message", "") for x in r.json().get("errors", []))
        except ValueError:
            msg = r.text[:200]
        if not any(x in msg for x in ("static IP", "Plus plan")):   # token problem, not a gated endpoint
            _dead = f"Upstox rejected the token (HTTP {r.status_code}): {msg}"
        log.warning("Upstox %s -> HTTP %s: %s", path, r.status_code, msg)
        return None, None
    if r.status_code != 200:
        log.info("Upstox %s -> HTTP %s: %s", path, r.status_code, r.text[:200])
        return None, None
    try:
        srv = parsedate_to_datetime(r.headers["date"]).astimezone(IST) if r.headers.get("date") else None
    except (TypeError, ValueError):
        srv = None
    try:
        return r.json(), srv or datetime.now(IST)
    except ValueError:
        return None, None


def ltp(keys: list[str]) -> dict[str, float]:
    j, _ = get("/v2/market-quote/ltp", {"instrument_key": ",".join(keys)})
    out = {}
    for v in ((j or {}).get("data") or {}).values():
        k = (v.get("instrument_token") or "")
        if v.get("last_price") is not None:
            out[k] = float(v["last_price"])
    return out


# ---------------- instruments ----------------

def master() -> dict:
    """NSE instrument master (cached per day under data/upstox/): {"eq": {symbol: key}, "index": set(keys)}."""
    global _master
    if _master is not None:
        return _master
    d = ROOT / "data" / "upstox"
    p = d / f"NSE_{date.today():%Y%m%d}.json.gz"
    if not p.exists():
        try:
            d.mkdir(parents=True, exist_ok=True)
            r = httpx.get(MASTER_URL, timeout=60, follow_redirects=True)
            r.raise_for_status()
            p.write_bytes(r.content)
            for old in d.glob("NSE_*.json.gz"):
                if old != p:
                    old.unlink()
        except (httpx.HTTPError, OSError) as e:
            log.info("Upstox instrument master download failed: %s", e)
            olds = sorted(d.glob("NSE_*.json.gz"))
            if not olds:
                _master = {"eq": {}, "index": set(), "fut": {}}
                return _master
            p = olds[-1]
    rows = json.load(gzip.open(p))
    _master = {"eq": {x["trading_symbol"]: x["instrument_key"] for x in rows
                      if x.get("segment") == "NSE_EQ" and x.get("instrument_type") == "EQ"},
               "index": {x["instrument_key"] for x in rows if x.get("segment") == "NSE_INDEX"}, "fut": {}}
    for x in rows:
        if x.get("segment") == "NSE_FO" and x.get("instrument_type") == "FUT" and x.get("expiry") and x.get("lot_size"):
            _master["fut"].setdefault(x.get("name") or x.get("asset_symbol"), []).append(
                {"key": x["instrument_key"], "symbol": x.get("trading_symbol"), "lot": int(x["lot_size"]),
                 "expiry": datetime.fromtimestamp(x["expiry"] / 1000, IST).date()})
    return _master


def futures(symbol: str) -> list[dict]:
    """Live futures contracts of an NSE underlying (NIFTY), nearest expiry first: [{key, symbol, lot, expiry}]."""
    return sorted(master().get("fut", {}).get(symbol.upper(), []), key=lambda c: c["expiry"])


def underlying_key(symbol: str) -> str | None:
    """NSE symbol (NIFTY, RELIANCE) -> Upstox key."""
    s = symbol.upper()
    return INDEX_KEYS.get(s) or master()["eq"].get(s)


def yf_key(ticker: str) -> str | None:
    """yfinance ticker (^NSEI, RELIANCE.NS) -> Upstox key."""
    if ticker in YF_INDEX:
        return YF_INDEX[ticker]
    if ticker.endswith(".NS"):
        return master()["eq"].get(ticker[:-3].upper())
    return None


# ---------------- option chain ----------------

def _iso(expiry: str | None) -> str | None:
    if not expiry:
        return None
    for fmt in (NSE_FMT, "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(expiry, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def _nse_date(iso: str) -> str:
    return datetime.strptime(iso, "%Y-%m-%d").strftime(NSE_FMT)


def contracts(key: str) -> list[dict]:
    if key not in _contracts:
        j, _ = get("/v2/option/contract", {"instrument_key": key})
        _contracts[key] = (j or {}).get("data") or []
    return _contracts[key]


def _div(x, lot: float):
    return None if x is None else float(x) / lot


def _leg(o: dict | None, k: float, exp: str, lot: float) -> dict | None:
    """One Upstox option leg -> the NSE chain leg format options._leg / derivatives read (OI, volume in contracts)."""
    if not o:
        return None
    m, g = o.get("market_data") or {}, o.get("option_greeks") or {}
    oi, prev = m.get("oi"), m.get("prev_oi")
    return {"strikePrice": k, "expiryDate": exp, "lastPrice": m.get("ltp"),
            "buyPrice1": m.get("bid_price"), "sellPrice1": m.get("ask_price"),
            "buyQuantity1": m.get("bid_qty"), "sellQuantity1": m.get("ask_qty"),
            "openInterest": _div(oi, lot) or 0, "changeinOpenInterest": _div((oi or 0) - (prev or 0), lot) if oi is not None and prev is not None else 0,
            "totalTradedVolume": _div(m.get("volume"), lot) or 0, "impliedVolatility": g.get("iv"),
            "instrument_key": o.get("instrument_key")}


def to_nse_rows(data: list[dict], lot: float) -> list[dict]:
    rows = []
    for r in data:
        k, exp = float(r["strike_price"]), _nse_date(r["expiry"])
        rows.append({"strikePrice": k, "expiryDate": exp,
                     "CE": _leg(r.get("call_options"), k, exp, lot), "PE": _leg(r.get("put_options"), k, exp, lot)})
    return sorted(rows, key=lambda x: x["strikePrice"])


def nse_rows(symbol: str, expiry: str | None = None) -> tuple[list[dict], float | None, str | None, str | None, list[str]] | None:
    """(rows in NSE format, spot, expiry 'DD-Mon-YYYY', timestamp 'DD-Mon-YYYY HH:MM:SS', all expiries) or None."""
    key = underlying_key(symbol)
    if not key:
        return None
    cs = contracts(key)
    exps = sorted({c["expiry"] for c in cs if c.get("expiry")})
    if not exps:
        return None
    exp = _iso(expiry) or exps[0]
    lots = {c.get("lot_size") for c in cs if c.get("expiry") == exp and c.get("lot_size")}
    if len(lots) != 1:
        log.info("Upstox %s %s: lot size not unique (%s); falling back", symbol, exp, lots)
        return None
    j, srv = get("/v2/option/chain", {"instrument_key": key, "expiry_date": exp})
    data = (j or {}).get("data") or []
    if not data:
        return None
    spot = next((r.get("underlying_spot_price") for r in data if r.get("underlying_spot_price")), None)
    return (to_nse_rows(data, float(lots.pop())), spot, _nse_date(exp), srv.strftime("%d-%b-%Y %H:%M:%S"),
            [_nse_date(e) for e in exps])


def chain(symbol: str, expiry: str | None = None) -> dict | None:
    """Same dict as options.fetch_chain, from Upstox. None -> caller uses the NSE chain."""
    got = nse_rows(symbol, expiry)
    if not got:
        return None
    from tech import options as O
    rows, spot, exp, ts, exps = got
    ch = O.from_rows(symbol, rows, spot, exp, ts, exps)
    if ch:
        ch["source"] = "upstox"
    return ch


# ---------------- candles ----------------

def _frame(candles: list[list]) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    cols = ["ts", "open", "high", "low", "close", "volume", "oi"][:max(6, min(7, len(candles[0])))]
    df = pd.DataFrame([c[:len(cols)] for c in candles], columns=cols)
    df.index = pd.to_datetime(df.pop("ts")).dt.tz_convert(IST)
    return df.astype(float).sort_index()


def candles(ticker: str, tf: str, today: date | None = None) -> pd.DataFrame | None:
    """Intraday bars (5m/15m/1h) for a yfinance ticker, over the same lookback yfinance gives, plus today's bars.
    None if the ticker has no Upstox key or nothing came back."""
    if tf not in CANDLES:
        return None
    key = yf_key(ticker)
    return bars(key, tf, today) if key else None


def bars(k: str, tf: str, today: date | None = None) -> pd.DataFrame | None:
    """Intraday bars (5m/15m/1h) for an Upstox instrument key (F&O bars also carry 'oi', in shares)."""
    if tf not in CANDLES:
        return None
    unit, n, days, chunk = CANDLES[tf]
    today = today or datetime.now(IST).date()
    parts, end, start = [], today - timedelta(days=1), today - timedelta(days=days)
    while end >= start:
        frm = max(start, end - timedelta(days=chunk))
        j, _ = get(f"/v3/historical-candle/{k}/{unit}/{n}/{end:%Y-%m-%d}/{frm:%Y-%m-%d}")
        if j is None and not status()[0]:
            return None
        parts.append(_frame(((j or {}).get("data") or {}).get("candles") or []))
        end = frm - timedelta(days=1)
    j, _ = get(f"/v3/historical-candle/intraday/{k}/{unit}/{n}")
    parts.append(_frame(((j or {}).get("data") or {}).get("candles") or []))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return None
    df = pd.concat(parts)
    return df[~df.index.duplicated(keep="last")].sort_index()
