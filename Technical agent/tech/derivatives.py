"""NSE option chain and futures data. Best-effort: NSE blocks bots often and changes endpoints.

Anything that fails is reported as missing; nothing is filled in.
Gamma exposure is not computed: dealer positioning (who is long/short each strike) is not
observable from public OI, so any GEX sign would be an assumption.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

log = logging.getLogger(__name__)
BASE = "https://www.nseindia.com"
IST = ZoneInfo("Asia/Kolkata")
FO_CACHE = "data/ingest/fo_cache"            # same parsed-bhavcopy cache the replay reads


class NSE:
    def __init__(self, ua: str, timeout: float):
        self.c = httpx.Client(headers={"User-Agent": ua, "Accept": "application/json, text/plain, */*",
                                       "Accept-Language": "en-US,en;q=0.9", "Referer": BASE + "/option-chain"},
                              timeout=timeout, follow_redirects=True, http2=False)
        self.warm = False

    def get(self, path: str, params: dict | None = None) -> dict | None:
        try:
            if not self.warm:
                self.c.get(BASE + "/option-chain")
                self.warm = True
            r = self.c.get(BASE + path, params=params)
            if r.status_code != 200 or not r.text.strip().startswith(("{", "[")):
                log.info("NSE %s -> HTTP %s", path, r.status_code)
                return None
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            log.info("NSE %s failed: %s", path, e)
            return None


def _parse_dt(s: str) -> date | None:
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except (ValueError, TypeError):
            pass
    return None


def option_chain(nse: NSE, symbol: str, is_index: bool) -> tuple[list[dict], float | None, str | None, str | None]:
    """Returns (rows, underlying, nearest_expiry, timestamp). Upstox first when a valid token is configured
    (rows converted to NSE format, OI in contracts), then NSE's legacy and v3 endpoints."""
    from tech import upstox
    if upstox.use("option_chain"):
        got = upstox.nse_rows(symbol)
        if got:
            return got[:4]
    path = "/api/option-chain-indices" if is_index else "/api/option-chain-equities"
    j = nse.get(path, {"symbol": symbol})
    if j and j.get("records", {}).get("data"):
        rec = j["records"]
        exps = rec.get("expiryDates") or []
        return rec["data"], rec.get("underlyingValue"), exps[0] if exps else None, rec.get("timestamp")
    info = nse.get("/api/option-chain-contract-info", {"symbol": symbol})
    exps = (info or {}).get("expiryDates") or []
    if not exps:
        return [], None, None, None
    j = nse.get("/api/option-chain-v3", {"type": "Indices" if is_index else "Equity", "symbol": symbol, "expiry": exps[0]})
    rec = (j or {}).get("records", {})
    return rec.get("data") or [], rec.get("underlyingValue"), exps[0], rec.get("timestamp")


def chain_metrics(rows: list[dict], spot: float, expiry: str | None) -> dict | None:
    rows = [r for r in rows if expiry is None or r.get("expiryDate", expiry) == expiry]
    if not rows or not spot:
        return None
    strikes = sorted({r["strikePrice"] for r in rows})
    ce = {r["strikePrice"]: r["CE"] for r in rows if r.get("CE")}
    pe = {r["strikePrice"]: r["PE"] for r in rows if r.get("PE")}
    tot_ce = sum(x.get("openInterest", 0) or 0 for x in ce.values())
    tot_pe = sum(x.get("openInterest", 0) or 0 for x in pe.values())
    if tot_ce <= 0:
        return None
    atm = min(strikes, key=lambda k: abs(k - spot))
    near = [k for k in strikes if abs(k - spot) / spot <= 0.06]

    def top(d: dict, key: str, side: str) -> list[tuple[float, float]]:
        pool = [(k, d[k].get(key, 0) or 0) for k in near if k in d and (k >= spot if side == "up" else k <= spot)]
        return sorted(pool, key=lambda x: -x[1])[:3]

    iv_ce = (ce.get(atm) or {}).get("impliedVolatility") or None
    iv_pe = (pe.get(atm) or {}).get("impliedVolatility") or None
    ivs = [x for x in (iv_ce, iv_pe) if x]
    otm_put = min([k for k in strikes if k <= spot * 0.97] or [None], key=lambda k: abs(k - spot * 0.97) if k else 0)
    otm_call = min([k for k in strikes if k >= spot * 1.03] or [None], key=lambda k: abs(k - spot * 1.03) if k else 0)
    skew = None
    if otm_put and otm_call and pe.get(otm_put) and ce.get(otm_call):
        a, b = pe[otm_put].get("impliedVolatility"), ce[otm_call].get("impliedVolatility")
        if a and b:
            skew = a - b
    return {
        "expiry": expiry, "atm": atm, "pcr_oi": tot_pe / tot_ce,
        "pcr_chg_oi": (sum(x.get("changeinOpenInterest", 0) or 0 for x in pe.values())
                       / (sum(x.get("changeinOpenInterest", 0) or 0 for x in ce.values()) or float("nan"))),
        "call_walls": top(ce, "openInterest", "up"), "put_walls": top(pe, "openInterest", "down"),
        "call_writing": top(ce, "changeinOpenInterest", "up"), "put_writing": top(pe, "changeinOpenInterest", "down"),
        "atm_iv": sum(ivs) / len(ivs) if ivs else None, "skew_3pct": skew,
        "opt_volume": sum((x.get("totalTradedVolume", 0) or 0) for x in list(ce.values()) + list(pe.values())),
    }


def futures(nse: NSE, symbol: str) -> dict | None:
    j = nse.get("/api/quote-derivative", {"symbol": symbol})
    if not j:
        return None
    futs = [s for s in j.get("stocks", []) if "Futures" in (s.get("metadata", {}).get("instrumentType") or "")]
    if not futs:
        return None
    futs.sort(key=lambda s: _parse_dt(s["metadata"].get("expiryDate")) or date.max)
    m = futs[0]["metadata"]
    ti = (futs[0].get("marketDeptOrderBook") or {}).get("tradeInfo") or {}
    oi, doi = ti.get("openInterest"), ti.get("changeinOpenInterest")
    chg = m.get("change")
    build = None
    if chg is not None and doi is not None:
        build = ("long buildup" if chg > 0 and doi > 0 else "short covering" if chg > 0 and doi < 0
                 else "short buildup" if chg < 0 and doi > 0 else "long unwinding" if chg < 0 and doi < 0 else "flat")
    return {"expiry": m.get("expiryDate"), "price": m.get("lastPrice"), "change": chg, "pchange": m.get("pChange"),
            "oi": oi, "chg_oi": doi, "buildup": build, "underlying": j.get("underlyingValue"),
            "timestamp": j.get("fut_timestamp") or j.get("opt_timestamp")}


class BhavcopyError(RuntimeError):
    """The F&O bhavcopy is missing, unreadable, or its schema changed. Never filled in."""


def buildup(chg: float | None, doi: float | None) -> str | None:
    if chg is None or doi is None:
        return None
    return ("long buildup" if chg > 0 and doi > 0 else "short covering" if chg > 0 and doi < 0
            else "short buildup" if chg < 0 and doi > 0 else "long unwinding" if chg < 0 and doi < 0 else "flat")


def _fo_before(day: date, cache: Path, symbol: str, max_back: int = 7) -> tuple[date, pd.DataFrame]:
    """Latest bhavcopy strictly before `day` (weekdays; holidays have no file). Raises BhavcopyError."""
    from tech.ingest import nse as N
    d, tried = day - timedelta(days=1), []
    for _ in range(max_back):
        if d.weekday() < 5:
            _, st = N.fetch_bhavcopy_day(d, cache, (symbol,))
            if st.startswith("parse_error"):
                raise BhavcopyError(f"F&O bhavcopy {d}: unreadable or schema changed ({st})")
            if st.startswith(("ok", "cached")):
                rows = pd.read_parquet(cache / f"fo_{d:%Y%m%d}.parquet")
                return d, rows[rows["Symbol"] == symbol]
            tried.append(str(d))
        d -= timedelta(days=1)
    raise BhavcopyError(f"no F&O bhavcopy for {', '.join(tried)} (missing, or NSE changed the URL: {N.UDIFF})")


def futures_from_bhavcopy(symbol: str, asof: date, cache: Path) -> dict:
    """Near-month index futures as NSE shows them before the open on `asof`: the previous trading day's bhavcopy,
    nearest expiry >= asof, price change vs the trading day before. Same inputs and rule as replay._derivs_from."""
    p, rows = _fo_before(asof, cache, symbol)
    fut = rows[(rows["Instrument"] == "FUT") & (rows["Expiry"] >= pd.Timestamp(asof))].sort_values("Expiry")
    if fut.empty:
        raise BhavcopyError(f"F&O bhavcopy {p}: no {symbol} futures rows (schema or symbol changed?)")
    fr = fut.iloc[0]
    chg, note = None, None
    try:
        pp, prev = _fo_before(p, cache, symbol)
        f0 = prev[(prev["Instrument"] == "FUT") & (prev["Expiry"] == fr["Expiry"])]
        chg = float(fr["Close"] - f0["Close"].iloc[0]) if len(f0) else None
    except BhavcopyError as e:                       # price change unknown -> buildup unknown, said so
        note = f"previous day: {e}"
    doi = float(fr["Chg_OI"]) if pd.notna(fr["Chg_OI"]) else None
    und = float(fr["Underlying"]) if pd.notna(fr.get("Underlying")) else None
    return {"expiry": pd.Timestamp(fr["Expiry"]).strftime("%d-%b-%Y"), "price": float(fr["Close"]), "change": chg,
            "pchange": (chg / (fr["Close"] - chg) * 100) if chg is not None else None,
            "oi": float(fr["OI"]), "chg_oi": doi, "buildup": buildup(chg, doi), "underlying": und,
            "timestamp": f"{p:%d-%b-%Y} 15:30:00", "source": f"NSE F&O bhavcopy {p}", "note": note}


def iv_percentile(db_path: Path, symbol: str, iv: float | None) -> tuple[float | None, int]:
    """Store today's ATM IV; return its percentile against stored history and the sample count."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as c:
        c.execute("CREATE TABLE IF NOT EXISTS atm_iv (symbol TEXT, day TEXT, iv REAL, PRIMARY KEY(symbol, day))")
        if iv:
            c.execute("INSERT OR REPLACE INTO atm_iv VALUES (?,?,?)", (symbol, date.today().isoformat(), iv))
        hist = [r[0] for r in c.execute("SELECT iv FROM atm_iv WHERE symbol=? ORDER BY day", (symbol,))]
    if not iv or len(hist) < 20:
        return None, len(hist)
    return sum(h < iv for h in hist) / len(hist) * 100, len(hist)


def analyse(symbol: str, is_index: bool, cfg: dict, root: Path) -> dict:
    out: dict = {"available": False, "missing": []}
    if not cfg["derivatives"]["enabled"]:
        out["missing"].append("derivatives disabled in config")
        return out
    nse = NSE(cfg["derivatives"]["user_agent"], cfg["derivatives"]["timeout_s"])
    rows, spot, exp, ts = option_chain(nse, symbol, is_index)
    m = chain_metrics(rows, spot, exp) if rows else None
    if m:
        out.update(chain=m, spot=spot, chain_ts=ts, available=True)
        try:                                    # P10.1: CE/PE table + snapshot from the rows already fetched
            from datetime import datetime as _dt
            from tech import options as O
            ch = O.from_rows(symbol, rows, spot, exp, ts)
            if ch and ch["spot"]:
                out["chain_table"] = O.table(ch, cfg["options"]["strikes_each_side"], cfg, _dt.now(O.IST))
                out["chain_freshness"] = O.freshness(ch, _dt.now(O.IST), cfg)
                c = O.snapshot_db(root, cfg)
                O.store_snapshot(c, ch)
                c.close()
        except Exception as e:                  # display is optional; never break the analysis
            out["missing"].append(f"option chain table: {e}")
        pct, n = iv_percentile(root / cfg["derivatives"]["snapshot_db"], symbol, m["atm_iv"])
        out["iv_pct"], out["iv_samples"] = pct, n
        if pct is None:
            out["missing"].append(f"IV percentile: only {n} daily IV snapshots stored (need 20; builds up as you run this)")
    else:
        out["missing"].append("option chain: NSE did not return data (blocked, symbol not in F&O, or endpoint changed)")
    if is_index:          # the live quote-derivative endpoint returns nothing for indices; use what the replay used
        f = None
        try:
            f = futures_from_bhavcopy(symbol, datetime.now(IST).date(), root / cfg["derivatives"].get("fo_cache", FO_CACHE))
        except BhavcopyError as e:
            log.error("futures OI FAILED: %s", e)
            out.setdefault("errors", []).append(f"futures OI: {e}")
            out["missing"].append(f"futures OI/basis: FAILED: {e}")
    else:
        f = futures(nse, symbol)
    if f:
        out["futures"] = f
        out["available"] = True
        if f.get("price") and (f.get("underlying") or spot):
            u = f.get("underlying") or spot
            out["basis"] = f["price"] - u
            out["basis_pct"] = (f["price"] - u) / u * 100
    elif not is_index:
        out["missing"].append("futures OI/basis: NSE quote-derivative returned nothing")
    out["missing"].append("gamma exposure: not computed (dealer positioning unobservable)")
    return out
