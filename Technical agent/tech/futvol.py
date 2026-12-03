"""Index volume from futures (added 2026-12-03): NIFTY index bars carry no volume (Yahoo and Upstox both give 0),
which left volume_profile, vwap and order_flow unscored, so the live maximum was 70, not 100.

Index PRICES are unchanged. Only the volume column is filled, in CONTRACTS, from the index's futures:
  5m / 15m  sum of every live futures contract's 5m volume (Upstox, shares / lot). Days on which a now-expired contract
            traded (before the last expiry) are missing that contract's volume, so each day with an NSE F&O bhavcopy
            is rescaled to the bhavcopy's total futures volume (all expiries). The day's intraday SHAPE comes from the
            live contracts; its TOTAL from the bhavcopy. A pre-expiry day without a bhavcopy gets volume 0 (unused).
  1d        bhavcopy total futures volume (contracts), last `daily_days` calendar days only (lot sizes change
            every few months, which makes contract counts incomparable over long spans); older days 0 and
            df.attrs["volume_from"] marks where coverage starts. Today's live bar uses the live intraday sum.
order_flow  computed from the FRONT contract's own 5m bars (price + volume): a close-location x volume proxy
            (vol.clv_pressure). It is NOT true order flow: no bid/ask, no aggressor side, no depth.

Unvalidated: none of this has been tested on history (expired contracts' intraday bars need Upstox Plus).
Replay (tech/replay.py) switches it off, so replays and the Tier 1 scaled test are unchanged.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
FO_CACHE = "data/ingest/fo_cache"


def bhav_totals(cache: Path, symbol: str, days: list[date], fetch_missing: list[date] = ()) -> dict[date, float]:
    """{day: total futures volume in contracts (all expiries)} for days with a bhavcopy. Fetches `fetch_missing`."""
    from tech.ingest import nse as N
    out = {}
    for d in sorted(set(days)):
        f = cache / f"fo_{d:%Y%m%d}.parquet"
        if not f.exists() and d in fetch_missing:
            try:
                N.fetch_bhavcopy_day(d, cache, (symbol,))
            except Exception as e:  # network / NSE: that day just stays unscaled
                log.info("bhavcopy %s: %s", d, e)
        if f.exists():
            x = pd.read_parquet(f, columns=["Symbol", "Instrument", "Volume"])
            x = x[(x["Symbol"] == symbol) & (x["Instrument"] == "FUT")]
            if len(x) and x["Volume"].notna().any():
                out[d] = float(x["Volume"].sum())
    return out


def intraday_volume(contracts: list[tuple[int, pd.DataFrame]], totals: dict[date, float],
                    last_expired: date | None) -> pd.Series:
    """5m volume in contracts per timestamp. contracts: [(lot, 5m df with 'volume' in shares)]."""
    parts = [df["volume"] / lot for lot, df in contracts if df is not None and not df.empty]
    if not parts:
        return pd.Series(dtype=float)
    v = pd.concat(parts, axis=1).fillna(0).sum(axis=1).sort_index()
    day = pd.Series(v.index.date, index=v.index)
    out = []
    for d, s in v.groupby(day):
        tot, have = totals.get(d), float(s.sum())
        if tot is not None and have > 0:
            out.append(s * (tot / have))
        elif last_expired is None or d > last_expired:     # every contract that traded that day is still live
            out.append(s)
        else:
            out.append(s * 0)
    return pd.concat(out)


def _to_index(bars: pd.DataFrame, vol5: pd.Series, minutes: int) -> pd.DataFrame:
    """Put futures volume on index bars of `minutes` (5 or 15), matched by bar start time. Missing -> 0."""
    v = vol5 if minutes == 5 else vol5.groupby(vol5.index.floor(f"{minutes}min")).sum()
    out = bars.copy()
    out["volume"] = v.reindex(out.index).fillna(0).to_numpy()
    out.attrs = dict(bars.attrs, volume="futures")
    return out


def apply(md, cfg: dict, root: Path) -> None:
    """Fill md.bars 5m/15m/1d volume for an index from its futures; set md.futures_5m (front contract bars).
    Never raises: on any failure the bars stay as they were (volume parts then stay unavailable, as before)."""
    fc = (cfg.get("upstox") or {}).get("futures_volume") or {}
    if md.inst.kind != "index" or not fc.get("enabled", True):
        return
    from tech import upstox
    if not upstox.use("futures_volume"):
        return
    try:
        _apply(md, fc, root, upstox)
    except Exception as e:  # the optional source must never break analysis
        log.warning("futures volume for %s failed: %s", md.inst.nse, e)
        md.notes.append(f"futures volume unavailable ({type(e).__name__}); volume parts not scored")


def _apply(md, fc: dict, root: Path, upstox) -> None:
    sym = md.inst.nse
    live = upstox.futures(sym)
    if not live:
        md.notes.append(f"futures volume: no live {sym} futures in the Upstox instrument master")
        return
    today = (md.fetched_at or datetime.now()).date()
    bars = [(c, upstox.bars(c["key"], "5m", today)) for c in live]
    bars = [(c, b) for c, b in bars if b is not None and not b.empty]
    if not bars:
        md.notes.append("futures volume: Upstox returned no futures bars")
        return
    cache = root / fc.get("fo_cache", FO_CACHE)
    i5 = md.bars.get("5m")
    days = sorted(set(i5.index.date)) if i5 is not None and not i5.empty else []
    dcut = today - timedelta(days=int(fc.get("daily_days", 250)))
    d1 = md.bars.get("1d")
    ddays = [d for d in (d1.index.date if d1 is not None and not d1.empty else []) if dcut <= d < today]
    # last expiry before today: the earliest live contract's predecessor expired on or before the day it took over
    last_expired = max((d for d in _expiries(cache, sym, days) if d < today), default=None)
    totals = bhav_totals(cache, sym, days + ddays, fetch_missing=[d for d in days if d < today][-int(fc.get("fetch_days", 60)):])
    vol5 = intraday_volume([(c["lot"], b) for c, b in bars], totals, last_expired)
    for tf, m in (("5m", 5), ("15m", 15)):
        if md.bars.get(tf) is not None and not md.bars[tf].empty:
            md.bars[tf] = _to_index(md.bars[tf], vol5, m)
    if d1 is not None and not d1.empty:
        live_today = float(vol5[vol5.index.date == today].sum()) if len(vol5) else 0.0
        dv = [totals.get(d, live_today if d == today else 0.0) if d >= dcut else 0.0 for d in d1.index.date]
        new = d1.copy()
        new["volume"] = dv
        new.attrs = dict(d1.attrs, volume="futures", volume_from=dcut)
        md.bars["1d"] = new
    front = min(bars, key=lambda cb: cb[0]["expiry"])
    md.futures_5m = front[1].assign(volume=front[1]["volume"] / front[0]["lot"])
    md.futures_5m.attrs = {"contract": front[0]["symbol"], "expiry": front[0]["expiry"]}
    scaled = sum(1 for d in days if d in totals)
    md.notes.append(f"index volume = {sym} futures volume in contracts ({len(bars)} live contracts via Upstox; "
                    f"{scaled}/{len(days)} intraday days scaled to the NSE bhavcopy total; daily from bhavcopy since {dcut}); "
                    f"order flow = close-location x volume proxy on {front[0]['symbol']}, not bid/ask data")


def _expiries(cache: Path, symbol: str, days: list[date]) -> set[date]:
    """Futures expiries seen in the bhavcopies of `days` (cheap: newest few files only)."""
    out: set[date] = set()
    for d in sorted(days)[-45:]:
        f = cache / f"fo_{d:%Y%m%d}.parquet"
        if f.exists():
            x = pd.read_parquet(f, columns=["Symbol", "Instrument", "Expiry"])
            out |= {e.date() for e in x[(x["Symbol"] == symbol) & (x["Instrument"] == "FUT")]["Expiry"]}
    return out
