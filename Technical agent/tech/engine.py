"""Runs every analysis step and returns one context dict that the report and the LLM read."""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from tech import data, derivatives, indicators as ind, quant, setups, structure as st, volume as vol

log = logging.getLogger(__name__)


def _earnings_event(yf_ticker: str, days: int, now: datetime) -> tuple[str | None, str | None]:
    try:
        import yfinance as yf
        cal = yf.Ticker(yf_ticker).calendar or {}
        ds = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not ds:
            return None, None
        d = ds[0] if isinstance(ds, (list, tuple)) else ds
        d = pd.Timestamp(d).date()
        delta = (d - now.date()).days
        txt = f"earnings date {d} (Yahoo calendar, unverified)"
        return (f"results due in {delta} day(s): {d}" if 0 <= delta <= days else None), txt
    except Exception:
        return None, None


def _news(db: Path, symbol: str, now: datetime, days: int = 7) -> list[dict]:
    if not db.exists():
        return []
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            since = (now - timedelta(days=days)).astimezone().isoformat()
            rows = c.execute("SELECT published_at, source, headline FROM announcements WHERE symbol=? AND published_at>=? "
                             "ORDER BY published_at DESC LIMIT 8", (symbol, since[:19])).fetchall()
        return [{"at": r[0], "source": r[1], "headline": r[2]} for r in rows]
    except sqlite3.Error:
        return []


def _daily(ticker: str) -> pd.DataFrame:
    return data.fetch(ticker, "1d")


def market_overview(inst: data.Instrument, cfg: dict) -> dict:
    out: dict = {"sectors": []}
    b = _daily(cfg["benchmark"])
    if not b.empty:
        c = b["close"]
        out["bench"] = {"name": "Nifty 50", "close": float(c.iloc[-1]), "date": b.index[-1].date(),
                        "ret5": float(c.iloc[-1] / c.iloc[-6] - 1) * 100, "ret20": float(c.iloc[-1] / c.iloc[-21] - 1) * 100,
                        "trend": st.ma_trend(b), "above200": bool(c.iloc[-1] > ind.ema(c, 200).iloc[-1])}
        out["bench_df"] = b
    v = _daily(cfg["vix"])
    if not v.empty:
        out["vix"] = {"level": float(v["close"].iloc[-1]), "pctile_1y": ind.percentile_rank(v["close"]),
                      "date": v.index[-1].date()}
    for t in cfg["sector_strength_indices"]:
        d = _daily(t)
        if len(d) > 21:
            out["sectors"].append({"index": t, "ret20": float(d["close"].iloc[-1] / d["close"].iloc[-21] - 1) * 100,
                                   "ret5": float(d["close"].iloc[-1] / d["close"].iloc[-6] - 1) * 100})
    out["sectors"].sort(key=lambda x: -x["ret20"])
    sec_t = cfg["sector_index"].get(inst.industry or "")
    if inst.kind == "stock" and sec_t:
        out["sector_index"] = sec_t
        out["sector_df"] = _daily(sec_t)
    return out


def run(symbol: str, cfg: dict, root: Path, equity: float | None, with_derivs: bool = True,
        with_backtest: bool = True) -> dict:
    inst = data.resolve(symbol, cfg)
    md = data.load(inst, cfg)
    daily = md.bars["1d"]
    if daily.empty or len(daily) < 250:
        return {"inst": inst, "fatal": f"insufficient daily data for {inst.yf} ({len(daily)} bars)", "md": md}
    fresh = data.freshness(md, cfg)
    intr = md.bars["5m"] if not md.bars["5m"].empty else md.bars["15m"]
    price = float(intr["close"].iloc[-1]) if not intr.empty else float(daily["close"].iloc[-1])
    price_ts = intr.index[-1] if not intr.empty else daily.index[-1]

    sc = cfg["structure"]
    structs, ma = {}, {}
    for tf in data.TIMEFRAMES:
        df = md.bars.get(tf)
        if df is None or df.empty:
            continue
        structs[tf] = st.analyse(df, sc["swing_k"][tf], sc["level_merge_atr"], sc["equal_level_atr"], sc["sweep_lookback_bars"])
        ma[tf] = st.ma_trend(df)

    mkt = market_overview(inst, cfg)
    bench = None if inst.yf == cfg["benchmark"] else mkt.get("bench_df")
    q = quant.stats(daily, bench, mkt.get("sector_df"))

    vp = cfg["volume_profile"]
    has_vol = md.has_volume("15m")
    profiles = {
        "composite": vol.profile(data.last_n_sessions(md.bars["15m"], vp["composite_sessions"]), vp["bins"], vp["value_area"]) if has_vol else None,
        "session": vol.profile(data.last_session(md.bars["5m"]), 40, vp["value_area"]) if md.has_volume("5m") else None,
        "daily_90": vol.profile(daily.tail(90), vp["bins"], vp["value_area"]) if md.has_volume("1d") else None,
    }
    vwap = vol.vwap_read(md.bars["5m"]) if md.has_volume("5m") else None
    dst = structs["1d"]
    lows = [s for s in dst.swings if s.kind == "low"]
    highs = [s for s in dst.swings if s.kind == "high"]
    vfrom = daily.attrs.get("volume_from")          # futures-based daily volume only covers recent days

    def _av(pos: int):
        if not md.has_volume("1d") or (vfrom and daily.index[pos].date() < vfrom):
            return None
        return vol.anchored_vwap(daily, pos)
    avwap = {"from_low": _av(lows[-1].pos) if lows else None,
             "from_high": _av(highs[-1].pos) if highs else None,
             "low_anchor": daily.index[lows[-1].pos].date() if lows else None,
             "high_anchor": daily.index[highs[-1].pos].date() if highs else None}
    accepted = None
    p = profiles["composite"]
    if p and len(md.bars["15m"]) >= 3:
        last3 = md.bars["15m"]["close"].tail(3)
        accepted = "bull" if (last3 > p["vah"]).all() else "bear" if (last3 < p["val"]).all() else None

    divs = {}
    for tf in ("1d", "4h"):
        df, s = md.bars.get(tf), structs.get(tf)
        if df is None or df.empty or not s or not s.swings:
            continue
        r = ind.rsi(df["close"])
        n = len(df)
        hs = [(x.pos, x.price) for x in s.swings if x.kind == "high" and n - x.pos <= 40]
        ls = [(x.pos, x.price) for x in s.swings if x.kind == "low" and n - x.pos <= 40]
        divs[tf] = ind.divergence(df["close"], r, hs, ls)

    deriv = derivatives.analyse(inst.nse, inst.kind == "index", cfg, root) if with_derivs else {"available": False, "missing": ["skipped (--no-derivs)"]}
    has_fno = inst.kind == "index" or bool(deriv.get("futures") or deriv.get("chain"))

    event, cal_txt = (None, None) if inst.kind == "index" else _earnings_event(inst.yf, cfg["regime"]["event_days"], md.fetched_at)
    reg = quant.regime(q, daily, cfg, event)

    bt = None
    if with_backtest:
        bt = quant.backtest(daily, cfg, "futures" if inst.kind == "index" else "equity_delivery",
                            "futures" if has_fno else None, sc["swing_k"]["1d"])

    ctx = {"inst": inst, "md": md, "fresh": fresh, "price": price, "price_ts": price_ts, "structs": structs, "ma": ma,
           "quant": q, "market": mkt, "profiles": profiles, "vwap": vwap, "avwap": avwap, "accepted_outside": accepted,
           "vol_beh": vol.volume_behaviour(daily), "clv": vol.clv_pressure(md.bars["15m"]) if has_vol else None,
           "order_flow": vol.order_flow_proxy(md.futures_5m if md.futures_5m is not None
                                               else md.bars["5m"] if inst.kind == "stock" and md.has_volume("5m") else None),
           "divergence": divs, "deriv": deriv, "event": event, "calendar": cal_txt, "regime": reg, "backtest": bt,
           "news": _news((root / cfg["news_db"]).resolve(), inst.name, md.fetched_at), "equity": equity}

    w = cfg["scoring"]["weights"]
    mode = cfg["scoring"].get("mode", "raw")
    if mode not in ("raw", "scaled"):
        raise ValueError(f"scoring.mode must be raw or scaled, not {mode!r}")
    parts = cfg["scoring"]["scaled_parts"] if mode == "scaled" else None     # raw = old path, all 9 parts
    sides = {}
    for side in ("bull", "bear"):
        s = setups.build(side, ctx)
        scd = setups.score(side, s, ctx, w, parts)
        seg, seg_txt = setups.segment_for(side, s, inst.kind, has_fno)
        lot = inst.lot if seg == "futures" else None
        sz = setups.size(s, equity, cfg, seg, lot)
        if seg == "futures" and inst.kind == "stock":
            sz["note"] = (sz.get("note", "") + " stock-futures lot size unknown: shares shown; round to lots").strip()
        ok, status = setups.confirmation_state(side, s, ctx)
        sides[side] = {"setup": s, "score": scd, "sizing": sz, "segment": seg_txt, "confirmed": ok, "confirm_status": status}
    ctx["sides"] = sides
    ctx["decision"] = setups.decide(ctx, sides["bull"], sides["bear"], cfg)
    return ctx
