"""Historical replay of `cli.py nifty-options` (premarket 08:45 + 15-minute status checks) on collated data.

The MODEL IS NOT CHANGED. nifty_options.recommend() and nifty_options._step() run exactly as in production; only
their DATA INPUTS are replaced by an as-of view of data/ingest (no information after the replay clock):

  live input                                  replay input (as of D 08:45)
  data.fetch (Yahoo ^NSEI etc.)               NSE daily (Yahoo-scaled volume) + aeron7 1-min resampled to 5m/15m/1h,
                                              same lookback windows as Yahoo (1h 730d, 15m/5m 60d), intraday volume 0
  derivatives.analyse (live NSE chain/futures) bhavcopy of D-1 (what NSE shows at 08:45), via the model's chain_metrics
  options.fetch_chain (live chain, bid/ask)   bhavcopy D-1 close; bid/ask = close x (1 -/+ half_spread)  [ASSUMPTION]
  options.iv_rank / iv_percentile             ATM IV history from bhavcopy up to D-1 (what a long-running snapshot DB holds)
  inst.lot (config, today's 65)               lot of the chosen expiry on D-1, inferred from bhavcopy OI (gcd)
  news                                        none (no history) -> the model's own "technical confidence only" path
  clock                                       D 08:45 for recommend; D 09:20, 09:35 ... 15:20 for status checks

Intraday option quotes for status checks are MODELLED: Black-Scholes at the check-time NIFTY spot, with the
contract's own IV implied from the previous day's real NSE close (no look-ahead). Everything is labelled so.
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tech import data as D, derivatives, engine, nifty_options as NO, options as O
from tech.ingest import iv as IV
from tech.ingest.session import IST, resample

YF_DAILY = {"^NSEI": "NIFTY", "^NSEBANK": "NIFTY_BANK", "^CNXIT": "NIFTY_IT", "NIFTY_FIN_SERVICE.NS": "NIFTY_FIN",
            "^INDIAVIX": "VIX"}
WINDOW_DAYS = {"1d": 3653, "1wk": 3653, "1h": 730, "15m": 60, "5m": 60}
CHECK_TIMES = [time(9, 20) ] + [time(9 + (20 + 15 * i) // 60, (20 + 15 * i) % 60) for i in range(1, 25)]   # 09:20..15:20
PREMARKET = time(8, 45)


def _gcd_lot(oi: np.ndarray) -> int | None:
    v = np.abs(oi[np.isfinite(oi)].astype(np.int64))
    v = v[v > 0]
    if len(v) < 3:
        return None
    g = int(np.gcd.reduce(v))
    return g if g > 0 else None


class Store:
    """Everything the replay needs, loaded once. All lookups are as-of a clock that the caller sets."""

    def __init__(self, root: Path, start: date, end: date, r: float, q: float):
        ing = root / "data" / "ingest"
        self.r, self.q = r, q
        self.daily = {}
        for yf_t, name in YF_DAILY.items():
            self.daily[yf_t] = self._daily_frame(pd.read_parquet(ing / "daily" / f"{name}.parquet"), name == "VIX")
        for f in (ing / "daily").glob("SECT_*.parquet"):
            self.daily["^" + f.stem[5:]] = self._daily_frame(pd.read_parquet(f), False)
        m1 = pd.read_parquet(ing / "intraday" / "aeron7_NIFTY.parquet")
        lo = pd.Timestamp(start - timedelta(days=WINDOW_DAYS["1h"] + 10), tz=IST)
        m1 = m1[m1.index >= lo]
        self.m1 = m1
        self.intr = {}
        for tf in ("5m", "15m", "1h"):
            b = resample(m1[["Open", "High", "Low", "Close", "Volume"]], tf, 1)
            out = pd.DataFrame({"open": b["Open"], "high": b["High"], "low": b["Low"], "close": b["Close"],
                                "volume": 0.0}, index=b.index)                     # Yahoo index intraday volume = 0
            out["_end"] = b["Bar_End"]
            self.intr[tf] = out
        # minute spot for status checks: close of the 1-min bar that ENDS at t
        self.minute_close = m1["Close"]
        # bhavcopy (NIFTY) with IV
        years = range(start.year - 1, end.year + 1)
        ch = pd.concat([pd.read_parquet(ing / "options" / f"daily_chain_{y}.parquet") for y in years
                        if (ing / "options" / f"daily_chain_{y}.parquet").exists()], ignore_index=True)
        ch = ch[(ch["Date"] >= pd.Timestamp(start - timedelta(days=400))) & (ch["Date"] <= pd.Timestamp(end))]
        self.opt = ch
        fo_files = [f for f in sorted((ing / "fo_cache").glob("fo_*.parquet"))
                    if f"{start - timedelta(days=30):%Y%m%d}" <= f.stem[3:] <= f"{end:%Y%m%d}"]
        fo = pd.concat([pd.read_parquet(f) for f in fo_files], ignore_index=True)
        self.fut = fo[(fo["Instrument"] == "FUT") & (fo["Symbol"] == "NIFTY")].copy()
        self.tdays = sorted({d.date() for d in ch["Date"].unique()})
        self.opt_by_day = {d.date(): g for d, g in ch.groupby("Date")}
        # lot per (date, expiry): gcd of OI and change-in-OI in shares (all strikes + futures of that expiry)
        lots = {}
        allx = pd.concat([ch[["Date", "Expiry", "OI", "Chg_OI"]], self.fut[["Date", "Expiry", "OI", "Chg_OI"]]])
        for (d, e), g in allx.groupby(["Date", "Expiry"]):
            lots[(d.date(), e.date())] = _gcd_lot(np.r_[g["OI"].to_numpy(float), g["Chg_OI"].to_numpy(float)])
        self.lots = lots
        # ATM IV history (nearest expiry, avg CE/PE at the strike nearest spot) -> IV rank / percentile
        atm = {}
        for d, g in self.opt_by_day.items():
            g = g[g["Expiry"] > pd.Timestamp(d)]
            if g.empty:
                continue
            ne = g[g["Expiry"] == g["Expiry"].min()]
            k = ne.loc[(ne["Strike"] - ne["Spot"]).abs().idxmin(), "Strike"]
            v = ne.loc[ne["Strike"] == k, "IV"].dropna()
            if len(v):
                atm[d] = float(v.mean())
        self.atm_iv = pd.Series(atm).sort_index()
        self.now: datetime | None = None

    @staticmethod
    def _daily_frame(df: pd.DataFrame, is_vix: bool) -> pd.DataFrame:
        vol = 0.0 if is_vix or "Volume" not in df else (pd.to_numeric(df["Volume"], errors="coerce").fillna(0) / 1000).round(-2)
        out = pd.DataFrame({"open": df["Open"], "high": df["High"], "low": df["Low"], "close": df["Close"], "volume": vol})
        out.index = pd.DatetimeIndex(df.index).tz_localize(IST)
        return out.dropna(subset=["close"])

    # ------------------------------------------------------------------ as-of helpers
    def prev_day(self, d: date) -> date | None:
        i = np.searchsorted(np.array(self.tdays, dtype="datetime64[D]"), np.datetime64(d), side="left") - 1
        return self.tdays[i] if i >= 0 else None

    def fetch(self, ticker: str, tf: str) -> pd.DataFrame:
        now = pd.Timestamp(self.now)
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        if tf in ("1h", "15m", "5m"):
            if ticker != "^NSEI":
                return empty
            b = self.intr[tf]
            b = b[(b["_end"] <= now) & (b.index >= now - pd.Timedelta(days=WINDOW_DAYS[tf]))]
            return b.drop(columns="_end").copy()
        d = self.daily.get(ticker)
        if d is None:
            return empty
        d = d[d.index < now.normalize()]                                       # today's daily bar does not exist yet
        if tf == "1d":
            return d[d.index >= now - pd.Timedelta(days=WINDOW_DAYS["1d"])].copy()
        if tf in ("1wk", "1mo"):
            if tf == "1wk":
                d = d[d.index >= now - pd.Timedelta(days=WINDOW_DAYS["1wk"])]
                key = d.index.tz_localize(None).to_period("W-SUN").start_time
            else:
                key = d.index.tz_localize(None).to_period("M").start_time
            g = d.groupby(key)
            out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                                "close": g["close"].last(), "volume": g["volume"].sum()})
            out.index = pd.DatetimeIndex(out.index).tz_localize(IST)
            return out
        return empty

    def chain_rows_prev(self, d: date) -> tuple[pd.DataFrame, date | None]:
        p = self.prev_day(d)
        g = self.opt_by_day.get(p) if p else None
        if g is None:
            return pd.DataFrame(), p
        return g[g["Expiry"] >= pd.Timestamp(d)], p

    def lot_for(self, p: date, expiry: date) -> int | None:
        return self.lots.get((p, expiry))

    def spot_at(self, t: datetime) -> float | None:
        """NIFTY at time t = close of the last completed 1-min bar (start <= t - 1min) of that day."""
        ts = pd.Timestamp(t)
        day = self.minute_close[(self.minute_close.index >= ts.normalize()) & (self.minute_close.index <= ts - pd.Timedelta(minutes=1))]
        return float(day.iloc[-1]) if len(day) else None


# ------------------------------------------------------------------ patched inputs
def _fmt_exp(e: pd.Timestamp) -> str:
    return pd.Timestamp(e).strftime("%d-%b-%Y")


def _chain_from(store: Store, d: date, half: float, expiry: str | None):
    rows, p = store.chain_rows_prev(d)
    if rows.empty:
        return None
    exps = sorted(rows["Expiry"].unique())
    if expiry:
        exp_ts = pd.Timestamp(O.parse_expiry(expiry).date())
    else:
        exp_ts = exps[0]
    x = rows[rows["Expiry"] == exp_ts]
    lot = store.lot_for(p, exp_ts.date()) or 1
    strikes = {}
    for k, g in x.groupby("Strike"):
        legs = {}
        for _, rw in g.iterrows():
            c = rw["Close"]
            ok = pd.notna(c) and c > 0
            legs[rw["Option_Type"]] = {
                "bid": round(c * (1 - half), 2) if ok else None, "ask": round(c * (1 + half), 2) if ok else None,
                "ltp": float(c) if ok else None, "oi": float(rw["OI"]) / lot, "chg_oi": float(rw["Chg_OI"] or 0) / lot,
                "iv": float(rw["IV"]) if pd.notna(rw["IV"]) and rw["IV"] > 0 else None,
                "volume": float(rw["Volume"] or 0), "bid_qty": None, "ask_qty": None}
        strikes[float(k)] = {"CE": legs.get("CE"), "PE": legs.get("PE")}
    spot = float(store.daily["^NSEI"].loc[store.daily["^NSEI"].index.date == p, "close"].iloc[0])
    return {"symbol": "NIFTY", "expiry": _fmt_exp(exp_ts), "expiries": [_fmt_exp(e) for e in exps], "spot": spot,
            "timestamp": datetime.combine(p, time(15, 30), tzinfo=IST).isoformat(), "strikes": dict(sorted(strikes.items()))}


def _derivs_from(store: Store, d: date) -> dict:
    out: dict = {"available": False, "missing": []}
    rows, p = store.chain_rows_prev(d)
    if rows.empty:
        out["missing"].append("option chain: no bhavcopy for previous day")
        return out
    ne = rows["Expiry"].min()
    x = rows[rows["Expiry"] == ne]
    lot = store.lot_for(p, ne.date()) or 1
    by_k = {}
    for _, rw in x.iterrows():
        leg = {"openInterest": float(rw["OI"]) / lot, "changeinOpenInterest": float(rw["Chg_OI"] or 0) / lot,
               "impliedVolatility": float(rw["IV"]) if pd.notna(rw["IV"]) else 0, "totalTradedVolume": float(rw["Volume"] or 0),
               "lastPrice": float(rw["Close"])}
        by_k.setdefault(float(rw["Strike"]), {"strikePrice": float(rw["Strike"]), "expiryDate": _fmt_exp(ne)})[rw["Option_Type"]] = leg
    spot = float(store.daily["^NSEI"].loc[store.daily["^NSEI"].index.date == p, "close"].iloc[0])
    m = derivatives.chain_metrics(list(by_k.values()), spot, _fmt_exp(ne))              # the model's own function
    if m:
        out.update(chain=m, spot=spot, chain_ts=f"{p:%d-%b-%Y} 15:30:00", available=True)
        hist = store.atm_iv[store.atm_iv.index <= p]
        iv = m["atm_iv"]
        if iv and len(hist) >= 20:
            out["iv_pct"], out["iv_samples"] = float((hist < iv).sum() / len(hist) * 100), len(hist)
        else:
            out["iv_pct"], out["iv_samples"] = None, len(hist)
            out["missing"].append(f"IV percentile: only {len(hist)} daily IV snapshots stored (need 20; builds up as you run this)")
    else:
        out["missing"].append("option chain: NSE did not return data (blocked, symbol not in F&O, or endpoint changed)")
    f = store.fut[(store.fut["Date"] == pd.Timestamp(p)) & (store.fut["Expiry"] >= pd.Timestamp(d))].sort_values("Expiry")
    if len(f):
        fr = f.iloc[0]
        pp = store.prev_day(p)
        f0 = store.fut[(store.fut["Date"] == pd.Timestamp(pp)) & (store.fut["Expiry"] == fr["Expiry"])] if pp else pd.DataFrame()
        chg = float(fr["Close"] - f0["Close"].iloc[0]) if len(f0) else None
        doi = float(fr["Chg_OI"]) if pd.notna(fr["Chg_OI"]) else None
        build = None
        if chg is not None and doi is not None:                                  # same rule as derivatives.futures()
            build = ("long buildup" if chg > 0 and doi > 0 else "short covering" if chg > 0 and doi < 0
                     else "short buildup" if chg < 0 and doi > 0 else "long unwinding" if chg < 0 and doi < 0 else "flat")
        out["futures"] = {"expiry": _fmt_exp(fr["Expiry"]), "price": float(fr["Close"]), "change": chg,
                          "pchange": (chg / (fr["Close"] - chg) * 100) if chg is not None else None,
                          "oi": float(fr["OI"]), "chg_oi": doi, "buildup": build, "underlying": spot, "timestamp": None}
        out["available"] = True
        out["basis"] = float(fr["Close"]) - spot
        out["basis_pct"] = (float(fr["Close"]) - spot) / spot * 100
    else:
        out["missing"].append("futures OI/basis: NSE quote-derivative returned nothing")
    out["missing"].append("gamma exposure: not computed (dealer positioning unobservable)")
    return out


@contextmanager
def patched(store: Store, half: float, ctx_cache: dict | None = None):
    """Swap the model's DATA INPUTS for the as-of store. Decision code is untouched."""
    saved = {}

    def setp(mod, name, val):
        saved[(mod, name)] = getattr(mod, name)
        setattr(mod, name, val)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return store.now if tz is None else store.now.astimezone(tz)

    def resolve(symbol, cfg):
        inst = saved[(D, "resolve")](symbol, cfg)
        inst.lot = store.cur_lot
        return inst

    def run_cached(symbol, cfg, root, equity, with_derivs=True, with_backtest=True):
        key = store.now.date()
        if ctx_cache is not None and key in ctx_cache:
            return ctx_cache[key]
        ctx = saved[(engine, "run")](symbol, cfg, root, equity, with_derivs=with_derivs, with_backtest=with_backtest)
        if ctx_cache is not None:
            ctx_cache[key] = ctx
        return ctx

    setp(D, "fetch", store.fetch)
    setp(D, "futures_volume", lambda md, cfg: None)          # live Upstox futures volume must never enter a replay
    setp(D, "datetime", Clock)
    setp(D, "resolve", resolve)
    setp(NO, "datetime", Clock)
    setp(engine, "_news", lambda db, symbol, now, days=7: [])
    setp(engine, "run", run_cached)
    setp(derivatives, "analyse", lambda symbol, is_index, cfg, root: _derivs_from(store, store.now.date()))
    setp(NO, "_nse", lambda cfg: None)
    setp(O, "fetch_chain", lambda nse, symbol, is_index, expiry=None: _chain_from(store, store.now.date(), half, expiry))
    setp(O, "snapshot_db", lambda root, cfg: sqlite3.connect(":memory:"))
    setp(O, "store_snapshot", lambda conn, chain: 0)

    def iv_rank(conn, symbol, iv_now, min_days):
        p = store.prev_day(store.now.date())
        hist = store.atm_iv[store.atm_iv.index <= p].tolist()
        if iv_now is None or len(hist) < min_days:
            return {"iv_rank": None, "days": len(hist), "note": f"needs {min_days} daily snapshots (have {len(hist)})"}
        lo, hi = min(hist), max(hist)
        return {"iv_rank": round((iv_now - lo) / (hi - lo) * 100, 1) if hi > lo else 50.0, "days": len(hist)}

    setp(O, "iv_rank", iv_rank)
    try:
        yield
    finally:
        for (mod, name), v in saved.items():
            setattr(mod, name, v)


def recommend_day(store: Store, cfg: dict, root: Path, d: date, half: float, ctx_cache: dict, capital: float = 500000,
                  lots: int = 1, style: str = "swing") -> dict:
    """Run the production recommend() as of D 08:45 (place=False: the journal is never touched)."""
    store.now = datetime.combine(d, PREMARKET, tzinfo=IST)
    rows, p = store.chain_rows_prev(d)
    store.cur_lot = None
    if len(rows):                                              # lot of the expiry the model's own rule will choose
        exps = [_fmt_exp(e) for e in sorted(rows["Expiry"].unique())]
        e, _ = O.choose_expiry(exps, style, store.now, cfg)
        if e:
            store.cur_lot = store.lot_for(p, O.parse_expiry(e).date())
    with patched(store, half, ctx_cache):
        return NO.recommend(cfg, root, style=style, lots=lots, capital=capital, place=False, news=None)


# ------------------------------------------------------------------ status-check simulation
def model_quote(store: Store, o: dict, t: datetime, half: float, spot: float) -> dict | None:
    """MODELLED intraday quote: BS at spot(t) with the contract's IV implied from the previous day's real close."""
    p = store.prev_day(t.date())
    g = store.opt_by_day.get(p)
    if g is None:
        return None
    exp = pd.Timestamp(o["expiry"])
    c = g[(g["Expiry"] == exp) & (g["Strike"] == o["strike"]) & (g["Option_Type"] == o["option_type"])]
    ivp = float(c["IV"].iloc[0]) if len(c) and pd.notna(c["IV"].iloc[0]) else None
    src = "contract"
    if ivp is None:                                             # fallback: ATM IV of the same expiry/type
        e = g[(g["Expiry"] == exp) & (g["Option_Type"] == o["option_type"]) & g["IV"].notna()]
        if e.empty:
            return None
        ivp = float(e.loc[(e["Strike"] - e["Spot"]).abs().idxmin(), "IV"])
        src = "atm_fallback"
    T = IV.years_to_expiry(pd.Series([pd.Timestamp(t)]), pd.Series([exp]))[0]
    P = IV.bs_price(spot, o["strike"], max(T, 0.0), store.r, store.q, ivp / 100, o["option_type"])
    P = max(P, 0.05)
    return {"bid": round(max(P * (1 - half), 0.05), 2), "ask": round(P * (1 + half), 2), "mid": P, "iv_src": src}


def simulate(store: Store, cfg: dict, recs: dict, half: float, days: list[date]) -> tuple[pd.DataFrame, list]:
    """Sequential replay: 08:45 recommend -> PLACE/SKIP (incl. the model's no-stacking rule) -> 15-min _step()."""
    live, done, log = [], [], []
    for d in days:
        out = recs.get(d) or {}
        log.append({"date": d, "recommendation": out.get("recommendation"), "confidence": out.get("confidence"),
                    "tech_confidence": out.get("tech_confidence"), "verdict": out.get("verdict"), "error": out.get("error"),
                    "engine_decision": out.get("engine_decision"), "bull": out.get("bull_score"), "bear": out.get("bear_score"),
                    "bull_raw": out.get("bull_raw"), "bear_raw": out.get("bear_raw"), "scoring_mode": out.get("scoring_mode"),
                    "orders": len(out.get("orders") or []), "rejected": "; ".join(f"{x['option_type']}: {x['reason']}" for x in out.get("rejected") or []),
                    "unavailable_parts": ",".join(out.get("unavailable_parts") or []), "missing_tfs": ",".join(out.get("missing_tfs") or []),
                    "data_errors": "; ".join(out.get("data_errors") or []),
                    **{f"{sd}_{n}": v for sd, ps in (out.get("parts") or {}).items() for n, v in ps.items()}})
        for o in out.get("orders") or []:
            held = any(x["real"] and x["o"]["option_type"] == o["option_type"] and x["st"]["status"] in ("PENDING", "OPEN") for x in live)
            verdict = "SKIP" if held else o["verdict"]
            real = verdict == "PLACE"
            r = {"time_stop": o["time_stop"], "limit_price": o["limit_price"], "prem_stop_est": o["prem_stop_est"],
                 "quantity": o["quantity"], "option_type": o["option_type"], "u_stop": o["u_stop"],
                 "u_t1": (o["u_targets"] + [None])[0]}
            live.append({"real": real, "held_skip": held, "created": d, "o": o, "r": r, "lot": o["lot_size"],
                         "confidence": out.get("confidence"), "recommendation": out.get("recommendation"),
                         "st": {"status": "PENDING", "fill_price": None, "stop": o["stop_loss"]}, "hist": {}})
        for tt in CHECK_TIMES:
            t = datetime.combine(d, tt, tzinfo=IST)
            spot = store.spot_at(t)
            for x in list(live):
                q = model_quote(store, x["o"], t, half, spot) if spot else None
                upd, _ = NO._step(x["r"], x["st"], q, spot, t, True, cfg)          # the model's own exit rules
                for k, v in upd.items():
                    if k in ("status", "fill_price", "stop"):
                        x["st"][k] = v
                    x["hist"][k] = v
                if x["st"]["status"] in ("CLOSED", "EXPIRED"):
                    live.remove(x)
                    done.append(x)
    for x in live:                                              # still open when the data ends: mark, flagged
        x["hist"]["exit_reason"] = "END OF DATA (marked, not a model exit)"
        done.append(x)
    rows = []
    for x in done:
        o, h, st = x["o"], x["hist"], x["st"]
        fill, exitp = st.get("fill_price"), h.get("exit_price", h.get("last_mark"))
        qty = o["quantity"]
        rows.append({
            "kind": "PLACED" if x["real"] else ("SKIP_held" if x["held_skip"] else "SKIP_conf"),
            "created": x["created"], "recommendation": x["recommendation"], "confidence": x["confidence"],
            "option_type": o["option_type"], "strike": o["strike"], "expiry": o["expiry"], "lot": x["lot"], "qty": qty,
            "limit": o["limit_price"], "stop_loss_plan": o["stop_loss"], "u_stop": o["u_stop"], "u_t1": x["r"]["u_t1"],
            "time_stop": o["time_stop"], "delta": o["delta"], "iv": o["iv"],
            "status": st["status"], "fill_time": h.get("fill_time"), "fill_price": fill,
            "exit_time": h.get("exit_time"), "exit_price": exitp, "exit_reason": h.get("exit_reason"),
            "gross_pnl": round((exitp - fill) * qty, 2) if fill and exitp is not None else 0.0,
            "fees": round(fees(fill, exitp, qty, cfg), 2) if fill and exitp is not None else 0.0})
    t = pd.DataFrame(rows)
    if len(t):
        t["net_pnl"] = t["gross_pnl"] - t["fees"]
    return t, log


def fees(buy: float, sell: float, qty: int, cfg: dict) -> float:
    """Config statutory/broker rates (today's) on the actual buy and sell turnover. Spread is already in the fills."""
    c = cfg["costs"]["options"]
    bt, st_ = buy * qty, sell * qty
    brok = c["brokerage_inr"] * 2
    exch = (bt + st_) * c["exch_pct"] / 100
    sebi = (bt + st_) * cfg["costs"]["sebi_per_crore_inr"] / 1e7
    gst = (brok + exch + sebi) * cfg["costs"]["gst_pct"] / 100
    return brok + st_ * c["stt_sell_pct"] / 100 + exch + sebi + gst + bt * c["stamp_buy_pct"] / 100


CASES = {"base_1pct_spread": 0.005, "stress_2pct_spread": 0.01, "wide_4.8pct_spread": 0.024}


def run_all(root: Path, cfg: dict, start: date, end: date, out_dir: Path) -> dict:
    import pickle
    store = Store(root, start, end, cfg["ingest"]["risk_free_rate"], cfg["ingest"]["dividend_yield"])
    days = [d for d in store.tdays if start <= d <= end]
    recs = {c: {} for c in CASES}
    for i, d in enumerate(days):
        cache: dict = {}                                    # engine context computed once per day, reused per case
        for c, h in CASES.items():
            try:
                recs[c][d] = recommend_day(store, cfg, root, d, h, cache)
            except Exception as e:                         # recorded, never silently dropped
                recs[c][d] = {"error": f"{type(e).__name__}: {e}"}
        if i % 100 == 0:
            print(f"recommend {d} ({i + 1}/{len(days)})", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "recs.pkl").write_bytes(pickle.dumps(recs))
    res = {}
    for c, h in CASES.items():
        trades, log = simulate(store, cfg, recs[c], h, days)
        trades.to_csv(out_dir / f"trades_{c}.csv", index=False)
        pd.DataFrame(log).to_csv(out_dir / f"daily_log_{c}.csv", index=False)
        res[c] = trades
        print(f"simulated {c}: {len(trades)} rows", flush=True)
    return res


def metrics(t: pd.DataFrame, col: str = "net_pnl") -> dict:
    t = t[t["fill_price"].notna()].sort_values("exit_time")
    n = len(t)
    if n == 0:
        return {"trades": 0}
    p = t[col].to_numpy()
    wins, losses = p[p > 0], p[p <= 0]
    eq = np.cumsum(p)
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    dd = eq - peak
    streak = cur = 0
    for x in p:
        cur = cur + 1 if x <= 0 else 0
        streak = max(streak, cur)
    return {"trades": n, "weak_sample(<30)": n < 30, "win_rate_pct": round(len(wins) / n * 100, 1),
            "avg_win": round(wins.mean(), 0) if len(wins) else 0, "avg_loss": round(losses.mean(), 0) if len(losses) else 0,
            "expectancy_per_trade": round(p.mean(), 0), "profit_factor": round(wins.sum() / -losses.sum(), 2) if losses.sum() < 0 else None,
            "total_pnl": round(p.sum(), 0), "max_drawdown": round(dd.min(), 0), "worst_trade": round(p.min(), 0),
            "best_trade": round(p.max(), 0), "longest_losing_streak": int(streak)}


def validate_premiums(store: "Store", trades: pd.DataFrame, half: float) -> dict:
    """Modelled 15:29 price vs the REAL NSE close of the same contract, on every day a position was held."""
    errs = []
    for _, x in trades[trades["fill_price"].notna()].iterrows():
        d0 = pd.Timestamp(x["fill_time"]).date()
        d1 = pd.Timestamp(x["exit_time"]).date() if pd.notna(x["exit_time"]) else d0
        for d in [d for d in store.tdays if d0 <= d <= d1]:
            g = store.opt_by_day.get(d)
            if g is None:
                continue
            real = g[(g["Expiry"] == pd.Timestamp(x["expiry"])) & (g["Strike"] == x["strike"]) & (g["Option_Type"] == x["option_type"])]
            t = datetime.combine(d, time(15, 30), tzinfo=IST)
            s = store.spot_at(t)
            if real.empty or not s or not (real["Volume"].iloc[0] > 0):
                continue
            q = model_quote(store, {"expiry": x["expiry"], "strike": x["strike"], "option_type": x["option_type"]}, t, half, s)
            if q:
                errs.append(q["mid"] / float(real["Close"].iloc[0]) - 1)
    e = np.array(errs) * 100
    return {"position_days": len(e), "median_error_pct": round(float(np.median(e)), 2) if len(e) else None,
            "median_abs_error_pct": round(float(np.median(np.abs(e))), 2) if len(e) else None,
            "p90_abs_error_pct": round(float(np.percentile(np.abs(e), 90)), 2) if len(e) else None}
