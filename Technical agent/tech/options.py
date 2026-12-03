"""P10 options layer: NSE option chain (CE and PE treated symmetrically), daily snapshots, display table,
max pain, Black-Scholes Greeks, deterministic strike/expiry selection, option costs and defined-risk sizing.

Rules that keep it honest:
- Quotes come only from NSE's public chain. Missing or zero bid/ask stays None ("n/a"); LTP is never used
  as an entry price. Buys are priced at the ASK.
- Freshness gate: during market hours a chain older than options.max_chain_age_minutes is a data FAIL.
- No historical option chains exist in free data, so option plans are forward-tested only. Every option
  signal is RESEARCH_ONLY until the underlying view is validated AND enough snapshots exist.
- Buy-only (CE for a bullish view, PE for a bearish view). No option selling.
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path

from scipy.stats import norm

from tech import data as mdata
from tech.derivatives import NSE

IST = mdata.IST


# ---------------- fetching ----------------

def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


def _leg(d: dict | None) -> dict | None:
    if not d:
        return None
    bid = _num(d.get("buyPrice1", d.get("bidprice", d.get("bidPrice"))))
    ask = _num(d.get("sellPrice1", d.get("askPrice", d.get("askprice"))))
    return {"bid": bid, "ask": ask, "ltp": _num(d.get("lastPrice")), "oi": float(d.get("openInterest") or 0),
            "chg_oi": float(d.get("changeinOpenInterest") or 0), "iv": _num(d.get("impliedVolatility")),
            "volume": float(d.get("totalTradedVolume") or 0), "bid_qty": d.get("buyQuantity1"), "ask_qty": d.get("sellQuantity1")}


def parse_expiry(s: str) -> datetime | None:
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(hour=15, minute=30, tzinfo=IST)
        except (TypeError, ValueError):
            pass
    return None


def expiries(nse: NSE, symbol: str) -> list[str]:
    info = nse.get("/api/option-chain-contract-info", {"symbol": symbol}) or {}
    return info.get("expiryDates") or []


def fetch_chain(nse: NSE, symbol: str, is_index: bool, expiry: str | None = None) -> dict | None:
    """Returns {symbol, expiry, spot, timestamp, strikes: {K: {CE, PE}}, source} for ONE expiry.
    Upstox first (live bid/ask) when a valid token is configured; otherwise NSE's public chain."""
    from tech import upstox
    if upstox.use("option_chain"):
        ch = upstox.chain(symbol, expiry)
        if ch:
            return ch
    exps = expiries(nse, symbol)
    exp = expiry or (exps[0] if exps else None)
    j = None
    if exp:
        j = nse.get("/api/option-chain-v3", {"type": "Indices" if is_index else "Equity", "symbol": symbol, "expiry": exp})
    if not j or not (j.get("records") or {}).get("data"):
        j = nse.get("/api/option-chain-indices" if is_index else "/api/option-chain-equities", {"symbol": symbol})
        exps = exps or (j or {}).get("records", {}).get("expiryDates", [])
        exp = exp or (exps[0] if exps else None)
    rec = (j or {}).get("records") or {}
    rows = rec.get("data") or []
    if not rows:
        return None
    strikes = {}
    for r in rows:
        e = r.get("expiryDate") or r.get("expiryDates")
        if e and exp and parse_expiry(e) and parse_expiry(exp) and parse_expiry(e).date() != parse_expiry(exp).date():
            continue
        k = float(r["strikePrice"])
        strikes[k] = {"CE": _leg(r.get("CE")), "PE": _leg(r.get("PE"))}
    ts = rec.get("timestamp")
    try:
        ts_dt = datetime.strptime(ts, "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST) if ts else None
    except ValueError:
        ts_dt = None
    return {"symbol": symbol, "expiry": exp, "expiries": exps, "spot": _num(rec.get("underlyingValue")),
            "timestamp": ts_dt.isoformat() if ts_dt else None, "strikes": dict(sorted(strikes.items())), "source": "nse"}


def from_rows(symbol: str, rows: list[dict], spot, expiry: str | None, ts: str | None, exps: list[str] | None = None) -> dict | None:
    """Build a chain dict from rows already fetched by derivatives.option_chain (no extra NSE call)."""
    if not rows:
        return None
    strikes = {}
    for r in rows:
        e = r.get("expiryDate") or r.get("expiryDates")
        if e and expiry and parse_expiry(e) and parse_expiry(expiry) and parse_expiry(e).date() != parse_expiry(expiry).date():
            continue
        strikes[float(r["strikePrice"])] = {"CE": _leg(r.get("CE")), "PE": _leg(r.get("PE"))}
    try:
        ts_dt = datetime.strptime(ts, "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST) if ts else None
    except ValueError:
        ts_dt = None
    return {"symbol": symbol, "expiry": expiry, "expiries": exps or ([expiry] if expiry else []), "spot": _num(spot),
            "timestamp": ts_dt.isoformat() if ts_dt else None, "strikes": dict(sorted(strikes.items()))}


def freshness(chain: dict, now: datetime, cfg: dict) -> dict:
    """P1.6-style gate. Market open: chain older than the limit => FAIL. Market closed: last-session chain is
    acceptable for PLANNING only (bid/ask may be empty after the close)."""
    lim = cfg["options"]["max_chain_age_minutes"]
    if not chain or not chain.get("timestamp"):
        return {"status": "FAIL", "reason": "no chain timestamp"}
    age = (now - datetime.fromisoformat(chain["timestamp"])).total_seconds() / 60
    is_open = mdata.market_status(now, cfg).startswith("open")
    if is_open and age > lim:
        return {"status": "FAIL", "age_minutes": round(age, 1), "reason": f"chain {age:.0f} min old during market hours (limit {lim})"}
    if not is_open:
        return {"status": "PASS_CLOSED", "age_minutes": round(age, 1), "reason": "market closed: last-session chain, planning only"}
    return {"status": "PASS", "age_minutes": round(age, 1)}


# ---------------- snapshots ----------------

def snapshot_db(root: Path, cfg: dict) -> sqlite3.Connection:
    p = root / cfg["options"]["snapshot_db"]
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.execute("""CREATE TABLE IF NOT EXISTS chain (symbol TEXT, snap_ts TEXT, expiry TEXT, strike REAL, side TEXT,
                 bid REAL, ask REAL, ltp REAL, oi REAL, chg_oi REAL, iv REAL, volume REAL, spot REAL,
                 PRIMARY KEY (symbol, snap_ts, expiry, strike, side))""")
    return c


def store_snapshot(conn: sqlite3.Connection, chain: dict) -> int:
    rows = []
    for k, legs in chain["strikes"].items():
        for side in ("CE", "PE"):
            l = legs.get(side)
            if l:
                rows.append((chain["symbol"], chain["timestamp"], chain["expiry"], k, side, l["bid"], l["ask"], l["ltp"],
                             l["oi"], l["chg_oi"], l["iv"], l["volume"], chain["spot"]))
    conn.executemany("INSERT OR REPLACE INTO chain VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    return len(rows)


def iv_rank(conn: sqlite3.Connection, symbol: str, iv_now: float | None, min_days: int) -> dict:
    """IV rank of today's ATM IV vs stored daily ATM IVs (one per snapshot day)."""
    q = """SELECT substr(snap_ts,1,10) d, AVG(iv) FROM chain c WHERE symbol=? AND iv IS NOT NULL AND
           ABS(strike - spot) = (SELECT MIN(ABS(strike - spot)) FROM chain c2 WHERE c2.symbol=c.symbol AND c2.snap_ts=c.snap_ts)
           GROUP BY d ORDER BY d"""
    hist = [r[1] for r in conn.execute(q, (symbol,)).fetchall()]
    if iv_now is None or len(hist) < min_days:
        return {"iv_rank": None, "days": len(hist), "note": f"needs {min_days} daily snapshots (have {len(hist)})"}
    lo, hi = min(hist), max(hist)
    return {"iv_rank": round((iv_now - lo) / (hi - lo) * 100, 1) if hi > lo else 50.0, "days": len(hist)}


def snapshot_days(conn: sqlite3.Connection, symbol: str | None = None) -> int:
    q = "SELECT COUNT(DISTINCT substr(snap_ts,1,10)) FROM chain" + (" WHERE symbol=?" if symbol else "")
    return conn.execute(q, (symbol,) if symbol else ()).fetchone()[0]


# ---------------- analytics ----------------

def atm_strike(chain: dict) -> float:
    return min(chain["strikes"], key=lambda k: abs(k - chain["spot"]))


def max_pain(chain: dict) -> float | None:
    ks = list(chain["strikes"])
    if not ks:
        return None
    best, val = None, None
    for s in ks:
        pay = sum((l["CE"]["oi"] if l["CE"] else 0) * max(0, s - k) + (l["PE"]["oi"] if l["PE"] else 0) * max(0, k - s)
                  for k, l in chain["strikes"].items())
        if val is None or pay < val:
            best, val = s, pay
    return best


def walls(chain: dict) -> dict:
    ce = max(chain["strikes"].items(), key=lambda kv: (kv[1]["CE"] or {}).get("oi", 0))
    pe = max(chain["strikes"].items(), key=lambda kv: (kv[1]["PE"] or {}).get("oi", 0))
    return {"call_wall": ce[0], "call_wall_oi": ce[1]["CE"]["oi"] if ce[1]["CE"] else None,
            "put_wall": pe[0], "put_wall_oi": pe[1]["PE"]["oi"] if pe[1]["PE"] else None}


def spread_pct(leg: dict | None) -> float | None:
    if not leg or leg["bid"] is None or leg["ask"] is None:
        return None
    mid = (leg["bid"] + leg["ask"]) / 2
    return (leg["ask"] - leg["bid"]) / mid * 100 if mid > 0 else None


def illiquid(leg: dict | None, cfg: dict) -> list[str]:
    o = cfg["options"]
    if not leg:
        return ["no quote"]
    out = []
    sp = spread_pct(leg)
    if sp is None:
        out.append("bid/ask missing")
    elif sp > o["max_spread_pct"]:
        out.append(f"spread {sp:.1f}% > {o['max_spread_pct']}%")
    if leg["oi"] < o["min_oi"]:
        out.append(f"OI {leg['oi']:.0f} < {o['min_oi']}")
    if leg["volume"] < o["min_volume"]:
        out.append(f"volume {leg['volume']:.0f} < {o['min_volume']}")
    return out


def bs_greeks(S: float, K: float, T_years: float, iv_pct: float | None, side: str, r: float) -> dict | None:
    """Black-Scholes (no dividends). theta per calendar day, vega per 1 IV point."""
    if not iv_pct or T_years <= 0 or S <= 0:
        return None
    s = iv_pct / 100
    d1 = (math.log(S / K) + (r + s * s / 2) * T_years) / (s * math.sqrt(T_years))
    d2 = d1 - s * math.sqrt(T_years)
    pdf = norm.pdf(d1)
    if side == "CE":
        delta = norm.cdf(d1)
        theta = (-S * pdf * s / (2 * math.sqrt(T_years)) - r * K * math.exp(-r * T_years) * norm.cdf(d2)) / 365
        price = S * norm.cdf(d1) - K * math.exp(-r * T_years) * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1
        theta = (-S * pdf * s / (2 * math.sqrt(T_years)) + r * K * math.exp(-r * T_years) * norm.cdf(-d2)) / 365
        price = K * math.exp(-r * T_years) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return {"delta": round(delta, 4), "gamma": round(pdf / (S * s * math.sqrt(T_years)), 6), "theta_per_day": round(theta, 3),
            "vega_per_iv_pt": round(S * pdf * math.sqrt(T_years) / 100, 3), "bs_price": round(price, 2)}


def years_to(expiry: datetime, now: datetime) -> float:
    return max((expiry - now).total_seconds(), 0) / (365 * 24 * 3600)


def table(chain: dict, n: int, cfg: dict, now: datetime) -> dict:
    ks = list(chain["strikes"])
    atm = atm_strike(chain)
    i = ks.index(atm)
    w = walls(chain)
    show = sorted(set(ks[max(0, i - n): i + n + 1]) | {w["call_wall"], w["put_wall"]})
    exp = parse_expiry(chain["expiry"])
    T = years_to(exp, now) if exp else 0
    rows = []
    for k in show:
        legs = chain["strikes"][k]
        row = {"strike": k, "tags": [t for t, c in (("ATM", k == atm), ("CALL_WALL", k == w["call_wall"]), ("PUT_WALL", k == w["put_wall"])) if c]}
        for side in ("CE", "PE"):
            l = legs.get(side)
            g = bs_greeks(chain["spot"], k, T, l["iv"] if l else None, side, cfg["options"]["risk_free_rate"]) if l else None
            row[side] = None if not l else {**{x: l[x] for x in ("bid", "ask", "ltp", "oi", "chg_oi", "iv", "volume")},
                                            "spread_pct": round(spread_pct(l), 2) if spread_pct(l) is not None else None,
                                            "illiquid": illiquid(l, cfg), "delta": g["delta"] if g else None}
        rows.append(row)
    return {"symbol": chain["symbol"], "expiry": chain["expiry"], "spot": chain["spot"], "timestamp": chain["timestamp"],
            "source": chain.get("source", "nse"),
            "atm": atm, "max_pain": max_pain(chain), **w, "rows": rows,
            "pcr_oi": round(sum((l["PE"] or {}).get("oi", 0) for l in chain["strikes"].values()) /
                            max(1, sum((l["CE"] or {}).get("oi", 0) for l in chain["strikes"].values())), 3)}


def render_table(t: dict) -> str:
    f = lambda x, d=2: "n/a" if x is None else f"{x:,.{d}f}"
    L = [f"{t['symbol']} options · expiry {t['expiry']} · spot {f(t['spot'])} · {t.get('source', 'nse').upper()} chain {t['timestamp']}",
         f"ATM {t['atm']:g} · max pain {t['max_pain']:g} · call wall {t['call_wall']:g} (OI {f(t['call_wall_oi'], 0)}) · "
         f"put wall {t['put_wall']:g} (OI {f(t['put_wall_oi'], 0)}) · PCR(OI) {t['pcr_oi']}",
         "| CE bid | CE ask | CE LTP | CE OI | CE ΔOI | CE IV | CE spr% | CE Δ | **Strike** | PE Δ | PE spr% | PE IV | PE ΔOI | PE OI | PE LTP | PE bid | PE ask | Flags |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in t["rows"]:
        c, p = r["CE"] or {}, r["PE"] or {}
        flags = list(r["tags"]) + [f"CE illiquid ({', '.join(c['illiquid'])})" for _ in [0] if c and c["illiquid"]] \
            + [f"PE illiquid ({', '.join(p['illiquid'])})" for _ in [0] if p and p["illiquid"]]
        L.append(f"| {f(c.get('bid'))} | {f(c.get('ask'))} | {f(c.get('ltp'))} | {f(c.get('oi'), 0)} | {f(c.get('chg_oi'), 0)} | "
                 f"{f(c.get('iv'), 1)} | {f(c.get('spread_pct'), 1)} | {f(c.get('delta'), 2)} | **{r['strike']:g}** | "
                 f"{f(p.get('delta'), 2)} | {f(p.get('spread_pct'), 1)} | {f(p.get('iv'), 1)} | {f(p.get('chg_oi'), 0)} | "
                 f"{f(p.get('oi'), 0)} | {f(p.get('ltp'))} | {f(p.get('bid'))} | {f(p.get('ask'))} | {'; '.join(flags)} |")
    L.append("Bid/ask missing shows n/a (never filled from LTP). Δ = Black-Scholes delta from NSE IV.")
    return "\n".join(L)


# ---------------- costs ----------------

def cost_per_lot(premium: float, lot: int, spread: float | None, cfg: dict, stress: bool = False) -> dict:
    """Round trip (buy then sell before expiry) for one lot. Slippage = max(half spread, slippage_pct of premium)
    per side. stress: spread x2 and statutory/broker costs x1.5."""
    c = cfg["costs"]["options"]
    turn = premium * lot
    half = (spread or 0) / 2 * (2 if stress else 1)
    slip_side = max(half, premium * cfg["costs"]["slippage_pct"] / 100) * lot
    brok = c["brokerage_inr"] * 2
    stt = turn * c["stt_sell_pct"] / 100
    exch = 2 * turn * c["exch_pct"] / 100
    sebi = 2 * turn * cfg["costs"]["sebi_per_crore_inr"] / 1e7
    gst = (brok + exch + sebi) * cfg["costs"]["gst_pct"] / 100
    stamp = turn * c["stamp_buy_pct"] / 100
    k = 1.5 if stress else 1.0
    fees = (brok + stt + exch + sebi + gst + stamp) * k
    return {"fees": round(fees, 2), "slippage": round(2 * slip_side, 2), "total": round(fees + 2 * slip_side, 2),
            "note": "STT on sell premium; if held to expiry ITM, STT applies on intrinsic value instead (plans exit before expiry)"}


# ---------------- selection ----------------

def choose_expiry(exps: list[str], style: str, now: datetime, cfg: dict) -> tuple[str | None, list[str]]:
    min_dte = cfg["options"]["min_dte"][style]
    log = []
    for e in exps:
        d = parse_expiry(e)
        if not d:
            continue
        dte = (d.date() - now.date()).days
        if dte < min_dte:
            log.append(f"skip expiry {e}: {dte} days < minimum {min_dte} for {style}")
            continue
        log.append(f"chose expiry {e}: {dte} days to expiry")
        return e, log
    log.append("no expiry meets the minimum days-to-expiry rule")
    return None, log


def choose_strike(chain: dict, option_type: str, now: datetime, cfg: dict, ivr: dict) -> tuple[dict | None, list[str]]:
    """ATM or 1 strike ITM, |delta| in the band, then liquidity / spread / IV-rank gates. Deterministic, logged."""
    o = cfg["options"]
    ks = list(chain["strikes"])
    atm = atm_strike(chain)
    i = ks.index(atm)
    itm = ks[i - 1] if option_type == "CE" and i > 0 else (ks[i + 1] if option_type == "PE" and i + 1 < len(ks) else None)
    exp = parse_expiry(chain["expiry"])
    T = years_to(exp, now)
    log, cands = [], []
    for k, label in ((atm, "ATM"), (itm, "1 ITM")):
        if k is None:
            continue
        leg = chain["strikes"][k].get(option_type)
        g = bs_greeks(chain["spot"], k, T, leg["iv"] if leg else None, option_type, o["risk_free_rate"]) if leg else None
        if not leg or not g:
            log.append(f"{label} {k:g}{option_type}: no quote/IV")
            continue
        d = abs(g["delta"])
        if not (o["delta_band"][0] <= d <= o["delta_band"][1]):
            log.append(f"{label} {k:g}{option_type}: |delta| {d:.2f} outside {o['delta_band']}")
            continue
        bad = illiquid(leg, cfg)
        if bad:
            log.append(f"{label} {k:g}{option_type}: rejected ({'; '.join(bad)})")
            continue
        if ivr.get("iv_rank") is not None and ivr["iv_rank"] > o["max_iv_rank"]:
            log.append(f"{label} {k:g}{option_type}: IV rank {ivr['iv_rank']} > {o['max_iv_rank']} (overpaying for volatility)")
            continue
        cands.append({"strike": k, "label": label, "leg": leg, "greeks": g, "dist": abs(d - 0.5)})
        log.append(f"{label} {k:g}{option_type}: passes (|delta| {d:.2f}, spread {spread_pct(leg):.1f}%)")
    if not cands:
        return None, log + ["no strike passed the selection rules"]
    best = min(cands, key=lambda c: c["dist"])
    log.append(f"selected {best['label']} {best['strike']:g}{option_type} (|delta| closest to 0.50)")
    return best, log


def plan(underlying: dict, chain: dict, option_type: str, style: str, lot: int | None, capital: float | None,
         now: datetime, cfg: dict, ivr: dict, sel_log: list[str]) -> dict:
    """Option leg on top of an underlying plan (dict from signals.build_plan)."""
    o = cfg["options"]
    best, log = choose_strike(chain, option_type, now, cfg, ivr)
    log = sel_log + log
    out = {"ok": False, "selection_log": log}
    if not best:
        out["reason"] = "no strike/expiry passed selection"
        return out
    if not lot:
        out["reason"] = "lot size not in NSE file"
        return out
    leg, g = best["leg"], best["greeks"]
    ask, bid = leg["ask"], leg["bid"]
    spread = ask - bid
    c = cost_per_lot(ask, lot, spread, cfg)
    cs = cost_per_lot(ask, lot, spread, cfg, stress=True)
    loss_lot = ask * lot + c["total"]
    loss_lot_stress = ask * lot + cs["total"]
    budget = capital * min(cfg["risk"]["risk_pct"], cfg["risk"]["max_risk_pct"]) / 100 if capital else None
    lots = int(budget // loss_lot) if budget else None
    if lots is not None:
        lots = max(lots, 0)
    buy_view = option_type == "CE"
    ue = underlying["entry"]
    u_entry = ue["maximum"] if buy_view else ue["minimum"]
    u_stop = underlying["stop_loss"]["price"]
    u_tg = [t["price"] for t in underlying["targets"]]
    est = lambda u: round(max(0.05, ask + g["delta"] * (u - u_entry) + 0.5 * g["gamma"] * (u - u_entry) ** 2), 2)
    exp = parse_expiry(chain["expiry"])
    if style == "intraday":
        tstop = datetime.combine(now.date() if mdata.market_status(now, cfg).startswith("open") else _next_wd(now).date(),
                                 time(15, 15), tzinfo=IST)
    elif style == "btst":
        tstop = datetime.combine(_next_wd(_next_wd(now) if not mdata.market_status(now, cfg).startswith("open") else now).date(),
                                 time(10, 30), tzinfo=IST)
    else:
        tstop = exp - timedelta(days=o["exit_days_before_expiry"])
        tstop = tstop.replace(hour=15, minute=15)
    out.update(ok=True, option={
        "option_type": option_type, "view": "BULLISH" if buy_view else "BEARISH", "strike": best["strike"],
        "expiry": exp.isoformat(), "days_to_expiry": (exp.date() - now.date()).days, "lot_size": lot,
        "selection": best["label"], "quote": {"bid": bid, "ask": ask, "ltp": leg["ltp"], "spread_pct": round(spread_pct(leg), 2),
                                              "oi": leg["oi"], "volume": leg["volume"], "iv": leg["iv"], "chain_timestamp": chain["timestamp"]},
        "iv_rank": ivr.get("iv_rank"), "iv_rank_note": ivr.get("note"), "greeks": g,
        "entry_premium": ask, "entry_basis": "ASK (buy); never LTP",
        "stop": {"underlying": u_stop, "premium_estimate": est(u_stop),
                 "basis": "exit when the UNDERLYING closes beyond its stop; premium stop is a delta-gamma estimate"},
        "targets_underlying": u_tg, "premium_estimates_at_targets": [est(x) for x in u_tg],
        "time_stop": tstop.isoformat(),
        "max_loss_per_lot": round(loss_lot, 2), "costs_per_lot": c,
        "stress": {"spread_x2_costs_x1_5": cs, "max_loss_per_lot": round(loss_lot_stress, 2),
                   "lots_at_stress": (max(int(budget // loss_lot_stress), 0) if budget else None)},
        "lots": lots, "quantity": (lots * lot if lots is not None else None),
        "maximum_loss": (round(lots * loss_lot, 2) if lots else None), "risk_budget": round(budget, 2) if budget else None,
        "defined_risk": True, "selection_log": log})
    if lots == 0:
        out["option"]["sizing_note"] = f"one lot risks {loss_lot:,.0f} > budget {budget:,.0f}: 0 lots"
    return out


def _next_wd(d: datetime) -> datetime:
    n = d + timedelta(days=1)
    while n.weekday() >= 5:
        n += timedelta(days=1)
    return n
