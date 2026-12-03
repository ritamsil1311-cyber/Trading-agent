"""NIFTY-only CE/PE recommendation + PAPER order (test). Nothing here talks to a broker.

  cli.py nifty-options [--lots 1] [--capital 500000] [--style swing|btst|intraday] [--no-order]
  cli.py nifty-options --status         # mark open paper orders to the live chain; apply fill/stop/target/time rules

Lean rule (deterministic, from the engine's bull/bear scenario scores 0-100):
  margin = bull - bear
  margin >= +10 -> CALL (CE)      margin <= -10 -> PUT (PE)      |margin| < 10 -> BOTH (long CE + long PE)
This lean is UNVALIDATED (no index/option family has passed Phase 4), so every order is a test paper order.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from tech import data as D, derivatives, engine, options as O, setups

SYMBOL = "NIFTY"
MARGIN = 10.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_orders (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL, symbol TEXT NOT NULL, option_type TEXT NOT NULL, strike REAL NOT NULL,
  expiry TEXT NOT NULL, side TEXT NOT NULL DEFAULT 'BUY', order_type TEXT NOT NULL DEFAULT 'LIMIT',
  lots INTEGER NOT NULL, lot_size INTEGER NOT NULL, quantity INTEGER NOT NULL, limit_price REAL NOT NULL,
  spot_at_order REAL, u_stop REAL, u_t1 REAL, u_t2 REAL, u_t3 REAL, prem_stop_est REAL, prem_t1_est REAL,
  time_stop TEXT, recommendation TEXT, bull_score REAL, bear_score REAL, engine_decision TEXT,
  mode TEXT NOT NULL DEFAULT 'paper', status TEXT NOT NULL DEFAULT 'PENDING',   -- PENDING|OPEN|CLOSED|CANCELLED
  fill_time TEXT, fill_price REAL, exit_time TEXT, exit_price REAL, exit_reason TEXT,
  last_mark REAL, last_mark_time TEXT, pnl_inr REAL, detail TEXT
);
"""


def connect(cfg: dict, root: Path) -> sqlite3.Connection:
    p = root / cfg["journal"]["db"]
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    cols = {r[1] for r in c.execute("PRAGMA table_info(paper_orders)")}
    for col, typ in (("confidence", "INTEGER"), ("verdict", "TEXT"), ("tech_confidence", "INTEGER"),
                     ("news_score", "INTEGER"), ("news_adj", "INTEGER"), ("stop_premium", "REAL"),
                     # shadow = what a SKIPPED recommendation would have done under the same rules (no alerts)
                     ("shadow_status", "TEXT"), ("shadow_fill_time", "TEXT"), ("shadow_fill_price", "REAL"),
                     ("shadow_stop", "REAL"), ("shadow_last_mark", "REAL"), ("shadow_pnl", "REAL"),
                     ("shadow_exit_time", "TEXT"), ("shadow_exit_price", "REAL"), ("shadow_exit_reason", "TEXT")):
        if col not in cols:
            c.execute(f"ALTER TABLE paper_orders ADD COLUMN {col} {typ}")
    c.commit()
    return c


PLACE_MIN = 6          # verdict PLACE only at confidence >= 6
UNVALIDATED_CAP = 6    # no NIFTY/option family has passed Phase 4: confidence can't exceed this


# Confidence matrix, PRE-REGISTERED 2026-11-27 before any outcome was seen. Rows: technical side.
# Columns: news sentiment band from the News agent (1-10). Cell = points added to the technical confidence.
NEWS_BANDS = (("Bearish", 1, 3), ("Neutral", 4, 6), ("Bullish", 7, 10))
MATRIX = {"CALL": {"Bearish": -2, "Neutral": 0, "Bullish": +1},
          "PUT": {"Bearish": +1, "Neutral": 0, "Bullish": -2},
          "BOTH": {"Bearish": 0, "Neutral": 0, "Bullish": 0}}


def news_band(score: int) -> str:
    return next(n for n, lo, hi in NEWS_BANDS if lo <= score <= hi)


def combine(tech: int, rec: str, news: dict | None) -> tuple[int, int, str | None, list[str]]:
    """-> (combined confidence, adjustment, news band, notes). Low-confidence news can only subtract."""
    if not news or news.get("error") or news.get("score") is None:
        return tech, 0, None, ["news unavailable: technical confidence only"]
    band = news_band(int(news["score"]))
    adj = MATRIX[rec][band]
    notes = [f"news {news['score']}/10 ({band}, {news.get('confidence')} confidence) → {adj:+d} for {rec}"]
    if adj > 0 and news.get("confidence") == "low":
        adj = 0
        notes.append("bonus dropped: news confidence low")
    c = int(min(max(tech + adj, 1), UNVALIDATED_CAP))
    return c, adj, band, notes


def confidence(ctx: dict, rec: str, cfg: dict | None = None) -> tuple[int, list[str]]:
    """Deterministic 1-10 confidence for the recommended side. Pre-registered 2026-11-26; not fitted to outcomes.
    Raw mode: base = score / 10. Scaled mode (Tier 1): base = 6 x score / good threshold, so a score exactly at the
    act threshold starts at 6, as 60 did on the old 0-100 design; the adjustments and the 1..6 clamp are unchanged."""
    bull, bear = ctx["sides"]["bull"]["score"]["total"], ctx["sides"]["bear"]["score"]["total"]
    best = max(bull, bear) if rec != "BOTH" else (bull + bear) / 2
    th = setups.thresholds(cfg) if cfg else {"mode": "raw"}
    if th["mode"] == "scaled":
        c, why = 6 * best / th["good"], [f"base 6 x {best:.0f} / {th['good']:g} (act threshold) -> {6 * best / th['good']:.1f}"]
    else:
        c, why = best / 10, [f"base {best:.0f}/100 -> {best / 10:.1f}"]
    dec = ctx["decision"][0]
    if dec == "NO TRADE":
        c -= 1; why.append("-1 engine says NO TRADE")
    elif dec.startswith(("BUY", "SELL", "STRONG")):
        c += 1; why.append(f"+1 engine says {dec}")
    if rec == "BOTH":
        c -= 1; why.append("-1 no clear side (BOTH pays two premiums)")
    rsi = (ctx.get("quant") or {}).get("rsi")
    if rsi is not None and ((rec == "CALL" and rsi > 70) or (rec == "PUT" and rsi < 30)):
        c -= 1; why.append(f"-1 RSI {rsi:.0f} stretched against the entry")
    against = "bearish" if rec == "CALL" else "bullish" if rec == "PUT" else None
    bad = [tf for tf, v in (ctx.get("divergence") or {}).items() if v and against and against in str(v) and tf in ("1d", "4h")]
    if bad:
        c -= 1; why.append(f"-1 opposing divergence on {', '.join(bad)}")
    if ctx["regime"][0] == 7:
        c -= 1; why.append("-1 event-driven regime")
    c = int(round(min(max(c, 1), UNVALIDATED_CAP)))
    if c == UNVALIDATED_CAP:
        why.append(f"capped at {UNVALIDATED_CAP}: strategy not validated")
    return c, why


def lean(bull: float, bear: float, margin: float = MARGIN) -> tuple[str, list[str]]:
    m = bull - bear
    if m >= margin:
        return "CALL", ["CE"]
    if m <= -margin:
        return "PUT", ["PE"]
    return "BOTH", ["CE", "PE"]


def score_log(ctx: dict) -> dict:
    """Per-day audit of the score: every part (None = unavailable that day), which parts were unavailable or
    dropped, timeframes missing from the alignment vote, and data errors (e.g. futures bhavcopy FAILED)."""
    sides = ctx["sides"]
    parts = {s: {n: (c["pts"] if c["available"] else None) for n, c in sides[s]["score"]["components"].items()
                 if c.get("scored", True)} for s in ("bull", "bear")}
    sc = sides["bull"]["score"]
    return {"parts": parts,
            "unavailable_parts": sorted(set(sc["unavailable"]) | set(sides["bear"]["score"]["unavailable"])),
            "dropped_parts": sc["dropped"], "missing_tfs": sc["missing_tfs"],
            "achievable_max": sc.get("achievable_max", 100),
            "data_errors": list((ctx.get("deriv") or {}).get("errors") or [])}


def _underlying(setup) -> dict:
    """Engine Setup -> the dict shape options.plan() expects."""
    return {"entry": {"minimum": setup.entry_lo, "maximum": setup.entry_hi},
            "stop_loss": {"price": setup.stop}, "targets": [{"price": t[0]} for t in setup.targets[:3]]}


def _nse(cfg):
    return derivatives.NSE(cfg["derivatives"]["user_agent"], cfg["derivatives"]["timeout_s"])


def recommend(cfg: dict, root: Path, style: str = "swing", lots: int = 1, capital: float | None = None,
              place: bool = True, news: dict | None = None) -> dict:
    if cfg.get("mode", "paper") != "paper":
        raise RuntimeError("only paper mode is supported")
    ctx = engine.run(SYMBOL, cfg, root, capital, with_derivs=True, with_backtest=False)
    if ctx.get("fatal"):
        return {"error": ctx["fatal"]}
    bull, bear = ctx["sides"]["bull"], ctx["sides"]["bear"]
    bs, rs = bull["score"]["total"], bear["score"]["total"]
    margin = MARGIN * setups.scale_factor(cfg)                 # 10 raw points, on the active scale
    rec, legs = lean(bs, rs, margin)
    tech_conf, conf_why = confidence(ctx, rec, cfg)
    conf, news_adj, band, news_notes = combine(tech_conf, rec, news)
    verdict = "PLACE" if conf >= PLACE_MIN else "SKIP"
    now = datetime.now(D.IST)
    nse = _nse(cfg)
    base = O.fetch_chain(nse, SYMBOL, True)
    out = {"as_of": now.isoformat(timespec="seconds"), "spot": ctx["price"], "regime": ctx["regime"],
           "bull_score": bs, "bear_score": rs, "scoring_mode": setups.thresholds(cfg)["mode"], "lean_margin": round(margin, 2),
           "bull_raw": bull["score"].get("raw_total", bs), "bear_raw": bear["score"].get("raw_total", rs),
           "engine_decision": ctx["decision"][0], "engine_why": ctx["decision"][1],
           "recommendation": rec, "confidence": conf, "confidence_why": conf_why, "verdict": verdict,
           "tech_confidence": tech_conf, "news_adj": news_adj, "news_band": band, "news_notes": news_notes,
           "news": ({k: news.get(k) for k in ("score", "sentiment", "confidence", "nifty_bias", "summary", "drivers",
                                               "risk_events", "model", "as_of", "n_headlines", "error")} if news else None),
           "rsi": (ctx.get("quant") or {}).get("rsi"), "bull_support": bull["setup"].support[:3], "bear_support": bear["setup"].support[:3],
           "orders": [], "rejected": [], **score_log(ctx)}
    if out["data_errors"]:
        out["error"] = "; ".join(out["data_errors"])
    if not base:
        out["error"] = "no NSE option chain"
        return out
    fr = O.freshness(base, now, cfg)
    out["chain_freshness"] = fr
    if fr["status"] == "FAIL":
        out["error"] = f"option chain FAIL: {fr.get('reason')}"
        return out
    exp, sel_log = O.choose_expiry(base.get("expiries") or [base["expiry"]], style, now, cfg)
    if not exp:
        out["error"] = "; ".join(sel_log)
        return out
    chain = base if exp == base["expiry"] else O.fetch_chain(nse, SYMBOL, True, exp)
    sconn = O.snapshot_db(root, cfg)
    O.store_snapshot(sconn, chain)
    atm = O.atm_strike(chain)
    lot = ctx["inst"].lot
    conn = connect(cfg, root) if place else None
    for otype in legs:
        side = bull if otype == "CE" else bear
        ivr = O.iv_rank(sconn, SYMBOL, (chain["strikes"][atm].get(otype) or {}).get("iv"), cfg["options"]["iv_rank_min_days"])
        res = O.plan(_underlying(side["setup"]), chain, otype, style, lot, capital, now, cfg, ivr, list(sel_log))
        if not res["ok"]:
            out["rejected"].append({"option_type": otype, "reason": res.get("reason"), "log": res["selection_log"][-4:]})
            continue
        o = res["option"]
        n = lots if lots else max(o["lots"] or 0, 1)
        ts = datetime.fromisoformat(o["time_stop"])
        while ts.weekday() >= 5:                       # never a weekend time stop
            ts -= timedelta(days=1)
        o["time_stop"] = ts.isoformat()
        stop_p = o["stop"]["premium_estimate"]
        if stop_p >= o["entry_premium"]:
            stop_p = round(o["entry_premium"] * 0.5, 2)
        pct = cfg["options"].get("paper_stop_max_loss_pct", 40)
        sl = round(max(stop_p, o["entry_premium"] * (1 - pct / 100)), 2)       # whichever is hit FIRST
        sl_basis = (f"NIFTY-stop estimate (premium at {side['setup'].stop:,.0f})" if sl == stop_p
                    else f"max premium loss {pct:g}%")
        order = {"symbol": SYMBOL, "option_type": otype, "strike": o["strike"], "expiry": o["expiry"][:10],
                 "side": "BUY", "order_type": "LIMIT", "lots": n, "lot_size": lot, "quantity": n * lot,
                 "limit_price": o["entry_premium"], "premium_outlay": round(n * lot * o["entry_premium"], 2),
                 "est_round_trip_costs": round(n * o["costs_per_lot"]["total"], 2),
                 "max_loss": round(n * o["max_loss_per_lot"], 2),
                 "u_stop": round(side["setup"].stop, 2), "u_targets": [round(t, 2) for t in o["targets_underlying"]],
                 "prem_stop_est": stop_p, "prem_targets_est": o["premium_estimates_at_targets"],
                 "stop_loss": sl, "stop_loss_basis": sl_basis, "stop_loss_pct": round((1 - sl / o["entry_premium"]) * 100, 1),
                 "loss_at_stop": round(n * lot * (o["entry_premium"] - sl) + n * o["costs_per_lot"]["total"], 2),
                 "time_stop": o["time_stop"], "delta": o["greeks"]["delta"], "iv": o["quote"]["iv"],
                 "spread_pct": o["quote"]["spread_pct"], "oi": o["quote"]["oi"], "selection": o["selection"],
                 "scenario_score": side["score"]["total"], "risk_sized_lots": o["lots"]}
        held = conn.execute("SELECT id FROM paper_orders WHERE option_type=? AND status IN ('PENDING','OPEN')",
                            (otype,)).fetchone() if place else None
        leg_verdict = "SKIP" if held else verdict
        order["verdict"] = leg_verdict
        if held:
            order["note"] = f"already holding paper order #{held['id']} ({otype}); not stacking"
        if place:
            cur = conn.execute(
                """INSERT INTO paper_orders (created_at, symbol, option_type, strike, expiry, lots, lot_size, quantity,
                   limit_price, spot_at_order, u_stop, u_t1, u_t2, u_t3, prem_stop_est, prem_t1_est, time_stop,
                   recommendation, bull_score, bear_score, engine_decision, detail, confidence, verdict, status,
                   tech_confidence, news_score, news_adj, stop_premium)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (now.isoformat(timespec="seconds"), SYMBOL, otype, o["strike"], order["expiry"], n, lot, n * lot,
                 order["limit_price"], ctx["price"], order["u_stop"], *(order["u_targets"] + [None] * 3)[:3],
                 stop_p, order["prem_targets_est"][0], order["time_stop"], rec, bs, rs, ctx["decision"][0],
                 json.dumps({"quote": o["quote"], "greeks": o["greeks"], "selection_log": o["selection_log"]}, default=str),
                 conf, leg_verdict, "PENDING" if leg_verdict == "PLACE" else "SKIPPED",
                 tech_conf, (news or {}).get("score"), news_adj, sl))
            order["paper_order_id"] = cur.lastrowid
        out["orders"].append(order)
    sconn.close()
    if conn:
        conn.commit()
        conn.close()
    return out


REAL_COLS = {"status": "status", "fill_time": "fill_time", "fill_price": "fill_price", "stop": "stop_premium",
             "last_mark": "last_mark", "pnl": "pnl_inr", "exit_time": "exit_time", "exit_price": "exit_price",
             "exit_reason": "exit_reason"}
SHADOW_COLS = {"status": "shadow_status", "fill_time": "shadow_fill_time", "fill_price": "shadow_fill_price",
               "stop": "shadow_stop", "last_mark": "shadow_last_mark", "pnl": "shadow_pnl",
               "exit_time": "shadow_exit_time", "exit_price": "shadow_exit_price", "exit_reason": "shadow_exit_reason"}


def _step(r, st: dict, leg: dict | None, spot, now: datetime, is_open: bool, cfg: dict) -> tuple[dict, str]:
    """One status check for one order under the paper rules. `st` = current {status, fill_price, stop}.
    Returns generic changes (keys of REAL_COLS) and a note. Shared by real and shadow tracking."""
    ts = now.isoformat(timespec="seconds")
    expired = bool(r["time_stop"]) and now >= datetime.fromisoformat(r["time_stop"])
    if st["status"] == "PENDING" and expired:
        return {"status": "EXPIRED", "exit_time": ts, "exit_reason": "not filled before the time stop"}, "expired unfilled"
    if not leg:
        return {}, "no quote"
    bid, ask = leg.get("bid"), leg.get("ask")
    upd, note = {}, ""
    if st["status"] == "PENDING":
        if is_open and ask and ask <= r["limit_price"]:
            # Stop-loss is re-based on the ACTUAL fill: max premium loss % below what was paid, or the
            # NIFTY-stop premium estimate if that is tighter and still below the fill. Never above the fill.
            pct = cfg["options"].get("paper_stop_max_loss_pct", 10)
            sl = round(ask * (1 - pct / 100), 2)
            if r["prem_stop_est"] and sl < r["prem_stop_est"] < ask:
                sl = r["prem_stop_est"]
            upd = {"status": "OPEN", "fill_time": ts, "fill_price": ask, "stop": sl}
            note = f"filled at ask {ask}; stop-loss {sl} ({pct:g}% below fill)"
        else:
            return {}, f"pending (ask {ask}, limit {r['limit_price']}{'' if is_open else ', market closed'})"
    fp = upd.get("fill_price") or st["fill_price"]
    if fp and bid is not None:
        pnl = round((bid - fp) * r["quantity"], 2)
        upd.update(last_mark=bid, pnl=pnl)
        ce = r["option_type"] == "CE"
        sl_now = upd.get("stop", st["stop"])
        reason = None
        if sl_now and bid <= sl_now:
            reason = f"stop-loss (bid {bid} <= SL {sl_now})"
        elif spot is not None and ((ce and spot <= r["u_stop"]) or (not ce and spot >= r["u_stop"])):
            reason = "underlying stop"
        elif spot is not None and r["u_t1"] and ((ce and spot >= r["u_t1"]) or (not ce and spot <= r["u_t1"])):
            reason = "underlying T1"
        elif expired:
            reason = "time stop"
        if reason and is_open:
            upd.update(status="CLOSED", exit_time=ts, exit_price=bid, exit_reason=reason)
        note = (note + "; " if note else "") + \
            f"{'CLOSED ' + reason if upd.get('status') == 'CLOSED' else 'open'}; bid {bid}, P&L ₹{pnl:,.0f}"
    return upd, note


def status(cfg: dict, root: Path) -> list[dict]:
    """Real orders: PENDING fills when the market is open and the ask <= limit; OPEN exits on premium stop-loss
    (bid <= SL), underlying stop, underlying T1, or the time stop — in that order; unfilled orders expire at the
    time stop. SKIPPED rows are tracked the same way in shadow_* columns (no alerts), so every recommendation,
    not just placed ones, gets an outcome. Marks use the BID, never LTP. Closed market: mark only."""
    conn = connect(cfg, root)
    rows = conn.execute("""SELECT * FROM paper_orders WHERE status IN ('PENDING','OPEN')
                           OR (status = 'SKIPPED' AND COALESCE(shadow_status, 'PENDING') IN ('PENDING','OPEN'))
                           ORDER BY id""").fetchall()
    if not rows:
        return []
    now = datetime.now(D.IST)
    is_open = D.market_status(now, cfg).startswith("open")
    nse, chains, out = _nse(cfg), {}, []
    for r in rows:
        e = datetime.strptime(r["expiry"], "%Y-%m-%d").strftime("%d-%b-%Y")
        if e not in chains:
            chains[e] = O.fetch_chain(nse, SYMBOL, True, e)
        ch = chains[e]
        leg = (ch["strikes"].get(r["strike"]) or {}).get(r["option_type"]) if ch else None
        spot = ch["spot"] if ch else None
        shadow = r["status"] == "SKIPPED"
        cols = SHADOW_COLS if shadow else REAL_COLS
        st = {"status": r[cols["status"]] or "PENDING", "fill_price": r[cols["fill_price"]], "stop": r[cols["stop"]]}
        if shadow and st["stop"] is None:
            st["stop"] = r["stop_premium"]
        gen, note = _step(r, st, leg, spot, now, is_open, cfg)
        upd = {cols[k]: v for k, v in gen.items()}
        if not shadow and "last_mark" in gen:
            upd["last_mark_time"] = now.isoformat(timespec="seconds")
        if upd:
            conn.execute(f"UPDATE paper_orders SET {', '.join(k + '=?' for k in upd)} WHERE id=?", (*upd.values(), r["id"]))
        new_status = gen.get("status", st["status"])
        out.append({"id": r["id"], "contract": f"NIFTY {r['expiry']} {r['strike']:g} {r['option_type']}",
                    "status": f"SKIPPED, shadow {new_status}" if shadow else new_status, "spot": spot,
                    "note": ("[shadow] " if shadow else "") + note, "shadow": shadow})
    conn.commit()
    conn.close()
    return out


def review(cfg: dict, root: Path) -> dict:
    """Outcomes of every recommendation, real and shadow, by combined confidence. Research only."""
    conn = connect(cfg, root)
    rows = [dict(r) for r in conn.execute("SELECT * FROM paper_orders ORDER BY id")]
    conn.close()
    # one recommendation per day and contract: extra same-day runs (manual tests) don't count twice; latest wins
    latest = {}
    for r in rows:
        latest[(r["created_at"][:10], r["option_type"], r["strike"], r["expiry"])] = r
    dupes = len(rows) - len(latest)
    rows = sorted(latest.values(), key=lambda r: r["id"])
    closed = []
    for r in rows:
        if r["status"] == "CLOSED":
            closed.append({"id": r["id"], "kind": "real", "conf": r["confidence"], "pnl": r["pnl_inr"],
                           "reason": r["exit_reason"], "date": r["created_at"][:10]})
        elif r["status"] == "SKIPPED" and r["shadow_status"] == "CLOSED":
            closed.append({"id": r["id"], "kind": "shadow", "conf": r["confidence"], "pnl": r["shadow_pnl"],
                           "reason": r["shadow_exit_reason"], "date": r["created_at"][:10]})
    buckets = {}
    for c in closed:
        k = "1-2" if (c["conf"] or 0) <= 2 else "3-4" if c["conf"] <= 4 else "5-6"
        b = buckets.setdefault(k, {"n": 0, "wins": 0, "pnl": 0.0})
        b["n"] += 1; b["wins"] += (c["pnl"] or 0) > 0; b["pnl"] += c["pnl"] or 0
    tracking = sum(1 for r in rows if r["status"] in ("PENDING", "OPEN")
                   or (r["status"] == "SKIPPED" and (r["shadow_status"] or "PENDING") in ("PENDING", "OPEN")))
    return {"closed": closed, "buckets": buckets, "still_tracking": tracking, "total": len(rows), "same_day_dupes": dupes}


def render_review(v: dict) -> str:
    L = [f"# Recommendation review — {len(v['closed'])} closed of {v['total']} recorded "
         f"({v['still_tracking']} still being tracked; {v.get('same_day_dupes', 0)} same-day repeat runs not counted)", "",
         "| Confidence | Closed | Win % | Total P&L ₹ | Avg P&L ₹ |", "|---|---:|---:|---:|---:|"]
    for k in ("1-2", "3-4", "5-6"):
        b = v["buckets"].get(k)
        if b:
            L.append(f"| {k} | {b['n']} | {b['wins'] / b['n'] * 100:.0f} | {b['pnl']:,.0f} | {b['pnl'] / b['n']:,.0f} |")
        else:
            L.append(f"| {k} | 0 | – | – | – |")
    L += ["", "| # | Date | Kind | Conf | P&L ₹ | Exit |", "|---|---|---|---:|---:|---|"]
    L += [f"| {c['id']} | {c['date']} | {c['kind']} | {c['conf'] or '–'} | {c['pnl'] or 0:,.0f} | {c['reason']} |"
          for c in v["closed"]]
    L += ["", "Shadow = a SKIP day traded on paper under the same rules (1 lot, same stop-loss). "
              "Needs about 30 closed rows per confidence band before the numbers mean much."]
    return "\n".join(L)


def matrix_md(r: dict) -> str:
    rows = ["Confidence matrix (points added to technical confidence; ● = today)", "",
            "| Tech side \\ News | " + " | ".join(f"{n} {lo}-{hi}" for n, lo, hi in NEWS_BANDS) + " |",
            "|---|" + "---:|" * len(NEWS_BANDS)]
    for side, cells in MATRIX.items():
        rows.append(f"| {side} | " + " | ".join(
            f"{'● ' if side == r['recommendation'] and n == r.get('news_band') else ''}{cells[n]:+d}"
            for n, _, _ in NEWS_BANDS) + " |")
    rows.append(f"\nCombined = technical + cell, clamped 1–{UNVALIDATED_CAP} (unvalidated cap); PLACE at ≥{PLACE_MIN}.")
    return "\n".join(rows)


def render(r: dict) -> str:
    if r.get("error") and not r.get("bull_score"):
        return f"ERROR: {r['error']}"
    L = [f"# NIFTY 50 options — {r['as_of']}", "",
         f"Spot **{r['spot']:,.2f}** · regime {r['regime'][0]} ({'; '.join(r['regime'][1][:2])})",
         f"Bull scenario **{r['bull_score']:.0f}/100** · Bear scenario **{r['bear_score']:.0f}/100** · "
         f"engine decision: {r['engine_decision']}", "",
         f"## Recommendation: **{r['recommendation']}**"
         + {"CALL": " (buy CE)", "PUT": " (buy PE)", "BOTH": " (buy CE + PE: no clear side)"}[r["recommendation"]],
         f"Rule: bull − bear = {r['bull_score'] - r['bear_score']:+.0f} (≥+{r.get('lean_margin', MARGIN):g} CALL, "
         f"≤−{r.get('lean_margin', MARGIN):g} PUT, else BOTH; scoring {r.get('scoring_mode', 'raw')}).", "",
         f"## Confidence: **{r['confidence']}/10** → **{r['verdict']}**"
         + (" (paper order placed)" if r["verdict"] == "PLACE" else f" (below {PLACE_MIN}; order shown, recorded as SKIPPED)"),
         f"- Technical {r['tech_confidence']}/10: " + "; ".join(r["confidence_why"]),
         "- News: " + "; ".join(r["news_notes"]), "", matrix_md(r)]
    n = r.get("news") or {}
    if n.get("score") is not None:
        L += ["", f"## Market sentiment (News agent): **{n['score']}/10** {n['sentiment']} — bias {n['nifty_bias']}",
              n.get("summary") or ""]
        L += [f"- {'▲' if d['direction'] == 'bullish' else '▼'} {d['why']}" for d in (n.get("drivers") or [])[:6]]
        if n.get("risk_events"):
            L.append("- Watch: " + "; ".join(n["risk_events"][:5]))
    if r.get("bull_support"):
        L.append("- Bull evidence: " + "; ".join(r["bull_support"]))
    if r.get("bear_support"):
        L.append("- Bear evidence: " + "; ".join(r["bear_support"]))
    if r.get("error"):
        L.append(f"\nERROR: {r['error']}")
    if r["orders"]:
        L += ["", "## Paper order " + ("(PLACED — test, not sent to any broker)" if r["verdict"] == "PLACE"
                                       else "(would-be order — NOT placed)"), "",
              "| # | Contract | Side | Lots×Size | Limit (ask) | Outlay ₹ | Max loss ₹ | Δ | IV | **Stop-loss** | Loss at SL ₹ | U-T1/T2/T3 | Prem T1 est | Time stop |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|"]
        for o in r["orders"]:
            L.append(f"| {o.get('paper_order_id', '-')} | NIFTY {o['expiry']} {o['strike']:g} {o['option_type']} | BUY {o['order_type']} | "
                     f"{o['lots']}×{o['lot_size']} | {o['limit_price']:.2f} | {o['premium_outlay']:,.0f} | {o['max_loss']:,.0f} | "
                     f"{o['delta']:+.2f} | {o['iv']} | **₹{o['stop_loss']:.2f}** (−{o['stop_loss_pct']:g}%) or NIFTY {'<' if o['option_type'] == 'CE' else '>'} {o['u_stop']:,.0f} | "
                     f"{o['loss_at_stop']:,.0f} | {' / '.join(f'{t:,.0f}' for t in o['u_targets'])} | "
                     f"{o['prem_targets_est'][0]:.0f} | {o['time_stop'][:16]} |")
        L += [f"- order #{o.get('paper_order_id', '-')}: {o['note']}" for o in r["orders"] if o.get("note")]
        L.append("\nExit rules (first hit wins): STOP-LOSS when the option bid falls to the SL price, or NIFTY trades "
                 "beyond its stop; take profit at NIFTY T1; else exit at the time stop. Max loss shown is the gap-risk worst case.")
    for x in r["rejected"]:
        L.append(f"- {x['option_type']} rejected: {x['reason']} — {'; '.join(x['log'])}")
    L += ["", "⚠ Research only: no NIFTY/option strategy has passed validation (Phase 4 / P10). "
              "Treat these as forward-test paper trades. Track with `cli.py nifty-options --status`."]
    return "\n".join(L)


# ---------------- HTML page opened from the notification ----------------

def orders(cfg: dict, root: Path, limit: int = 15) -> list[dict]:
    conn = connect(cfg, root)
    rows = [dict(r) for r in conn.execute("SELECT * FROM paper_orders ORDER BY id DESC LIMIT ?", (limit,))]
    conn.close()
    return rows


def render_html(res: dict | None, rows: list[dict], updated: str) -> str:
    import html as H
    e = lambda x: H.escape(str(x)) if x is not None else "—"
    money = lambda x: f"₹{x:,.0f}" if isinstance(x, (int, float)) else "—"
    parts = []
    if res and res.get("bull_score") is not None:
        v = res["verdict"]
        parts.append(f"""<section class="hero {'place' if v == 'PLACE' else 'skip'}">
<div class="k">Premarket · {e(res['as_of'][:16].replace('T', ' '))} IST · spot {res['spot']:,.2f}</div>
<h1>{e(res['recommendation'])} <span>{ {'CALL': 'buy CE', 'PUT': 'buy PE', 'BOTH': 'buy CE + PE'}[res['recommendation']] }</span></h1>
<div class="conf"><b>{res['confidence']}/10</b> → <b class="v">{v}</b>
{'' if v == 'PLACE' else f'<em>below {PLACE_MIN}: order not placed</em>'}</div>
<p class="why">Technical {res.get('tech_confidence', res['confidence'])}/10 (bull {res['bull_score']:.0f}/100 · bear {res['bear_score']:.0f}/100 · engine {e(res['engine_decision'])}):
{e('; '.join(res['confidence_why']))}<br>News: {e('; '.join(res.get('news_notes') or ['n/a']))}</p></section>""")
        n = res.get("news") or {}
        if n.get("score") is not None:
            pct = (n["score"] - 1) / 9 * 100
            drv = "".join(f"<li class='{d['direction']}'>{e(d['why'])}</li>" for d in (n.get("drivers") or [])[:8])
            parts.append(f"""<section class="card"><h2>Market sentiment · News agent ({e(n.get('model'))})</h2>
<div class="sent"><b>{n['score']}/10</b> {e(n['sentiment']).replace('_', ' ').title()} · bias {e(n['nifty_bias'])} · {e(n['confidence'])} confidence</div>
<div class="scale"><i style="left:{pct:.0f}%"></i></div><div class="scale-l"><span>1 Bearish</span><span>10 Bullish</span></div>
<p>{e(n.get('summary'))}</p><ul class="drv">{drv}</ul>
{('<p class="note">Watch: ' + e('; '.join(n['risk_events'][:6])) + '</p>') if n.get('risk_events') else ''}</section>""")
        if "tech_confidence" in res:
            hd = "".join(f"<th>{nm} {lo}–{hi}</th>" for nm, lo, hi in NEWS_BANDS)
            body = "".join("<tr><th>" + side + "</th>" + "".join(
                f"<td class='{'on' if side == res['recommendation'] and nm == res.get('news_band') else ''}'>{c[nm]:+d}</td>"
                for nm, _, _ in NEWS_BANDS) + "</tr>" for side, c in MATRIX.items())
            parts.append(f"""<section class="card"><h2>Confidence matrix</h2>
<table class="mx"><thead><tr><th>Tech side \\ News</th>{hd}</tr></thead><tbody>{body}</tbody></table>
<p class="note">Combined = technical {res['tech_confidence']} {res['news_adj']:+d} = <b>{res['confidence']}/10</b>
(clamped 1–{UNVALIDATED_CAP} while unvalidated; PLACE at ≥{PLACE_MIN}). Rules pre-registered 2026-11-27.</p></section>""")
        for o in res.get("orders", []):
            tg = " / ".join(f"{t:,.0f}" for t in o["u_targets"])
            parts.append(f"""<section class="card"><h2>{'Paper order' if o.get('verdict') == 'PLACE' else 'Would-be order (not placed)'}
 #{e(o.get('paper_order_id'))}</h2>
<div class="contract">NIFTY {e(o['expiry'])} {o['strike']:g} {e(o['option_type'])}</div>
<dl><dt>Order</dt><dd>BUY LIMIT {o['lots']} lot × {o['lot_size']} = {o['quantity']} qty @ ₹{o['limit_price']:.2f} (ask)</dd>
<dt>Outlay</dt><dd>{money(o['premium_outlay'])}</dd><dt>Max loss</dt><dd>{money(o['max_loss'])} incl. costs (only if it gaps through the stop)</dd>
<dt>Stop-loss</dt><dd><b>₹{o['stop_loss']:.2f}</b> (−{o['stop_loss_pct']:g}%, {e(o['stop_loss_basis'])}) or NIFTY {'below' if o['option_type'] == 'CE' else 'above'} {o['u_stop']:,.0f} — loss at SL ≈ {money(o['loss_at_stop'])}</dd>
<dt>Targets</dt><dd>NIFTY {tg} (premium at T1 ≈ ₹{o['prem_targets_est'][0]:.0f})</dd>
<dt>Time stop</dt><dd>{e(o['time_stop'][:16].replace('T', ' '))}</dd>
<dt>Greeks / IV</dt><dd>Δ {o['delta']:+.2f} · IV {e(o['iv'])} · spread {o['spread_pct']}% · OI {o['oi']:,}</dd></dl>
{f'<p class="note">{e(o["note"])}</p>' if o.get('note') else ''}</section>""")
        for x in res.get("rejected", []):
            parts.append(f"<p class='note'>{e(x['option_type'])} rejected: {e(x['reason'])}</p>")
    trs = "".join(
        f"<tr class='{e(r['status']).lower()}'><td>{r['id']}</td><td>{e(r['created_at'][:16].replace('T', ' '))}</td>"
        f"<td>NIFTY {e(r['expiry'])} {r['strike']:g} {e(r['option_type'])}</td><td>{e(r['status'])}</td>"
        f"<td>{e(r['confidence'])}</td><td>₹{r['limit_price']:.2f}</td>"
        + (f"<td>{e(r.get('shadow_stop'))}</td><td>{e(r.get('shadow_fill_price'))}</td><td>{e(r.get('shadow_last_mark'))}</td>"
           f"<td>{money(r.get('shadow_pnl'))}</td><td>shadow: {e(r.get('shadow_status') or 'PENDING')}"
           f"{' · ' + e(r.get('shadow_exit_reason')) if r.get('shadow_exit_reason') else ''}</td></tr>"
           if r['status'] == 'SKIPPED' else
           f"<td>{e(r.get('stop_premium'))}</td><td>{e(r['fill_price'])}</td><td>{e(r['last_mark'])}</td>"
           f"<td>{money(r['pnl_inr'])}</td><td>{e(r['exit_reason'])}</td></tr>") for r in rows)
    parts.append(f"""<section class="card"><h2>Paper order book</h2><table><thead><tr><th>#</th><th>Created</th><th>Contract</th>
<th>Status</th><th>Conf</th><th>Limit</th><th>SL</th><th>Fill</th><th>Bid</th><th>P&amp;L</th><th>Exit</th></tr></thead><tbody>{trs}</tbody></table></section>""")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NIFTY paper order</title><style>
:root{{--bg:#f6f7f9;--fg:#15181d;--mut:#667085;--card:#fff;--line:#e4e7ec;--ok:#0f7b4b;--no:#b54708}}
@media(prefers-color-scheme:dark){{:root{{--bg:#0f1115;--fg:#e6e8eb;--mut:#98a2b3;--card:#171a20;--line:#2a2f37;--ok:#3ccb8a;--no:#f5a35c}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif}}
main{{max-width:860px;margin:32px auto;padding:0 20px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 24px;margin-bottom:16px}}
.k,.why,.note,em{{color:var(--mut)}} .k{{font-size:13px}} h1{{margin:6px 0;font-size:34px}} h1 span{{font-size:18px;color:var(--mut);font-weight:500}}
.conf{{font-size:20px}} .place .v{{color:var(--ok)}} .skip .v{{color:var(--no)}} h2{{font-size:16px;margin:0 0 8px}}
.contract{{font-size:22px;font-weight:600;margin-bottom:10px;font-variant-numeric:tabular-nums}}
dl{{display:grid;grid-template-columns:120px 1fr;gap:6px 12px;margin:0}} dt{{color:var(--mut)}} dd{{margin:0;font-variant-numeric:tabular-nums}}
table{{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}}
th{{color:var(--mut);font-weight:500}}
.sent{{font-size:20px}} .scale{{position:relative;height:8px;border-radius:4px;margin:12px 0 4px;
background:linear-gradient(90deg,#d64545,#9aa0a6 50%,#1f9d61)}} .scale i{{position:absolute;top:-5px;width:4px;height:18px;
margin-left:-2px;background:var(--fg);border-radius:2px}} .scale-l{{display:flex;justify-content:space-between;font-size:12px;color:var(--mut)}}
.drv{{padding-left:18px}} .drv li.bullish::marker{{content:"▲  ";color:var(--ok)}} .drv li.bearish::marker{{content:"▼  ";color:var(--no)}}
.mx td,.mx th{{text-align:center}} .mx td.on{{background:var(--fg);color:var(--bg);font-weight:700;border-radius:6px}} tr.skipped td{{color:var(--mut)}} footer{{color:var(--mut);font-size:12px;margin:8px 0 40px}}
</style></head><body><main>{''.join(parts)}
<footer>Updated {e(updated)} · Paper only, nothing sent to a broker · Unvalidated strategy: research/forward test.</footer></main></body></html>"""
