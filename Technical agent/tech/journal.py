"""Module 6: record every recommendation (paper only) and score it against what the market then did.

Every run is recorded, including WAIT and NO TRADE: their "shadow" outcome (as if the aggressive entry
had been placed) is what lets us check probability calibration across all predictions, not just trades.
Nothing here places orders or changes parameters.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from tech import history, quant

SCHEMA = """
CREATE TABLE IF NOT EXISTS recs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL, as_of TEXT NOT NULL, instrument TEXT NOT NULL, yf TEXT NOT NULL,
  side TEXT NOT NULL, decision TEXT NOT NULL, python_decision TEXT, claude_decision TEXT,
  actionable INTEGER NOT NULL, style TEXT, regime INTEGER, score REAL,
  entry REAL, entry_cons REAL, stop REAL, t1 REAL, t2 REAL, t3 REAL,
  p_t1 REAL, p_t2 REAL, p_t3 REAL, p_stop REAL, exp_r REAL, n_analogs INTEGER,
  ml_model TEXT, ml_p REAL, qty INTEGER, risk_inr REAL, segment TEXT,
  mode TEXT NOT NULL DEFAULT 'paper',
  status TEXT NOT NULL DEFAULT 'pending',          -- pending | filled | closed | expired
  fill_date TEXT, fill_price REAL, exit_date TEXT, exit_price REAL,
  outcome TEXT, hit_t1 INTEGER, hit_t2 INTEGER, hit_t3 INTEGER, stop_first INTEGER,
  realized_r REAL, mfe_r REAL, mae_r REAL, updated_at TEXT, detail TEXT
);
"""


def connect(cfg: dict, root: Path) -> sqlite3.Connection:
    p = root / cfg["journal"]["db"]
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    cols = {r[1] for r in c.execute("PRAGMA table_info(recs)")}
    for col, typ in (("strategy", "TEXT"), ("source", "TEXT")):          # Phase 4 columns (migration)
        if col not in cols:
            c.execute(f"ALTER TABLE recs ADD COLUMN {col} {typ}")
    c.commit()
    return c


def record_scan(conn: sqlite3.Connection, res: dict, cfg: dict) -> list[int]:
    """Record a scanner run: one row per qualified candidate, or one NO TRADE row (status no_trade)."""
    if cfg.get("mode", "paper") != "paper":
        raise RuntimeError("only paper mode is supported")
    now, ids = datetime.now().isoformat(timespec="seconds"), []
    as_of = res.get("as_of") or now[:10]
    if not res.get("candidates"):
        cur = conn.execute("""INSERT INTO recs (created_at, as_of, instrument, yf, side, decision, actionable, mode, status,
                              strategy, source, detail) VALUES (?,?,?,?,?,?,0,'paper','no_trade',?,?,?)""",
                           (now, as_of, "MARKET", "-", "none", "NO TRADE", ",".join(res.get("validated_families", [])) or None,
                            "scanner", json.dumps({"reason": res.get("reason"), "signals_today": res.get("signals_today_all_families")})))
        conn.commit()
        return [cur.lastrowid]
    for c in res["candidates"]:
        cur = conn.execute("""INSERT INTO recs (created_at, as_of, instrument, yf, side, decision, actionable, style, regime,
                              entry, entry_cons, stop, t1, t2, t3, p_t1, p_t2, p_t3, p_stop, exp_r, n_analogs, qty, risk_inr,
                              segment, mode, strategy, source, detail)
                              VALUES (?,?,?,?,'bull','BUY',1,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'equity_delivery','paper',?, 'scanner', ?)""",
                           (now, as_of, c["ticker"].replace(".NS", ""), c["ticker"], c["strategy"], c["regime"], c["aggressive"],
                            c["conservative"], c["stop"], *c["targets"], c["p_t1"], c["p_t2"], c["p_t3"], c["p_stop"], c["exp_r"],
                            c["n"], c["qty"], c["max_risk_inr"], c["strategy"], json.dumps({"variant": c["variant"]}, default=str)))
        ids.append(cur.lastrowid)
    conn.commit()
    return ids


def record_forward(conn: sqlite3.Connection, rows: list[dict], as_of: str, cfg: dict) -> list[int]:
    """Forward-test rows: tracked like trades (status pending), never actionable, never shown as recommendations."""
    if cfg.get("mode", "paper") != "paper":
        raise RuntimeError("only paper mode is supported")
    now, ids = datetime.now().isoformat(timespec="seconds"), []
    for c in rows:
        if conn.execute("SELECT 1 FROM recs WHERE yf=? AND as_of=? AND strategy=?", (c["ticker"], as_of, c["strategy"])).fetchone():
            continue                                  # one forward-test row per stock per day
        cur = conn.execute("""INSERT INTO recs (created_at, as_of, instrument, yf, side, decision, actionable, style, regime,
                              entry, entry_cons, stop, t1, t2, t3, p_t1, p_t2, p_t3, p_stop, exp_r, n_analogs, qty, segment,
                              mode, strategy, source) VALUES (?,?,?,?,'bull','FORWARD TEST',0,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,
                              'equity_delivery','paper',?,'forward_test')""",
                           (now, as_of, c["ticker"].replace(".NS", ""), c["ticker"], c["strategy"], c["regime"], c["aggressive"],
                            c["conservative"], c["stop"], *c["targets"], c["p_t1"], c["p_t2"], c["p_t3"], c["p_stop"], c["exp_r"],
                            c["n"], c["strategy"]))
        ids.append(cur.lastrowid)
    conn.commit()
    return ids


def dashboard(conn: sqlite3.Connection, min_independent: int = 30) -> dict:
    """Predicted vs actual, by period/regime/strategy. Conclusions only with enough independent observations
    (distinct instrument-weeks among closed trades)."""
    d = pd.read_sql_query("SELECT * FROM recs", conn)
    if d.empty:
        return {"empty": True}
    d["created"] = pd.to_datetime(d["created_at"])
    d["strategy"] = d["strategy"].fillna(d["style"]).fillna("phase2")
    closed = d[d.status == "closed"].copy()
    out = {"total": len(d), "status": d.status.value_counts().to_dict(), "decisions": d.decision.value_counts().to_dict(),
           "closed": len(closed), "min_independent": min_independent}
    if closed.empty:
        out["independent_obs"] = 0
        out["enough"] = False
        return out
    closed["wk"] = closed["created"].dt.to_period("W").astype(str)
    out["independent_obs"] = int(closed.groupby(["instrument", "wk"]).ngroups)
    out["enough"] = out["independent_obs"] >= min_independent

    def block(g):
        r = {"n": len(g), "pred_p_t1": g.p_t1.mean(), "actual_t1": g.hit_t1.mean(), "pred_p_t2": g.p_t2.mean(),
             "actual_t2": g.hit_t2.mean(), "pred_p_stop": g.p_stop.mean(), "actual_stop": (g.outcome == "stop").mean(),
             "pred_exp_r": g.exp_r.mean(), "actual_r": g.realized_r.mean(), "win_rate": (g.realized_r > 0).mean() * 100}
        cal = g.dropna(subset=["p_t1"])
        r["brier_t1"] = float(((cal.p_t1 - cal.hit_t1) ** 2).mean()) if len(cal) else None
        return {k: (float(v) if v == v and v is not None else None) for k, v in r.items()}
    out["overall"] = block(closed)
    for key, col in (("weekly", closed["created"].dt.to_period("W").astype(str)), ("monthly", closed["created"].dt.to_period("M").astype(str))):
        out[key] = {k: block(g) for k, g in closed.groupby(col)}
    out["by_regime"] = {str(k): block(g) for k, g in closed.groupby("regime")}
    out["by_strategy"] = {str(k): block(g) for k, g in closed.groupby("strategy")}
    return out


def record(conn: sqlite3.Connection, ctx: dict, opt: dict, final: str, py: str, claude_dec: str | None,
           prob: dict, ml_out: dict | None, as_of: pd.Timestamp, detail: dict) -> int:
    if detail.get("mode", "paper") != "paper":
        raise RuntimeError("only paper mode is supported")
    a = opt["entries"]["aggressive"]
    t = [x for x, _ in opt["targets"]]
    ml = (ml_out or {}).get("targets", {}).get("target_vs_stop", {}) if ml_out else {}
    cur = conn.execute(
        """INSERT INTO recs (created_at, as_of, instrument, yf, side, decision, python_decision, claude_decision,
           actionable, style, regime, score, entry, entry_cons, stop, t1, t2, t3, p_t1, p_t2, p_t3, p_stop, exp_r,
           n_analogs, ml_model, ml_p, qty, risk_inr, segment, mode, detail)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (datetime.now().isoformat(timespec="seconds"), str(pd.Timestamp(as_of).date()), ctx["inst"].name, ctx["inst"].yf,
         opt["side"], final, py, claude_dec, int(final in ("BUY", "STRONG BUY", "SELL", "STRONG SELL")), opt["style"],
         int(ctx["regime"][0]), ctx["sides"][opt["side"]]["score"]["total"], a["price"],
         opt["entries"]["conservative"]["price"], opt["stop"], t[0], t[1], t[2],
         opt["p_t1"], opt["p_t2"], opt["p_t3"], opt["p_stop"], opt["exp_r"], prob.get("n"),
         ml.get("selected"), ml.get("prediction"), a["sizing"].get("qty"), a["sizing"].get("risk_inr"),
         a["sizing"].get("segment"), "paper", json.dumps(detail, default=str)))
    conn.commit()
    return cur.lastrowid


def _evaluate(row: sqlite3.Row, bars: pd.DataFrame, cfg: dict) -> dict | None:
    """Fill at the aggressive entry if touched within entry_window bars after as_of, then first-touch to max_hold."""
    after = bars[bars.index.normalize() > pd.Timestamp(row["as_of"]).tz_localize(bars.index.tz)]
    if after.empty:
        return None
    side = 1 if row["side"] == "bull" else -1
    e, stop = row["entry"], row["stop"]
    tg = [row["t1"], row["t2"], row["t3"]]
    win = cfg["journal"]["entry_window_bars"]
    H = cfg["similarity"]["max_hold_bars"]
    fill_i = None
    for i in range(min(win, len(after))):
        b = after.iloc[i]
        if b["low"] <= e <= b["high"] or (side > 0 and b["open"] <= e) or (side < 0 and b["open"] >= e):
            fill_i = i
            break
    if fill_i is None:
        return {"status": "expired"} if len(after) >= win else None
    fb = after.iloc[fill_i]
    fill = min(e, fb["open"]) if side > 0 and fb["open"] <= e else max(e, fb["open"]) if side < 0 and fb["open"] >= e else e
    risk = abs(fill - stop)
    seg = after.iloc[fill_i:fill_i + H]
    hits = {1: False, 2: False, 3: False}
    exit_px = exit_d = outcome = None
    mfe = mae = 0.0
    for j in range(len(seg)):
        b = seg.iloc[j]
        fav = (b["high"] - fill) if side > 0 else (fill - b["low"])
        adv = (fill - b["low"]) if side > 0 else (b["high"] - fill)
        mfe, mae = max(mfe, fav / risk), max(mae, adv / risk)
        stop_hit = b["low"] <= stop if side > 0 else b["high"] >= stop
        if stop_hit:
            exit_px, exit_d, outcome = stop, seg.index[j], "stop"
            break
        for k, t in enumerate(tg, 1):
            if (b["high"] >= t) if side > 0 else (b["low"] <= t):
                hits[k] = True
        if hits[2]:
            exit_px, exit_d, outcome = tg[1], seg.index[j], "t2" if not hits[3] else "t3"
            break
    if exit_px is None:
        if len(seg) < H:
            return {"status": "filled", "fill_date": str(after.index[fill_i].date()), "fill_price": fill}
        exit_px, exit_d, outcome = seg["close"].iloc[-1], seg.index[-1], "time" if not hits[1] else "t1_time"
    seg_name = row["segment"] or "equity_delivery"
    cost_pct = quant.round_trip_pct(fill, max(1, row["qty"] or 1), seg_name, cfg)
    r = side * (exit_px - fill) / risk - cost_pct / 100 * fill / risk
    return {"status": "closed", "fill_date": str(after.index[fill_i].date()), "fill_price": fill,
            "exit_date": str(pd.Timestamp(exit_d).date()), "exit_price": float(exit_px), "outcome": outcome,
            "hit_t1": int(hits[1]), "hit_t2": int(hits[2]), "hit_t3": int(hits[3]),
            "stop_first": int(outcome == "stop" and not hits[1]), "realized_r": float(r),
            "mfe_r": float(mfe), "mae_r": float(mae)}


def update(conn: sqlite3.Connection, cfg: dict, root: Path, fetch=None) -> dict:
    rows = conn.execute("SELECT * FROM recs WHERE status IN ('pending','filled')").fetchall()
    counts = {"checked": len(rows), "closed": 0, "expired": 0, "filled": 0}
    cache: dict[str, pd.DataFrame] = {}
    for r in rows:
        if r["yf"] not in cache:
            cache[r["yf"]] = history.daily(r["yf"], cfg, root, fetch)
        res = _evaluate(r, cache[r["yf"]], cfg)
        if not res:
            continue
        sets = ", ".join(f"{k}=?" for k in res) + ", updated_at=?"
        conn.execute(f"UPDATE recs SET {sets} WHERE id=?", (*res.values(), datetime.now().isoformat(timespec="seconds"), r["id"]))
        counts[res["status"]] = counts.get(res["status"], 0) + 1
    conn.commit()
    return counts


def _perf(d: pd.DataFrame) -> dict:
    if d.empty:
        return {"n": 0}
    r = d["realized_r"]
    eq = r.cumsum()
    wins, losses = r[r > 0], r[r <= 0]
    out = {"n": len(d), "win_rate": float((r > 0).mean() * 100), "expectancy_r": float(r.mean()),
           "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else None,
           "max_dd_r": float((eq - eq.cummax()).min())}
    cal = d.dropna(subset=["p_t1"])
    if len(cal):
        out["brier_t1"] = float(((cal["p_t1"] - cal["hit_t1"]) ** 2).mean())
        out["mean_p_t1"] = float(cal["p_t1"].mean())
        out["actual_t1"] = float(cal["hit_t1"].mean())
    ml = d.dropna(subset=["ml_p"])
    if len(ml):
        out["ml_accuracy"] = float(((ml["ml_p"] >= 0.5) == (ml["hit_t2"] == 1)).mean() * 100)
    return out


def report(conn: sqlite3.Connection, period: str) -> dict:  # Phase 2 report (kept)
    d = pd.read_sql_query("SELECT * FROM recs", conn)
    if d.empty:
        return {"empty": True}
    d["created"] = pd.to_datetime(d["created_at"])
    closed = d[d["status"] == "closed"].copy()
    out = {"total": len(d), "by_status": d["status"].value_counts().to_dict(),
           "by_decision": d["decision"].value_counts().to_dict(), "periods": [], "groups": {}}
    if closed.empty:
        return out
    closed["period"] = closed["created"].dt.to_period("W" if period == "weekly" else "M").astype(str)
    for p, g in closed.groupby("period"):
        out["periods"].append({"period": p, "all": _perf(g), "actionable": _perf(g[g["actionable"] == 1])})
    out["overall_all"] = _perf(closed)
    out["overall_actionable"] = _perf(closed[closed["actionable"] == 1])
    for key in ("regime", "instrument", "style"):
        out["groups"][key] = {str(k): _perf(g) for k, g in closed.groupby(key)}
    bins = pd.cut(closed["p_t1"], [0, .2, .35, .5, .65, 1.0], include_lowest=True)
    out["calibration"] = [(str(b), float(g["p_t1"].mean()), float(g["hit_t1"].mean()), len(g))
                          for b, g in closed.groupby(bins, observed=True)]
    return out
