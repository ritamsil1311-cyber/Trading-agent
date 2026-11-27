"""Phase 2 orchestration: data -> technical/quant -> history/ML -> Claude -> decision/risk -> journal.

Python owns every number. Claude gets the finished numbers and can only lower the decision.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import pandas as pd

from tech import engine, history, journal, ml, optimizer, probability, quant, similarity as sim


def _template(ctx: dict, side: str, H: int) -> dict:
    s = ctx["sides"][side]["setup"]
    return {"side": 1 if side == "bull" else -1, "stop_atr": round(s.risk / ctx["quant"]["atr"], 2),
            "r_mults": [round(x, 2) for x in s.rr], "t2_r": round(s.rr[1], 2), "horizon": H}


def _cached(root: Path, name: str, key_obj, fn):
    d = root / "data" / "cache" / name
    d.mkdir(parents=True, exist_ok=True)
    f = d / (hashlib.sha256(json.dumps(key_obj, sort_keys=True, default=str).encode()).hexdigest()[:16] + ".pkl")
    if f.exists():
        return pickle.loads(f.read_bytes())
    v = fn()
    f.write_bytes(pickle.dumps(v))
    return v


def run(symbol: str, cfg: dict, root: Path, equity: float | None, use_claude: bool = False,
        with_derivs: bool = True, walk_forward: bool = True, use_ml: bool = True, record: bool = True,
        fetch=None, claude_client=None, ctx: dict | None = None) -> dict:
    if cfg.get("mode", "paper") != "paper":
        raise RuntimeError("mode must be 'paper': live execution is not supported")
    ctx = ctx or engine.run(symbol, cfg, root, equity, with_derivs=with_derivs, with_backtest=False)
    out = {"ctx": ctx}
    if ctx.get("fatal"):
        return out
    inst = ctx["inst"]
    H = cfg["similarity"]["max_hold_bars"]

    # Layer 3: historical pool, features, analogs, probabilities, ML
    tickers = history.pool_tickers(inst, cfg, root)
    bars = history.load_pool(tickers, cfg, root, fetch)
    bench_df = bars.get("^NSEI")
    if bench_df is None:
        bench_df = history.daily("^NSEI", cfg, root, fetch)
    if inst.yf not in bars:
        out["fatal"] = f"no daily history for {inst.yf}"
        return out
    pool = sim.build_pool(bars, bench_df, cfg)
    table = pool.table()
    own = pool.feats[inst.yf]
    query, qdate = own.iloc[-1], own.index[-1]
    cutoff = sim.resolved_cutoff(own.index, H)
    out["pool"] = {"tickers": len(pool.feats), "rows": len(table), "from": str(table["date"].min().date()),
                   "to": str(table["date"].max().date()), "survivorship_note": cfg["history"]["pool"] == "nifty50"}
    out["query_features"] = query

    hist, wf, analogs = {}, {}, {}
    for side in ("bull", "bear"):
        tpl = _template(ctx, side, H)
        seg = ctx["sides"][side]["sizing"].get("segment") or ("futures" if inst.kind == "index" else "equity_delivery")
        cost = quant.round_trip_pct(ctx["price"], max(1, ctx["sides"][side]["sizing"].get("qty") or 100), seg, cfg)
        an = sim.find(table, query, qdate, tpl["side"], cfg, cutoff_bars_date=cutoff)
        ao = probability.analog_outcomes(pool, an, tpl["side"], tpl["stop_atr"], tpl["r_mults"], H, cost)
        hist[side] = probability.summarise(ao, cfg)
        hist[side]["template"] = tpl
        hist[side]["cost_pct_round_trip"] = cost
        analogs[side] = an.head(10)[["ticker", "date", "dist"]] if len(an) else an
        hist[side]["avg_distance"] = float(an["dist"].mean()) if len(an) else None
    sc = {s: ctx["sides"][s]["score"]["total"] for s in ("bull", "bear")}
    best = "bull" if sc["bull"] >= sc["bear"] else "bear"          # same rule as setups.decide
    if walk_forward:
        tpl = hist[best]["template"]
        wf = _cached(root, "walkforward", [sorted(pool.feats), str(qdate.date()), tpl, cfg["probability"], cfg["similarity"]],
                     lambda: probability.walk_forward(pool, table, tpl["side"], tpl["stop_atr"], tpl["r_mults"], cfg,
                                                      hist[best]["cost_pct_round_trip"]))
    out.update(hist=hist, wf=wf, analogs=analogs, best_side=best)

    ml_out = ml.run(pool, inst.yf, hist[best]["template"], cfg, root) if use_ml else None
    out["ml"] = ml_out

    # Layer 5 (Python): optimisation and decision
    opts = {s: optimizer.optimise(s, ctx, hist[s], wf if s == best else None, ml_out if s == best else None, cfg)
            for s in ("bull", "bear")}
    py_dec, py_why = optimizer.python_decision(ctx, opts[best], wf)
    out.update(opts=opts, python_decision=(py_dec, py_why))

    missing = ["order flow (bid/ask, delta, CVD, depth)", "gamma exposure"]
    if not ctx["profiles"].get("composite"):
        missing.append("intraday volume profile and VWAP (no volume for this ticker)")
    missing += [m for m in ctx["deriv"].get("missing", []) if "gamma" not in m]
    if not ml.HAVE_XGB:
        missing.append("XGBoost (libomp not installed); sklearn gradient boosting used instead")
    missing.append("historical matching uses daily features only (intraday history is ~60 days)")
    out["missing"] = missing

    # Layer 4: Claude
    claude = None
    if use_claude:
        from tech import claude_engine
        best_score = ctx["sides"][best]["score"]["total"]
        if best_score < cfg["claude"]["skip_below_score"]:
            claude = {"accepted": False, "problems": [f"skipped: best score {best_score} below threshold"], "cached": False}
        else:
            payload = claude_engine.build_payload(ctx, {s: {k: v for k, v in h.items()} for s, h in hist.items()} |
                                                  {"walk_forward": {k: v for k, v in (wf or {}).items() if k != "by_fold"}},
                                                  ml_out, opts, (py_dec, py_why), missing)
            out["payload"] = payload
            claude = claude_engine.assess(payload, cfg, root, client=claude_client)
            if claude.get("usage"):
                claude["cost_usd"] = claude_engine.cost_usd(claude["usage"])
    out["claude"] = claude
    final, combine_note = optimizer.combine(py_dec, best, claude)
    out["final"] = (final, combine_note)

    if record:
        conn = journal.connect(cfg, root)
        out["journal_id"] = journal.record(
            conn, ctx, opts[best], final, py_dec,
            claude["result"]["decision"] if claude and claude.get("accepted") else None,
            hist[best], ml_out, qdate, {"mode": cfg["mode"], "py_reasons": py_why, "combine": combine_note})
    return out
