"""Technical agent CLI.

  .venv/bin/python cli.py analyze RELIANCE --equity 500000
  .venv/bin/python cli.py analyze NIFTY BANKNIFTY --no-backtest
  .venv/bin/python cli.py analyze HDFCBANK --equity 500000 --llm     # adds an LLM write-up of the computed facts
  .venv/bin/python cli.py backtest TCS INFY
  .venv/bin/python cli.py recommend RELIANCE --equity 500000 [--claude]   # Phase 2 A-L report, recorded as paper
  .venv/bin/python cli.py journal update        # score recorded recommendations against later prices
  .venv/bin/python cli.py journal report --period weekly|monthly
  .venv/bin/python cli.py phase4 --equity 500000     # audit, strategies, mean reversion, calibration, walk-forward, scan, dashboard
  .venv/bin/python cli.py scan --equity 500000       # market-wide scanner only (validated families only)
  .venv/bin/python cli.py journal dashboard
  .venv/bin/python cli.py generate-signals --universe nifty500 --style swing --json [--out f.json] [--capital 500000]
  .venv/bin/python cli.py signal-schema              # JSON Schema of the signal contract (v1.0)
  .venv/bin/python cli.py nifty-options [--lots 1] [--capital 500000]   # NIFTY only: CALL/PUT/BOTH + test paper order
  .venv/bin/python cli.py nifty-options --status     # mark NIFTY paper orders + shadow SKIPs (fills only while market open)
  .venv/bin/python cli.py nifty-options --review     # outcomes of every recommendation by confidence
  .venv/bin/python cli.py regime [--json]            # in-regime-daily: ALLOW / RESTRICT / CASH posture for new long risk
  .venv/bin/python cli.py regime --backfill-oi       # fetch NSE participant-wise OI history (once; then daily top-up)
  .venv/bin/python cli.py regime --test              # does the pre-registered posture improve MR-extension / families?
  .venv/bin/python cli.py upstox                     # Upstox read-only data: token, expiry, live NIFTY quote + chain
Exit codes for generate-signals: 0 ok (incl. NO_TRADE), 1 unexpected error, 2 data quality FAIL, 3 output failed schema.

Output is printed only; nothing is written to reports/.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tech import engine, report  # noqa: E402


def load_cfg() -> dict:
    with open(ROOT / "config.yaml") as fh:
        return yaml.safe_load(fh)


def cmd_analyze(a, cfg) -> int:
    equity = a.equity or cfg["risk"]["equity_inr"]
    if a.risk:
        if a.risk > cfg["risk"]["max_risk_pct"]:
            print(f"--risk {a.risk}% exceeds max {cfg['risk']['max_risk_pct']}%; using max")
        cfg["risk"]["risk_pct"] = min(a.risk, cfg["risk"]["max_risk_pct"])
    for sym in a.symbols:
        ctx = engine.run(sym, cfg, ROOT, equity, with_derivs=not a.no_derivs, with_backtest=not a.no_backtest)
        text = report.render(ctx, cfg)
        print(text)
        if a.llm and not ctx.get("fatal"):
            from tech import llm
            print("\n---\n## LLM write-up (from the computed facts above only)\n")
            print(llm.write_up(text, cfg, ROOT))
        print("\n" + "=" * 100 + "\n")
    return 0


def cmd_backtest(a, cfg) -> int:
    from tech import data, quant
    print("| Symbol | Period | Trades | Win% | Exp (R) | PF | MaxDD | Sharpe | Sortino | Strategy | Buy&Hold |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sym in a.symbols:
        inst = data.resolve(sym, cfg)
        d = data.fetch(inst.yf, "1d")
        bt = quant.backtest(d, cfg, "futures" if inst.kind == "index" else "equity_delivery",
                            "futures" if a.shorts or inst.kind == "index" else None, cfg["structure"]["swing_k"]["1d"])
        if not bt.get("trades"):
            print(f"| {sym} | - | 0 | | | | | | | | {bt.get('note') or bt.get('error')} |")
            continue
        print(f"| {sym} | {bt['period'][0]}→{bt['period'][1]} | {bt['trades']} | {bt['win_rate']:.0f} | {bt['expectancy_r']:+.2f} | "
              f"{bt['profit_factor']:.2f} | {bt['max_dd_pct']:.1f}% | {bt['sharpe'] or 0:.2f} | {bt['sortino'] or 0:.2f} | "
              f"{bt['total_return_pct']:+.1f}% | {bt['buy_hold_pct']:+.1f}% |")
    print("\nIn-sample, fixed untuned rules, costs+slippage included, current index members (survivorship bias).")
    return 0


def cmd_recommend(a, cfg) -> int:
    from tech import pipeline, report2
    equity = a.equity or cfg["risk"]["equity_inr"]
    if a.risk:
        cfg["risk"]["risk_pct"] = min(a.risk, cfg["risk"]["max_risk_pct"])
    if a.pool:
        cfg["history"]["pool"] = a.pool
    for sym in a.symbols:
        res = pipeline.run(sym, cfg, ROOT, equity, use_claude=a.claude, with_derivs=not a.no_derivs,
                           walk_forward=not a.no_wf, use_ml=not a.no_ml, record=not a.no_record)
        print(report2.render(res, cfg))
        print("\n" + "=" * 100 + "\n")
    return 0


def cmd_journal(a, cfg) -> int:
    from tech import journal, report2
    conn = journal.connect(cfg, ROOT)
    if a.action == "update":
        print(journal.update(conn, cfg, ROOT))
    elif a.action == "dashboard":
        from tech import phase4
        print(phase4.render_dashboard(journal.dashboard(conn)))
    else:
        print(report2.render_journal(journal.report(conn, a.period), a.period))
    return 0


def cmd_phase4(a, cfg) -> int:
    from tech import phase4
    print(phase4.run_all_reports(cfg, ROOT, a.equity or cfg["risk"]["equity_inr"], record=not a.no_record))
    return 0


def cmd_scan(a, cfg) -> int:
    from tech import journal, phase4, scanner
    r50 = phase4.research_universe("nifty50", cfg, ROOT)
    r500 = phase4.research_universe("nifty500", cfg, ROOT)
    s = scanner.scan(r500["bars"], r500["trades"], r500["val"], r50["val"], cfg, a.equity or cfg["risk"]["equity_inr"],
                     cfg["scanner"]["top"])
    ids = [] if a.no_record else journal.record_scan(journal.connect(cfg, ROOT), s, cfg)
    print(phase4.render_scan(s, ids))
    return 0


def cmd_generate(a, cfg) -> int:
    import json as _json
    import warnings
    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.ERROR)
    for n in ("yfinance", "peewee", "urllib3"):
        logging.getLogger(n).setLevel(logging.CRITICAL)
    from tech import signal_schema, signals
    try:
        rep, code = signals.generate(a.universe, a.style, cfg, ROOT, capital=a.capital,
                                     deep_k=cfg["signals"]["deep_evidence"] if a.deep is None else a.deep,
                                     top_n=a.top or cfg["signals"]["top_n"], use_claude=a.claude, instrument=a.instrument)
    except Exception as e:                        # never emit a half-formed plan
        rep, code = {"schema_version": signal_schema.SCHEMA_VERSION, "agent": "technical_agent",
                     "error": f"{type(e).__name__}: {e}"}, 1
    text = _json.dumps(rep, indent=None if a.json else 2, default=str, allow_nan=False)
    if a.out:
        Path(a.out).write_text(text)
    if a.json or not a.out:
        print(text)
    return code


def cmd_schema(a, cfg) -> int:
    import json as _json
    from tech import signal_schema
    signal_schema.write_schema(ROOT)
    print(_json.dumps(signal_schema.json_schema(a.version), indent=2))
    return 0


def cmd_chain(a, cfg) -> int:
    import json as _json
    from datetime import datetime
    from tech import derivatives, options as O, data as D
    nse = derivatives.NSE(cfg["derivatives"]["user_agent"], cfg["derivatives"]["timeout_s"])
    sym = a.symbol.upper()
    is_idx = sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
    chain = O.fetch_chain(nse, sym, is_idx, None if a.expiry == "nearest" else a.expiry)
    if not chain:
        print(f"no option chain for {sym}")
        return 2
    now = datetime.now(D.IST)
    t = O.table(chain, a.strikes or cfg["options"]["strikes_each_side"], cfg, now)
    fr = O.freshness(chain, now, cfg)
    conn = O.snapshot_db(ROOT, cfg)
    O.store_snapshot(conn, chain)
    if a.json:
        print(_json.dumps({"freshness": fr, **t}, default=str))
    else:
        print(O.render_table(t))
        print(f"Freshness: {fr['status']} ({fr.get('reason', '')}); expiries: {', '.join(chain['expiries'][:6])}")
    return 2 if fr["status"] == "FAIL" else 0


def cmd_snapshot(a, cfg) -> int:
    from tech import derivatives, options as O
    nse = derivatives.NSE(cfg["derivatives"]["user_agent"], cfg["derivatives"]["timeout_s"])
    conn = O.snapshot_db(ROOT, cfg)
    syms = a.symbols.split(",") if a.symbols else cfg["options"]["snapshot_symbols"]
    total, bad = 0, []
    for sym in syms:
        sym = sym.strip().upper()
        is_idx = sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
        base = O.fetch_chain(nse, sym, is_idx)
        if not base:
            bad.append(sym)
            continue
        for e in (base.get("expiries") or [base["expiry"]])[:3]:          # nearest three expiries
            ch = base if e == base["expiry"] else O.fetch_chain(nse, sym, is_idx, e)
            if ch:
                total += O.store_snapshot(conn, ch)
    print(f"stored {total} option rows for {len(syms) - len(bad)} symbols; failed: {bad or 'none'}; "
          f"snapshot days now: {O.snapshot_days(conn)}")
    return 0 if not bad else 2


def cmd_regime(a, cfg) -> int:
    import json
    import warnings
    warnings.filterwarnings("ignore")
    from tech import history, phase4, regime
    bars, ind, _secs, _note, _m = phase4.load("nifty500", cfg, ROOT)
    sessions = [d.date() for d in bars["^NSEI"].index if d.year >= 2017]
    if a.backfill_oi:
        print("participant OI backfill:", regime.backfill_participant_oi(ROOT, cfg, sessions))
    else:                                          # daily top-up: only the last few sessions
        regime.backfill_participant_oi(ROOT, cfg, sessions[-10:], verbose=False)
    fd = [] if a.offline else regime.store_fii_dii(ROOT, cfg)
    pn = regime.panel(bars, ind, history.daily(cfg["vix"], cfg, ROOT), cfg, regime.positioning(ROOT, cfg))
    last = bars["^NSEI"].index[-1]
    have = sum(1 for t, d in bars.items() if not t.startswith("^") and t in ind and len(d) and d.index[-1] == last)
    cov = {"members_today": have, "universe": len(ind), "pct": have / max(len(ind), 1) * 100}
    d = regime.today(pn, cfg, fd, cov)
    if a.json:
        print(json.dumps(d, indent=2, default=str))
    else:
        print(regime.render_today(d))
    if a.test:
        from tech import meanrev
        r500 = phase4.research_universe("nifty500", cfg, ROOT)
        raw = phase4._cache(ROOT, "mr_raw500", [r500["last"], "v2"], lambda: meanrev.signal_grid(
            r500["bars"], cfg, r500["industry"], r500["sectors"]))
        P = meanrev.PRIMARY
        mr = raw[(raw.signal == P[0]) & (raw["filter"] == P[1]) & (raw.hold == P[2])].copy()
        mr["sector"] = mr["ticker"].map(r500["industry"]).fillna("other")
        evs = [regime.evaluate(mr, pn, cfg, "E2 MR-extension (forward-test lead): ext<-2.5ATR, stock & Nifty > EMA200, 10d")]
        tr = r500["trades"]
        for fam, g in tr[tr.canonical].groupby("family"):
            evs.append(regime.evaluate(g, pn, cfg, f"{fam} (canonical variant, Nifty 500)"))
        ps = {e["name"]: e["allow_minus_rest"]["p"] for e in evs if e["allow_minus_rest"]}
        adj = __import__("tech.research", fromlist=["holm"]).holm(ps)
        print("\n" + regime.render_eval(evs, pn, regime.positioning_test(mr, pn)))
        print("\nHolm-adjusted p (ALLOW beats the rest), across all " + str(len(ps)) + " trade sets: "
              + "; ".join(f"{k.split(' ')[0]} {v:.3f}" for k, v in adj.items()))
    return 0


def cmd_nifty_options(a, cfg) -> int:
    import warnings
    warnings.filterwarnings("ignore")
    from tech import nifty_options as N
    import json as _json
    from datetime import datetime
    if a.review:
        print(N.render_review(N.review(cfg, ROOT)))
        return 0
    if a.status:
        rows = N.status(cfg, ROOT)
        if not rows:
            print("no open NIFTY paper orders")
        for r in rows:
            print(f"#{r['id']} {r['contract']} [{r['status']}] spot {r['spot']}: {r['note']}")
        res = None
        if a.html:                                 # reuse today's premarket result for the page header
            j = Path(a.html).with_suffix(".json")
            res = _json.loads(j.read_text()) if j.exists() else None
    else:
        news = None
        if a.news_json and Path(a.news_json).exists() and Path(a.news_json).stat().st_size:
            try:
                news = _json.loads(Path(a.news_json).read_text())
            except ValueError:
                news = {"error": "news JSON unreadable"}
        res = N.recommend(cfg, ROOT, a.style, a.lots, a.capital, place=not a.no_order, news=news)
        print(N.render(res))
        if a.html:
            Path(a.html).with_suffix(".json").write_text(_json.dumps(res, default=str))
    if a.html:
        Path(a.html).write_text(N.render_html(res, N.orders(cfg, ROOT), datetime.now().strftime("%Y-%m-%d %H:%M")))
    return 2 if res and res.get("error") else 0


def cmd_symmetry(a, cfg) -> int:
    import warnings
    warnings.filterwarnings("ignore")
    from tech import phase4
    print(phase4.render_symmetry(cfg, ROOT))
    return 0


def cmd_upstox(a, cfg) -> int:
    """Read-only check: token, expiry, and one live quote + option chain. Never prints the token."""
    from tech import upstox as U
    ok, why = U.status()
    c = U.claims() if U.token() else {}
    exp = U.expires_at()
    print(f"Upstox: {'READY' if ok else 'NOT USED'} ({why})")
    if c:
        print(f"  token: {'extended (read-only, ~1 year)' if c.get('isExtended') else 'daily'}; expires {exp:%Y-%m-%d %H:%M} IST" if exp else "  token: no expiry claim")
    print(f"  option_chain: {U.use('option_chain')} · intraday_bars: {U.use('intraday_bars')}  (config.yaml upstox:)")
    if not ok:
        print("  fallback in use: NSE public option chain + yfinance bars")
        return 0
    px = U.ltp([U.INDEX_KEYS["NIFTY"], U.INDEX_KEYS["INDIAVIX"]])
    print("  LTP:", ", ".join(f"{k.split('|')[1]} {v:,.2f}" for k, v in px.items()) or "none returned")
    got = U.nse_rows("NIFTY")
    if got:
        rows, spot, e, ts, exps = got
        print(f"  NIFTY chain: expiry {e}, {len(rows)} strikes, spot {spot}, server time {ts} IST, next expiries {exps[1:4]}")
    else:
        print("  NIFTY chain: none returned (NSE fallback would be used)")
    return 0


def cmd_ingest(a, cfg) -> int:
    """Research data only; prints a summary and the paths written."""
    import json
    from datetime import date
    from tech.ingest import build as B
    P = B.Paths(ROOT, cfg)
    start = date.fromisoformat(a.start or cfg["ingest"]["start"])
    end = date.fromisoformat(a.end) if a.end else date.today()
    rep = {}
    steps = ["daily", "fo", "intraday", "build"] if a.what == "all" else [a.what]
    for st in steps:
        print(f"== ingest {st} ...", flush=True)
        if st == "daily":
            rep["daily"] = B.fetch_daily(cfg, P, start, end)
        elif st == "fo":
            rep["fo_fetch"] = B.fetch_fo(cfg, P, start, end)
            rep["fo_build"] = B.build_fo(cfg, P, a.workers)
        elif st == "intraday":
            rep["intraday_fetch"] = B.fetch_intraday(cfg, P)
        elif st == "build":
            rep["build"] = B.build_bars(cfg, P, a.csv)
    f = B.write_report(P, rep)
    print(json.dumps(rep, indent=1, default=str)[:20000])
    print(f"\ncoverage report: {f}\noutput dir: {P.out}")
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Institutional-style technical analysis for NSE stocks and indices")
    sub = p.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="full A-H analysis with scenarios, score, sizing and decision")
    an.add_argument("symbols", nargs="+", help="NSE symbol (RELIANCE) or NIFTY / BANKNIFTY / FINNIFTY")
    an.add_argument("--equity", type=float, help="account equity in INR (needed for position sizing)")
    an.add_argument("--risk", type=float, help="risk per trade in %% (default 0.5, capped at 1.0)")
    an.add_argument("--no-derivs", action="store_true", help="skip NSE option chain / futures")
    an.add_argument("--no-backtest", action="store_true")
    an.add_argument("--llm", action="store_true", help="add an OpenAI write-up using the role prompt (prompts/role.md)")
    bt = sub.add_parser("backtest", help="backtest the daily rule across symbols")
    bt.add_argument("symbols", nargs="+")
    bt.add_argument("--shorts", action="store_true", help="include short trades (assumes futures)")
    rc = sub.add_parser("recommend", help="Phase 2: analogs, probabilities, ML, optional Claude review, A-L report")
    rc.add_argument("symbols", nargs="+")
    rc.add_argument("--equity", type=float)
    rc.add_argument("--risk", type=float)
    rc.add_argument("--claude", action="store_true", help="ask Claude to review the evidence (uses the API; cached)")
    rc.add_argument("--pool", choices=["self", "nifty50"], help="analog/ML pool (default from config)")
    rc.add_argument("--no-derivs", action="store_true")
    rc.add_argument("--no-wf", action="store_true", help="skip walk-forward validation (faster; decision capped at WAIT)")
    rc.add_argument("--no-ml", action="store_true")
    rc.add_argument("--no-record", action="store_true", help="don't write this run to the journal")
    jn = sub.add_parser("journal", help="paper-trade journal: update outcomes or print performance")
    jn.add_argument("action", choices=["update", "report", "dashboard"])
    jn.add_argument("--period", choices=["weekly", "monthly"], default="weekly")
    p4 = sub.add_parser("phase4", help="strategy discovery: audit, 7 families, mean reversion, calibration, walk-forward, scan")
    p4.add_argument("--equity", type=float)
    p4.add_argument("--no-record", action="store_true")
    sc = sub.add_parser("scan", help="market-wide scanner (only validated strategy families can produce candidates)")
    sc.add_argument("--equity", type=float)
    sc.add_argument("--no-record", action="store_true")
    gs = sub.add_parser("generate-signals", help="machine-readable trade signals (JSON contract v1.0); never executes")
    gs.add_argument("--universe", choices=["nifty50", "nifty500", "indices"], required=True)
    gs.add_argument("--style", choices=["intraday", "btst", "swing"], required=True)
    gs.add_argument("--json", action="store_true", help="compact JSON only on stdout")
    gs.add_argument("--out", help="also write the JSON to this file")
    gs.add_argument("--capital", type=float, help="trading capital in INR (overrides signals.capital_inr)")
    gs.add_argument("--claude", action="store_true", help="Claude review of ACTIONABLE/CONDITIONAL signals (can only add caution)")
    gs.add_argument("--deep", type=int, help="number of top signals to enrich with multi-timeframe evidence")
    gs.add_argument("--top", type=int)
    gs.add_argument("--instrument", choices=["equity", "option", "both"], default="equity",
                    help="option/both add CE (bullish) / PE (bearish) buy plans; output schema v1.1")
    ch = sub.add_parser("chain", help="print the CE/PE option chain table for a symbol")
    ch.add_argument("symbol")
    ch.add_argument("--expiry", default="nearest", help="nearest or an NSE expiry like 08-Dec-2026")
    ch.add_argument("--strikes", type=int, help="strikes each side of ATM")
    ch.add_argument("--json", action="store_true")
    snp = sub.add_parser("chain-snapshot", help="store today's option chains (run daily after 15:30 IST to build history)")
    snp.add_argument("--symbols", help="comma list (default: options.snapshot_symbols)")
    sc2 = sub.add_parser("signal-schema", help="print the JSON Schema of the signal contract")
    sc2.add_argument("--version", choices=["1.0", "1.1"], default="1.0")
    rg = sub.add_parser("regime", help="in-regime-daily: market posture (ALLOW/RESTRICT/CASH) for new long risk")
    rg.add_argument("--json", action="store_true")
    rg.add_argument("--test", action="store_true", help="evaluate the posture against historical trades")
    rg.add_argument("--backfill-oi", action="store_true", help="fetch NSE participant-wise OI history since 2017")
    rg.add_argument("--offline", action="store_true", help="skip live NSE FII/DII fetch")
    no = sub.add_parser("nifty-options", help="NIFTY 50 only: CALL/PUT/BOTH lean + test PAPER option order(s)")
    no.add_argument("--style", choices=["intraday", "btst", "swing"], default="swing")
    no.add_argument("--lots", type=int, default=1, help="lots per leg for the test order (0 = size from --capital)")
    no.add_argument("--capital", type=float, help="capital in INR for risk-based lot sizing (shown alongside)")
    no.add_argument("--no-order", action="store_true", help="recommend only; don't record paper orders")
    no.add_argument("--status", action="store_true", help="mark open NIFTY paper orders to the live chain")
    no.add_argument("--review", action="store_true", help="outcomes of all recommendations (real + shadow SKIPs) by confidence")
    no.add_argument("--html", help="also write a paper-order page (HTML) to this path")
    no.add_argument("--news-json", help="News agent `market --json` output to fold into the confidence matrix")
    sub.add_parser("symmetry", help="P10.4: bullish (CE) vs bearish (PE) strategy validation, reported separately")
    ig = sub.add_parser("ingest", help="free-data pipeline: NSE/yfinance/aeron7 -> aligned 5m/15m/1h/4h Parquet")
    ig.add_argument("what", choices=["daily", "fo", "intraday", "build", "all"],
                    help="daily=index+VIX, fo=bhavcopy+IV, intraday=aeron7+yfinance, build=align+write, all=everything")
    ig.add_argument("--start", help="YYYY-MM-DD (default: ingest.start)")
    ig.add_argument("--end", help="YYYY-MM-DD (default: today)")
    ig.add_argument("--csv", action="store_true", help="also write bars as CSV")
    ig.add_argument("--workers", type=int, default=4)
    sub.add_parser("upstox", help="check the Upstox read-only market-data connection (token, expiry, live quote)")
    a = p.parse_args(argv)
    cfg = load_cfg()
    return {"analyze": cmd_analyze, "backtest": cmd_backtest, "recommend": cmd_recommend,
            "journal": cmd_journal, "phase4": cmd_phase4, "scan": cmd_scan, "generate-signals": cmd_generate,
            "signal-schema": cmd_schema, "symmetry": cmd_symmetry, "nifty-options": cmd_nifty_options, "regime": cmd_regime,
            "chain": cmd_chain, "chain-snapshot": cmd_snapshot, "ingest": cmd_ingest,
            "upstox": cmd_upstox}[a.cmd](a, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
