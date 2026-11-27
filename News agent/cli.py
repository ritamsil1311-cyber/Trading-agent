"""Command-line entry point.  python cli.py <command> --help"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Any

from settings import load_config, load_symbols, setup_logging
from store import db

log = logging.getLogger("cli")


def _d(s: str) -> date:
    return date.fromisoformat(s)


# ------------------------------------------------------------------ backfill

def cmd_backfill(args: argparse.Namespace, cfg: dict) -> int:
    from collectors.base import CollectorBlocked
    from collectors.bse import BSECollector
    from extract.extractor import is_order_candidate
    from prices import fundamentals, loader

    syms = load_symbols(args.symbols)
    conn = db.connect(cfg["db_path"])
    until = min(args.to, date.today())
    bse = BSECollector(cfg, {s["symbol"]: s["bse_code"] for s in syms})
    pdf_mode = cfg["bse"].get("pdf_download", "none")   # none | candidates | all

    def one(sym: str) -> None:
        items = bse.fetch(sym, args.from_, until)
        known = {r["id"] for r in conn.execute("SELECT id FROM announcements WHERE symbol=?", (sym,))}
        new = [it for it in items if it.id not in known]
        n_pdf = 0
        for it in new:
            if pdf_mode == "all" or (pdf_mode == "candidates"
                                     and is_order_candidate(it.category, it.headline, "")):
                txt = bse.attach_text(it)
                if txt:
                    it.body = (it.body + "\n\n" + txt).strip()
                    n_pdf += 1
        ins = db.insert_items(conn, new)
        log.info("%s: %d fetched, %d new, %d inserted, %d PDFs parsed", sym, len(items), len(new), ins, n_pdf)

    failed: list[str] = []
    for s in syms:
        sym = s["symbol"]
        if not args.skip_announcements:
            try:
                one(sym)
            except CollectorBlocked as e:
                log.error("BSE blocked while fetching %s: %s. Stopping BSE backfill.", sym, e)
                return 2
            except Exception as e:   # one bad symbol/transient error must not kill the whole run
                log.error("BSE fetch failed for %s: %s (will retry once at the end)", sym, e)
                failed.append(sym)
        if not args.skip_prices:
            loader.load(conn, sym, args.from_ - timedelta(days=60), until, cfg["prices"]["suffix"])
            fundamentals.load_revenue(conn, sym, cfg["prices"]["suffix"])
    still_failed = []
    for sym in failed:
        try:
            one(sym)
        except Exception as e:
            log.error("BSE retry failed for %s: %s", sym, e)
            still_failed.append(sym)
    if not args.skip_prices:
        loader.load(conn, cfg["prices"]["benchmark"], args.from_ - timedelta(days=60), until)
    if still_failed:
        log.error("symbols with no announcements fetched: %s", still_failed)
        return 1
    return 0


# ------------------------------------------------------------------ extract

def cmd_extract(args: argparse.Namespace, cfg: dict) -> int:
    from extract.extractor import (LLMRefusal, make_llm, extract_text, is_order_candidate,
                                   name_variants, order_pct)
    from prices.fundamentals import revenue_as_of

    conn = db.connect(cfg["db_path"])
    names = {s["symbol"]: s["company_name"] for s in load_symbols(args.symbols)}
    llm = make_llm(cfg["llm"])
    pv = cfg["llm"]["extraction_prompt_version"]
    blind = args.blind or cfg["extract"].get("blind_mode", False)
    only_orders = "order_win" in (cfg["extract"].get("event_types_filter") or []) and not args.all
    rows = db.get_announcements(conn, symbol=args.symbol, include_live_only=False)
    rows = [r for r in rows if not only_orders or is_order_candidate(r["category"], r["headline"], r["body"] or "")]
    if args.limit:
        rows = rows[-args.limit:] if args.latest else rows[:args.limit]
    log.info("extracting %d announcements (blind=%s, model=%s)", len(rows), blind, llm.model)
    out = []
    for r in rows:
        try:
            res = extract_text(conn, llm, symbol=r["symbol"], headline=r["headline"],
                               category=r["category"] or "", text=r["body"] or "", prompt_version=pv,
                               blind=blind, names=name_variants(names.get(r["symbol"], ""), r["symbol"]),
                               max_chars=cfg["llm"]["max_source_chars"])
        except LLMRefusal as e:
            log.error("refused %s: %s", r["id"], e); continue
        except Exception as e:
            log.error("extraction failed for %s: %s", r["id"], e); continue
        pub = datetime.fromisoformat(r["published_at"])
        pct = order_pct(res.extraction, revenue_as_of(conn, r["symbol"], pub))
        ext = res.extraction.model_dump(mode="json")
        ext["order_pct_of_last_fy_revenue"] = pct
        db.upsert_extraction(conn, r["id"], ext, res.flags, res.model, pv, blind)
        out.append({"id": r["id"], "symbol": r["symbol"], "published_at": r["published_at"],
                    "headline": r["headline"], "url": r["url"], **ext, "flags": res.flags,
                    "model": res.model, "cached": res.cached})
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=1)
    for o in out:
        print(f"{o['published_at'][:16]} {o['symbol']:<10} {o['event_type']:<14} s={o['sentiment']:+d} "
              f"order={o['numbers']['order_value_cr']} pct={o['order_pct_of_last_fy_revenue']} "
              f"flags={o['flags']}")
    return 0


# ------------------------------------------------------------------ collect (live poll)

def cmd_collect(args: argparse.Namespace, cfg: dict) -> int:
    """One live poll: BSE for the last N days + RSS news (RSS is live-only, never backtested)."""
    from collectors.base import CollectorBlocked
    from collectors.bse import BSECollector
    from collectors.rss import RSSCollector

    syms = load_symbols(args.symbols)
    if args.symbol:
        syms = [s for s in syms if s["symbol"] == args.symbol]
    conn = db.connect(cfg["db_path"])
    today = date.today()
    since = today - timedelta(days=args.days)
    if not args.news_only:
        bse = BSECollector(cfg, {s["symbol"]: s["bse_code"] for s in syms if s["bse_code"]})
        for s in syms:
            if not s["bse_code"]:
                log.info("%s has no BSE code (not BSE-listed); news only", s["symbol"])
                continue
            try:
                n = db.insert_items(conn, bse.fetch(s["symbol"], since, today))
                log.info("BSE %s: %d new", s["symbol"], n)
            except CollectorBlocked as e:
                log.error("BSE blocked: %s", e); break
            except Exception as e:
                log.error("BSE %s failed: %s", s["symbol"], e)
    items = RSSCollector(cfg, syms).fetch(None, since, today)
    n = db.insert_items(conn, items)
    log.info("RSS: %d items, %d new", len(items), n)
    if args.print:
        for it in sorted(items, key=lambda i: i.published_at, reverse=True):
            print(f"{it.published_at.astimezone().strftime('%Y-%m-%d %H:%M')} {it.symbol:<10} "
                  f"[{it.source[4:]}] {it.headline[:110]}")
    return 0


# ------------------------------------------------------------------ analyze

def cmd_analyze(args: argparse.Namespace, cfg: dict) -> int:
    from analyze.analyzer import analyze
    from extract.extractor import make_llm
    from prices import loader

    syms = {s["symbol"]: s for s in load_symbols(args.symbols)}
    targets = args.symbol or list(syms)
    as_of = (datetime.fromisoformat(args.as_of) if args.as_of else datetime.now(timezone.utc))
    if as_of.tzinfo is None:
        from collectors.base import IST
        as_of = as_of.replace(tzinfo=IST)
    conn = db.connect(cfg["db_path"])
    llm = make_llm(cfg["llm"])
    acfg = cfg["analysis"]
    fsnaps = fundamentals_for(conn, list(syms.values()), as_of, cfg)
    results = []
    for sym in targets:
        if db.get_prices(conn, sym).empty or not args.as_of:
            loader.load(conn, sym, as_of.date() - timedelta(days=120), as_of.date(), cfg["prices"]["suffix"])
        try:
            a = analyze(conn, llm, sym, as_of, company=syms.get(sym, {}).get("company_name", ""),
                        lookback_days=acfg["lookback_days"], max_items=acfg["max_items"],
                        prompt_version=cfg["llm"]["analysis_prompt_version"], fundamentals=fsnaps.get(sym))
        except Exception as e:
            log.error("analysis failed for %s: %s", sym, e)
            continue
        results.append(a.model_dump(mode="json"))
        pc = a.price_context
        print(f"\n=== {sym}  lean={a.lean.upper()}  confidence={a.confidence}  "
              f"priced_in={a.possibly_priced_in}  5d={pc['ret_5d_pct']}% 20d={pc['ret_20d_pct']}% "
              f"vol={pc['vol_5d_vs_20d']}x  items={a.n_items}  model={a.model}")
        for label, xs in (("+", a.bullish_factors), ("-", a.bearish_factors), ("?", a.unknowns)):
            for x in xs:
                print(f"  {label} {x}")
        if a.priced_in_reason:
            print(f"  priced-in: {a.priced_in_reason}")
        for u in a.source_urls[:4]:
            print(f"  src: {u}")
        if a.flags:
            print(f"  flags: {a.flags}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=1)
    return 0


# ------------------------------------------------------------------ compare models

def cmd_compare(args: argparse.Namespace, cfg: dict) -> int:
    """Run the same point-in-time analysis with several LLM providers on identical inputs."""
    import csv
    from analyze.analyzer import analyze
    from collectors.base import IST
    from extract.extractor import make_llm

    syms = {s["symbol"]: s for s in load_symbols(args.symbols)}
    targets = args.symbol or list(syms)
    as_of = datetime.fromisoformat(args.as_of) if args.as_of else datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=IST)
    conn = db.connect(cfg["db_path"])
    acfg = cfg["analysis"]
    providers = args.providers or cfg["llm"]["compare_providers"]
    fsnaps = fundamentals_for(conn, list(syms.values()), as_of, cfg)
    res: dict[str, dict[str, dict]] = {}
    for prov in providers:
        llm = make_llm({**cfg["llm"], "provider": prov})
        for sym in targets:
            try:
                a = analyze(conn, llm, sym, as_of, company=syms[sym]["company_name"],
                            lookback_days=acfg["lookback_days"], max_items=acfg["max_items"],
                            prompt_version=cfg["llm"]["analysis_prompt_version"], fundamentals=fsnaps.get(sym))
                res.setdefault(sym, {})[prov] = a.model_dump(mode="json")
                log.info("%s %s: %s/%s", prov, sym, a.lean, a.confidence)
            except Exception as e:
                log.error("%s %s failed: %s", prov, sym, e)
    stamp = as_of.astimezone(IST).strftime("%Y-%m-%d_%H%M")
    rows = []
    for sym in targets:
        r = res.get(sym, {})
        pc = next(iter(r.values()), {}).get("price_context", {})
        row = {"symbol": sym, "ret_5d_pct": pc.get("ret_5d_pct"), "ret_20d_pct": pc.get("ret_20d_pct"),
               "vol_5d_vs_20d": pc.get("vol_5d_vs_20d")}
        for prov in providers:
            a = r.get(prov)
            row[f"{prov}_lean"] = a["lean"] if a else "FAILED"
            row[f"{prov}_confidence"] = a["confidence"] if a else ""
            row[f"{prov}_priced_in"] = a["possibly_priced_in"] if a else ""
            row[f"{prov}_n_bull"] = len(a["bullish_factors"]) if a else ""
            row[f"{prov}_n_bear"] = len(a["bearish_factors"]) if a else ""
            row[f"{prov}_model"] = a["model"] if a else ""
        leans = {row[f"{p}_lean"] for p in providers if row[f"{p}_lean"] != "FAILED"}
        row["agree"] = len(leans) == 1 and len([p for p in providers if row[f"{p}_lean"] != "FAILED"]) > 1
        rows.append(row)
    out = f"reports/compare_{stamp}"
    if args.save:
        with open(out + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        with open(out + ".json", "w") as f:
            json.dump(res, f, indent=1)
    hdr = f"{'symbol':<11}{'5d%':>7}{'20d%':>7}  " + "".join(f"{p:<26}" for p in providers) + "agree"
    print(hdr); print("-" * len(hdr))
    for row in rows:
        cells = "".join(f"{row[p + '_lean'] + '/' + str(row[p + '_confidence']) + (' PI' if row[p + '_priced_in'] is True else ''):<26}"
                        for p in providers)
        print(f"{row['symbol']:<11}{row['ret_5d_pct']!s:>7}{row['ret_20d_pct']!s:>7}  {cells}{row['agree']}")
    print("\n(PI = possibly priced in)" + (f"  wrote {out}.csv and {out}.json" if args.save else ""))
    return 0


# ------------------------------------------------------------------ pick (top-5 shortlist)

def cmd_market(args: argparse.Namespace, cfg: dict) -> int:
    """NIFTY 50 market-level news sentiment from live headlines (one LLM call, cached)."""
    from analyze import market
    from extract.extractor import make_llm
    conn = db.connect(cfg["db_path"])
    lc = {**cfg["llm"], "provider": args.provider or cfg["llm"]["provider"]}
    if lc["provider"] == "anthropic":
        lc.update(model=lc.get("market_model", lc["model"]), effort=lc.get("market_effort", lc["effort"]),
                  max_tokens=lc.get("market_max_tokens", lc["max_tokens"]))
    llm = make_llm(lc)
    r = market.analyze(conn, llm, cfg, args.hours)
    if args.json:
        print(json.dumps({k: v for k, v in r.items() if k != "items"}, default=str))
    else:
        print(market.render(r))
    return 2 if r.get("error") else 0


def cmd_pick(args: argparse.Namespace, cfg: dict) -> int:
    """Stage 1: point-in-time analysis per stock. Stage 2: each picker model ranks exactly 5."""
    from analyze.analyzer import analyze
    from analyze.picker import pick
    from collectors.base import IST
    from extract.extractor import LLMQuotaExhausted, make_llm
    from prices import loader

    syms = load_symbols(args.symbols)
    as_of = datetime.fromisoformat(args.as_of) if args.as_of else datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=IST)
    conn = db.connect(cfg["db_path"])
    acfg = cfg["analysis"]
    if not args.skip_prices:
        for s in syms:
            loader.load(conn, s["symbol"], as_of.date() - timedelta(days=120), as_of.date(), cfg["prices"]["suffix"])
    llm = make_llm({**cfg["llm"], "provider": args.analysis_provider or cfg["llm"]["provider"]})
    fsnaps = fundamentals_for(conn, syms, as_of, cfg)
    analyses = []
    for i, s in enumerate(syms, 1):
        try:
            a = analyze(conn, llm, s["symbol"], as_of, company=s["company_name"],
                        lookback_days=acfg["lookback_days"], max_items=acfg["max_items"],
                        prompt_version=cfg["llm"]["analysis_prompt_version"], fundamentals=fsnaps.get(s["symbol"]))
            analyses.append(a.model_dump(mode="json"))
            log.info("[%d/%d] %s %s/%s fund=%s val=%s gov=%s", i, len(syms), s["symbol"], a.lean, a.confidence,
                     a.fundamentals_view, a.valuation_view, a.governance_view)
        except LLMQuotaExhausted as e:
            log.error("stopping: %s", e)
            return 3
        except Exception as e:
            log.error("analysis failed for %s: %s", s["symbol"], e)
    if len(analyses) < max(5, len(syms) // 2):
        log.error("only %d of %d stocks analysed; not running the picker on a partial universe",
                  len(analyses), len(syms))
        return 4
    stamp = as_of.astimezone(IST).strftime("%Y-%m-%d_%H%M")
    as_of_txt = as_of.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
    out: dict[str, Any] = {"as_of": as_of.isoformat(), "analysis_model": llm.model, "analyses": analyses,
                           "shortlists": {}}
    for prov in args.pick_providers or cfg["llm"]["compare_providers"]:
        try:
            sl, model = pick(make_llm({**cfg["llm"], "provider": prov}), analyses, as_of_txt)
        except Exception as e:
            log.error("picker %s failed: %s", prov, e)
            continue
        out["shortlists"][prov] = {"model": model, **sl.model_dump()}
        print(f"\n######## {prov} ({model})\n{sl.market_context}\n")
        for p in sl.picks:
            print(f"{p.rank}. {p.symbol:<11} conviction={p.conviction:<6} evidence={p.evidence_strength:<18} "
                  f"priced_in={p.possibly_priced_in}\n   {p.thesis}\n   risks: {'; '.join(p.risks[:3])}")
        print(f"\nNote: {sl.overall_note}")
    if args.save:
        path = f"reports/picks_{stamp}.json"
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\nwrote {path}")
    return 0


# ------------------------------------------------------------------ fundamentals

def fundamentals_for(conn, syms: list[dict], as_of: datetime, cfg: dict) -> dict[str, dict]:
    """Point-in-time snapshots for every symbol at as_of, with same-sector peer medians."""
    from fundamentals.metrics import add_peer_medians, snapshot
    snaps = []
    for s in syms:
        try:
            snaps.append(snapshot(conn, s["symbol"], as_of, cfg.get("fundamentals")))
        except Exception as e:
            log.error("fundamentals snapshot failed for %s: %s", s["symbol"], e)
    add_peer_medians(snaps)
    return {x["symbol"]: x for x in snaps}


def cmd_fundamentals(args: argparse.Namespace, cfg: dict) -> int:
    """Load statements + shareholding + filings history, then print a point-in-time scorecard."""
    from collectors.base import IST, CollectorBlocked
    from collectors.bse import BSECollector
    from fundamentals import statements
    from fundamentals.shareholding import ShareholdingLoader
    from prices import loader

    syms = load_symbols(args.symbols)
    if args.symbol:
        syms = [s for s in syms if s["symbol"] in args.symbol]
    conn = db.connect(cfg["db_path"])
    fc = cfg["fundamentals"]
    today = date.today()
    if args.load:
        from fundamentals.metrics import FX_SYMBOL
        loader.load(conn, FX_SYMBOL, today - timedelta(days=365 * (fc["price_history_years"] + 1)), today, "")
        shl = ShareholdingLoader(cfg)
        bse = BSECollector(cfg, {s["symbol"]: s["bse_code"] for s in syms if s["bse_code"]})
        for i, s in enumerate(syms, 1):
            sym = s["symbol"]
            statements.load(conn, sym, cfg["prices"]["suffix"])
            loader.load(conn, sym, today - timedelta(days=365 * fc["price_history_years"]), today, cfg["prices"]["suffix"])
            try:
                n_sh = shl.load(conn, sym, s["bse_code"], fc["shareholding_quarters"], today)
                n_f = db.insert_items(conn, bse.fetch(sym, today - timedelta(days=fc["red_flag_days"]), today)) if s["bse_code"] else 0
            except CollectorBlocked as e:
                log.error("BSE blocked: %s", e); return 2
            except Exception as e:
                log.error("BSE load failed for %s: %s", sym, e); n_sh = n_f = 0
            log.info("[%d/%d] %s: %d shareholding quarters, %d new filings", i, len(syms), sym, n_sh, n_f)
    as_of = datetime.fromisoformat(args.as_of) if args.as_of else datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=IST)
    snaps = fundamentals_for(conn, load_symbols(args.symbols), as_of, cfg)   # peers from the full universe
    cols = [("pe", "P/E"), ("pe_hist_percentile", "PEpct"), ("peer_median_pe", "peerPE"), ("pb", "P/B"),
            ("roe_pct", "ROE%"), ("roce_pct", "ROCE%"), ("debt_to_equity", "D/E"), ("interest_coverage", "IntCov"),
            ("revenue_cagr_3y_pct", "Rev3y%"), ("implied_fcf_growth_10y_pct", "implG%"),
            ("promoter_pct", "Prom%"), ("promoter_change_4q_pp", "dProm"), ("pledged_pct_of_promoter", "Pledg%")]
    print(f"{'symbol':<11}" + "".join(f"{h:>8}" for _, h in cols) + "  red flags (12m BSE filings)")
    for s in syms:
        x = snaps.get(s["symbol"], {})
        cells = "".join(f"{str(x.get(k, '') if x.get(k) is not None else '-')[:7]:>8}" for k, _ in cols)
        rf = ", ".join(f.split(" (")[0] for f in x.get("red_flags_12m", [])) or "-"
        print(f"{s['symbol']:<11}{cells}  {rf}")
    return 0


# ------------------------------------------------------------------ backtest

def cmd_backtest(args: argparse.Namespace, cfg: dict) -> int:
    import pandas as pd
    from backtest import engine

    syms = [s["symbol"] for s in load_symbols(args.symbols)]
    conn = db.connect(cfg["db_path"])
    res, meta = engine.run(conn, syms, cfg, until=args.until)
    print(f"News backtest: {meta['symbols']} stocks, {meta['filings']} BSE filings "
          f"{meta['first']}..{meta['last']}; tune <= {meta['tune_until']} < holdout; "
          f"round-trip cost {meta['cost_pct']}%; {meta['cells_tested']} (signal, horizon) cells tested in tune")
    print("excess = abnormal return vs Nifty minus the same stock on matched random dates (pp). "
          "q = BH-adjusted tune p. net = holdout return after costs on the tune-chosen side.\n")
    if res.empty:
        print("No cells had enough events.")
        return 0
    cols = ["signal", "n_hold", "n_t", "excess_t", "q", "side", "n_h", "excess_h", "ci_lo_h", "ci_hi_h",
            "p_h_side", "net_side_h", "net_drop_h", "hit_net_h", "move_ratio_h", "verdict"]
    view = res[cols].copy()
    order = {"VALIDATED": 0, "FRAGILE": 1, "FAILED_HOLDOUT": 2, "NO_HOLDOUT": 3, "NOT_DISCOVERED": 4}
    view = view.assign(_o=view["verdict"].map(order)).sort_values(["_o", "q"]).drop(columns="_o")
    if not args.all:
        best = view[view.verdict == "NOT_DISCOVERED"].groupby("signal", as_index=False).first()
        view = pd.concat([view[view.verdict != "NOT_DISCOVERED"], best.sort_values("q")])
    with pd.option_context("display.max_rows", 500, "display.width", 220, "display.float_format", "{:.2f}".format):
        print(view.to_string(index=False))
    counts = res["verdict"].value_counts().to_dict()
    print(f"\nverdicts: {counts}")
    if args.json_out:
        res.to_json(args.json_out, orient="records", indent=1)
        print(f"wrote {args.json_out}")
    return 0


# ------------------------------------------------------------------ main

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cli.py", description="Indian equities news-signal research tool")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backfill", help="historical BSE announcements + prices into SQLite")
    b.add_argument("--symbols", required=True, help="CSV: symbol,bse_code,company_name")
    b.add_argument("--from", dest="from_", type=_d, required=True)
    b.add_argument("--to", type=_d, default=date.today())
    b.add_argument("--skip-prices", action="store_true")
    b.add_argument("--skip-announcements", action="store_true")
    b.set_defaults(func=cmd_backfill)

    c = sub.add_parser("collect", help="live poll: recent BSE + RSS news (news is live-only)")
    c.add_argument("--symbols", default="symbols/liquid30.csv")
    c.add_argument("--symbol")
    c.add_argument("--days", type=int, default=2)
    c.add_argument("--news-only", action="store_true")
    c.add_argument("--print", action="store_true", help="print collected news headlines")
    c.set_defaults(func=cmd_collect)

    a = sub.add_parser("analyze", help="point-in-time news analysis for one or more symbols")
    a.add_argument("symbol", nargs="*")
    a.add_argument("--symbols", default="symbols/liquid30.csv")
    a.add_argument("--as-of", help="ISO time; default now. Naive times are IST")
    a.add_argument("--json-out")
    a.set_defaults(func=cmd_analyze)

    cm = sub.add_parser("compare", help="same analysis across LLM providers on identical inputs")
    cm.add_argument("symbol", nargs="*")
    cm.add_argument("--symbols", default="symbols/liquid30.csv")
    cm.add_argument("--as-of", help="ISO time; default now. Naive times are IST")
    cm.add_argument("--providers", nargs="+", help="override llm.compare_providers")
    cm.add_argument("--save", action="store_true", help="also write CSV/JSON to reports/ (off by default)")
    cm.set_defaults(func=cmd_compare)

    pk = sub.add_parser("pick", help="research shortlist: rank the 5 strongest news-backed cases")
    pk.add_argument("--symbols", default="symbols/nifty50.csv")
    pk.add_argument("--as-of", help="ISO time; default now. Naive times are IST")
    pk.add_argument("--analysis-provider", help="provider for per-stock analysis (default llm.provider)")
    pk.add_argument("--pick-providers", nargs="+", help="providers for the shortlist step")
    pk.add_argument("--skip-prices", action="store_true")
    pk.add_argument("--save", action="store_true", help="also write JSON to reports/ (off by default)")
    pk.set_defaults(func=cmd_pick)

    mk = sub.add_parser("market", help="NIFTY 50 market-level news sentiment (live headlines, one LLM call)")
    mk.add_argument("--hours", type=int, default=36, help="headline lookback window")
    mk.add_argument("--provider", help="override llm.provider")
    mk.add_argument("--json", action="store_true")
    mk.set_defaults(func=cmd_market)

    fd = sub.add_parser("fundamentals", help="load statements/shareholding/filings and print a scorecard")
    fd.add_argument("symbol", nargs="*")
    fd.add_argument("--symbols", default="symbols/nifty50.csv")
    fd.add_argument("--load", action="store_true", help="fetch from yfinance + BSE before printing")
    fd.add_argument("--as-of", help="ISO time; default now. Naive times are IST")
    fd.set_defaults(func=cmd_fundamentals)

    bt = sub.add_parser("backtest", help="event-study backtest of BSE news signals (tune/holdout, costs)")
    bt.add_argument("--symbols", default="symbols/nifty50.csv")
    bt.add_argument("--all", action="store_true", help="print every (signal, horizon) cell")
    bt.add_argument("--until", help="YYYY-MM-DD: ignore filings and prices after this date")
    bt.add_argument("--json-out", help="optional: write all cells as JSON")
    bt.set_defaults(func=cmd_backtest)

    e = sub.add_parser("extract", help="run the extraction LLM over stored announcements")
    e.add_argument("--symbols", default="symbols/liquid30.csv")
    e.add_argument("--symbol")
    e.add_argument("--limit", type=int)
    e.add_argument("--latest", action="store_true", help="with --limit, take the most recent N")
    e.add_argument("--all", action="store_true", help="ignore the order_win pre-filter")
    e.add_argument("--blind", action="store_true", help="strip company names and dates before sending")
    e.add_argument("--json-out")
    e.set_defaults(func=cmd_extract)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg.get("log_level", "INFO"))
    return args.func(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
