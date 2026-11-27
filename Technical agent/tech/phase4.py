"""Phase 4 orchestration + text reports (printed only). Everything is cached under data/cache/research."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from tech import audit, calibration, history, journal, meanrev, research, scanner, universe
from tech.report import f

SECTOR_EXTRA = ["^NSEI", "^CRSLDX"]


def load(name: str, cfg: dict, root: Path):
    members, note = universe.get(name, root, cfg)
    ind = universe.industry_map(members)
    tick = universe.tickers(members) + SECTOR_EXTRA
    bars = {t: history.daily(t, cfg, root) for t in tick}
    bars = {t: d for t, d in bars.items() if len(d) > 0}
    secs = {s: history.daily(s, cfg, root) for s in set(cfg["sector_index"].values())}
    return bars, ind, secs, note, members


def _cache(root: Path, name: str, key, fn):
    d = root / "data" / "cache" / "research"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}_{hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()[:12]}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    v = fn()
    p.write_bytes(pickle.dumps(v))
    return v


def research_universe(name: str, cfg: dict, root: Path) -> dict:
    bars, ind, secs, note, members = load(name, cfg, root)
    last = str(max(df.index[-1] for df in bars.values()).date())
    tr = research.run_all(bars, cfg, root, ind, secs, cache_key=name)
    rot = _cache(root, f"rot_{name}", [last, len(bars), "v2-liq-pnorm"], lambda: {
        f"G_rs_rotation[N={N},L={L}]": research.rotation(bars, cfg, N, L) for N in (5, 10) for L in (63, 126, 252)})
    val = _cache(root, f"val_{name}", [last, len(tr), "v3-pnorm"], lambda: research.validate(tr, rot, cfg))
    return {"name": name, "note": note, "bars": bars, "industry": ind, "sectors": secs, "trades": tr, "rot": rot, "val": val,
            "last": last, "members": members}


def research_universe_short(name: str, cfg: dict, root: Path) -> dict:
    """P10.4: bearish mirrors on the F&O subset of the universe (only F&O names can be shorted overnight)."""
    from tech import lots as lotmod
    bars, ind, secs, note, members = load(name, cfg, root)
    fno = {f"{s}.NS" for s in lotmod.load(root, cfg["derivatives"]["user_agent"])["lots"]}
    last = str(max(df.index[-1] for df in bars.values()).date())
    tr = research.run_all(bars, cfg, root, ind, secs, cache_key=name + "_short", side=-1, only=fno)
    val = _cache(root, f"val_short_{name}", [last, len(tr), "v1"], lambda: research.validate(tr, {}, cfg))
    return {"name": name, "trades": tr, "val": val, "last": last, "fno_names": len(fno & set(bars))}


# ---------------- renderers ----------------

def _pct(x):
    return "n/a" if x is None or x != x else f"{x * 100:.0f}%"


def _ci(c):
    return "" if not c or c[0] != c[0] else f" [{c[0] * 100:.0f}–{c[1] * 100:.0f}]"


def render_audit(a: dict, surv: list[dict], leak: dict, xs: dict | None, uni: str) -> str:
    s = a["summary"]
    L = [f"# 1. Historical data audit — {uni} ({s['tickers']} tickers, {s['total_bars']:,} daily bars)",
         "| Check | Result | Action |", "|---|---|---|",
         f"| Duplicate dates | {s['with_dup_dates']} tickers | loader drops duplicates (keep last) |",
         f"| NaN OHLC rows | {s['with_nan_rows']} tickers | rows with no close dropped at load |",
         f"| OHLC inconsistencies (high<max(o,c), low>min(o,c), low<=0) | {s['ohlc_violation_rows']} rows in {s['with_ohlc_violations']} tickers | reported; not repaired (source data) |",
         f"| Zero-volume days | {s['zero_volume_days']} days in {s['with_zero_volume_days']} tickers | volume features treat as missing |",
         f"| Stale prices (≥5 identical closes) | {s['with_stale_runs']} tickers | reported |",
         f"| Sessions missing vs Nifty calendar | {s['missing_sessions_total']} total; {s['tickers_missing_gt5_sessions']} tickers > 5 | trades simulated on each ticker's own bars; no forward-fill |",
         f"| Extra sessions not in Nifty calendar | {s['extra_sessions_total']} (~{s['extra_sessions_total'] / max(s['tickers'], 1):.0f}/ticker) | Yahoo's ^NSEI history lacks a few sessions the stocks have; stock bars are used as-is |",
         f"| Daily moves > 20% | {s['moves_gt20pct_total']} in {s['with_moves_gt20pct']} tickers | reported; may be real (results, circuit moves) or bad prints |",
         f"| Split-day jumps in adjusted series (>15%) | {s.get('split_days_moving_gt_15pct', 'n/a')} of {s.get('tickers_with_splits_in_window', 'n/a')} tickers with splits"
         + (f" ({', '.join(a['rows'].loc[a['rows'].get('split_day_max_move_pct', pd.Series(dtype=float)) > 15, 'ticker'].str.replace('.NS', '').tolist())})" if 'split_day_max_move_pct' in a['rows'] else "")
         + " | Yahoo auto-adjusted prices used; these names may carry unadjusted jumps — treat their signals with caution |",
         f"| Timestamps not at 00:00 IST | {s['timestamp_misaligned_rows']} rows | daily bars normalised to IST dates |",
         f"| History < 5 years | {s['short_history_lt_5y']} tickers | later listings; enter the sample only after listing |",
         f"| Future-information leakage (features recomputed on truncated data) | {leak['checks']} checks, max diff {leak['max_abs_diff']:.2e} → {'PASS' if leak['pass'] else 'FAIL'} | also covered by unit tests |"]
    if xs:
        mae = np.mean([r["ret_mae_bp"] for r in xs["rows"]])
        L.append(f"| Cross-source vs News agent price table | {xs['symbols']} symbols; mean daily-return gap {mae:.2f} bp | both from Yahoo (not independent) |")
    else:
        L.append("| Cross-source check | no overlapping second source available | only Yahoo is free; NSE bhavcopy would be the independent check |")
    L.append("- Dividends: auto-adjusted series fold dividends into past prices, so returns are total-return-like; the "
             "index (^NSEI) is price-only. Strategy-vs-index comparisons slightly favour stocks by the dividend yield (~1–1.5%/yr).")
    L.append("\n# 2. Survivorship-bias assessment")
    L.append("Historical index membership is **not available** from free sources. Every universe here is TODAY's list. "
             "Measured bias = equal-weight buy-and-hold of today's members minus the index over the same window:")
    L += ["| Universe vs index | Window | Members used | Excluded (listed later) | EW members CAGR | Index CAGR | Bias (pp/yr) | Median member total |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for u, rows in surv:
        for r in rows:
            L.append(f"| {u} | {r['years']}y | {r['members_used']} | {r['excluded_late_listing']} | {r['ew_cagr_pct']:.1f}% | "
                     f"{r['index_cagr_pct']:.1f}% | **{r['bias_cagr_pp']:+.1f}** | {r['median_member_total_pct']:+.0f}% |")
    L.append("- Part of the gap is equal-weight vs cap-weight and dividends (stock series are adjusted, the index isn't), "
             "but most of it comes from selecting today's survivors and winners. Anything that tilts toward past winners "
             "(momentum, RS rotation, trend) inherits this bias most.")
    L.append("- Controls used: (1) every strategy is tested on BOTH Nifty 50 and Nifty 500, and an edge must hold on both; "
             "(2) strategies are judged against the equal-weight return of the same survivor universe, not just the index; "
             "(3) the most recent 2 years (least affected) are checked separately.")
    return "\n".join(L)


def render_strategies(r50: dict, r500: dict) -> str:
    L = ["# 3. Independent strategy comparison (canonical variants, long-only, delivery costs + slippage)",
         f"Tests run: {r500['val']['n_tests']} per universe (all variants + rotation); Holm correction applied within each universe.",
         "| Family | Universe | Trades | Indep. | E[R] [95% CI] | Holm p | Win% | P(T1) | P(T2) | P(T3) | P(stop) | P(expiry) | Avg bars | WF OOS E[R] | %variants+ | Recent 2y E[R] | Portfolio CAGR / MaxDD | Validated |",
         "|---|---|---:|---:|---|---:|---:|---|---|---|---|---|---:|---:|---:|---:|---|---|"]
    for fam in sorted(r500["val"]["families"]):
        if fam == "G_rs_rotation":
            continue
        for u, r in (("N50", r50), ("N500", r500)):
            v = r["val"]["families"].get(fam)
            if not v:
                continue
            c = v["canonical_stats"]
            wf = v["walk_forward"].get("oos", {})
            p = v["portfolio"]
            L.append(f"| {fam} | {u} | {c['n']} | {c.get('n_independent', 0)} | {c['exp_r']:+.3f} [{c['exp_r_ci'][0]:+.3f}, {c['exp_r_ci'][1]:+.3f}] | "
                     f"{f(v['holm_p'], 3)} | {c['win_rate']:.0f} | {_pct(c['p_t1'])}{_ci(c['ci_t1'])} | {_pct(c['p_t2'])}{_ci(c['ci_t2'])} | "
                     f"{_pct(c['p_t3'])} | {_pct(c['p_exit_stop'])}{_ci(c['ci_exit_stop'])} | {_pct(c['p_exit_expiry'])} | {c['avg_bars']:.1f} | "
                     f"{f(wf.get('exp_r'), 3)} | {v['pct_variants_positive']:.0f}% | {f(v['recent_2y'].get('exp_r'), 3)} | "
                     f"{f(p.get('cagr_pct'), 1)}% / {f(p.get('max_dd_pct'), 1)}% | {'**YES**' if v['validated'] else 'no'} |")
    L.append("\nValidation checks failed (Nifty 500): " + "; ".join(
        f"{fam}: " + ", ".join(k for k, ok in v["checks"].items() if not ok) for fam, v in r500["val"]["families"].items() if v.get("checks")))
    L.append("\n**G. Relative-strength rotation (monthly, point-in-time liquidity filter ≥ ₹10 cr, costs on turnover)**")
    L += ["| Universe | Variant | Strategy CAGR | EW same-universe CAGR | Nifty CAGR | Excess vs EW / month [95% CI] | p | Holm p | Last 24m excess | MaxDD |",
          "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for u, r in (("N50", r50), ("N500", r500)):
        for k, x in r["val"]["families"]["G_rs_rotation"]["variants"].items():
            L.append(f"| {u} | {k.split('[')[1][:-1]} | {x['strategy']['cagr_pct']:.1f}% | {x['ew_universe']['cagr_pct']:.1f}% | {x['nifty']['cagr_pct']:.1f}% | "
                     f"{x['mean_excess_vs_ew_pct']:+.2f}% [{x['excess_vs_ew_ci_pct'][0]:+.2f}, {x['excess_vs_ew_ci_pct'][1]:+.2f}] | "
                     f"{x['p_value_vs_ew']:.3f} | {f(x['holm_p'], 3)} | {x['last24_excess_vs_ew_pct']:+.2f}% | {x['strategy']['max_dd_pct']:.0f}% |")
    g50, g500 = r50["val"]["families"]["G_rs_rotation"], r500["val"]["families"]["G_rs_rotation"]
    L.append(f"- Rotation checks pass on N50: {'yes' if g50.get('validated') else 'no'}; on N500: {'yes' if g500.get('validated') else 'no'}. "
             f"**Validated overall: {'yes' if g50.get('validated') and g500.get('validated') else 'NO'}** — the edge must hold on both universes (survivorship control). The Nifty 500 result is the one most exposed to "
             "survivorship: past momentum leaders that later collapsed and left the index are missing, and those are exactly "
             "the stocks this strategy would have held.")
    return "\n".join(L)


def render_by(r500: dict) -> str:
    L = ["\n**Performance by market regime at entry (canonical, Nifty 500)** — regime ids: 1 bull trend, 2 bear trend, 3 sideways, 4 vol breakout, 5 compression, 7 uncertain"]
    L += ["| Family | " + " | ".join(f"R{i}" for i in (1, 2, 3, 4, 5, 7)) + " |", "|---|" + "---|" * 6]
    for fam, v in sorted(r500["val"]["families"].items()):
        if "by_regime" not in v:
            continue
        cells = []
        for i in (1, 2, 3, 4, 5, 7):
            s = v["by_regime"].get(i)
            cells.append(f"{s['exp_r']:+.2f} (n={s['n']})" if s and s["n"] else "–")
        L.append(f"| {fam} | " + " | ".join(cells) + " |")
    L.append("\n**By Nifty regime at entry (benchmark)**")
    L += ["| Family | " + " | ".join(f"N{i}" for i in (1, 2, 3, 4, 5, 7)) + " |", "|---|" + "---|" * 6]
    for fam, v in sorted(r500["val"]["families"].items()):
        if not v.get("by_bench_regime"):
            continue
        L.append(f"| {fam} | " + " | ".join(
            (f"{v['by_bench_regime'][i]['exp_r']:+.2f} (n={v['by_bench_regime'][i]['n']})" if i in v["by_bench_regime"] else "–")
            for i in (1, 2, 3, 4, 5, 7)) + " |")
    L.append("\n**By year (canonical E[R], Nifty 500)**")
    yrs = sorted({y for v in r500["val"]["families"].values() for y in v.get("by_year", {})})
    L += ["| Family | " + " | ".join(map(str, yrs)) + " |", "|---|" + "---|" * len(yrs)]
    for fam, v in sorted(r500["val"]["families"].items()):
        if "by_year" in v:
            L.append(f"| {fam} | " + " | ".join(f"{v['by_year'][y]['exp_r']:+.2f}" if y in v["by_year"] else "–" for y in yrs) + " |")
    L.append("\n**By instrument (canonical, Nifty 500, tickers with ≥5 trades)**")
    for fam, v in sorted(r500["val"]["families"].items()):
        bi = v.get("by_instrument")
        if bi:
            L.append(f"- {fam}: {bi['pct_positive']:.0f}% of {bi['instruments_with_5+_trades']} instruments positive")
    return "\n".join(L)


def render_meanrev(auc: dict, grid50: pd.DataFrame, grid500: pd.DataFrame, vw: dict) -> str:
    L = ["# 4. Mean-reversion research", "## Why did the Phase 2 random forest score AUC 0.70?",
         f"- Label: after |z20| > 2, does price touch the 20-day mean within 10 bars. Rows: {auc['rows']:,}; touch base rate {auc['base_rate_touch']:.0%}.",
         f"- Random forest test AUC: **{auc['rf_test_auc']:.2f}**. One feature alone (distance to the mean in ATR) scores "
         f"**{auc['single_feature_test_auc']['dist_atr']:.2f}**; |z20| alone {auc['single_feature_test_auc']['absz']:.2f}. "
         f"Top RF importances: {auc['importances']}.",
         "- So the AUC mostly measures geometry: the closer price is to the mean, the likelier it touches it. It is not a forecast of profit.",
         f"- Trading the touch (oversold longs, buy next open, exit at the mean, 3-ATR stop, costs): touch rate "
         f"{auc['trade_the_touch_longs']['touch_rate']:.0%}, but E[R] **{auc['trade_the_touch_longs']['exp_r']:+.3f}** "
         f"[{auc['trade_the_touch_longs']['exp_r_ci'][0]:+.3f}, {auc['trade_the_touch_longs']['exp_r_ci'][1]:+.3f}] over {auc['trade_the_touch_longs']['n']:,} trades. "
         "The target (the mean) is small relative to the stop and costs, so a high hit rate doesn't pay.",
         f"- Using the RF to pick its top 30% (test): n {auc['rf_top30pct_test_longs']['n']}, touch rate {_pct(auc['rf_top30pct_test_longs']['touch_rate'])}, "
         f"E[R] {f(auc['rf_top30pct_test_longs']['exp_r'], 3)} vs {f(auc['rf_top30pct_test_longs']['all_test_longs_exp_r'], 3)} for all test longs.",
         "## Signal grid (exit on close > SMA5 or time; 3-ATR stop; costs). Top 12 and bottom 5 by E[R], Nifty 500"]
    cols = ["signal", "filter", "hold", "n", "exp_r", "ci_lo", "ci_hi", "holm_p", "win%", "stocks_positive%", "recent2y_exp_r"]
    def tbl(d):
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in d.iterrows():
            out.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) and c not in ("win%", "stocks_positive%") else
                                          (f"{r[c]:.0f}" if isinstance(r[c], float) else str(r[c])) for c in cols) + " |")
        return out
    L += tbl(pd.concat([grid500.head(12), grid500.tail(5)]))
    sig500 = grid500[(grid500.holm_p < 0.05) & (grid500.exp_r > 0) & (grid500.ci_lo > 0)]
    L.append(f"- Combinations tested on Nifty 500: {len(grid500)}; positive with Holm p < 0.05: **{len(sig500)}**.")
    if len(sig500):
        both = sig500.merge(grid50, on=["signal", "filter", "hold"], suffixes=("", "_n50"))
        both = both[(both.exp_r_n50 > 0)]
        L.append(f"- Of those, also positive on Nifty 50: {len(both)}; positive in the last 2 years: {int((both.recent2y_exp_r > 0).sum())}.")
        for _, r in both.head(6).iterrows():
            L.append(f"  - {r.signal} / {r['filter']} / hold {r.hold}: N500 {r.exp_r:+.3f} (n={r.n}), N50 {r.exp_r_n50:+.3f}, recent {r.recent2y_exp_r:+.3f}, "
                     f"stocks positive {r['stocks_positive%']:.0f}%")
    L.append("## Intraday VWAP deviation (15m bars, last ~60 days, liquid Nifty 50, intraday costs)")
    if vw.get("n"):
        L.append(f"- {vw['n']} trades over {vw['days']} days in {vw['tickers']} stocks: mean net {vw['mean_net_bp']:+.1f} bp, win {vw['win%']:.0f}%, "
                 f"day-block 95% CI [{vw['day_block_ci_bp'][0]:+.1f}, {vw['day_block_ci_bp'][1]:+.1f}] bp; round-trip cost {vw['cost_bp_round_trip']:.1f} bp. "
                 "Too short a window (one market phase) to validate anything.")
    else:
        L.append("- No usable intraday data.")
    return "\n".join(L)


def render_primary(ev: dict) -> str:
    st, wf, p = ev["stats"], ev["walk_forward"], ev["portfolio"]
    L = [f"## Validation of the mean-reversion rule the grid singled out: {ev['rule'][0]} / {ev['rule'][1]} / hold {ev['rule'][2]} (Nifty 500)",
         f"- Trades {st['n']} (independent {st['n_independent']}), E[R] **{st['exp_r']:+.3f}** [{st['exp_r_ci'][0]:+.3f}, {st['exp_r_ci'][1]:+.3f}], "
         f"Holm p {ev['holm_p']:.3f}, win {st['win_rate']:.0f}%, avg net return {ev['avg_ret_pct']:+.2f}% per trade on {ev['avg_risk_pct']:.1f}% risk (3 ATR), "
         f"avg {st['avg_bars']:.1f} sessions. Nifty 50 same rule: {ev['n50_exp_r']:+.3f}.",
         f"- P(T1) {_pct(st['p_t1'])}{_ci(st['ci_t1'])}, P(T2) {_pct(st['p_t2'])}, P(T3) {_pct(st['p_t3'])}, P(stop) {_pct(st['p_exit_stop'])}{_ci(st['ci_exit_stop'])}, "
         f"P(signal exit) {_pct(st['p_exit_signal'])}, P(expiry) {_pct(st['p_exit_expiry'])}",
         f"- Neighbouring parameters (sensitivity): " + ", ".join(f"{k} {v:+.3f}" for k, v in ev["neighbours"].items()),
         f"- Walk-forward over the WHOLE 160-combination grid (pick best on trailing 3y, trade next year): OOS n {wf['oos_n']}, "
         f"E[R] {f(wf['oos_exp_r'], 3)} [{f(wf['oos_ci'][0], 3)}, {f(wf['oos_ci'][1], 3)}], years positive {wf['pct_years_positive']:.0f}%; "
         "picks " + ", ".join(f"{x['year']}:{x['chosen']}" for x in wf["picks"]),
         f"- Portfolio with limits: CAGR {f(p.get('cagr_pct'), 1)}%, max DD {f(p.get('max_dd_pct'), 1)}%, Sharpe {f(p.get('sharpe_monthly'))}, trades taken {p.get('trades_taken')}",
         f"- Recent 2 years: n {ev['recent_2y']['n']}, E[R] {f(ev['recent_2y']['exp_r'], 3)}",
         "- By year: " + ", ".join(f"{y}: {v['mean']:+.2f} (n={v['count']})" for y, v in ev["by_year"].items()),
         "- By stock regime: " + ", ".join(f"R{k}: {v['mean']:+.2f} (n={v['count']})" for k, v in ev["by_regime"].items()),
         "- Checks: " + ", ".join(f"{k} {'✓' if ok else '✗'}" for k, ok in ev["checks"].items()),
         f"- **Validated: {'YES (provisional, see caveats)' if ev['validated'] else 'NO'}**. Caveats: it was found by searching 160 combinations "
         "(Holm and the grid walk-forward account for that); it buys dips in today's survivors, so dips that ended in "
         "delisting are missing; the Nifty 50 cross-check is NOT independent (Nifty 50 ⊂ Nifty 500)."]
    return "\n".join(L)


def render_calibration(cal: dict) -> str:
    L = ["# 5. Probability calibration and model comparison (canonical trades, Nifty 500; split by date with embargo; "
         "Platt/isotonic fitted on validation only; all numbers below are TEST period)"]
    L += ["| Family | Target | Test rate | Plain avg Brier | Best raw model (test Brier, AUC) | Best calibrated (test Brier) | Selected on val | Beats plain on test | Top-30% test E[R] vs all |",
          "|---|---|---:|---:|---|---|---|---|---|"]
    for fam, c in cal.items():
        if "error" in c:
            L.append(f"| {fam} | – | {c['error']} | | | | | | |")
            continue
        for t, r in c["targets"].items():
            pa = r["methods"]["plain_average"]["test"]["brier"]
            raw = {k: v for k, v in r["methods"].items() if k.endswith("+raw")}
            calb = {k: v for k, v in r["methods"].items() if k.endswith(("+platt", "+isotonic"))}
            br = min(raw, key=lambda k: raw[k]["test"]["brier"])
            bc = min(calb, key=lambda k: calb[k]["test"]["brier"])
            econ = ""
            if t == "t2":
                e = r["methods"].get(f"{r['selected_on_validation'].split('+')[0]}+raw", {}).get("economic")
                if e:
                    econ = f"{f(e['test_top30_exp_r'], 3)} vs {f(e['test_all_exp_r'], 3)} (n={e['test_top30_n']})"
            L.append(f"| {fam} | {t} | {r['test_rate']:.2f} | {pa:.4f} | {br.split('+')[0]} {raw[br]['test']['brier']:.4f}, {f(raw[br]['test']['auc'])} | "
                     f"{bc} {calb[bc]['test']['brier']:.4f} | {r['selected_on_validation']} | {'yes' if r['selected_beats_plain_on_test'] else 'no'} | {econ} |")
    L.append("\nReliability (test) for the plain average vs isotonic logistic, T2 target, first family with data:")
    for fam, c in cal.items():
        if "error" in c:
            continue
        r = c["targets"]["t2"]["methods"]
        L.append(f"- {fam} logistic+isotonic: " + "; ".join(f"{b}: {p:.2f}→{a:.2f} (n={n})" for b, p, a, n in r["logistic+isotonic"]["reliability"]))
        reg = r["logistic+isotonic"].get("by_regime", {})
        if reg:
            L.append(f"  Brier by regime: " + ", ".join(f"R{k} {v:.3f}" for k, v in reg.items()))
        break
    return "\n".join(L)


def render_wf(r500: dict) -> str:
    L = ["# 6. Walk-forward validation (choose the best variant on the trailing 3 years, trade it the next year; Nifty 500)",
         "| Family | OOS trades | OOS E[R] [95% CI] | Years positive | Avg in-sample minus OOS (selection decay) | Picks |", "|---|---:|---|---:|---:|---|"]
    for fam, v in sorted(r500["val"]["families"].items()):
        wf = v.get("walk_forward")
        if not wf or "oos" not in wf:
            continue
        o = wf["oos"]
        picks = ", ".join(f"{p['year']}:{p['chosen'].split('[')[1].split(';')[0]}" for p in wf["picks"])
        L.append(f"| {fam} | {o['n']} | {o.get('exp_r', 0):+.3f} [{o['exp_r_ci'][0]:+.3f}, {o['exp_r_ci'][1]:+.3f}] | {wf['pct_years_positive']:.0f}% | "
                 f"{f(wf['selection_decay_r'], 3)}R | {picks} |")
    L.append("- Selection decay > 0 means the variant that looked best in the past did worse in the next year: the expected "
             "result of picking the best historical backtest.")
    return "\n".join(L)


def render_scan(s: dict, ids: list[int]) -> str:
    L = [f"# 7–8. Market-wide scanner — {s['universe']} liquid NSE stocks (20d median traded value ≥ ₹{s['min_traded_value_inr'] / 1e7:.0f} cr), as of {s['as_of']}",
         f"- Validated families: {', '.join(s['validated_families']) or 'none'}",
         "- Canonical signals firing today (all families, validated or not): " + ", ".join(f"{k} {v}" for k, v in s["signals_today_all_families"].items())]
    if not s["candidates"]:
        L.append(f"\n## Decision: **NO TRADE** — {s['reason']}.")
        L.append("Signals from unvalidated families are listed above only for transparency. They are not recommendations.")
    else:
        for i, c in enumerate(s["candidates"], 1):
            L += [f"\n### {i}. {c['ticker'].replace('.NS', '')} — {c['strategy']}",
                  "| Parameter | Value |", "|---|---|",
                  f"| Entry zone | {c['conservative']:.2f} – {c['aggressive']:.2f} |", f"| Stop-loss | {c['stop']:.2f} |",
                  f"| Targets | {' / '.join(f'{x:.2f}' for x in c['targets'])} |",
                  f"| Quantity / capital / max risk | {c['qty']} / ₹{c['capital']:,.0f} / ₹{c['max_risk_inr']:,.0f} |",
                  f"| Expected R [95% CI] | {c['exp_r']:+.3f} [{c['exp_r_ci'][0]:+.3f}, {c['exp_r_ci'][1]:+.3f}] |",
                  f"| P(T1) / P(T2) / P(T3) | {_pct(c['p_t1'])}{_ci(c['ci_t1'])} / {_pct(c['p_t2'])}{_ci(c['ci_t2'])} / {_pct(c['p_t3'])}{_ci(c['ci_t3'])} |",
                  f"| P(stop) / P(expiry) | {_pct(c['p_stop'])}{_ci(c['ci_stop'])} / {_pct(c['p_expiry'])} |",
                  f"| Sample | {c['n']} trades ({'regime-specific' if c['regime_specific'] else 'all regimes'}) |",
                  f"| Holding | ~{c['hold_bars']:.0f} sessions |", f"| Data confidence | {c['data_confidence']} ({'; '.join(c['dc_notes'])}) |",
                  f"| Invalidation | {c['invalidation']} |"]
    if ids:
        L.append(f"\nRecorded in paper journal: ids {ids}.")
    return "\n".join(L)


def render_dashboard(d: dict) -> str:
    L = ["# 10. Paper-trading performance dashboard"]
    if d.get("empty"):
        return "\n".join(L + ["- Journal is empty."])
    L.append(f"- Recommendations: {d['total']} · status {d['status']} · decisions {d['decisions']}")
    L.append(f"- Closed: {d['closed']} · independent observations (instrument-weeks): {d.get('independent_obs', 0)} "
             f"(need {d['min_independent']} before drawing conclusions) → {'enough' if d.get('enough') else '**NOT ENOUGH: no conclusions**'}")
    if d.get("closed"):
        hdr = ["| Group | n | P(T1) pred→actual | P(T2) pred→actual | P(stop) pred→actual | E[R] pred→actual | Win% | Brier T1 |",
               "|---|---:|---|---|---|---|---:|---:|"]
        row = lambda k, b: (f"| {k} | {b['n']:.0f} | {f(b['pred_p_t1'])}→{f(b['actual_t1'])} | {f(b['pred_p_t2'])}→{f(b['actual_t2'])} | "
                            f"{f(b['pred_p_stop'])}→{f(b['actual_stop'])} | {f(b['pred_exp_r'])}→{f(b['actual_r'])} | {f(b['win_rate'], 0)} | {f(b['brier_t1'], 3)} |")
        for sec in ("weekly", "monthly", "by_regime", "by_strategy"):
            L += [f"\n**{sec}**"] + hdr + [row(k, b) for k, b in d[sec].items()]
        L += ["\n**overall**"] + hdr + [row("all", d["overall"])]
    return "\n".join(L)


def run_all_reports(cfg: dict, root: Path, equity: float | None, record: bool = True) -> str:
    out = []
    r50 = research_universe("nifty50", cfg, root)
    r500 = research_universe("nifty500", cfg, root)
    # 1-2 audit + survivorship
    a = _cache(root, "audit500", [r500["last"], len(r500["bars"])], lambda: audit.run(r500["bars"], cfg, root))
    leak = audit.leakage_spot_check(r500["bars"], cfg)
    xs = audit.cross_source(r500["bars"], (root / cfg["news_db"]).resolve())
    n50_t = [t for t in r50["bars"] if not t.startswith("^")]
    n500_t = [t for t in r500["bars"] if not t.startswith("^")]
    surv = [("Nifty 50 members vs ^NSEI", audit.survivorship(r50["bars"], r50["bars"]["^NSEI"], n50_t, [3, 5, 9])),
            ("Nifty 500 members vs ^CRSLDX", audit.survivorship(r500["bars"], r500["bars"]["^CRSLDX"], n500_t, [3, 5, 9]))
            if "^CRSLDX" in r500["bars"] else ("Nifty 500", [])]
    out.append(render_audit(a, surv, leak, xs, "Nifty 500 + indices"))
    # 3
    out.append(render_strategies(r50, r500))
    out.append(render_by(r500))
    # 4
    auc = _cache(root, "mr_auc", [r50["last"], "v1"], lambda: meanrev.auc_investigation(r50["bars"], cfg))
    g50 = _cache(root, "mr_grid50", [r50["last"], "v2"], lambda: meanrev.summarise_grid(
        meanrev.signal_grid(r50["bars"], cfg, r50["industry"], r50["sectors"])))
    raw500 = _cache(root, "mr_raw500", [r500["last"], "v2"], lambda: meanrev.signal_grid(r500["bars"], cfg, r500["industry"], r500["sectors"]))
    g500 = meanrev.summarise_grid(raw500)
    ev = meanrev.evaluate_primary(raw500, g500, g50, cfg, r500["industry"])
    vw = _cache(root, "mr_vwap", [r50["last"], "v1"], lambda: meanrev.vwap_intraday(n50_t, cfg))
    out.append(render_meanrev(auc, g50, g500, vw))
    out.append(render_primary(ev))
    # 5
    cal = _cache(root, "calib500", [r500["last"], "v1"], lambda: calibration.run(r500["trades"]))
    out.append(render_calibration(cal))
    # 6
    out.append(render_wf(r500))
    # 7-8
    s = scanner.scan(r500["bars"], r500["trades"], r500["val"], r50["val"], cfg, equity)
    s["mr_rule_validated"] = ev["validated"]
    if ev["validated"]:
        mr = scanner.scan_mr(r500["bars"], ev, cfg, equity)
        s["validated_families"] = s["validated_families"] + ["E2_mr_extension"]
        if mr:
            s["candidates"] = sorted(s["candidates"] + mr, key=lambda c: -c["exp_r_ci"][0])[:cfg["scanner"]["top"]]
            s["decision"] = "CANDIDATES"
        elif not s["candidates"]:
            s["reason"] = "the validated mean-reversion rule did not fire on any liquid stock today"
    ids = journal.record_scan(journal.connect(cfg, root), s, cfg) if record else []
    out.append(render_scan(s, ids))
    fwd = scanner.forward_test_mr(r500["bars"], ev, cfg)
    fids = journal.record_forward(journal.connect(cfg, root), fwd, s["as_of"], cfg) if record else []
    out.append("## Pre-registered forward test (not recommendations)\n"
               f"- Rule fixed today: {ev['rule'][0]} / {ev['rule'][1]} / exit on close > SMA5 or 10 sessions / 3-ATR stop. "
               f"Firing today on {len(fwd)} liquid stocks: {', '.join(c['ticker'].replace('.NS', '') for c in fwd) or 'none'}. "
               f"Journal ids {fids or '-'}. Historical prediction attached: E[R] {f(ev['stats']['exp_r'], 3)}, P(stop) "
               f"{_pct(ev['stats']['p_exit_stop'])}. The journal scores these against real prices; judge only after "
               "≥ 30 independent observations.")
    # 10
    conn = journal.connect(cfg, root)
    journal.update(conn, cfg, root)
    out.append(render_dashboard(journal.dashboard(conn)))
    return "\n\n".join(out)


def render_symmetry(cfg: dict, root: Path) -> str:
    """P10.4: bullish (CE-signal) vs bearish (PE-signal) validation, reported separately, Nifty 50 and Nifty 500."""
    L = ["# Symmetry check: bullish families (drive CE buys) vs bearish mirrors (drive PE buys)",
         "Same simulator logic mirrored, same validation (bootstrap, Holm, walk-forward, sensitivity, recent 2y, portfolio). "
         "Long side: cash delivery costs. Short side: futures costs, F&O names only. Nifty 50 is a subset of Nifty 500 (not independent). "
         "Survivorship bias flatters longs and penalises shorts (today's survivors mostly rose).",
         "| Side | Family | Universe | Trades | E[R] [95% CI] | Holm p | WF OOS E[R] | Recent 2y | %variants+ | Validated |",
         "|---|---|---|---:|---|---:|---:|---:|---:|---|"]
    summary = {}
    for u in ("nifty50", "nifty500"):
        lng, sht = research_universe(u, cfg, root), research_universe_short(u, cfg, root)
        for side, r in (("BULLISH (CE)", lng), ("BEARISH (PE)", sht)):
            for fam, v in sorted(r["val"]["families"].items()):
                if fam == "G_rs_rotation":
                    continue
                c = v["canonical_stats"]
                wf = v["walk_forward"].get("oos", {})
                L.append(f"| {side} | {fam} | {u} | {c['n']} | {c['exp_r']:+.3f} [{c['exp_r_ci'][0]:+.3f}, {c['exp_r_ci'][1]:+.3f}] | "
                         f"{f(v['holm_p'], 3)} | {f(wf.get('exp_r'), 3)} | {f(v['recent_2y'].get('exp_r'), 3)} | "
                         f"{v['pct_variants_positive']:.0f}% | {'**YES**' if v['validated'] else 'no'} |")
                summary.setdefault(side, {}).setdefault(fam, {})[u] = v["validated"]
        if u == "nifty500":
            L.append(f"\nShort side tested on {sht['fno_names']} F&O names in the universe.")
    both = {side: [fam for fam, d in fams.items() if all(d.values())] for side, fams in summary.items()}
    L.append(f"\nValidated on both universes — bullish: {both.get('BULLISH (CE)') or 'none'}; bearish: {both.get('BEARISH (PE)') or 'none'}.")
    L.append("Option-layer results: none possible yet (no free historical option chains). CE/PE signals stay RESEARCH_ONLY.")
    return "\n".join(L)
