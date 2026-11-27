"""Module 7: the A-L recommendation report (printed only). Sections A-C reuse the Phase 1 report text."""
from __future__ import annotations

import re

from tech import report as r1
from tech.report import f


def _sections(md: str) -> dict[str, str]:
    parts = re.split(r"\n(?=## [A-H]\. )", md)
    out = {"head": parts[0]}
    for p in parts[1:]:
        out[p[3]] = p.split("\n", 1)[1] if "\n" in p else ""
    return out


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _ci(c):
    return "" if not c or c[0] is None else f" [{c[0] * 100:.0f}–{c[1] * 100:.0f}%]"


def render(res: dict, cfg: dict) -> str:
    ctx = res["ctx"]
    if ctx.get("fatal") or res.get("fatal"):
        return f"# NO TRADE\n\n{ctx.get('fatal') or res.get('fatal')}"
    old = _sections(r1.render(ctx, cfg))
    best = res["best_side"]
    o = res["opts"][best]
    h = res["hist"][best]
    L = [old["head"]]
    add = L.append
    add("\n## A. Market overview\n" + old.get("A", ""))
    add("\n## B. Technical analysis\n" + old.get("B", "") + "\n**Derivatives**\n" + old.get("C", ""))
    add("\n## C. Quantitative analysis\n" + old.get("D", ""))

    # D
    add("\n## D. Historical pattern comparison")
    p = res["pool"]
    add(f"- Pool: {p['tickers']} instruments, {p['rows']:,} daily rows, {p['from']} → {p['to']}"
        + (" (today's Nifty 50 members: survivorship bias)" if p["survivorship_note"] else ""))
    add("- Matching: daily features only (trend, structure, RSI, MACD/ATR, ADX, ATR%, relative volume, "
        "60d POC distance, 20d VWAP distance, RS vs Nifty, regime, HV, distance to support/resistance). "
        f"Analogs must have resolved ({cfg['similarity']['max_hold_bars']} bars) before today; same-instrument analogs "
        f"< {cfg['similarity']['min_spacing_bars']} bars apart count once.")
    for side in ("bull", "bear"):
        hs = res["hist"][side]
        tpl = hs["template"]
        add(f"- {side}: {hs['n']} analogs from {hs.get('tickers', 0)} instruments, {hs.get('date_range', ('-', '-'))[0]} → "
            f"{hs.get('date_range', ('-', '-'))[1]}, mean distance {f(hs.get('avg_distance'))}; template stop {tpl['stop_atr']} ATR, "
            f"targets {', '.join(f'{x}R' for x in tpl['r_mults'])}")
    an = res["analogs"].get(best)
    if an is not None and len(an):
        add("  Nearest analogs (" + best + "): " + "; ".join(f"{r.ticker.replace('.NS', '')} {r.date.date()} (d={r.dist:.2f})"
                                                       for r in an.head(6).itertuples()))

    # E
    add("\n## E. ML prediction")
    m = res.get("ml")
    if not m:
        add("- ML skipped")
    else:
        add(f"- Models: baseline (training base rate), logistic regression, random forest, "
            f"{'XGBoost' if m['xgboost_available'] else 'sklearn gradient boosting (XGBoost needs `brew install libomp`)'}. "
            "Split by date (train → validation → test) with an embargo; selection on validation Brier only.")
        add("| Target | Applies now | Selected | Prediction | Base rate | Val Brier (sel / base) | Test Brier (sel / base) | Test AUC | Holds on test |")
        add("|---|---|---|---:|---:|---|---|---:|---|")
        for t, r in m["targets"].items():
            if "error" in r:
                add(f"| {t} | – | – | – | – | {r['error']} | | | |")
                continue
            sel = r["selected"]
            sv = r["baseline"]["val"] if sel == "baseline" else r["models"][sel]["val"]
            st = r["baseline"]["test"] if sel == "baseline" else r["models"][sel]["test"]
            add(f"| {t} | {'yes' if r['applicable_now'] else 'no'} | {sel} | {_pct(r['prediction'])} | {_pct(r['baseline']['p'])} | "
                f"{sv['brier']:.4f} / {r['baseline']['val']['brier']:.4f} | {st['brier']:.4f} / {r['baseline']['test']['brier']:.4f} | "
                f"{f(st.get('auc'))} | {'yes' if r.get('holds_on_test') else 'no (not used)' if sel != 'baseline' else '-'} |")
        tv = m["targets"].get("target_vs_stop", {})
        if "models" in tv:
            add("- target_vs_stop, all models on TEST: " + "; ".join(
                f"{k}: Brier {v['test']['brier']:.4f}, AUC {f(v['test'].get('auc'))}{' (overfit flag)' if v['overfit_flag'] else ''}"
                for k, v in tv["models"].items()) + f"; baseline Brier {tv['baseline']['test']['brier']:.4f}")
            if tv.get("periods"):
                add(f"- Periods: train {tv['periods']['train'][0]}→{tv['periods']['train'][1]}, val {tv['periods']['val'][0]}→"
                    f"{tv['periods']['val'][1]}, test {tv['periods']['test'][0]}→{tv['periods']['test'][1]}")
            if tv.get("logistic_top_coefs"):
                add("- Logistic top weights (standardised): " + ", ".join(f"{c} {v:+.2f}" for c, v in tv["logistic_top_coefs"]))

    # F
    add("\n## F. Claude's independent assessment")
    c = res.get("claude")
    if c is None:
        add("- Not requested (run with --claude).")
    elif not c.get("accepted"):
        add(f"- Not accepted: {'; '.join(c.get('problems', []))}. The Python decision stands.")
    else:
        v = c["result"]
        add(f"- Verdict: **{v['decision']}** ({v['confidence']} confidence, side {v['side_considered']})"
            f"{' · cached' if c.get('cached') else ''}{' · cost ≈ $' + format(c.get('cost_usd', 0), '.3f') if c.get('cost_usd') else ''}")
        add(f"- {v['summary']}")
        for name in ("bullish", "bearish", "neutral"):
            sc = v["scenarios"][name]
            add(f"- **{name.title()}**: {sc['assessment']}")
            if sc["failure_modes"]:
                add("  - Could fail because: " + "; ".join(sc["failure_modes"]))
        for title, key in (("Conflicting evidence", "conflicting_evidence"), ("Weak hypotheses challenged", "weak_hypotheses_challenged"),
                           ("Why the setup may fail", "why_setup_may_fail"), ("Missing information", "missing_information")):
            if v[key]:
                add(f"- {title}: " + "; ".join(v[key]))
        he = v["historical_evidence_assessment"]
        add(f"- Historical evidence supports the trade: **{he['supports_trade']}** — {he['explanation']}")
        if not v["agrees_with_python_decision"]:
            add(f"- Disagrees with Python: {v['disagreement_reason']}")

    # G/H/I
    add(f"\n## G. Entry, stop-loss and targets ({'long' if best == 'bull' else 'short'}, {o['style']})")
    add("| | Price | R:R T1 / T2 / T3 |")
    add("|---|---:|---|")
    for k in ("aggressive", "conservative"):
        e = o["entries"][k]
        add(f"| {k.title()} entry | {f(e['price'])} | {' / '.join(f'{x:.1f}' for x in e['rr'])} |")
    add(f"| Stop-loss | {f(o['stop'])} | |")
    for i, (t, src) in enumerate(o["targets"], 1):
        add(f"| Target {i} | {f(t)} | {src} |")
    add(f"- Confirmation: {o['confirmation']}")
    add(f"- Expected holding period: {o['holding_text']}")

    add("\n## H. Position sizing")
    for k in ("aggressive", "conservative"):
        z = o["entries"][k]["sizing"]
        if z.get("ok"):
            add(f"- {k.title()}: qty {z['qty']:,}" + (f" ({z['lots']} lot)" if z.get("lots") else "") +
                f", capital ₹{z['notional']:,.0f}, risk ₹{z['risk_inr']:,.0f} ({z['risk_pct']:.2f}% of equity) incl. costs ₹{z['costs_inr']:,.0f}"
                + (f" — {z['note']}" if z.get("note") else ""))
        else:
            add(f"- {k.title()}: not sized — {z.get('why')}")
    add(f"- Limits: default {cfg['risk']['risk_pct']}% / max {cfg['risk']['max_risk_pct']}% per trade, daily loss limit "
        f"{cfg['risk']['daily_loss_limit_pct']}%. Paper mode: nothing is sent to a broker.")

    add("\n## I. Risk/reward")
    er = o["exp_r"]
    add(f"- Structural R:R (aggressive): {' / '.join(f'{x:.1f}' for x in o['entries']['aggressive']['rr'])}")
    add(f"- Historical expected R per trade (exit at T2/stop/time, after costs): "
        + ("n/a (insufficient sample)" if er is None else f"{er:+.2f}R, 95% CI [{o['exp_r_ci'][0]:+.2f}, {o['exp_r_ci'][1]:+.2f}]"))

    # J
    add("\n## J. Historical probabilities and sample size")
    add("| Side | n | P(T1 first) | P(T2 first) | P(T3 first) | P(stop first) | Avg bars T1/T2 | Avg MFE / MAE | E[R] |")
    add("|---|---:|---|---|---|---|---|---|---:|")
    for side in ("bull", "bear"):
        hs = res["hist"][side]
        if not hs.get("sufficient"):
            add(f"| {side} | {hs['n']} | not reported (n < {hs['min_samples']}) | | | | | | |")
            continue
        add(f"| {side} | {hs['n']} | {_pct(hs['p_t1'])}{_ci(hs['ci_t1'])} | {_pct(hs['p_t2'])}{_ci(hs['ci_t2'])} | "
            f"{_pct(hs['p_t3'])}{_ci(hs['ci_t3'])} | {_pct(hs['p_stop_first'])}{_ci(hs['ci_stop_first'])} | "
            f"{f(hs['avg_bars_t1'], 1)} / {f(hs['avg_bars_t2'], 1)} | {hs['avg_mfe_r']:.2f}R / {hs['avg_mae_r']:.2f}R | {hs['exp_r']:+.2f} |")
    wf = res.get("wf") or {}
    if wf.get("error"):
        add(f"- Walk-forward: {wf['error']}")
    elif wf:
        add(f"- Walk-forward ({best}, folds {wf['folds']}, {wf['n']} out-of-sample test points): Brier {wf['brier']:.4f} vs "
            f"base rate {wf['brier_base']:.4f} → skill {f(wf['skill'], 3)} ({'VALIDATED' if wf.get('validated') else 'NOT validated'}: needs ≥ {wf.get('min_skill')}). "
            f"Actual R: all {wf['actual_r_all']:+.2f}, top tercile of predicted E[R] {f(wf['actual_r_top_tercile'])}; "
            f"corr(pred E[R], actual R) {f(wf['corr_er_r'])}")
        add("  Calibration (pred → actual, n): " + "; ".join(f"{b}: {p_:.2f}→{a:.2f} ({n})" for b, p_, a, n in wf["calibration"]))
    add("- Backtested/out-of-sample history only. No live record yet: see `cli.py journal report`.")

    # K
    add("\n## K. Data confidence")
    dc = o["confidence"]
    add(f"- **{dc['level']}** ({dc['points']}/100). " + ("; ".join(dc["notes"]) if dc["notes"] else "no major gaps"))
    add("- Missing: " + "; ".join(res["missing"]))

    # L
    fin, note = res["final"]
    add(f"\n## L. Final decision: **{fin}**")
    add(f"- Python decision: {res['python_decision'][0]}")
    for w in res["python_decision"][1]:
        add(f"  - {w}")
    add(f"- {note}")
    if res.get("journal_id"):
        add(f"- Recorded as paper recommendation #{res['journal_id']} (journal: {cfg['journal']['db']}).")
    return "\n".join(L)


def render_journal(rep: dict, period: str) -> str:
    if rep.get("empty"):
        return "Journal is empty. Run `cli.py recommend SYMBOL` first."
    L = [f"# Paper-trade journal — {period}", f"- Recommendations: {rep['total']} · status {rep['by_status']} · decisions {rep['by_decision']}"]
    if not rep.get("periods"):
        L.append("- No recommendations have closed yet. Run `cli.py journal update` after the market moves.")
        return "\n".join(L)

    def row(name, p):
        if not p.get("n"):
            return f"| {name} | 0 | | | | | | | |"
        return (f"| {name} | {p['n']} | {p['win_rate']:.0f}% | {p['expectancy_r']:+.2f} | {f(p.get('profit_factor'))} | "
                f"{p['max_dd_r']:.2f}R | {f(p.get('brier_t1'), 3)} | {f(p.get('mean_p_t1'))}→{f(p.get('actual_t1'))} | "
                f"{f(p.get('ml_accuracy'), 0)} |")
    hdr = ["| Group | n | Win% | Exp R | PF | Max DD | Brier T1 | P(T1) pred→actual | ML acc% |", "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    L += ["\n## By period (all = incl. shadow WAIT/NO TRADE outcomes; actionable = BUY/SELL only)"] + hdr
    for p in rep["periods"]:
        L.append(row(p["period"] + " all", p["all"]))
        L.append(row(p["period"] + " actionable", p["actionable"]))
    L.append(row("OVERALL all", rep["overall_all"]))
    L.append(row("OVERALL actionable", rep["overall_actionable"]))
    for g, vals in rep["groups"].items():
        L += [f"\n## By {g}"] + hdr + [row(k, v) for k, v in vals.items()]
    L.append("\n## Calibration of P(T1)")
    L += [f"- {b}: predicted {p:.2f}, actual {a:.2f} (n={n})" for b, p, a, n in rep.get("calibration", [])]
    L.append("\nParameters are never retrained or changed automatically from these results.")
    return "\n".join(L)
