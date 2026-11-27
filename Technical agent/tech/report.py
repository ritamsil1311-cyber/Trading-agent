"""Renders the A-H report as Markdown text (printed to the terminal; nothing is saved)."""
from __future__ import annotations

from tech import quant, setups


def f(x, d=2, suf=""):
    if x is None:
        return "n/a"
    if isinstance(x, float) and x != x:
        return "n/a"
    return f"{x:,.{d}f}{suf}"


def _lv(lst, n=3):
    return ", ".join(f"{x['price']:.2f}({x['touches']})" for x in lst[:n]) or "none"


def render(ctx: dict, cfg: dict) -> str:
    if ctx.get("fatal"):
        return f"# NO TRADE\n\n{ctx['fatal']}\n"
    i, q, m = ctx["inst"], ctx["quant"], ctx["market"]
    fr, S = ctx["fresh"], ctx["structs"]
    L: list[str] = []
    add = L.append
    title = f"{i.name}" + (f" — {i.company}" if i.company and i.company != i.name else "")
    add(f"# {title}")
    add(f"Price **{f(ctx['price'])}** at {ctx['price_ts']:%Y-%m-%d %H:%M} IST · run {fr['now']:%Y-%m-%d %H:%M} IST · market {fr['market']}")
    for w in fr["warnings"]:
        add(f"> ⚠ {w}")

    # A
    add("\n## A. Market Overview")
    b = m.get("bench")
    if b:
        add(f"- Nifty 50 {f(b['close'])} ({b['date']}): 5d {f(b['ret5'], 1, '%')}, 20d {f(b['ret20'], 1, '%')}, "
            f"EMA trend {b['trend']}, {'above' if b['above200'] else 'below'} 200-EMA")
    v = m.get("vix")
    if v:
        add(f"- India VIX {f(v['level'])} ({f(v['pctile_1y'], 0)}th pctile, 1y)")
    if m["sectors"]:
        add("- Sector indices, 20d return: " + ", ".join(f"{s['index'].replace('^CNX', '').replace('^NSE', '')} {s['ret20']:+.1f}%" for s in m["sectors"]))
    if m.get("sector_index"):
        add(f"- Instrument sector: {i.industry} → {m['sector_index']}; 63d RS vs sector {f(q.get('rs_sector_63d'), 1, '%')}")
    rid, rwhy = ctx["regime"]
    add(f"- **Regime: {rid}. {quant.REGIMES[rid]}** — {'; '.join(rwhy)}")
    add(f"- Volatility: ATR(14) {f(q['atr'])} ({f(q['atr_pct_of_price'], 2, '%')} of price, {f(q['atr_pctile_1y'], 0)}th pctile), HV20 {f(q['hv20'], 1, '%')}, HV60 {f(q['hv60'], 1, '%')}")
    if ctx.get("calendar"):
        add(f"- Corporate calendar: {ctx['calendar']}")
    if ctx["news"]:
        add("- Recent headlines (News agent DB, last 7d, not verified here):")
        for n in ctx["news"][:5]:
            add(f"  - {n['at'][:16]} [{n['source']}] {n['headline'][:140]}")
    else:
        add("- News/corporate events: none found in News agent DB for the last 7 days (or DB absent)")

    # B
    add("\n## B. Institutional Analysis")
    add("| TF | Last bar | Swings | EMA | Last BOS/CHoCH | Supports (touches) | Resistances | Zone |")
    add("|---|---|---|---|---|---|---|---|")
    for tf in ["1mo", "1wk", "1d", "4h", "1h", "15m", "5m"]:
        s = S.get(tf)
        if not s:
            add(f"| {tf} | no data | | | | | | |")
            continue
        ts = ctx["md"].last_ts(tf)
        e = s.last_event
        ev = f"{e['type']} {e['dir']} @{e['level']:.2f} ({e['bars_ago']} bars ago)" if e else "none"
        add(f"| {tf} | {ts:%m-%d %H:%M} | {s.trend} | {ctx['ma'].get(tf)} | {ev} | {_lv(s.supports)} | {_lv(s.resistances)} | {s.zone or 'n/a'} |")
    add("\n**Liquidity** (price-pattern labels, not observed institutional orders)")
    for tf in ("1d", "4h", "1h", "15m"):
        s = S.get(tf)
        if not s:
            continue
        bits = []
        if s.equal_highs:
            bits.append("equal highs (buy-side liq.) " + ", ".join(f"{x:.2f}" for x in s.equal_highs[:3]))
        if s.equal_lows:
            bits.append("equal lows (sell-side liq.) " + ", ".join(f"{x:.2f}" for x in s.equal_lows[-3:]))
        if s.sweep:
            bits.append(f"{s.sweep['dir']} at {s.sweep['level']:.2f} {s.sweep['bars_ago']} bars ago")
        for g in s.fvgs[-2:]:
            bits.append(f"unfilled {g['dir']} FVG {g['low']:.2f}-{g['high']:.2f}")
        for ob in s.order_blocks[-2:]:
            bits.append(f"{ob['dir']} OB candidate {ob['low']:.2f}-{ob['high']:.2f}")
        add(f"- {tf}: " + ("; ".join(bits) if bits else "nothing notable"))

    add("\n**Volume Profile** (bar volume spread across each bar's range — approximation)")
    for name, label in (("daily_90", "90-day daily"), ("composite", f"{cfg['volume_profile']['composite_sessions']}-session 15m"), ("session", "last session 5m")):
        p = ctx["profiles"].get(name)
        if p:
            add(f"- {label}: POC {f(p['poc'])}, VAH {f(p['vah'])}, VAL {f(p['val'])}; HVN {', '.join(f(x) for x in p['hvn'][:4]) or '-'}; "
                f"LVN {', '.join(f(x) for x in p['lvn'][:4]) or '-'}")
        else:
            add(f"- {label}: unavailable (no volume)")
    from tech.volume import position_vs_profile
    if ctx["profiles"].get("composite"):
        add(f"- Price is {position_vs_profile(ctx['price'], ctx['profiles']['composite'])}")
    vb = ctx.get("vol_beh")
    if vb:
        add(f"- Daily: up-day/down-day volume (20d) {f(vb['up_down_vol_ratio'])}, last session volume {f(vb['last_vs_avg'])}x 20d avg")

    add("\n**VWAP**")
    vw = ctx.get("vwap")
    if vw:
        lc = vw["last_cross"]
        add(f"- Session {vw['session']}: VWAP {f(vw['vwap'])}, price {vw['side']} by {vw['dev_sd']:+.1f}σ; {vw['pct_bars_above']:.0f}% of bars above; "
            f"{vw['crosses']} crosses" + (f"; last {lc['type']} at {lc['time']:%H:%M} on {f(lc['vol_ratio'], 1)}x volume" if lc else ""))
        add("- Being above VWAP shows where the average participant's cost sits; it does not by itself mean institutional buying.")
    else:
        add("- Session VWAP unavailable (no intraday volume)")
    av = ctx["avwap"]
    add(f"- Anchored VWAP from daily swing low {av['low_anchor']}: {f(av['from_low'])}; from swing high {av['high_anchor']}: {f(av['from_high'])}")

    add("\n**Order flow**: unavailable. Yahoo bars have no bid/ask volume, delta, CVD, footprint or depth. "
        "This part of the analysis is incomplete and scores 0.")
    if ctx.get("clv") is not None:
        add(f"- Bar-shape proxy (close-location × volume, last 20×15m): {ctx['clv']:+.2f}. Not order flow; shown for context only, not scored.")

    # C
    add("\n## C. Derivatives Analysis")
    d = ctx["deriv"]
    fut = d.get("futures")
    if fut:
        add(f"- Near futures ({fut['expiry']}): {f(fut['price'])}, chg {f(fut['pchange'], 2, '%')}, OI {f(fut['oi'], 0)}, ΔOI {f(fut['chg_oi'], 0)} → **{fut['buildup']}**"
            + (f"; basis {f(d.get('basis'))} ({f(d.get('basis_pct'), 2, '%')})" if d.get("basis") is not None else ""))
    ch = d.get("chain")
    if ch:
        add(f"- Option chain {ch['expiry']} (NSE ts {d.get('chain_ts')}): PCR(OI) {f(ch['pcr_oi'])}, PCR(ΔOI) {f(ch['pcr_chg_oi'])}, ATM {ch['atm']}, "
            f"ATM IV {f(ch['atm_iv'], 1, '%')}, IV pctile {f(d.get('iv_pct'), 0)} ({d.get('iv_samples', 0)} samples), 3% put-call skew {f(ch['skew_3pct'], 1)}")
        add(f"- Call OI walls (resistance candidates): {', '.join(f'{k:g} ({v:,.0f})' for k, v in ch['call_walls'])}")
        add(f"- Put OI walls (support candidates): {', '.join(f'{k:g} ({v:,.0f})' for k, v in ch['put_walls'])}")
        add(f"- Fresh writing: calls {', '.join(f'{k:g} ({v:+,.0f})' for k, v in ch['call_writing'])}; puts {', '.join(f'{k:g} ({v:+,.0f})' for k, v in ch['put_writing'])}")
        add("- OI is read together with price; a wall can be a hedge, not a directional bet.")
        if d.get("chain_table"):
            from tech.options import render_table
            add("\n**Option chain (CE | strike | PE)**")
            add(render_table(d["chain_table"]))
            cfr = d.get("chain_freshness") or {}
            add(f"- Chain freshness: {cfr.get('status')} ({cfr.get('reason', '')})")
    for msg in d.get("missing", []):
        add(f"- Missing: {msg}")

    # D
    add("\n## D. Quantitative Analysis")
    mh = q["macd"]
    add(f"- RSI(14) {f(q['rsi'], 1)} · MACD {f(mh['macd'])} / signal {f(mh['signal'])} / hist {f(mh['hist'])} ({'rising' if q['macd_hist_rising'] else 'falling'}) · "
        f"ADX {f(q['adx'], 1)} (+DI {f(q['pdi'], 1)}, -DI {f(q['mdi'], 1)})")
    bb = q["bb"]
    add(f"- Bollinger(20,2): {f(bb['lower'])} / {f(bb['mid'])} / {f(bb['upper'])}, %B {f(bb['pct_b'])}, bandwidth pctile {f(q['bb_bw_pctile_1y'], 0)}")
    e = q["ema"]
    add(f"- EMA20 {f(e[20])}, EMA50 {f(e[50])}, EMA200 {f(e[200])}")
    add("- Returns: " + ", ".join(f"{k} {v:+.1f}%" for k, v in q["ret"].items()))
    add(f"- RS vs Nifty 63d {f(q.get('rs_bench_63d'), 1, '%')}; corr/beta vs Nifty 60d {f(q.get('corr_bench_60d'))}/{f(q.get('beta_bench_60d'))}; "
        f"vs sector {f(q.get('corr_sector_60d'))}/{f(q.get('beta_sector_60d'))}")
    dist = q["dist"]
    add(f"- Daily return distribution (1y): mean {f(dist['mean_d'], 3, '%')}, sd {f(dist['sd_d'], 2, '%')}, skew {f(dist['skew'])}, excess kurtosis {f(dist['kurt'])}")
    add(f"- Mean reversion / persistence: z-score vs 20d mean {f(q['zscore_20'])}, lag-1 autocorr {f(q['autocorr_1'])}, "
        f"variance ratio(5) {f(q['variance_ratio_5'])}, Hurst {f(q['hurst'])} (≈0.5 random walk, >0.5 trending, <0.5 mean-reverting)")
    dv = {k: v for k, v in ctx["divergence"].items() if v}
    add(f"- RSI divergence: {', '.join(f'{k}: {v}' for k, v in dv.items()) if dv else 'none on 1d/4h'}")
    bt = ctx.get("backtest")
    if bt and bt.get("trades"):
        b = cfg["backtest"]
        add(f"\n**Backtest — daily trend-pullback rule on this instrument** ({bt['period'][0]} → {bt['period'][1]}, {bt['years']:.1f}y; "
            f"stop {b['atr_stop']} ATR, target {b['target_r']}R, max {b['max_hold_bars']} bars, costs + slippage included, risk {bt['risk_pct']}%/trade)")
        add("| Trades | Win rate | Avg win | Avg loss | Expectancy | Profit factor | Max DD | Sharpe | Sortino | Strategy | Buy & hold |")
        add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        add(f"| {bt['trades']} ({bt['longs']}L/{bt['shorts']}S) | {bt['win_rate']:.0f}% | {bt['avg_win_r']:+.2f}R ({bt['avg_win_pct']:+.1f}%) | "
            f"{bt['avg_loss_r']:+.2f}R ({bt['avg_loss_pct']:+.1f}%) | {bt['expectancy_r']:+.2f}R | {f(bt['profit_factor'])} | {bt['max_dd_pct']:.1f}% | "
            f"{f(bt['sharpe'])} | {f(bt['sortino'])} | {bt['total_return_pct']:+.1f}% | {bt['buy_hold_pct']:+.1f}% |")
        add(f"- Exits: {bt['exits']}; avg {bt['avg_bars']:.1f} bars held. In-sample, one instrument, untuned fixed rules. "
            "The instrument is a current index member (survivorship bias). This tests the daily rule only, not the full "
            "multi-timeframe score, which has no forward-tested record yet.")
    elif bt:
        add(f"- Backtest: {bt.get('note') or bt.get('error')}")

    # E
    add("\n## E. Trading Opportunities")
    for side, label in (("bull", "A. Bullish scenario"), ("bear", "B. Bearish scenario")):
        sd = ctx["sides"][side]
        s, scd = sd["setup"], sd["score"]
        add(f"\n### {label} — {scd['total']:.0f}/100 ({setups.band(scd['total'], cfg['scoring']['bands'])})")
        add("| Parameter | Recommendation |")
        add("|---|---|")
        add(f"| Instrument | {i.name} — {sd['segment']} |")
        add(f"| Direction | {'Long' if side == 'bull' else 'Short'} ({s.style}) |")
        add(f"| Entry | {f(s.entry_lo)} – {f(s.entry_hi)} (from: {'; '.join(s.entry_sources[:3])}) |")
        add(f"| Confirmation | {s.confirmation} |")
        add(f"| Stop-loss | {f(s.stop)} — {s.stop_source} |")
        for k, (t, src) in enumerate(s.targets, 1):
            add(f"| Target {k} | {f(t)} — {src} ({s.rr[k - 1]:.1f}R) |")
        add(f"| Risk/reward | T1 {s.rr[0]:.1f} · T2 {s.rr[1]:.1f} · T3 {s.rr[2]:.1f} |")
        add(f"| Holding period | {s.holding} |")
        add(f"| Invalidation | {s.invalidation} |")
        add(f"| Confidence score | {scd['total']:.0f}/100 (evidence available for {scd['available_max']} of 100 points; {scd['pct_of_available']:.0f}% of available) |")
        add(f"| Confirmation now | {'MET' if sd['confirmed'] else 'not met'} — {sd['confirm_status']} |")
        add("\n| Component | Points | Evidence |")
        add("|---|---:|---|")
        for name, c in scd["components"].items():
            add(f"| {name.replace('_', ' ')} | {c['pts']:.1f}/{c['max']}{'' if c['available'] else ' (n/a)'} | {'; '.join(c['why'])} |")
        other = ctx["sides"]["bear" if side == "bull" else "bull"]["score"]["components"]
        against = [f"{k.replace('_', ' ')}: {'; '.join(v['why'])}" for k, v in other.items()
                   if v["available"] and k != "risk_reward" and v["pts"] >= 0.6 * v["max"]]
        add(f"\nContradictory evidence: {' | '.join(against) if against else 'nothing strong on the other side'}")
    add("\n### C. No-trade scenario")
    add("Stand aside if neither confirmation appears, if price chops between the two entry zones, or if the regime turns event-driven. "
        "No position is the default.")

    # F
    add("\n## F. Risk Assessment")
    eq = ctx.get("equity")
    add(f"- Account equity: {f(eq, 0) if eq else 'not given'}; default risk {cfg['risk']['risk_pct']}%, max {cfg['risk']['max_risk_pct']}%, "
        f"daily loss limit {cfg['risk']['daily_loss_limit_pct']}%" + (f" (₹{eq * cfg['risk']['daily_loss_limit_pct'] / 100:,.0f})" if eq else ""))
    for side in ("bull", "bear"):
        z = ctx["sides"][side]["sizing"]
        lab = "Long" if side == "bull" else "Short"
        if z.get("ok"):
            add(f"- {lab}: qty {z['qty']:,}" + (f" ({z['lots']} lot × {z['lot']})" if z.get("lot") else "") +
                f", notional ₹{z['notional']:,.0f}, risk ₹{z['risk_inr']:,.0f} ({z['risk_pct']:.2f}%) incl. est. costs ₹{z['costs_inr']:,.0f} "
                f"({z['segment']})" + (f" — {z['note']}" if z.get("note") else ""))
        else:
            add(f"- {lab}: not sized — {z.get('why')}")
    corr = q.get("corr_bench_60d")
    add(f"- Correlation: {f(corr)} with Nifty (60d). Counts against the max {cfg['risk']['max_correlated_positions']} correlated positions if you hold other index-heavy longs/shorts.")
    add("- Rules: never average down, never widen or remove the stop, no re-entry after a stop-out on the same setup the same day.")
    add("- Gap risk: daily stops can fill beyond the stop on overnight gaps (results, global cues).")

    # G
    dec, why = ctx["decision"]
    add(f"\n## G. Final Decision: **{dec}**")
    for w in why:
        add(f"- {w}")
    add("- HOLD is only meaningful for an existing position; this run assumes none.")

    # H
    add("\n## H. Evidence and Data Quality")
    add("- **Observed facts**: OHLCV bars from Yahoo Finance (yfinance) for " + i.yf + "; NSE derivatives JSON where returned; timestamps per timeframe:")
    add("  " + ", ".join(f"{tf} {ts:%Y-%m-%d %H:%M}" if ts else f"{tf} n/a" for tf, ts in fr["per_tf"].items()))
    add("- **Model-derived estimates**: swings/BOS/CHoCH (pivot k per timeframe), S/R clusters, volume profile (range-spread approximation), "
        "VWAP, regime, indicator values, score, backtest metrics.")
    add("- **Trading hypotheses**: scenario entries/targets, liquidity/order-block labels.")
    add("- **Assumptions**: Yahoo intraday may be delayed; cost rates and lot sizes from config (verify); exchange holidays not checked; "
        "stop executes at stop or the open if gapped.")
    missing = ["order flow (bid/ask, delta, CVD, footprint, depth)", "gamma exposure"]
    if not ctx["profiles"].get("composite"):
        missing.append("volume profile & VWAP (no volume for this ticker)")
    missing += [x for x in d.get("missing", []) if "gamma" not in x]
    missing += ctx["md"].notes
    add("- **Missing data**: " + "; ".join(missing))
    add("- A high score does not guarantee a profit. Backtest figures are historical and in-sample, not a live record.")
    return "\n".join(L)
