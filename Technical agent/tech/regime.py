"""in-regime-daily: one market posture (ALLOW / RESTRICT / CASH) for new long risk, plus the test of whether it helps.

Components (0-100 each, point-in-time at the close of day t; usable for entries at the open of t+1):
  trend         Nifty: close>EMA200, EMA50>EMA200, close>EMA50 (each one third)
  breadth       mean of % of Nifty 500 members above their 50-DMA and 200-DMA (tech.market.breadth)
  volatility    100 - India VIX percentile over the past year
  distribution  O'Neil distribution days on Nifty still live in the window
Reported, not scored: FII / Client / Pro index-futures long share (NSE participant-wise OI; the sign of its
effect is not known in advance) and today's FII/DII cash flows (no history, so it can't be tested).

Thresholds are pre-registered in config.yaml (regime_gate). The posture is a ceiling on new risk, never a
buy signal: in generate-signals it may only downgrade.

Caveat: breadth is computed over TODAY's Nifty 500 members (survivorship), so historical breadth reads
stronger than it was and the past posture leans towards ALLOW.
"""
from __future__ import annotations

import io
import logging
import sqlite3
import time
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from tech import market, research, strategies as S

log = logging.getLogger(__name__)
OI_URL = "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d}.csv"
OI_COLS = {"future index long": "fut_idx_long", "future index short": "fut_idx_short",
           "future stock long": "fut_stk_long", "future stock short": "fut_stk_short",
           "option index call long": "opt_idx_call_long", "option index put long": "opt_idx_put_long",
           "option index call short": "opt_idx_call_short", "option index put short": "opt_idx_put_short"}


# ---------------- storage ----------------

def _db(root: Path, cfg: dict) -> sqlite3.Connection:
    p = root / cfg["regime_gate"]["db"]
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE IF NOT EXISTS participant_oi (date TEXT, client TEXT, fut_idx_long REAL, fut_idx_short REAL,"
              " fut_stk_long REAL, fut_stk_short REAL, opt_idx_call_long REAL, opt_idx_put_long REAL,"
              " opt_idx_call_short REAL, opt_idx_put_short REAL, PRIMARY KEY (date, client))")
    c.execute("CREATE TABLE IF NOT EXISTS oi_missing (date TEXT PRIMARY KEY, http INTEGER)")
    c.execute("CREATE TABLE IF NOT EXISTS fii_dii (date TEXT, category TEXT, buy REAL, sell REAL, net REAL,"
              " PRIMARY KEY (date, category))")
    return c


def parse_participant_oi(text: str) -> list[dict]:
    """NSE's CSV: a title line, a header (stray spaces/tabs), rows Client/DII/FII/Pro/TOTAL."""
    lines = [l for l in text.splitlines() if l.strip()]
    hi = next(i for i, l in enumerate(lines) if l.lower().lstrip('"').startswith("client type"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hi:])))
    df.columns = [" ".join(str(c).split()).lower() for c in df.columns]
    out = []
    for _, r in df.iterrows():
        client = str(r["client type"]).strip().upper()
        if client in ("", "NAN"):
            continue
        row = {"client": client}
        for k, v in OI_COLS.items():
            row[v] = float(str(r[k]).replace(",", "")) if k in df.columns else None
        out.append(row)
    return out


def backfill_participant_oi(root: Path, cfg: dict, sessions: list[date], verbose: bool = True) -> dict:
    """Fetch any session not yet stored. 404s are remembered (holidays / unpublished) so they aren't retried."""
    c = _db(root, cfg)
    have = {r[0] for r in c.execute("SELECT DISTINCT date FROM participant_oi")} | \
           {r[0] for r in c.execute("SELECT date FROM oi_missing")}
    todo = [d for d in sessions if d.isoformat() not in have]
    cli = httpx.Client(headers={"User-Agent": cfg["derivatives"]["user_agent"]}, timeout=20, follow_redirects=True)
    got = miss = err = 0
    for i, d in enumerate(todo):
        try:
            r = cli.get(OI_URL.format(d=d.strftime("%d%m%Y")))
        except httpx.HTTPError as e:
            err += 1
            log.info("participant OI %s: %s", d, e)
            continue
        if r.status_code == 200 and "client type" in r.text.lower():
            rows = parse_participant_oi(r.text)
            c.executemany("INSERT OR REPLACE INTO participant_oi VALUES (?,?,?,?,?,?,?,?,?,?)",
                          [(d.isoformat(), x["client"], *[x[v] for v in OI_COLS.values()]) for x in rows])
            got += 1
        elif r.status_code == 404:
            c.execute("INSERT OR REPLACE INTO oi_missing VALUES (?,?)", (d.isoformat(), 404))
            miss += 1
        else:
            err += 1
        if i % 50 == 0:
            c.commit()
            if verbose:
                print(f"  participant OI {i + 1}/{len(todo)} ({d}) stored={got} missing={miss} errors={err}", flush=True)
        time.sleep(cfg["regime_gate"]["oi_request_pause_s"])
    c.commit()
    return {"requested": len(todo), "stored": got, "missing_404": miss, "errors": err}


def store_fii_dii(root: Path, cfg: dict) -> list[dict]:
    """Today's provisional FII/DII cash flows (NSE only serves the latest day, so history accrues from now)."""
    from tech.derivatives import NSE
    rows = NSE(cfg["derivatives"]["user_agent"], cfg["derivatives"]["timeout_s"]).get("/api/fiidiiTradeReact") or []
    out = []
    for r in rows:
        try:
            d = pd.to_datetime(r["date"], format="%d-%b-%Y").date().isoformat()
            out.append({"date": d, "category": r["category"], "buy": float(r["buyValue"]),
                        "sell": float(r["sellValue"]), "net": float(r["netValue"])})
        except (KeyError, ValueError):
            continue
    if out:
        c = _db(root, cfg)
        c.executemany("INSERT OR REPLACE INTO fii_dii VALUES (:date,:category,:buy,:sell,:net)", out)
        c.commit()
    return out


def positioning(root: Path, cfg: dict) -> pd.DataFrame:
    """Index-futures long share (%) per participant per day, and FII's 1-year percentile of it."""
    c = _db(root, cfg)
    d = pd.read_sql("SELECT date, client, fut_idx_long, fut_idx_short FROM participant_oi", c)
    if d.empty:
        return pd.DataFrame()
    d["long_pct"] = d.fut_idx_long / (d.fut_idx_long + d.fut_idx_short) * 100
    p = d.pivot(index="date", columns="client", values="long_pct")
    p.index = pd.to_datetime(p.index)
    p = p.rename(columns=lambda x: f"{x.lower()}_idx_fut_long_pct")
    if "fii_idx_fut_long_pct" in p:
        p["fii_long_pct_rank_1y"] = p["fii_idx_fut_long_pct"].rolling(252, min_periods=120).rank(pct=True) * 100
        p["fii_long_pct_chg_5d"] = p["fii_idx_fut_long_pct"].diff(5)
    return p.sort_index()


# ---------------- components ----------------

def distribution_days(nifty: pd.DataFrame, g: dict) -> pd.Series:
    """Live O'Neil distribution-day count per session. Zero/missing volume => that day can't be one."""
    c, v = nifty["close"].to_numpy(), nifty["volume"].to_numpy(dtype=float)
    live: list[tuple[int, float]] = []
    out = np.zeros(len(c))
    for i in range(len(c)):
        live = [(j, px) for j, px in live if i - j < g["dd_window"] and c[i] < px * (1 + g["dd_invalidate_pct"] / 100)]
        if i > 0 and v[i] > 0 and v[i - 1] > 0 and c[i] <= c[i - 1] * (1 - g["dd_drop_pct"] / 100) and v[i] > v[i - 1]:
            live.append((i, c[i]))
        out[i] = len(live)
    return pd.Series(out, index=nifty.index)


def _dd_score(n: float, tab: dict) -> float:
    for k in sorted(int(x) for x in tab):
        if n <= k:
            return float(tab[k] if k in tab else tab[str(k)])
    return 0.0


def panel(bars: dict[str, pd.DataFrame], industry: dict[str, str], vix: pd.DataFrame, cfg: dict,
          pos: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily posture history (row = session, values known at that session's close)."""
    g = cfg["regime_gate"]
    nifty = bars["^NSEI"]
    f = S.frame(nifty)
    out = pd.DataFrame(index=nifty.index)
    out["nifty"] = f["close"]
    out["above200"], out["ema50_gt_200"], out["above50"] = f["close"] > f["ema200"], f["ema50"] > f["ema200"], f["close"] > f["ema50"]
    out["trend"] = out[["above200", "ema50_gt_200", "above50"]].mean(axis=1) * 100
    out.loc[f["ema200"].isna(), "trend"] = np.nan

    br = market.breadth(market.build_panel(bars, industry))
    out["pct_above_50"], out["pct_above_200"] = br["pct_above_50"], br["pct_above_200"]
    out["net_new_highs"] = br["new_52w_highs"] - br["new_52w_lows"]
    out["breadth"] = (br["pct_above_50"] + br["pct_above_200"]) / 2

    vx = vix["close"].reindex(nifty.index)
    out["vix"] = vx
    out["vix_pct_1y"] = vx.rolling(g["vix_pct_window"], min_periods=120).rank(pct=True) * 100
    out["vix_spike"] = (vx / vx.shift(5) - 1) >= g["vix_spike_5d"]
    out["volatility"] = 100 - out["vix_pct_1y"]

    out["dist_days"] = distribution_days(nifty, g)
    out["distribution"] = out["dist_days"].map(lambda n: _dd_score(n, g["dd_score"]))
    out.loc[: nifty.index[min(g["dd_window"], len(nifty) - 1)], "distribution"] = np.nan   # warm-up

    w = pd.Series(g["weights"], dtype=float)
    comp = out[list(w.index)]
    have = comp.notna()
    out["composite"] = (comp.fillna(0) * w).sum(axis=1) / (have * w).sum(axis=1).replace(0, np.nan)
    out["components_used"] = have.sum(axis=1)

    post = np.where(out["composite"] >= g["allow_min"], "ALLOW", np.where(out["composite"] < g["cash_below"], "CASH", "RESTRICT"))
    post = pd.Series(post, index=out.index).where(out["composite"].notna())
    capped = (out["vix_spike"] | (out["dist_days"] >= g["dd_cap"])) & (post == "ALLOW")
    post[capped] = "RESTRICT"
    out["posture"] = post
    out["capped_by"] = np.where(capped & out["vix_spike"], "vix_spike", np.where(capped, "distribution_days", ""))

    if pos is not None and not pos.empty:
        p = pos.copy()
        p.index = p.index.tz_localize(nifty.index.tz) if p.index.tz is None else p.index
        out = out.join(p, how="left")
    return out


# ---------------- today's posture ----------------

def today(pn: pd.DataFrame, cfg: dict, fii_dii: list[dict], coverage: dict) -> dict:
    g = cfg["regime_gate"]
    x = pn.dropna(subset=["composite"]).iloc[-1]
    post = x["posture"]
    missing = [k for k in g["weights"] if x[k] != x[k]]
    conf = "LOW" if missing or coverage["pct"] < 80 else "MEDIUM" if coverage["pct"] < 95 else "HIGH"
    r = lambda v, n=1: None if v is None or v != v else round(float(v), n)
    d = {"as_of": str(x.name.date()), "posture": post, **g["posture"][post], "composite": r(x["composite"]),
         "confidence": conf, "capped_by": x["capped_by"] or None, "missing_components": missing,
         "components": {k: r(x[k], 0) for k in g["weights"]},
         "inputs": {"nifty": r(x["nifty"], 2), "nifty_above_ema200": bool(x["above200"]), "ema50_above_ema200": bool(x["ema50_gt_200"]),
                    "pct_above_50dma": r(x["pct_above_50"]), "pct_above_200dma": r(x["pct_above_200"]),
                    "net_new_52w_highs": int(x["net_new_highs"]), "india_vix": r(x["vix"], 2), "vix_pct_1y": r(x["vix_pct_1y"], 0),
                    "vix_spike_5d": bool(x["vix_spike"]), "distribution_days_live": int(x["dist_days"])},
         "positioning_unscored": {k: r(x.get(k)) for k in ("fii_idx_fut_long_pct", "fii_long_pct_rank_1y", "fii_long_pct_chg_5d",
                                                         "client_idx_fut_long_pct", "pro_idx_fut_long_pct") if k in x.index},
         "fii_dii_cash_cr": {r_["category"]: r_["net"] for r_ in fii_dii} or None,
         "coverage": coverage,
         "previous": {"posture_5d_ago": pn["posture"].dropna().iloc[-6] if len(pn["posture"].dropna()) > 5 else None,
                      "days_in_posture": int((pn["posture"].dropna()[::-1] != post).argmax() or len(pn["posture"].dropna()))}}
    return d


def render_today(d: dict) -> str:
    i, c = d["inputs"], d["components"]
    L = [f"# Market posture — {d['as_of']} (decided at the close; applies to new risk from the next open)",
         f"**{d['posture']}** · composite {d['composite']} · exposure ceiling {d['exposure_ceiling_pct']}% · "
         f"risk × {d['risk_mult']} · confidence {d['confidence']}"
         + (f" · capped by {d['capped_by']}" if d["capped_by"] else ""),
         f"In this posture for {d['previous']['days_in_posture']} sessions (5 sessions ago: {d['previous']['posture_5d_ago']}).",
         "", "| Component | Score | Inputs |", "|---|---|---|",
         f"| Trend (Nifty) | {c['trend']} | {i['nifty']:,} · above EMA200 {i['nifty_above_ema200']} · EMA50>EMA200 {i['ema50_above_ema200']} |",
         f"| Breadth (Nifty 500) | {c['breadth']} | {i['pct_above_50dma']}% > 50-DMA · {i['pct_above_200dma']}% > 200-DMA · net new highs {i['net_new_52w_highs']:+d} |",
         f"| Volatility | {c['volatility']} | India VIX {i['india_vix']} ({i['vix_pct_1y']}th pct of 1y) · 5-day spike {i['vix_spike_5d']} |",
         f"| Distribution days | {c['distribution']} | {i['distribution_days_live']} live in last 25 sessions |"]
    p = d["positioning_unscored"]
    if p:
        L.append(f"| Positioning (not scored) | – | FII index-futures long {p.get('fii_idx_fut_long_pct')}% "
                 f"(1y pct {p.get('fii_long_pct_rank_1y')}, 5d Δ {p.get('fii_long_pct_chg_5d')}) · Client {p.get('client_idx_fut_long_pct')}% · Pro {p.get('pro_idx_fut_long_pct')}% |")
    if d["fii_dii_cash_cr"]:
        L.append("| Cash flows today (not scored) | – | " + " · ".join(f"{k} {v:+,.0f} cr" for k, v in d["fii_dii_cash_cr"].items()) + " |")
    if d["missing_components"]:
        L.append(f"\nMissing: {', '.join(d['missing_components'])} (weights renormalised; confidence lowered).")
    L.append(f"\nCoverage: {d['coverage']['members_today']}/{d['coverage']['universe']} Nifty 500 members ({d['coverage']['pct']:.0f}%). "
             "Breadth uses today's members (survivorship). Posture is a ceiling on new long risk, not a buy signal.")
    return "\n".join(L)


# ---------------- does the gate help? ----------------

def _key(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s)
    return (d.dt.tz_convert("Asia/Kolkata") if d.dt.tz is not None else d).dt.normalize().dt.tz_localize(None)


def attach(tr: pd.DataFrame, pn: pd.DataFrame) -> pd.DataFrame:
    p = pn[["posture", "composite", "trend", "breadth", "volatility", "distribution"]].copy()
    p.index = _key(pd.Series(p.index)).to_numpy()
    t = tr.copy()
    t["_d"] = _key(t["date"])
    return t.join(p, on="_d").drop(columns="_d")


def diff_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 7) -> tuple[float, float, float, float]:
    """Mean R of a minus mean R of b, resampling calendar months jointly (both sets share the month draw)."""
    m = lambda x: _key(x["date"]).dt.to_period("M").astype(str)
    A = a.assign(m=m(a)).groupby("m")["r"].agg(["sum", "count"])
    B = b.assign(m=m(b)).groupby("m")["r"].agg(["sum", "count"])
    months = sorted(set(A.index) | set(B.index))
    A, B = A.reindex(months, fill_value=0), B.reindex(months, fill_value=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(months), size=(n_boot, len(months)))
    sa, ca, sb, cb = (x.to_numpy() for x in (A["sum"], A["count"], B["sum"], B["count"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    d = d[np.isfinite(d)]
    obs = a["r"].mean() - b["r"].mean()
    from scipy.stats import norm
    p = float(norm.sf(obs / d.std())) if d.std() > 0 else float("nan")
    return float(obs), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), p


def evaluate(tr: pd.DataFrame, pn: pd.DataFrame, cfg: dict, name: str) -> dict:
    """Pre-registered verdict: the gate adds value if (1) ALLOW beats RESTRICT+CASH with the CI of the difference > 0,
    (2) the difference has the same sign in both halves of the sample, (3) the gated portfolio's CAGR/|maxDD| is >= ungated."""
    t = attach(tr, pn).dropna(subset=["posture"])
    out = {"name": name, "n": len(t), "dropped_no_posture": len(tr) - len(t), "buckets": {}}
    for k in ("ALLOW", "RESTRICT", "CASH"):
        x = t[t.posture == k]
        s = research.stats(x) if len(x) else {"n": 0}
        out["buckets"][k] = {"n": len(x), "share_pct": len(x) / max(len(t), 1) * 100, "exp_r": s.get("exp_r"),
                             "ci": s.get("exp_r_ci"), "win_rate": s.get("win_rate")}
    a, b = t[t.posture == "ALLOW"], t[t.posture != "ALLOW"]
    if len(a) >= 30 and len(b) >= 30:
        obs, lo, hi, p = diff_bootstrap(a, b)
        mid = _key(t["date"]).sort_values().iloc[len(t) // 2]
        halves = []
        for part in (t[_key(t["date"]) < mid], t[_key(t["date"]) >= mid]):
            pa, pb = part[part.posture == "ALLOW"], part[part.posture != "ALLOW"]
            halves.append(float(pa.r.mean() - pb.r.mean()) if len(pa) >= 10 and len(pb) >= 10 else None)
        out["allow_minus_rest"] = {"diff_r": obs, "ci": (lo, hi), "p": p, "halves": halves}
    else:
        out["allow_minus_rest"] = None
    tt = t.copy()
    if "sector" not in tt:
        tt["sector"] = "other"
    ung = research.portfolio(tt, cfg)
    gated = research.portfolio(tt[tt.posture != "CASH"].assign(r=lambda x: x["r"] * x["posture"].map(
        {k: v["risk_mult"] for k, v in cfg["regime_gate"]["posture"].items()})), cfg)
    out["portfolio"] = {"ungated": ung, "gated": gated}
    ratio = lambda p: (p.get("cagr_pct", 0) / abs(p["max_dd_pct"])) if p.get("max_dd_pct") else None
    d = out["allow_minus_rest"]
    checks = {"1_allow_beats_rest_ci>0": bool(d and d["ci"][0] > 0),
              "2_same_sign_both_halves": bool(d and all(h is not None and h > 0 for h in d["halves"])),
              "3_gated_return/drawdown>=ungated": bool(ratio(gated) is not None and ratio(ung) is not None and ratio(gated) >= ratio(ung))}
    out["checks"], out["adds_value"] = checks, all(checks.values())
    # exploratory only (not part of the verdict): which component separates outcomes? top vs bottom half
    expl = {}
    for comp in ("trend", "breadth", "volatility", "distribution"):
        x = t.dropna(subset=[comp])
        if len(x) < 60:
            continue
        med = x[comp].median()
        hi_, lo_ = x[x[comp] > med], x[x[comp] <= med]
        if len(hi_) >= 30 and len(lo_) >= 30:
            obs, l, h, p = diff_bootstrap(hi_, lo_)
            expl[comp] = {"median": float(med), "diff_r": obs, "ci": (l, h), "p": min(1.0, 2 * min(p, 1 - p))}   # two-sided
    out["exploratory_components"] = expl
    out["exploratory_holm"] = research.holm({k: v["p"] for k, v in expl.items()})
    return out


def positioning_test(tr: pd.DataFrame, pn: pd.DataFrame) -> dict | None:
    """Exploratory: MR trades split by FII index-futures long share (1y percentile) tercile at entry."""
    if "fii_long_pct_rank_1y" not in pn:
        return None
    p = pn[["fii_long_pct_rank_1y"]].copy()
    p.index = _key(pd.Series(p.index)).to_numpy()
    t = tr.copy()
    t["_d"] = _key(t["date"])
    t = t.join(p, on="_d").dropna(subset=["fii_long_pct_rank_1y"])
    if len(t) < 90:
        return {"n": len(t), "note": "too few trades with positioning history"}
    t["tercile"] = pd.cut(t["fii_long_pct_rank_1y"], [0, 33.3, 66.7, 100.1], labels=["low", "mid", "high"])
    res = {"n": len(t)}
    for k, x in t.groupby("tercile", observed=True):
        s = research.stats(x)
        res[str(k)] = {"n": len(x), "exp_r": s.get("exp_r"), "ci": s.get("exp_r_ci")}
    hi_, lo_ = t[t.tercile == "high"], t[t.tercile == "low"]
    if len(hi_) >= 30 and len(lo_) >= 30:
        obs, l, h, pv = diff_bootstrap(hi_, lo_)
        res["high_minus_low"] = {"diff_r": obs, "ci": (l, h), "p_two_sided": min(1.0, 2 * min(pv, 1 - pv))}
    return res


def render_eval(evs: list[dict], pn: pd.DataFrame, pos_test: dict | None) -> str:
    f2 = lambda v: "n/a" if v is None or v != v else f"{v:+.3f}"
    ci = lambda c: "" if not c or c[0] != c[0] else f" [{c[0]:+.2f}, {c[1]:+.2f}]"
    p = pn["posture"].dropna()
    L = ["# Does the posture gate help? (pre-registered thresholds; nothing tuned to these results)",
         f"Posture history {p.index[0].date()} → {p.index[-1].date()}: " + ", ".join(
             f"{k} {v:.0f}%" for k, v in (p.value_counts(normalize=True) * 100).items()),
         "Breadth uses today's Nifty 500 members (survivorship): history leans towards ALLOW.", ""]
    for e in evs:
        L.append(f"## {e['name']} — {e['n']} trades" + (f" ({e['dropped_no_posture']} before posture history)" if e["dropped_no_posture"] else ""))
        L += ["| Posture at entry | Trades | Share | E[R] [95% CI] | Win % |", "|---|---|---|---|---|"]
        for k, b in e["buckets"].items():
            L.append(f"| {k} | {b['n']} | {b['share_pct']:.0f}% | {f2(b['exp_r'])}{ci(b['ci'])} | "
                     f"{'n/a' if b['win_rate'] is None else f'{b['win_rate']:.0f}'} |")
        d = e["allow_minus_rest"]
        if d:
            L.append(f"\nALLOW − (RESTRICT+CASH): {f2(d['diff_r'])}R{ci(d['ci'])}, p={d['p']:.3f}; "
                     f"first half {f2(d['halves'][0])}, second half {f2(d['halves'][1])}")
        u, g = e["portfolio"]["ungated"], e["portfolio"]["gated"]
        fp = lambda x: "n/a" if not x.get("trades_taken") else f"CAGR {x['cagr_pct']:.1f}%, max DD {x['max_dd_pct']:.1f}%, Sharpe {x['sharpe_monthly'] or float('nan'):.2f}, {x['trades_taken']} taken"
        L.append(f"Portfolio ungated: {fp(u)}\nPortfolio gated (no CASH entries, RESTRICT at half risk): {fp(g)}")
        L.append("Checks: " + " · ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in e["checks"].items())
                 + f" → **{'gate adds value' if e['adds_value'] else 'gate NOT shown to add value'}**")
        if e["exploratory_components"]:
            L.append("Exploratory (top minus bottom half of each component; two-sided, Holm-adjusted p): " + "; ".join(
                f"{k} {f2(v['diff_r'])}R{ci(v['ci'])} p_holm={e['exploratory_holm'].get(k, float('nan')):.2f}"
                for k, v in e["exploratory_components"].items()))
        L.append("")
    if pos_test:
        L.append("## Exploratory: FII index-futures long share (1y percentile tercile) vs MR-extension outcome")
        if "note" in pos_test:
            L.append(pos_test["note"])
        else:
            L.append(" · ".join(f"{k}: n={pos_test[k]['n']} E[R] {f2(pos_test[k]['exp_r'])}{ci(pos_test[k]['ci'])}"
                                for k in ("low", "mid", "high") if k in pos_test))
            if "high_minus_low" in pos_test:
                h = pos_test["high_minus_low"]
                L.append(f"high − low: {f2(h['diff_r'])}R{ci(h['ci'])}, two-sided p={h['p_two_sided']:.3f} (exploratory; not used in the posture)")
    return "\n".join(L)
