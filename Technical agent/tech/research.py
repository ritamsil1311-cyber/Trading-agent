"""Deliverables 3 and 6: run every strategy family independently, then validate.

A family counts as having an edge only if its PRE-REGISTERED canonical variant passes all of:
  1. E[R] > 0 after costs with Holm-adjusted p < 0.05 across ALL variants tested (multiple-testing control),
     p from a month-block bootstrap (trades in the same month are correlated).
  2. Walk-forward: choosing the best variant on the trailing 3 years and trading it the next year gives
     positive out-of-sample E[R] and >= 60% positive years (selection bias is measured, not ignored).
  3. Parameter sensitivity: >= 70% of the family's variants have E[R] > 0.
  4. The most recent 2 years (never used to pick anything) have E[R] > 0.
  5. A portfolio with exposure limits (max positions, max per sector, 0.5% risk, capital cap) grows.
The best historical return is never the selection criterion.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tech import probability, quant, strategies as S


# ---------- statistics ----------

def block_bootstrap(r: np.ndarray, months: np.ndarray, n_boot: int = 2000, seed: int = 1) -> tuple[float, float, float]:
    """95% CI and one-sided p-value (H0: mean <= 0) for the trade-weighted mean, resampling calendar months."""
    if len(r) < 10:
        return (float("nan"), float("nan"), float("nan"))
    df = pd.DataFrame({"r": r, "m": months})
    g = df.groupby("m")["r"].agg(["sum", "count"])
    sums, cnts = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    # p from the bootstrap standard error (normal approximation): no 1/n_boot resolution floor, which matters
    # once Holm multiplies p by the number of tests
    from scipy.stats import norm
    sd = means.std()
    p = float(norm.sf(sums.sum() / cnts.sum() / sd)) if sd > 0 else (0.0 if sums.sum() > 0 else 1.0)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), p


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(((k, v) for k, v in pvals.items() if v == v), key=lambda x: x[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def stats(tr: pd.DataFrame, min_n: int = 30) -> dict:
    n = len(tr)
    out = {"n": n, "sufficient": n >= min_n}
    if n == 0:
        return out
    r = tr["r"].to_numpy()
    months = pd.to_datetime(tr["date"]).dt.to_period("M").astype(str).to_numpy()
    lo, hi, p = block_bootstrap(r, months)
    wins, losses = r[r > 0], r[r <= 0]
    out.update(
        n_independent=int(tr.assign(m=months).groupby(["ticker", "m"]).ngroups),
        exp_r=float(r.mean()), exp_r_ci=(lo, hi), p_value=p, median_r=float(np.median(r)),
        win_rate=float((r > 0).mean() * 100), profit_factor=float(wins.sum() / -losses.sum()) if losses.sum() < 0 else None,
        avg_ret_pct=float(tr["ret_pct"].mean()), avg_bars=float(tr["bars"].mean()),
        avg_mfe_r=float(tr["mfe_r"].mean()), avg_mae_r=float(tr["mae_r"].mean()))
    for k in ("t1", "t2", "t3"):
        c = int(tr[k].sum())
        out[f"p_{k}"], out[f"ci_{k}"] = c / n, probability.wilson(c, n)
    for reason in ("stop", "expiry", "target", "signal"):
        c = int((tr["reason"] == reason).sum())
        out[f"p_exit_{reason}"], out[f"ci_exit_{reason}"] = c / n, probability.wilson(c, n)
    return out


# ---------- running families ----------

def _worker(args):
    ticker, df, variants, cost_pct, ctx = args[:5]
    side = args[5] if len(args) > 5 else 1
    if len(df) < 400:
        return []
    f = S.frame(df)
    if ctx is not None:
        f = f.join(ctx, how="left")
    trades = []
    runner = S.run_variant if side == 1 else S.run_variant_short
    for v in variants:
        for t in runner(f, v, cost_pct, ticker):
            if ctx is not None:
                for col in ctx.columns:
                    t[col] = f[col].iloc[t["pos"]]
            for col in ("rsi2", "rsi14", "adx", "pdi", "mdi", "atr_rank", "rel_vol", "ext20", "z20", "pct_b", "ret21",
                        "ret63", "bw_rank", "traded_value"):
                t[col] = float(f[col].iloc[t["pos"]])
            c, a = f["close"].iloc[t["pos"]], f["atr"].iloc[t["pos"]]
            t["dist_hh55_atr"] = float((f["hh55"].iloc[t["pos"]] - c) / a)
            t["dist_low20_atr"] = float((c - f["low"].iloc[max(0, t["pos"] - 19):t["pos"] + 1].min()) / a)
            trades.append(t)
    return trades


def context_frame(bench: pd.DataFrame, sector: pd.DataFrame | None) -> pd.DataFrame:
    """Benchmark trend/regime and sector relative strength, point-in-time, keyed by date."""
    bf = S.frame(bench)
    ctx = pd.DataFrame({"bench_regime": bf["regime"], "bench_above200": (bf["close"] > bf["ema200"]).astype(float),
                        "bench_ret63": bf["ret63"]}, index=bench.index)
    if sector is not None and len(sector) > 300:
        sc = sector["close"].reindex(bench.index).ffill()
        ctx["sector_rs63"] = (sc / sc.shift(63) - 1 - ctx["bench_ret63"]) * 100
    else:
        ctx["sector_rs63"] = np.nan
    return ctx


def run_all(bars: dict[str, pd.DataFrame], cfg: dict, root: Path, industry: dict[str, str], sector_bars: dict,
            variants: list[S.Variant] | None = None, workers: int = 6, cache_key: str = "", side: int = 1,
            only: set[str] | None = None) -> pd.DataFrame:
    """side=1 long (cash delivery costs); side=-1 short (futures costs, F&O names only via `only`)."""
    variants = variants or (S.grid() if side == 1 else S.grid_short())
    key = hashlib.sha256(json.dumps([cache_key, side, sorted(only or []), sorted(bars), [v.name for v in variants],
                                     str(max(df.index[-1] for df in bars.values()))]).encode()).hexdigest()[:16]
    cf = root / "data" / "cache" / "research" / f"trades_{key}.pkl"
    cf.parent.mkdir(parents=True, exist_ok=True)
    if cf.exists():
        return pd.read_pickle(cf)
    cost = quant.round_trip_pct(1000, 100, "equity_delivery" if side == 1 else "futures", cfg)   # incl. slippage
    bench = bars["^NSEI"]
    ctx_cache = {}
    jobs = []
    for t, df in bars.items():
        if t.startswith("^") or t == "NIFTY_FIN_SERVICE.NS" or (only is not None and t not in only):
            continue
        sec_t = cfg["sector_index"].get(industry.get(t, ""))
        if sec_t not in ctx_cache:
            ctx_cache[sec_t] = context_frame(bench, sector_bars.get(sec_t))
        ctx = ctx_cache[sec_t].copy()
        ctx["rs63"] = np.nan
        c = df["close"].reindex(ctx.index)
        ctx["rs63"] = (c / c.shift(63) - 1 - ctx["bench_ret63"]) * 100
        jobs.append((t, df, variants, cost, ctx.reindex(df.index), side))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker, jobs, chunksize=4):
            rows.extend(res)
    tr = pd.DataFrame(rows)
    if not tr.empty:
        tr["sector"] = tr["ticker"].map(industry).fillna("Index/other")
        tr["year"] = pd.to_datetime(tr["date"]).dt.year
    tr.to_pickle(cf)
    return tr


# ---------- validation ----------

def walk_forward_selection(tr: pd.DataFrame, family: str, train_years: int = 3, min_n: int = 30) -> dict:
    fam = tr[tr.family == family]
    years = sorted(fam.year.unique())
    picks, oos = [], []
    for y in years:
        past = fam[(fam.year >= y - train_years) & (fam.year < y)]
        if past.year.nunique() < train_years:
            continue
        g = past.groupby("variant")["r"].agg(["mean", "count"])
        g = g[g["count"] >= min_n]
        if g.empty:
            continue
        best = g["mean"].idxmax()
        test = fam[(fam.year == y) & (fam.variant == best)]
        picks.append({"year": int(y), "chosen": best, "train_mean_r": float(g.loc[best, "mean"]),
                      "oos_n": len(test), "oos_mean_r": float(test.r.mean()) if len(test) else None,
                      "all_variants_oos_mean_r": float(fam[fam.year == y].r.mean())})
        oos.append(test)
    if not oos:
        return {"error": "not enough years"}
    o = pd.concat(oos)
    s = stats(o)
    pos_years = [p for p in picks if p["oos_mean_r"] is not None]
    return {"picks": picks, "oos": s,
            "pct_years_positive": 100 * np.mean([p["oos_mean_r"] > 0 for p in pos_years]) if pos_years else 0,
            "selection_decay_r": float(np.mean([p["train_mean_r"] - (p["oos_mean_r"] or 0) for p in pos_years])) if pos_years else None}


def portfolio(tr: pd.DataFrame, cfg: dict, max_pos: int = 5, max_per_sector: int = 2, risk_pct: float = 0.5,
              cap_frac: float = 0.25, start_equity: float = 1_000_000) -> dict:
    """Chronological portfolio with exposure limits. Equity moves by risk x R at each exit (compounding)."""
    if tr.empty:
        return {"trades_taken": 0}
    t = tr.sort_values(["date", "ticker"]).reset_index(drop=True)
    t["exit_date"] = pd.to_datetime(t["date"]) + pd.to_timedelta(t["bars"] * 1.45, unit="D")   # approx calendar days
    eq, open_, curve, taken, skipped = start_equity, [], [], 0, 0
    for _, r in t.iterrows():
        d = pd.Timestamp(r["date"])
        still = []
        for p in open_:
            if p["exit_date"] <= d:
                eq += p["risk_amt"] * p["r"]
                curve.append((p["exit_date"], eq))
            else:
                still.append(p)
        open_ = still
        if len(open_) >= max_pos or sum(p["sector"] == r["sector"] for p in open_) >= max_per_sector \
                or any(p["ticker"] == r["ticker"] for p in open_):
            skipped += 1
            continue
        risk_amt = eq * risk_pct / 100
        notional = risk_amt / (r["risk_pct"] / 100)
        scale = min(1.0, cap_frac * eq / notional) if notional > 0 else 0
        open_.append({"exit_date": r["exit_date"], "risk_amt": risk_amt * scale, "r": r["r"], "sector": r["sector"],
                      "ticker": r["ticker"]})
        taken += 1
    for p in open_:
        eq += p["risk_amt"] * p["r"]
        curve.append((p["exit_date"], eq))
    c = pd.Series([v for _, v in curve], index=pd.DatetimeIndex([d for d, _ in curve])).sort_index()
    if c.empty:
        return {"trades_taken": 0}
    years = max((c.index[-1] - pd.Timestamp(t["date"].iloc[0])).days / 365.25, 0.5)
    m = c.resample("ME").last().ffill()
    mr = m.pct_change().dropna()
    return {"trades_taken": taken, "skipped_for_limits": skipped, "final_equity": float(eq),
            "cagr_pct": ((eq / start_equity) ** (1 / years) - 1) * 100,
            "max_dd_pct": float((c / c.cummax() - 1).min() * 100),
            "sharpe_monthly": float(mr.mean() / mr.std() * math.sqrt(12)) if mr.std() > 0 else None,
            "limits": {"max_positions": max_pos, "max_per_sector": max_per_sector, "risk_pct": risk_pct, "cap_frac": cap_frac}}


def rotation(bars: dict[str, pd.DataFrame], cfg: dict, top_n: int, lookback: int, min_traded_value: float = 1e8) -> dict:
    """G: monthly relative-strength rotation. Ranks at month-end close, trades next open, holds a month.
    Only stocks whose 20-day median traded value at the ranking date was >= min_traded_value (INR) are eligible."""
    bench = bars["^NSEI"]
    closes = pd.DataFrame({t: df["close"] for t, df in bars.items() if not t.startswith("^") and len(df) > 400})
    opens = pd.DataFrame({t: df["open"] for t, df in bars.items() if t in closes})
    tv = pd.DataFrame({t: (df["close"] * df["volume"]).rolling(20).median() for t, df in bars.items() if t in closes})
    closes, opens, tv = closes.reindex(bench.index), opens.reindex(bench.index), tv.reindex(bench.index)
    me = bench.index.to_series().groupby(bench.index.to_period("M")).last().to_numpy()
    me = [d for d in me if bench.index.get_loc(d) > lookback]
    cost = quant.round_trip_pct(1000, 100, "equity_delivery", cfg) / 100
    rets, ew, nifty, turn = [], [], [], []
    prev = set()
    for a, b in zip(me[:-1], me[1:]):
        ia, ib = bench.index.get_loc(a), bench.index.get_loc(b)
        if ib + 1 >= len(bench):
            break
        past = closes.iloc[ia] / closes.iloc[ia - lookback] - 1
        bret = bench["close"].iloc[ia] / bench["close"].iloc[ia - lookback] - 1
        rs = (past - bret)[tv.iloc[ia] >= min_traded_value].dropna()
        if len(rs) < top_n * 2:
            continue
        pick = set(rs.nlargest(top_n).index)
        o1, o2 = opens.iloc[ia + 1], opens.iloc[ib + 1]
        r = (o2 / o1 - 1)
        pr = r[list(pick)].dropna()
        changed = len(pick - prev) / top_n
        rets.append(pr.mean() - changed * cost)
        ew.append(r[rs.index].dropna().mean())                   # equal-weight of the SAME eligible set
        nifty.append(bench["open"].iloc[ib + 1] / bench["open"].iloc[ia + 1] - 1)
        turn.append(changed)
        prev = pick
    s = pd.Series(rets)
    ex_ew, ex_n = s - pd.Series(ew), s - pd.Series(nifty)

    def ann(x):
        x = pd.Series(x)
        return {"cagr_pct": ((1 + x).prod() ** (12 / len(x)) - 1) * 100, "sharpe": float(x.mean() / x.std() * math.sqrt(12)),
                "max_dd_pct": float(((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min() * 100)}
    rng = np.random.default_rng(3)
    boot = rng.choice(ex_ew.to_numpy(), size=(4000, len(ex_ew))).mean(1)
    from scipy.stats import norm
    p_norm = float(norm.sf(ex_ew.mean() / boot.std())) if boot.std() > 0 else 1.0
    return {"months": len(s), "strategy": ann(s), "ew_universe": ann(ew), "nifty": ann(nifty),
            "mean_excess_vs_ew_pct": float(ex_ew.mean() * 100), "excess_vs_ew_ci_pct": (float(np.quantile(boot, .025) * 100), float(np.quantile(boot, .975) * 100)),
            "p_value_vs_ew": p_norm, "mean_excess_vs_nifty_pct": float(ex_n.mean() * 100),
            "avg_turnover": float(np.mean(turn)), "last24_excess_vs_ew_pct": float(ex_ew.tail(24).mean() * 100)}


def validate(tr: pd.DataFrame, rot: dict[str, dict], cfg: dict) -> dict:
    per_variant = {v: stats(g) for v, g in tr.groupby("variant")}
    pvals = {v: s["p_value"] for v, s in per_variant.items() if s.get("p_value") == s.get("p_value") and s["n"] >= 30}
    pvals.update({k: r["p_value_vs_ew"] for k, r in rot.items()})
    adj = holm(pvals)
    out = {"n_tests": len(pvals), "families": {}, "per_variant": per_variant, "holm": adj}
    last2 = tr["year"].max() - 1
    for fam, g in tr.groupby("family"):
        canon = g[g.canonical]
        cname = canon["variant"].iloc[0] if len(canon) else None
        cs = stats(canon)
        wf = walk_forward_selection(tr, fam)
        fam_var = [per_variant[v] for v in g.variant.unique()]
        pct_pos = 100 * np.mean([s.get("exp_r", -1) > 0 for s in fam_var if s["n"] >= 30]) if fam_var else 0
        recent = stats(canon[canon.year >= last2])
        port = portfolio(canon, cfg)
        checks = {
            "1_holm_p<0.05": bool(cname in adj and adj[cname] < 0.05 and cs.get("exp_r", -1) > 0),
            "2_walk_forward_oos_positive": bool(wf.get("oos", {}).get("exp_r", -1) > 0 and wf.get("pct_years_positive", 0) >= 60),
            "3_sensitivity_>=70%_variants_positive": bool(pct_pos >= 70),
            "4_recent_2y_positive": bool(recent.get("exp_r", -1) > 0 and recent["n"] >= 30),
            "5_portfolio_grows": bool(port.get("cagr_pct", -1) > 0),
        }
        out["families"][fam] = {"canonical": cname, "canonical_stats": cs, "holm_p": adj.get(cname), "walk_forward": wf,
                                "pct_variants_positive": pct_pos, "variants": len(fam_var), "recent_2y": recent,
                                "portfolio": port, "checks": checks, "validated": all(checks.values()),
                                "by_regime": {int(k): stats(v) for k, v in canon.groupby("regime")},
                                "by_bench_regime": {int(k): stats(v) for k, v in canon.groupby("bench_regime")} if "bench_regime" in canon else {},
                                "by_year": {int(k): stats(v) for k, v in canon.groupby("year")},
                                "by_instrument": _instrument_summary(canon)}
    for k, r in rot.items():
        canon = k == "G_rs_rotation[N=10,L=126]"
        checks = {"1_holm_p<0.05": bool(adj.get(k, 1) < 0.05), "2_recent_24m_excess_positive": r["last24_excess_vs_ew_pct"] > 0,
                  "3_beats_ew_universe": r["mean_excess_vs_ew_pct"] > 0}
        out["families"].setdefault("G_rs_rotation", {"variants": {}, "canonical": "G_rs_rotation[N=10,L=126]"})
        out["families"]["G_rs_rotation"]["variants"][k] = {**r, "holm_p": adj.get(k), "checks": checks}
        if canon:
            out["families"]["G_rs_rotation"]["validated"] = all(checks.values())
            out["families"]["G_rs_rotation"]["checks"] = checks
    g = out["families"].get("G_rs_rotation")
    if g:
        g["pct_variants_positive"] = 100 * np.mean([v["mean_excess_vs_ew_pct"] > 0 for v in g["variants"].values()])
        if g["pct_variants_positive"] < 70:
            g["validated"] = False
            g.setdefault("checks", {})["4_sensitivity_>=70%_variants_positive"] = False
        else:
            g.setdefault("checks", {})["4_sensitivity_>=70%_variants_positive"] = True
    return out


def _instrument_summary(tr: pd.DataFrame) -> dict:
    g = tr.groupby("ticker")["r"].agg(["mean", "count"])
    g = g[g["count"] >= 5]
    if g.empty:
        return {}
    return {"instruments_with_5+_trades": len(g), "pct_positive": float((g["mean"] > 0).mean() * 100),
            "best": g["mean"].nlargest(3).round(2).to_dict(), "worst": g["mean"].nsmallest(3).round(2).to_dict()}
