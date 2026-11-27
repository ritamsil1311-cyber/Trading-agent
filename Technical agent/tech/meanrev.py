"""Deliverable 4: mean-reversion research, including why the Phase 2 random forest scored AUC 0.70.

Part 1, the AUC: the Phase 2 label was "after |z20| > 2, does price touch the 20-day mean within 10 bars".
That label is almost mechanical: the further price is from the mean (in ATR), the less likely a touch, and a
single feature captures that. We compare the RF AUC with one-feature AUCs, then check whether "touching
the mean" makes money once a stop, the exit price and costs are included.

Part 2, signals: RSI(2), RSI(14), Bollinger %B, ATR-normalised extension below EMA20, a volume-exhaustion
proxy (down day on >= 2x volume), each x filters (stock above EMA200, Nifty above EMA200, regime, sector RS)
x holding periods 3/5/10/20, judged on net E[R] (block-bootstrap CI), per stock, pooled, by regime.

Part 3, intraday VWAP deviation: 15-minute bars (Yahoo keeps ~60 days), entry below session VWAP - 2 sigma,
exit at VWAP or the session close, intraday costs. A small sample, reported as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from tech import quant, research, strategies as S
from tech import data as mdata


def auc_investigation(bars: dict[str, pd.DataFrame], cfg: dict, H: int = 10) -> dict:
    rows = []
    for t, df in bars.items():
        if t.startswith("^") or len(df) < 400:
            continue
        f = S.frame(df)
        c, hi, lo = f["close"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy()
        sma, z, a = f["sma20"].to_numpy(), f["z20"].to_numpy(), f["atr"].to_numpy()
        o = f["open"].to_numpy()
        cost = quant.round_trip_pct(1000, 100, "equity_delivery", cfg)
        for i in np.flatnonzero(np.abs(np.nan_to_num(z)) > 2):
            if i < 252 or i + H + 1 >= len(f):
                continue
            side = -1 if z[i] > 0 else 1
            seg_h, seg_l = hi[i + 1:i + 1 + H], lo[i + 1:i + 1 + H]
            touch = (seg_l <= sma[i]).any() if z[i] > 0 else (seg_h >= sma[i]).any()
            # tradeable version (longs only; shorts need F&O): oversold, buy next open, take profit at the mean
            r = np.nan
            if side == 1:
                e, risk = o[i + 1], 3.0 * a[i]
                stop, tp = e - risk, sma[i]
                r_ = (c[i + H] - e) / risk
                for j in range(H):
                    if seg_l[j] <= stop:
                        r_ = -1.0
                        break
                    if seg_h[j] >= tp:
                        r_ = (max(tp, o[i + 1 + j]) - e) / risk
                        break
                r = r_ - cost / 100 * e / risk
            rows.append({"ticker": t, "date": f.index[i], "y": float(touch), "side": side,
                         "dist_atr": abs(c[i] - sma[i]) / a[i], "absz": abs(z[i]), "rsi14": f["rsi14"].iloc[i],
                         "rel_vol": f["rel_vol"].iloc[i], "atr_rank": f["atr_rank"].iloc[i], "adx": f["adx"].iloc[i],
                         "ret21": f["ret21"].iloc[i], "r_long": r})
    d = pd.DataFrame(rows).dropna(subset=["dist_atr", "absz", "rsi14", "rel_vol", "atr_rank", "adx", "ret21"])
    d = d.sort_values("date")
    cut = d["date"].quantile(0.7)
    tr, te = d[d["date"] < cut - pd.Timedelta(days=20)], d[d["date"] >= cut]
    X = ["dist_atr", "absz", "rsi14", "rel_vol", "atr_rank", "adx", "ret21", "side"]
    rf = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=100, n_jobs=-1, random_state=0)
    rf.fit(tr[X], tr["y"])
    out = {"rows": len(d), "base_rate_touch": float(d["y"].mean()), "test_rows": len(te),
           "rf_test_auc": float(roc_auc_score(te["y"], rf.predict_proba(te[X])[:, 1])),
           "single_feature_test_auc": {k: float(roc_auc_score(te["y"], -te[k])) for k in ("dist_atr", "absz")},
           "importances": dict(sorted(zip(X, rf.feature_importances_.round(3)), key=lambda x: -x[1])[:4])}
    longs = d[d["side"] == 1].dropna(subset=["r_long"])
    longs_te = longs[longs["date"] >= cut]
    p_hat = rf.predict_proba(longs_te[X])[:, 1]
    hi_conf = longs_te[p_hat >= np.quantile(p_hat, 0.7)] if len(longs_te) > 30 else longs_te
    m = lambda x: pd.to_datetime(x["date"]).dt.to_period("M").astype(str).to_numpy()
    out["trade_the_touch_longs"] = {"n": len(longs), "touch_rate": float(longs["y"].mean()),
                                    "exp_r": float(longs["r_long"].mean()),
                                    "exp_r_ci": research.block_bootstrap(longs["r_long"].to_numpy(), m(longs))[:2]}
    out["rf_top30pct_test_longs"] = {"n": len(hi_conf), "touch_rate": float(hi_conf["y"].mean()) if len(hi_conf) else None,
                                     "exp_r": float(hi_conf["r_long"].mean()) if len(hi_conf) else None,
                                     "all_test_longs_exp_r": float(longs_te["r_long"].mean()) if len(longs_te) else None}
    return out


SIGNALS = {
    "rsi2<10": lambda f: f["rsi2"] < 10,
    "rsi2<5": lambda f: f["rsi2"] < 5,
    "rsi14<30": lambda f: f["rsi14"] < 30,
    "%B<0": lambda f: f["pct_b"] < 0,
    "ext<-2ATR": lambda f: f["ext20"] < -2.0,
    "ext<-2.5ATR": lambda f: f["ext20"] < -2.5,
    "ext<-3ATR": lambda f: f["ext20"] < -3.0,
    "vol_exhaustion": lambda f: (f["close"] < f["open"]) & (f["rel_vol"] >= 2.0) & (f["rsi14"] < 40),
}
FILTERS = {
    "none": lambda f: pd.Series(True, index=f.index),
    "stock>EMA200": lambda f: f["close"] > f["ema200"],
    "nifty>EMA200": lambda f: f["bench_above200"] == 1,
    "both>EMA200": lambda f: (f["close"] > f["ema200"]) & (f["bench_above200"] == 1),
    "sector_rs>0": lambda f: f["sector_rs63"] > 0,
}


def _mr_worker(args):
    t, df, ctx, cost, holds = args
    f = S.frame(df).join(ctx, how="left")
    out = []
    for sname, sfn in SIGNALS.items():
        base = sfn(f).fillna(False)
        for fname, ffn in FILTERS.items():
            sig = (base & ffn(f).fillna(False) & f["atr"].notna()).to_numpy()
            for H in holds:
                v = S.Variant("E_mean_rev", {"sig": sname, "filt": fname}, 3.0, horizon=H, exit_mode="mean")
                busy = -1
                for i in np.flatnonzero(sig):
                    if i <= busy or i < 252:
                        continue
                    r = S.simulate(f, int(i), v, cost)
                    if r is None:
                        continue
                    busy = r["exit_pos"]
                    out.append({"ticker": t, "date": f.index[i], "signal": sname, "filter": fname, "hold": H,
                                "r": r["r"], "reason": r["reason"], "bars": r["bars"], "regime": int(f["regime"].iloc[i]),
                                "t1": r["t1"], "t2": r["t2"], "t3": r["t3"], "mfe_r": r["mfe_r"], "mae_r": r["mae_r"],
                                "ret_pct": r["ret_pct"], "risk_pct": r["risk_pct"],
                                "bench_regime": f["bench_regime"].iloc[i]})
    return out


def signal_grid(bars: dict[str, pd.DataFrame], cfg: dict, industry: dict, sector_bars: dict, holds=(3, 5, 10, 20)) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    cost = quant.round_trip_pct(1000, 100, "equity_delivery", cfg)
    bench = bars["^NSEI"]
    jobs, cache = [], {}
    for t, df in bars.items():
        if t.startswith("^") or len(df) < 400:
            continue
        sec = cfg["sector_index"].get(industry.get(t, ""))
        if sec not in cache:
            cache[sec] = research.context_frame(bench, sector_bars.get(sec))
        jobs.append((t, df, cache[sec].reindex(df.index), cost, holds))
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(_mr_worker, jobs, chunksize=4):
            rows.extend(r)
    return pd.DataFrame(rows)


def _months(x) -> np.ndarray:
    d = pd.to_datetime(x["date"])
    d = d.dt.tz_localize(None) if d.dt.tz is not None else d
    return d.dt.to_period("M").astype(str).to_numpy()


def summarise_grid(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, f, h), x in g.groupby(["signal", "filter", "hold"]):
        months = _months(x)
        lo, hi, p = research.block_bootstrap(x["r"].to_numpy(), months)
        per_stock = x.groupby("ticker")["r"].mean()
        rows.append({"signal": s, "filter": f, "hold": h, "n": len(x), "exp_r": x["r"].mean(), "ci_lo": lo, "ci_hi": hi,
                     "p": p, "win%": (x["r"] > 0).mean() * 100, "avg_ret%": x["ret_pct"].mean(),
                     "stocks_positive%": (per_stock > 0).mean() * 100,
                     "recent2y_exp_r": x[pd.to_datetime(x["date"]).dt.year >= pd.to_datetime(g["date"]).dt.year.max() - 1]["r"].mean()})
    t = pd.DataFrame(rows)
    t["holm_p"] = t.index.map(research.holm(dict(zip(t.index, t["p"]))))
    return t.sort_values("exp_r", ascending=False)


def vwap_intraday(tickers: list[str], cfg: dict) -> dict:
    """Long-only: 15m close below session VWAP - 2 sigma after 10:30 -> buy next bar open, exit at VWAP touch or 15:15."""
    cost = quant.round_trip_pct(1000, 100, "equity_intraday", cfg)
    from tech.volume import session_vwap
    trades = []
    for t in tickers:
        df = mdata.fetch(t, "15m")
        if df.empty or df["volume"].sum() <= 0:
            continue
        for d, s in df.groupby(df.index.date):
            if len(s) < 10:
                continue
            vw = session_vwap(s)
            low_band = vw["vwap"] - 2 * vw["sd"]
            taken = False
            for i in range(len(s) - 2):
                ts = s.index[i]
                if taken or ts.hour * 60 + ts.minute < 10 * 60 + 30 or ts.hour * 60 + ts.minute > 14 * 60 + 30:
                    continue
                if s["close"].iloc[i] < low_band.iloc[i]:
                    e = s["open"].iloc[i + 1]
                    exit_px = s["close"].iloc[-1]
                    for j in range(i + 1, len(s)):
                        if s["high"].iloc[j] >= vw["vwap"].iloc[i]:
                            exit_px = max(vw["vwap"].iloc[i], s["open"].iloc[j])
                            break
                    trades.append({"ticker": t, "day": d, "ret_bp": ((exit_px / e - 1) * 100 - cost) * 100})
                    taken = True
    tr = pd.DataFrame(trades)
    if tr.empty:
        return {"n": 0}
    rng = np.random.default_rng(2)
    days = tr.groupby("day")["ret_bp"].mean().to_numpy()
    boot = rng.choice(days, size=(4000, len(days))).mean(1)
    return {"n": len(tr), "days": int(tr["day"].nunique()), "tickers": int(tr["ticker"].nunique()),
            "mean_net_bp": float(tr["ret_bp"].mean()), "win%": float((tr["ret_bp"] > 0).mean() * 100),
            "day_block_ci_bp": (float(np.quantile(boot, .025)), float(np.quantile(boot, .975))),
            "cost_bp_round_trip": cost * 100}


PRIMARY = ("ext<-2.5ATR", "both>EMA200", 10)          # the rule singled out by the grid; judged below
NEIGHBOURS = [("ext<-2ATR", "both>EMA200", 10), ("ext<-3ATR", "both>EMA200", 10), ("ext<-2.5ATR", "both>EMA200", 5),
              ("ext<-2.5ATR", "both>EMA200", 20), ("ext<-2.5ATR", "stock>EMA200", 10), ("ext<-2.5ATR", "nifty>EMA200", 10)]


def grid_walk_forward(g: pd.DataFrame, train_years: int = 3, min_n: int = 30) -> dict:
    """Selection-aware test of the WHOLE grid search: each year, pick the best combination on the trailing
    3 years and trade only it the next year. If searching the grid were just mining noise, this OOS result
    would be ~0 or negative."""
    g = g.copy()
    g["year"] = pd.to_datetime(g["date"]).dt.year
    g["combo"] = g["signal"] + "|" + g["filter"] + "|" + g["hold"].astype(str)
    picks, oos = [], []
    for y in sorted(g.year.unique()):
        past = g[(g.year >= y - train_years) & (g.year < y)]
        if past.year.nunique() < train_years:
            continue
        s = past.groupby("combo")["r"].agg(["mean", "count"])
        s = s[s["count"] >= min_n]
        if s.empty:
            continue
        best = s["mean"].idxmax()
        t = g[(g.year == y) & (g.combo == best)]
        picks.append({"year": int(y), "chosen": best, "train": float(s.loc[best, "mean"]), "oos": float(t.r.mean()) if len(t) else None, "n": len(t)})
        oos.append(t)
    o = pd.concat(oos) if oos else pd.DataFrame()
    lo, hi, p = research.block_bootstrap(o["r"].to_numpy(), _months(o)) if len(o) else (np.nan, np.nan, np.nan)
    return {"picks": picks, "oos_n": len(o), "oos_exp_r": float(o.r.mean()) if len(o) else None, "oos_ci": (lo, hi), "oos_p": p,
            "pct_years_positive": 100 * np.mean([x["oos"] > 0 for x in picks if x["oos"] is not None]) if picks else 0}


def evaluate_primary(g500: pd.DataFrame, s500: pd.DataFrame, s50: pd.DataFrame, cfg: dict, industry: dict) -> dict:
    """All five Phase 4 checks for the primary mean-reversion rule, plus the Nifty 50 cross-check."""
    key = lambda t: (t[0], t[1], t[2])
    row = s500.set_index(["signal", "filter", "hold"]).loc[key(PRIMARY)]
    row50 = s50.set_index(["signal", "filter", "hold"]).loc[key(PRIMARY)]
    tr = g500[(g500.signal == PRIMARY[0]) & (g500["filter"] == PRIMARY[1]) & (g500.hold == PRIMARY[2])].copy()
    tr["sector"] = tr["ticker"].map(industry).fillna("other")
    tr["year"] = pd.to_datetime(tr["date"]).dt.year
    last2 = tr.year.max() - 1
    recent = tr[tr.year >= last2]
    nb = s500.set_index(["signal", "filter", "hold"])
    neigh = {"|".join(map(str, k)): float(nb.loc[k, "exp_r"]) for k in NEIGHBOURS if k in nb.index}
    wf = grid_walk_forward(g500)
    port = research.portfolio(tr, cfg)
    st = research.stats(tr.assign(reason=tr["reason"]))
    checks = {"1_holm_p<0.05": bool(row["holm_p"] < 0.05 and row["exp_r"] > 0),
              "2_grid_walk_forward_oos_positive": bool((wf["oos_exp_r"] or -1) > 0 and wf["oos_ci"][0] > 0),
              "3_neighbours_>=70%_positive": bool(np.mean([v > 0 for v in neigh.values()]) >= 0.7),
              "4_recent_2y_positive": bool(len(recent) >= 30 and recent.r.mean() > 0),
              "5_portfolio_grows": bool(port.get("cagr_pct", -1) > 0),
              "6_positive_on_nifty50": bool(row50["exp_r"] > 0)}
    return {"rule": PRIMARY, "stats": st, "holm_p": float(row["holm_p"]), "n50_exp_r": float(row50["exp_r"]),
            "neighbours": neigh, "walk_forward": wf, "portfolio": port, "recent_2y": {"n": len(recent), "exp_r": float(recent.r.mean()) if len(recent) else None},
            "by_year": tr.groupby("year")["r"].agg(["mean", "count"]).round(3).to_dict("index"),
            "by_regime": tr.groupby("regime")["r"].agg(["mean", "count"]).round(3).to_dict("index"),
            "avg_ret_pct": float(tr.ret_pct.mean()), "avg_risk_pct": float(tr.risk_pct.mean()),
            "checks": checks, "validated": all(checks.values()), "trades": tr}
