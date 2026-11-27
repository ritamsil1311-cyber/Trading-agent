"""Module 2: conditional probabilities from analogs, with confidence intervals and walk-forward validation."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tech import outcomes, similarity as sim
from tech.similarity import Pool


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(conf, 1.96)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean_ci(x: np.ndarray, conf: float = 0.95, n_boot: int = 2000, seed: int = 7) -> tuple[float, float]:
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    a = (1 - conf) / 2
    return (float(np.quantile(means, a)), float(np.quantile(means, 1 - a)))


def analog_outcomes(pool: Pool, analogs: pd.DataFrame, side: int, stop_atr: float, r_mults: list[float],
                    horizon: int, cost_pct: float) -> pd.DataFrame:
    out = []
    for tkr, grp in analogs.groupby("ticker"):
        df = pool.bars[tkr]
        f = pool.feats[tkr]
        atr = np.full(len(df), np.nan)
        atr[f["pos"].to_numpy(dtype=int)] = f["atr"].to_numpy()
        o = outcomes.first_touch(df, grp["pos"].to_numpy(dtype=int), side, stop_atr, r_mults, horizon, atr, cost_pct)
        o["ticker"] = tkr
        o["date"] = grp["date"].to_numpy()
        out.append(o)
    res = pd.concat(out) if out else pd.DataFrame()
    return res[res.get("resolved", False) == True] if not res.empty else res  # noqa: E712


def summarise(o: pd.DataFrame, cfg: dict) -> dict:
    pc = cfg["probability"]
    n = len(o)
    s = {"n": n, "sufficient": n >= pc["min_samples"], "min_samples": pc["min_samples"]}
    if n == 0:
        return s
    for key in ("t1", "t2", "t3", "stop_first"):
        k = int(o[key].sum())
        s[f"p_{key}"] = k / n
        s[f"ci_{key}"] = wilson(k, n, pc["ci"])
    for key in ("t1", "t2", "t3"):
        b = o[f"bars_{key}"].dropna()
        s[f"avg_bars_{key}"] = float(b.mean()) if len(b) else None
    s["avg_mfe_r"] = float(o["mfe_r"].mean())
    s["avg_mae_r"] = float(o["mae_r"].mean())
    s["exp_r"] = float(o["r"].mean())
    s["exp_r_ci"] = bootstrap_mean_ci(o["r"].to_numpy(), pc["ci"])
    s["median_r"] = float(o["r"].median())
    s["tickers"] = int(o["ticker"].nunique())
    s["date_range"] = (pd.Timestamp(o["date"].min()).date(), pd.Timestamp(o["date"].max()).date())
    if not s["sufficient"]:
        for key in list(s):
            if key.startswith(("p_", "ci_", "exp_r")):
                s[key] = None                      # do not report probabilities on inadequate samples
    return s


def walk_forward(pool: Pool, table: pd.DataFrame, side: int, stop_atr: float, r_mults: list[float], cfg: dict,
                 cost_pct: float, seed: int = 11) -> dict:
    """Out-of-sample check of the analog method itself.

    Folds = the last `walk_forward_folds` years. For each sampled test row (same EMA-trend side as `side`),
    analogs come only from rows resolved before (test date - embargo). Predicted P(T1) and E[R] are compared
    with what actually happened, against a base-rate baseline fitted on the same past window."""
    pc, H = cfg["probability"], cfg["similarity"]["max_hold_bars"]
    rng = np.random.default_rng(seed)
    dates = np.sort(table["date"].unique())
    if len(dates) < 500:
        return {"error": "not enough history for walk-forward"}
    end = pd.Timestamp(dates[-(H + 2)])
    folds = []
    for i in range(pc["walk_forward_folds"], 0, -1):
        f_end = end - pd.DateOffset(years=i - 1)
        f_start = f_end - pd.DateOffset(years=1)
        folds.append((f_start, f_end))
    preds = []
    for f_start, f_end in folds:
        test = table[(table["date"] > f_start) & (table["date"] <= f_end)]
        test = test[np.sign(test["trend"]) == np.sign(side)] if side else test
        if test.empty:
            continue
        test = test.iloc[rng.choice(len(test), size=min(pc["wf_test_points"], len(test)), replace=False)]
        cutoff_base = f_start - pd.Timedelta(days=int(pc["embargo_bars"] * 1.5))
        past = table[table["date"] <= cutoff_base]
        past_side = past[np.sign(past["trend"]) == np.sign(side)] if side else past
        if len(past_side) < 200:
            continue
        base_sample = past_side.iloc[rng.choice(len(past_side), size=min(600, len(past_side)), replace=False)]
        bo = analog_outcomes(pool, base_sample, side, stop_atr, r_mults, H, cost_pct)
        base_p, base_r = float(bo["t1"].mean()), float(bo["r"].mean())
        for _, row in test.iterrows():
            cutoff = row["date"] - pd.Timedelta(days=int(pc["embargo_bars"] * 1.5))
            an = sim.find(table, row, row["date"], side, cfg, k=cfg["similarity"]["k"], cutoff_bars_date=cutoff)
            if len(an) < pc["min_samples"]:
                continue
            ao = analog_outcomes(pool, an, side, stop_atr, r_mults, H, cost_pct)
            actual = analog_outcomes(pool, pd.DataFrame([row]), side, stop_atr, r_mults, H, cost_pct)
            if actual.empty or ao.empty:
                continue
            preds.append({"fold": f_end.year, "p_t1": ao["t1"].mean(), "e_r": ao["r"].mean(), "base_p": base_p,
                          "base_r": base_r, "y_t1": float(actual["t1"].iloc[0]), "r": float(actual["r"].iloc[0])})
    if not preds:
        return {"error": "walk-forward produced no test points"}
    p = pd.DataFrame(preds)
    brier = float(((p.p_t1 - p.y_t1) ** 2).mean())
    brier_base = float(((p.base_p - p.y_t1) ** 2).mean())
    top = p[p.e_r >= p.e_r.quantile(2 / 3)]
    bins = pd.cut(p.p_t1, [0, .2, .35, .5, .65, 1.0], include_lowest=True)
    calib = p.groupby(bins, observed=True).agg(pred=("p_t1", "mean"), actual=("y_t1", "mean"), n=("y_t1", "size"))
    skill = 1 - brier / brier_base if brier_base > 0 else None
    return {"n": len(p), "folds": sorted(p.fold.unique().tolist()), "brier": brier, "brier_base": brier_base,
            "skill": skill, "min_skill": pc["min_wf_skill"],
            "validated": bool(skill is not None and skill >= pc["min_wf_skill"]),
            "corr_er_r": float(p.e_r.corr(p.r)) if p.e_r.std() > 0 else None,
            "actual_r_all": float(p.r.mean()), "actual_r_top_tercile": float(top.r.mean()) if len(top) else None,
            "calibration": [(str(i), float(r.pred), float(r.actual), int(r.n)) for i, r in calib.iterrows()],
            "by_fold": p.groupby("fold").agg(n=("r", "size"), actual_r=("r", "mean"), p_t1=("p_t1", "mean"),
                                             hit=("y_t1", "mean")).reset_index().to_dict("records")}
