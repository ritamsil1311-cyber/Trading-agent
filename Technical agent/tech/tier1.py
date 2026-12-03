"""Tier 1 (2026-12-03): make the NIFTY score testable.

tune_thresholds  best-side scaled scores on the tuning period -> pre-registered percentile bands (scores only: no
                 returns, fills or P&L are read here, so outcomes cannot leak into the thresholds).
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

import numpy as np

from tech import engine, setups

HOLDOUT_START = date(2023, 3, 1)          # reserved holdout: never read by anything in this module


def guard(end: date) -> None:
    if end >= HOLDOUT_START:
        raise ValueError(f"{end} is inside the reserved holdout (from {HOLDOUT_START}); Tier 1 must not use it")


def bands_from_scores(scores, percentiles: dict) -> dict:
    """{band: numpy linear percentile of scores, rounded to 0.1}. Ordered weak < good < strong or it fails."""
    x = np.asarray([s for s in scores if s is not None and np.isfinite(s)], dtype=float)
    if len(x) < 100:
        raise ValueError(f"only {len(x)} scores: too few to set percentile thresholds")
    out = {k: round(float(np.percentile(x, p)), 1) for k, p in percentiles.items()}
    if not out["weak"] <= out["good"] <= out["strong"]:
        raise ValueError(f"bands not ordered: {out}")
    return out


@contextmanager
def _no_decision():
    """Scores are computed before decide(); while tuning there are no bands yet, so decide() is stubbed."""
    saved = setups.decide
    setups.decide = lambda *a, **k: ("N/A (tuning)", [])
    try:
        yield
    finally:
        setups.decide = saved


def scaled_scores(root: Path, cfg: dict, start: date, end: date) -> list[dict]:
    """As-of 08:45 scaled bull/bear scores for every trading day in [start, end], from the replay's data store."""
    from tech import replay as R
    from tech.ingest.session import IST
    guard(end)
    c = copy.deepcopy(cfg)
    c["scoring"]["mode"] = "scaled"
    store = R.Store(root, start, end, c["ingest"]["risk_free_rate"], c["ingest"]["dividend_yield"])
    rows = []
    days = [d for d in store.tdays if start <= d <= end]
    for i, d in enumerate(days):
        store.now = datetime.combine(d, R.PREMARKET, tzinfo=IST)
        store.cur_lot = None                                   # lot only affects sizing, never the score
        with R.patched(store, 0.005, None), _no_decision():
            ctx = engine.run("NIFTY", c, root, 500000, with_derivs=True, with_backtest=False)
        if ctx.get("fatal"):
            rows.append({"date": d, "error": ctx["fatal"]})
            continue
        b, r = ctx["sides"]["bull"]["score"], ctx["sides"]["bear"]["score"]
        rows.append({"date": d, "bull": b["total"], "bear": r["total"], "best": max(b["total"], r["total"]),
                     "bull_raw": b["raw_total"], "bear_raw": r["raw_total"], "unavailable": b["unavailable"],
                     "missing_tfs": b["missing_tfs"]})
        if i % 100 == 0:
            print(f"tuning scores {d} ({i + 1}/{len(days)})", flush=True)
    return rows


def tune_thresholds(root: Path, cfg: dict) -> dict:
    sc = cfg["scoring"]["scaled"]
    start, end = (p if isinstance(p, date) else date.fromisoformat(str(p)) for p in sc["tuning_period"])
    rows = scaled_scores(root, cfg, start, end)
    ok = [r for r in rows if "error" not in r]
    bands = bands_from_scores([r["best"] for r in ok], sc["percentiles"])
    best = np.array([r["best"] for r in ok])
    return {"bands": bands, "period": [str(start), str(end)], "days": len(rows), "scored_days": len(ok),
            "errors": [r for r in rows if "error" in r],
            "best_summary": {"min": float(best.min()), "median": float(np.median(best)), "max": float(best.max())},
            "days_with_unavailable_parts": sum(bool(r["unavailable"]) for r in ok),
            "days_with_missing_tfs": sum(bool(r["missing_tfs"]) for r in ok), "rows": rows}


REPLAY_PERIOD = (date(2019, 2, 11), date(2023, 2, 28))
REPLAY_CASES = {"base_1pct_spread": 0.005, "wide_4.8pct_spread": 0.024}


def run_scaled_replay(root: Path, cfg: dict, out_dir: Path) -> dict:
    """Step 4: the existing replay, unchanged exits/contracts, with scoring.mode = scaled, at 1% and 4.8% spread."""
    from tech import replay as R
    guard(REPLAY_PERIOD[1])
    c = copy.deepcopy(cfg)
    c["scoring"]["mode"] = "scaled"
    setups.thresholds(c)                                       # fails if the pre-registered bands are missing
    saved = R.CASES
    R.CASES = REPLAY_CASES
    try:
        return R.run_all(root, c, *REPLAY_PERIOD, out_dir)
    finally:
        R.CASES = saved


# ================================================================== step 5: score validity (no options, no stops)
# PRE-REGISTERED 2026-12-03, committed before any forward return was computed:
#   sample     evaluation window 2021-01-01..2023-02-28 (NOT clean: earlier stop/target sweeps used it)
#   signal     margin = bull - bear (scaled scores as of 08:45 on day D)
#   buckets    quintiles of margin within the evaluation window (by rank; Q5 = most bullish)
#   outcome    3-day NIFTY close-to-close return from the last close known at 08:45 (D-1) to the close of D+2
#   statistic  mean(Q5) - mean(Q1)
#   inference  moving-block bootstrap of the day sequence, 10-day blocks, 2000 resamples, seed 20261203;
#              95% percentile interval; one-sided p = share of resamples <= 0
# Everything else (1d/5d, best-side score, tuning period, by year, shadow-trade P&L) is EXPLORATORY.
EVAL_PERIOD = (date(2021, 1, 1), date(2023, 2, 28))
PRIMARY = {"signal": "margin", "horizon": 3, "block": 10, "n_boot": 2000, "seed": 20261203}
HORIZONS = (1, 3, 5)


def forward_returns(close, days, horizons=HORIZONS, end: date = REPLAY_PERIOD[1]):
    """r_h(D) = close[D+h-1] / close[D-1] - 1, in trading days of `close` (NIFTY daily). Days whose window ends after
    `end` get NaN (the series is cut at `end` first, so nothing from the holdout is ever read)."""
    import pandas as pd
    guard(end)
    c = close[close.index <= pd.Timestamp(end)].astype(float)
    idx = c.index
    out = {}
    for d in days:
        i = idx.searchsorted(pd.Timestamp(d))                 # position of D (or the next session if D is missing)
        row = {}
        for h in horizons:
            j0, j1 = i - 1, i + h - 1
            ok = j0 >= 0 and j1 < len(idx) and i < len(idx) and idx[i] == pd.Timestamp(d)
            row[f"r{h}"] = float(c.iloc[j1] / c.iloc[j0] - 1) if ok else np.nan
        out[d] = row
    return pd.DataFrame.from_dict(out, orient="index")


def quintiles(x):
    """1..5 by rank (ties broken by order), equal-sized up to rounding. NaN stays NaN."""
    import pandas as pd
    s = pd.Series(x, dtype=float)
    q = pd.Series(np.nan, index=s.index)
    ok = s.notna()
    q[ok] = pd.qcut(s[ok].rank(method="first"), 5, labels=False) + 1
    return q


def mbb_index(n: int, block: int, rng) -> np.ndarray:
    """Moving-block bootstrap: random contiguous blocks of `block` days, concatenated and cut to n."""
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def mbb_stat(values, groups, stat, block=10, n_boot=2000, seed=20261203):
    """Point estimate and bootstrap draws of stat(values, groups) over a time-ordered sequence."""
    v, g = np.asarray(values, float), np.asarray(groups)
    rng = np.random.default_rng(seed)
    draws = np.array([stat(v[ix], g[ix]) for ix in (mbb_index(len(v), block, rng) for _ in range(n_boot))])
    return stat(v, g), draws


def _diff(a, b):
    def f(v, g):
        x, y = v[g == a], v[g == b]
        return x.mean() - y.mean() if len(x) and len(y) else np.nan
    return f


def top_minus_bottom(values, q, block=10, n_boot=2000, seed=20261203) -> dict:
    est, draws = mbb_stat(values, q, _diff(5, 1), block, n_boot, seed)
    d = draws[np.isfinite(draws)]
    return {"estimate": float(est), "ci95": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))),
            "p_one_sided": float((d <= 0).mean()), "n_boot": len(d), "block": block}


def bucket_table(values, q, block=10, n_boot=2000, seed=20261203):
    """Per bucket: n, mean, hit rate (share > 0), block-bootstrap 95% interval of the mean."""
    import pandas as pd
    v, g = np.asarray(values, float), np.asarray(q)
    ok = np.isfinite(v) & pd.notna(g)
    v, g = v[ok], g[ok]
    rows = []
    for b in sorted(set(g)):
        _, draws = mbb_stat(v, g, lambda vv, gg, b=b: vv[gg == b].mean() if (gg == b).any() else np.nan, block, n_boot, seed)
        d = draws[np.isfinite(draws)]
        x = v[g == b]
        rows.append({"bucket": int(b), "n": len(x), "mean_pct": x.mean() * 100, "hit_rate_pct": (x > 0).mean() * 100,
                     "ci_lo_pct": np.percentile(d, 2.5) * 100, "ci_hi_pct": np.percentile(d, 97.5) * 100})
    return pd.DataFrame(rows)
