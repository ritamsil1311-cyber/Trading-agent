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
