"""Module 3: simple, interpretable ML on pooled daily features, time-ordered and embargoed.

Targets (each a yes/no probability, horizon H daily bars):
  breakout_success   rows that closed beyond the prior 20-day high/low: +2 ATR in breakout direction before -1 ATR
  trend_continuation rows with an EMA trend: close[t+H] beyond close[t] by 0.5 ATR in the trend direction
  mean_reversion     rows with |z20| > 2: price touches the 20-day mean within H bars
  reversal           rows after a 20-day move > 2 ATR: close[t+H] moves 1.5 ATR against that move
  target_vs_stop     the CURRENT setup's template (side, stop in ATR, T2 multiple): T2 before stop within max_hold

Split by calendar date: train (oldest), validation, test (newest), with an embargo of H bars at each
boundary so no label window straddles two sets. Model choice uses VALIDATION Brier score only and must
beat the training base rate by a margin, otherwise the base rate is used. Test metrics are reported as-is.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tech import features as feat
from tech import outcomes
from tech.similarity import Pool

log = logging.getLogger(__name__)
X_COLS = [c for c in feat.FEATURES if c != "regime"] + [f"reg_{i}" for i in feat.REGIME_IDS] + ["dir"]

try:
    from xgboost import XGBClassifier  # noqa: F401
    HAVE_XGB = True
except Exception:                     # libomp missing on macOS, or not installed
    HAVE_XGB = False


def _models() -> dict:
    m = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=100, n_jobs=-1,
                                                random_state=0),
    }
    if HAVE_XGB:
        from xgboost import XGBClassifier
        m["xgboost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=50, random_state=0,
                                     eval_metric="logloss")
    else:
        m["grad_boost (xgboost unavailable)"] = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                                              max_iter=200, l2_regularization=5.0,
                                                                              min_samples_leaf=100, random_state=0)
    return m


def _rows(pool: Pool, target: str, H: int, template: dict | None) -> pd.DataFrame:
    parts = []
    for tkr, f in pool.feats.items():
        df = pool.bars[tkr]
        pos = f["pos"].to_numpy(dtype=int)
        atr_full = np.full(len(df), np.nan)
        atr_full[pos] = f["atr"].to_numpy()
        c = df["close"].to_numpy(dtype=float)
        x = f.copy()
        x["ticker"], x["date"] = tkr, f.index
        if target == "breakout_success":
            hi20 = df["high"].shift(1).rolling(20).max().to_numpy()
            lo20 = df["low"].shift(1).rolling(20).min().to_numpy()
            d = np.where(c > hi20, 1, np.where(c < lo20, -1, 0))[pos]
            y_full = outcomes.label_fixed(df, np.ones(len(df)), 2.0, 1.0, H, atr_full)
            y_short = outcomes.label_fixed(df, -np.ones(len(df)), 2.0, 1.0, H, atr_full)
            y = np.where(d > 0, y_full[pos], np.where(d < 0, y_short[pos], np.nan))
            x["dir"], x["y"] = d, y
            x = x[d != 0]
        elif target == "trend_continuation":
            d = x["trend"].to_numpy()
            fwd = np.full(len(df), np.nan)
            fwd[:len(df) - H] = c[H:] - c[:len(df) - H]
            y = (d * fwd[pos] > 0.5 * atr_full[pos]).astype(float)
            y[np.isnan(fwd[pos])] = np.nan
            x["dir"], x["y"] = d, y
            x = x[d != 0]
        elif target == "mean_reversion":
            sma = df["close"].rolling(20).mean().to_numpy()
            z = x["z20"].to_numpy()
            hi, lo = df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float)
            y = np.full(len(pos), np.nan)
            for i, t in enumerate(pos):
                if abs(z[i]) > 2 and t + H < len(df):
                    seg_h, seg_l = hi[t + 1:t + 1 + H], lo[t + 1:t + 1 + H]
                    y[i] = float((seg_l <= sma[t]).any() if z[i] > 0 else (seg_h >= sma[t]).any())
            x["dir"], x["y"] = -np.sign(z), y
            x = x[np.abs(z) > 2]
        elif target == "reversal":
            prior = np.full(len(df), np.nan)
            prior[20:] = c[20:] - c[:-20]
            d = np.sign(prior)[pos]
            big = np.abs(prior[pos]) > 2 * atr_full[pos]
            fwd = np.full(len(df), np.nan)
            fwd[:len(df) - H] = c[H:] - c[:len(df) - H]
            y = (-d * fwd[pos] > 1.5 * atr_full[pos]).astype(float)
            y[np.isnan(fwd[pos])] = np.nan
            x["dir"], x["y"] = -d, y
            x = x[big]
        elif target == "target_vs_stop":
            side = template["side"]
            Ht = template["horizon"]
            r = outcomes.label_fixed(df, np.full(len(df), side), template["t2_r"] * template["stop_atr"],
                                     template["stop_atr"], Ht, atr_full)
            x["dir"], x["y"] = side, r[pos]
        parts.append(x)
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if d.empty:
        return d
    for i in feat.REGIME_IDS:
        d[f"reg_{i}"] = (d["regime"] == i).astype(float)
    return d


def split(d: pd.DataFrame, cfg: dict, H: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = cfg["ml"]
    dates = np.sort(d["date"].unique())
    a, b = int(len(dates) * m["train_frac"]), int(len(dates) * (m["train_frac"] + m["val_frac"]))
    tr_end, va_start, va_end, te_start = dates[a], dates[min(a + H, len(dates) - 1)], dates[b], dates[min(b + H, len(dates) - 1)]
    tr = d[d["date"] < tr_end]
    va = d[(d["date"] >= va_start) & (d["date"] < va_end)]
    te = d[d["date"] >= te_start]
    return tr, va, te


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    out = {"brier": float(brier_score_loss(y, p)), "logloss": float(log_loss(y, p, labels=[0, 1])), "n": int(len(y)),
           "base_rate": float(y.mean())}
    out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return out


def train_eval(d: pd.DataFrame, cfg: dict, H: int) -> dict:
    d = d.dropna(subset=["y"] + X_COLS)
    if len(d) < cfg["ml"]["min_rows"]:
        return {"error": f"only {len(d)} labelled rows (need {cfg['ml']['min_rows']})"}
    tr, va, te = split(d, cfg, H)
    if min(len(tr), len(va), len(te)) < 50 or tr["y"].nunique() < 2:
        return {"error": "split too small"}
    Xtr, ytr = tr[X_COLS].to_numpy(), tr["y"].to_numpy()
    base = float(ytr.mean())
    res = {"rows": {"train": len(tr), "val": len(va), "test": len(te)},
           "periods": {k: (str(pd.Timestamp(v['date'].min()).date()), str(pd.Timestamp(v['date'].max()).date()))
                       for k, v in (("train", tr), ("val", va), ("test", te))},
           "models": {}, "baseline": {"val": _metrics(va["y"].to_numpy(), np.full(len(va), base)),
                                     "test": _metrics(te["y"].to_numpy(), np.full(len(te), base)), "p": base}}
    fitted = {}
    for name, mdl in _models().items():
        mdl.fit(Xtr, ytr)
        fitted[name] = mdl
        pr = {k: mdl.predict_proba(v[X_COLS].to_numpy())[:, 1] for k, v in (("train", tr), ("val", va), ("test", te))}
        res["models"][name] = {k: _metrics(v["y"].to_numpy(), pr[k]) for k, v in (("train", tr), ("val", va), ("test", te))}
        mtr, mva = res["models"][name]["train"], res["models"][name]["val"]
        res["models"][name]["overfit_flag"] = bool(mtr["auc"] and mva["auc"] and mtr["auc"] - mva["auc"] > 0.08)
    margin = cfg["ml"]["min_improvement_brier"]
    best, best_b = "baseline", res["baseline"]["val"]["brier"] - margin
    for name, r in res["models"].items():
        if r["val"]["brier"] < best_b and not r["overfit_flag"]:
            best, best_b = name, r["val"]["brier"]
    res["selected"] = best
    sel_test = res["baseline"]["test"] if best == "baseline" else res["models"][best]["test"]
    res["holds_on_test"] = bool(best != "baseline" and sel_test["brier"] < res["baseline"]["test"]["brier"])
    res["selection_rule"] = f"lowest validation Brier, must beat base rate by {margin}, no overfit flag"
    res["_fitted"] = fitted
    if "logistic" in fitted:
        lr = fitted["logistic"][-1]
        coefs = sorted(zip(X_COLS, lr.coef_[0]), key=lambda x: -abs(x[1]))[:6]
        res["logistic_top_coefs"] = [(c, float(v)) for c, v in coefs]
    return res


def current_row(f_last: pd.Series, side: int) -> np.ndarray:
    row = f_last.copy()
    for i in feat.REGIME_IDS:
        row[f"reg_{i}"] = float(row["regime"] == i)
    row["dir"] = side
    return row[X_COLS].to_numpy(dtype=float).reshape(1, -1)


def applicable(target: str, f_last: pd.Series, bars: pd.DataFrame, side: int) -> tuple[bool, int]:
    c = bars["close"].iloc[-1]
    if target == "breakout_success":
        hi20, lo20 = bars["high"].iloc[-21:-1].max(), bars["low"].iloc[-21:-1].min()
        d = 1 if c > hi20 else -1 if c < lo20 else 0
        return d != 0, d
    if target == "trend_continuation":
        return f_last["trend"] != 0, int(f_last["trend"])
    if target == "mean_reversion":
        return abs(f_last["z20"]) > 2, int(-np.sign(f_last["z20"]))
    if target == "reversal":
        prior = c - bars["close"].iloc[-21]
        return abs(prior) > 2 * f_last["atr"], int(-np.sign(prior))
    return True, side


def run(pool: Pool, target_tkr: str, template: dict, cfg: dict, root: Path) -> dict:
    """Train/evaluate every target (cached per pool+last date+template) and predict for today's row."""
    H = cfg["ml"]["horizon_bars"]
    last_date = str(pool.feats[target_tkr].index[-1].date())
    key = hashlib.sha256(json.dumps([sorted(pool.feats), last_date, template, cfg["ml"], X_COLS, HAVE_XGB],
                                    sort_keys=True, default=str).encode()).hexdigest()[:16]
    cdir = root / cfg["ml"]["cache_dir"]
    cdir.mkdir(parents=True, exist_ok=True)
    cf = cdir / f"{key}.pkl"
    if cf.exists():
        trained = pickle.loads(cf.read_bytes())
    else:
        trained = {}
        for tgt in ("breakout_success", "trend_continuation", "mean_reversion", "reversal", "target_vs_stop"):
            h = template["horizon"] if tgt == "target_vs_stop" else H
            trained[tgt] = train_eval(_rows(pool, tgt, h, template), cfg, h)
        cf.write_bytes(pickle.dumps(trained))
    f_last = pool.feats[target_tkr].iloc[-1]
    bars = pool.bars[target_tkr]
    out = {"xgboost_available": HAVE_XGB, "targets": {}}
    for tgt, r in trained.items():
        if "error" in r:
            out["targets"][tgt] = {"error": r["error"]}
            continue
        ok, d = applicable(tgt, f_last, bars, template["side"])
        pred = None
        if ok:
            x = current_row(f_last, d)
            pred = (r["baseline"]["p"] if r["selected"] == "baseline"
                    else float(r["_fitted"][r["selected"]].predict_proba(x)[0, 1]))
        public = {k: v for k, v in r.items() if k != "_fitted"}
        public.update(applicable_now=ok, direction=d, prediction=pred)
        out["targets"][tgt] = public
    return out
