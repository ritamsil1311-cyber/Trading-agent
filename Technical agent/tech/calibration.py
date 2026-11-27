"""Deliverable 5 (+ section 5 comparison): probability calibration and does complexity help out of sample?

Per strategy family (canonical variant trades), per target (T1 hit, T2 hit, stop exit):
  methods  : plain historical average (train) | kNN (k=50, standardised) | logistic | random forest |
             gradient boosting (XGBoost if available, else sklearn HistGB)
  split    : by date, train 60% -> validation 20% -> test 20%, 30-day embargo between sets
  calibrate: Platt (logistic on the model score) and isotonic, FITTED ON VALIDATION ONLY, scored on test
  metrics  : Brier, log loss, AUC, reliability by bucket, Brier by regime, and the economic check:
             trades the method ranks in its top 30% (threshold set on validation) vs all trades, on test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tech import ml

FEATS = ["rsi2", "rsi14", "adx", "atr_rank", "rel_vol", "ext20", "z20", "pct_b", "ret21", "ret63", "bw_rank",
         "dist_hh55_atr", "dist_low20_atr", "rs63", "sector_rs63", "bench_above200", "bench_regime", "regime"]
TARGETS = {"t1": lambda d: d["t1"].astype(float), "t2": lambda d: d["t2"].astype(float),
           "stop": lambda d: (d["reason"] == "stop").astype(float)}


def _methods() -> dict:
    gb = (__import__("xgboost").XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                              reg_lambda=5.0, min_child_weight=50, eval_metric="logloss")
          if ml.HAVE_XGB else HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                             l2_regularization=5.0, min_samples_leaf=100, random_state=0))
    return {"knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=50)),
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
            "random_forest": RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=100, n_jobs=-1, random_state=0),
            "xgboost" if ml.HAVE_XGB else "grad_boost": gb}


def split(d: pd.DataFrame, embargo_days: int = 30):
    d = d.sort_values("date")
    dates = pd.to_datetime(d["date"])
    a, b = dates.quantile(0.6), dates.quantile(0.8)
    e = pd.Timedelta(days=embargo_days)
    return d[dates < a - e], d[(dates >= a) & (dates < b - e)], d[dates >= b]


def _m(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"brier": float(brier_score_loss(y, p)), "logloss": float(log_loss(y, p, labels=[0, 1])),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None}


def reliability(y, p, bins=(0, .1, .2, .3, .4, .5, .6, .7, 1.0)) -> list[tuple]:
    b = pd.cut(p, bins, include_lowest=True)
    g = pd.DataFrame({"y": y, "p": p, "b": b}).groupby("b", observed=True)
    return [(str(k), float(v["p"].mean()), float(v["y"].mean()), len(v)) for k, v in g]


def evaluate_family(tr: pd.DataFrame, family: str) -> dict:
    d = tr[(tr.family == family) & tr.canonical].dropna(subset=["rsi14", "adx", "atr_rank"]).copy()
    d[FEATS] = d[FEATS].fillna(0.0)
    if len(d) < 600:
        return {"error": f"only {len(d)} trades"}
    a, v, t = split(d)
    out = {"n": {"train": len(a), "val": len(v), "test": len(t)},
           "periods": {k: (str(pd.Timestamp(x.date.min()).date()), str(pd.Timestamp(x.date.max()).date())) for k, x in (("train", a), ("val", v), ("test", t))},
           "targets": {}}
    for tname, fn in TARGETS.items():
        ya, yv, yt = fn(a).to_numpy(), fn(v).to_numpy(), fn(t).to_numpy()
        base = ya.mean()
        res = {"base_rate_train": float(base), "test_rate": float(yt.mean()),
               "methods": {"plain_average": {"test": _m(yt, np.full(len(yt), base)),
                                             "reliability": reliability(yt, np.full(len(yt), base))}}}
        best_name, best_val = "plain_average", brier_score_loss(yv, np.full(len(yv), base))
        for name, mdl in _methods().items():
            mdl.fit(a[FEATS].to_numpy(), ya)
            sv, st = mdl.predict_proba(v[FEATS].to_numpy())[:, 1], mdl.predict_proba(t[FEATS].to_numpy())[:, 1]
            platt = LogisticRegression().fit(sv.reshape(-1, 1), yv)
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, yv)
            variants = {"raw": (sv, st), "platt": (platt.predict_proba(sv.reshape(-1, 1))[:, 1], platt.predict_proba(st.reshape(-1, 1))[:, 1]),
                        "isotonic": (iso.predict(sv), iso.predict(st))}
            for cal, (pv, pt) in variants.items():
                key = f"{name}+{cal}"
                vb = brier_score_loss(yv, np.clip(pv, 1e-4, 1 - 1e-4))
                res["methods"][key] = {"val_brier": float(vb), "test": _m(yt, pt), "reliability": reliability(yt, pt),
                                       "by_regime": {int(r): float(brier_score_loss(yt[t.regime.to_numpy() == r], pt[t.regime.to_numpy() == r]))
                                                     for r in np.unique(t.regime) if (t.regime == r).sum() >= 30}}
                # calibrated versions are fitted on validation, so their validation score is optimistic: select on raw only
                if cal == "raw" and vb < best_val - 0.001:
                    best_name, best_val = key, vb
            if tname == "t2":
                thr = np.quantile(sv, 0.7)
                sel = st >= thr
                res["methods"][f"{name}+raw"]["economic"] = {
                    "test_top30_n": int(sel.sum()), "test_top30_exp_r": float(t.r.to_numpy()[sel].mean()) if sel.any() else None,
                    "test_all_exp_r": float(t.r.mean())}
        res["selected_on_validation"] = best_name
        sel = res["methods"][best_name]["test"]
        res["selected_beats_plain_on_test"] = bool(best_name != "plain_average" and sel["brier"] < res["methods"]["plain_average"]["test"]["brier"])
        out["targets"][tname] = res
    return out


def run(tr: pd.DataFrame) -> dict:
    return {fam: evaluate_family(tr, fam) for fam in sorted(tr.family.unique())}
