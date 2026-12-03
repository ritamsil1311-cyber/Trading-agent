"""Tier 1 step 5: score validity on the scaled replay log. Primary test pre-registered in tech/tier1.py (commit 6a8ec50);
everything else here is exploratory. Run from the Technical agent folder: .venv/bin/python scripts/tier1_validity.py"""
import sys, warnings
from datetime import date
import numpy as np, pandas as pd
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
from tech import tier1 as T

pd.set_option("display.width", 200)
P = T.PRIMARY
L = pd.read_csv("data/replay/2026-12-03-tier1/daily_log_base_1pct_spread.csv", parse_dates=["date"])
O = pd.read_csv("data/replay/2026-12-03-oldpath/daily_log_base_1pct_spread.csv", parse_dates=["date"])
close = pd.read_parquet("data/ingest/daily/NIFTY.parquet")["Close"]
fr = T.forward_returns(close, [d.date() for d in L["date"]])
fr.index = pd.to_datetime(fr.index)
L = L.set_index("date").join(fr)
L["margin"] = L["bull"] - L["bear"]
L["best"] = L[["bull", "bear"]].max(axis=1)
L["dirn"] = np.sign(L["bull"] - L["bear"])          # +1 bull best, -1 bear best
L["year"] = L.index.year
ev = L[(L.index >= "2021-01-01") & (L.index <= "2023-02-28")]
tu = L[L.index <= "2020-12-31"]

def fmt(t):
    return t.round(3).to_string(index=False)

print("=== PRIMARY (pre-registered) ===")
e = ev.dropna(subset=["r3"])
q = T.quintiles(e["margin"].to_numpy())
res = T.top_minus_bottom(e["r3"].to_numpy(), q.to_numpy(), P["block"], P["n_boot"], P["seed"])
print("days", len(e), "Q5-Q1 3d:", {k: (round(v * 100, 3) if k == "estimate" else v) for k, v in res.items()})
print("ci95 pct", [round(x * 100, 3) for x in res["ci95"]])
print("margin quintile edges (eval):", np.percentile(e["margin"], [0, 20, 40, 60, 80, 100]).round(1))

print("\n=== EXPLORATORY: margin quintiles, eval window, r1/r3/r5 ===")
for h in (1, 3, 5):
    x = ev.dropna(subset=[f"r{h}"]); qq = T.quintiles(x["margin"].to_numpy())
    t = T.bucket_table(x[f"r{h}"].to_numpy(), qq.to_numpy(), 10, 2000, P["seed"])
    tm = T.top_minus_bottom(x[f"r{h}"].to_numpy(), qq.to_numpy(), 10, 2000, P["seed"])
    print(f"-- r{h}: Q5-Q1 {tm['estimate']*100:.3f}% ci [{tm['ci95'][0]*100:.3f}, {tm['ci95'][1]*100:.3f}] p={tm['p_one_sided']:.3f}"); print(fmt(t))

print("\n=== EXPLORATORY: margin quintiles, TUNING window (2019-02-11..2020-12-31), r3 ===")
x = tu.dropna(subset=["r3"]); qq = T.quintiles(x["margin"].to_numpy())
tm = T.top_minus_bottom(x["r3"].to_numpy(), qq.to_numpy(), 10, 2000, P["seed"])
print(f"Q5-Q1 {tm['estimate']*100:.3f}% ci [{tm['ci95'][0]*100:.3f}, {tm['ci95'][1]*100:.3f}] p={tm['p_one_sided']:.3f}")
print(fmt(T.bucket_table(x["r3"].to_numpy(), qq.to_numpy(), 10, 2000, P["seed"])))

print("\n=== EXPLORATORY: best-side score quintiles, eval, directional r3 (return signed by best side) ===")
x = ev.dropna(subset=["r3"]); x = x[x.dirn != 0]
qq = T.quintiles(x["best"].to_numpy())
dr = (x["r3"] * x["dirn"]).to_numpy()
tm = T.top_minus_bottom(dr, qq.to_numpy(), 10, 2000, P["seed"])
print(f"Q5-Q1 {tm['estimate']*100:.3f}% ci [{tm['ci95'][0]*100:.3f}, {tm['ci95'][1]*100:.3f}] p={tm['p_one_sided']:.3f}")
print(fmt(T.bucket_table(dr, qq.to_numpy(), 10, 2000, P["seed"])))
print("best-score edges:", np.percentile(x["best"], [0, 20, 40, 60, 80, 100]).round(1))

print("\n=== EXPLORATORY: by year, margin quintiles within year, r3 ===")
rows = []
for y, g in L.dropna(subset=["r3"]).groupby("year"):
    qq = T.quintiles(g["margin"].to_numpy()).to_numpy()
    tm = T.top_minus_bottom(g["r3"].to_numpy(), qq, 10, 2000, P["seed"])
    v = g["r3"].to_numpy()
    rows.append({"year": y, "days": len(g), "Q1_mean%": v[qq == 1].mean() * 100, "Q5_mean%": v[qq == 5].mean() * 100,
                 "Q1_hit%": (v[qq == 1] > 0).mean() * 100, "Q5_hit%": (v[qq == 5] > 0).mean() * 100,
                 "Q5-Q1%": tm["estimate"] * 100, "ci_lo": tm["ci95"][0] * 100, "ci_hi": tm["ci95"][1] * 100,
                 "p": tm["p_one_sided"], "NIFTY_3d_mean%": v.mean() * 100})
print(fmt(pd.DataFrame(rows)))

print("\n=== by year: score distribution (scaled best side), missing timeframes, unavailable parts ===")
rows = []
for y, g in L.groupby("year"):
    rows.append({"year": y, "days": len(g), "best_min": g.best.min(), "best_p20": g.best.quantile(.2), "best_med": g.best.median(),
                 "best_p80": g.best.quantile(.8), "best_max": g.best.max(), "%>=57.3": (g.best >= 57.3).mean() * 100,
                 "%>=62.6": (g.best >= 62.6).mean() * 100, "%>=69.9": (g.best >= 69.9).mean() * 100,
                 "margin_med": g.margin.median(), "%missing_tf": (g.missing_tfs.fillna("") != "").mean() * 100,
                 "%unavail": (g.unavailable_parts.fillna("") != "").mean() * 100})
print(fmt(pd.DataFrame(rows)))

print("\n=== by year: confidence histogram old (raw) vs new (scaled) ===")
O["year"] = O.date.dt.year
ho = O.groupby(["year", "confidence"]).size().unstack(fill_value=0)
hn = L.groupby(["year", "confidence"]).size().unstack(fill_value=0)
print("OLD"); print(ho.to_string()); print("NEW"); print(hn.to_string())

print("\n=== EXPLORATORY: shadow/all fills (1% spread, scaled run) by leg-side score quintile and by confidence ===")
tr = pd.read_csv("data/replay/2026-12-03-tier1/trades_base_1pct_spread.csv", parse_dates=["created"])
f = tr[tr.fill_price.notna()].copy()
f = f.join(L[["bull", "bear"]], on="created")
f["leg_score"] = np.where(f.option_type == "CE", f.bull, f.bear)
f["sq"] = T.quintiles(f["leg_score"].to_numpy()).to_numpy()
f["year"] = f.created.dt.year
agg = lambda g: pd.Series({"n": len(g), "total": g.net_pnl.sum(), "mean": g.net_pnl.mean(), "win%": (g.net_pnl > 0).mean() * 100})
print("by leg-score quintile (edges", np.percentile(f.leg_score, [0, 20, 40, 60, 80, 100]).round(1), ")")
print(f.groupby("sq").apply(agg).round(0).to_string())
print("by confidence"); print(f.groupby("confidence").apply(agg).round(0).to_string())
print("by year x leg-score quintile (total net P&L)"); print(f.pivot_table(index="year", columns="sq", values="net_pnl", aggfunc="sum").round(0).to_string())
print("by year x confidence (total net P&L)"); print(f.pivot_table(index="year", columns="confidence", values="net_pnl", aggfunc="sum").round(0).to_string())
print("by year x confidence (n)"); print(f.pivot_table(index="year", columns="confidence", values="net_pnl", aggfunc="count").to_string())
# old-path confidence buckets on the same fills
fo = pd.read_csv("data/replay/2026-12-03-oldpath/trades_base_1pct_spread.csv")
fo = fo[fo.fill_price.notna()]
print("OLD-path confidence buckets (same fills)"); print(fo.groupby("confidence").apply(agg).round(0).to_string())
