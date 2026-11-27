from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tech import data, regime
from tests.test_phase2 import daily_bars

ROOT = Path(__file__).parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
G = CFG["regime_gate"]


def _nifty(closes, vols):
    idx = pd.bdate_range("2024-01-01", periods=len(closes), tz=data.IST)
    c = np.asarray(closes, float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": np.asarray(vols, float)}, idx)


def test_distribution_day_needs_drop_and_higher_volume():
    n = _nifty([100, 99.9, 99.5, 99.0, 98.0], [10, 20, 30, 5, 0])
    dd = regime.distribution_days(n, G).tolist()
    # day1 -0.1% (too small), day2 -0.4% on higher vol (DD), day3 -0.5% on LOWER vol (no), day4 zero volume (no)
    assert dd == [0, 0, 1, 1, 1]


def test_distribution_day_expires_and_is_invalidated_by_rally():
    closes = [100, 99] + [99] * 30
    vols = [10, 20] + [20] * 30
    dd = regime.distribution_days(_nifty(closes, vols), G)
    assert dd.iloc[2] == 1 and dd.iloc[1 + G["dd_window"]] == 0          # gone after the 25-session window
    closes = [100, 99, 99.5, 104.5, 104]
    dd = regime.distribution_days(_nifty(closes, [10, 20, 5, 5, 5]), G)
    assert dd.tolist() == [0, 1, 1, 0, 0]                                 # close >= 5% above the DD close removes it


def test_dd_score_table():
    t = G["dd_score"]
    assert [regime._dd_score(n, t) for n in (0, 2, 3, 4, 5, 6, 9)] == [100, 100, 66, 66, 33, 0, 0]


def test_parse_participant_oi_handles_nse_header_quirks():
    txt = ('"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Nov 25, 2026",,,,,,,,,\n'
           "Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short\t,"
           "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,Total Long Contracts\n"
           "Client,100,300,5,6,7,8,9,10,999\nFII,25,75,1,2,3,4,5,6,999\nTOTAL,125,375,6,8,10,12,14,16,999\n")
    rows = {r["client"]: r for r in regime.parse_participant_oi(txt)}
    assert set(rows) == {"CLIENT", "FII", "TOTAL"}
    assert rows["FII"]["fut_idx_long"] == 25 and rows["FII"]["fut_stk_short"] == 2 and rows["FII"]["opt_idx_put_short"] == 6


def _universe(n=700):
    bars = {"^NSEI": daily_bars(n, seed=1, drift=0.0008)}
    ind = {}
    for i in range(12):
        t = f"S{i}.NS"
        bars[t] = daily_bars(n, seed=10 + i, drift=0.0006)
        ind[t] = "Sector A" if i % 2 else "Sector B"
    vix = daily_bars(n, seed=99, drift=0.0)
    return bars, ind, vix


def test_panel_is_point_in_time():
    bars, ind, vix = _universe()
    full = regime.panel(bars, ind, vix, CFG)
    t = 600
    cut = {k: v.iloc[: t + 1] for k, v in bars.items()}
    part = regime.panel(cut, ind, vix.iloc[: t + 1], CFG)
    cols = ["trend", "breadth", "volatility", "distribution", "composite"]
    a, b = full.iloc[t][cols].astype(float), part.iloc[-1][cols].astype(float)
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)
    assert full.iloc[t]["posture"] == part.iloc[-1]["posture"]


def test_posture_thresholds_and_vix_spike_cap():
    bars, ind, vix = _universe()
    pn = regime.panel(bars, ind, vix, CFG).dropna(subset=["composite"])
    unc = np.where(pn.composite >= G["allow_min"], "ALLOW", np.where(pn.composite < G["cash_below"], "CASH", "RESTRICT"))
    capped = pn.capped_by != ""
    assert (pn.posture[~capped].to_numpy() == unc[~capped.to_numpy()]).all()
    assert (pn.posture[capped] == "RESTRICT").all()
    # force a 40% VIX jump on the last day: ALLOW must be capped
    v2 = vix.copy()
    v2.iloc[-1, v2.columns.get_loc("close")] = v2["close"].iloc[-6] * 1.4
    pn2 = regime.panel(bars, ind, v2, CFG)
    assert bool(pn2["vix_spike"].iloc[-1]) and pn2["posture"].iloc[-1] in ("RESTRICT", "CASH")


def test_diff_bootstrap_detects_a_real_difference():
    rng = np.random.default_rng(3)
    d = pd.date_range("2019-01-01", periods=1200, freq="D")
    a = pd.DataFrame({"date": d, "r": rng.normal(0.4, 1, 1200)})
    b = pd.DataFrame({"date": d, "r": rng.normal(0.0, 1, 1200)})
    obs, lo, hi, p = regime.diff_bootstrap(a, b)
    assert lo > 0 and p < 0.01
    obs, lo, hi, p = regime.diff_bootstrap(b, b.assign(r=rng.normal(0, 1, 1200)))
    assert lo < 0 < hi
