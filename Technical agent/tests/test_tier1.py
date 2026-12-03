"""Tier 1 (2026-12-03): live futures OI from the F&O bhavcopy, and the fixed score-part set."""
import io
import zipfile
from datetime import date

import pandas as pd
import pytest

from tech import derivatives as DV, engine
from tech.ingest import nse as N
from tests.test_integration import setup  # noqa: F401  (fixture re-export)

UDIFF_COLS = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,"
              "OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,"
              "ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4")


def _fut(day: str, expiry: str, close: float, oi: int, chg_oi: int, und: float = 26000.0) -> str:
    return (f"{day},{day},FO,NSE,IDF,1,,NIFTY,,{expiry},{expiry},,,NIFTYFUT,{close},{close},{close},{close},{close},"
            f"{close},{und},{close},{oi},{chg_oi},1000,1,1,F1,75,,,,,")


def _cache_day(cache, d: date, rows: list[str]):
    cache.mkdir(parents=True, exist_ok=True)
    N.parse_bhavcopy(UDIFF_COLS + "\n" + "\n".join(rows) + "\n", ("NIFTY",)).to_parquet(cache / f"fo_{d:%Y%m%d}.parquet")


@pytest.fixture
def offline(monkeypatch):
    """No network: any uncached day is 'missing' (404)."""
    calls = []
    monkeypatch.setattr(N, "_get", lambda url, timeout=30: calls.append(url))
    return calls


# ------------------------------------------------------------------ bhavcopy parser: fail loudly
def test_bhavcopy_unknown_schema_raises():
    with pytest.raises(ValueError, match="unrecognised bhavcopy columns"):
        N.parse_bhavcopy("Foo,Bar,Baz\n1,2,3\n", ("NIFTY",))


def test_bhavcopy_udiff_futures_row():
    fo = N.parse_bhavcopy(UDIFF_COLS + "\n" + _fut("2026-11-27", "2026-12-29", 25699.3, 12294945, -205335) + "\n", ("NIFTY",))
    r = fo.iloc[0]
    assert r["Instrument"] == "FUT" and pd.isna(r["Strike"]) and r["Close"] == 25699.3
    assert r["OI"] == 12294945 and r["Chg_OI"] == -205335 and r["Expiry"] == pd.Timestamp("2026-12-29")


def test_changed_schema_in_download_is_reported_not_cached(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("BhavCopy.csv", "NewCol1,NewCol2\n1,2\n")
    monkeypatch.setattr(N, "_get", lambda url, timeout=30: buf.getvalue())
    d, st = N.fetch_bhavcopy_day(date(2026, 11, 27), tmp_path, ("NIFTY",))
    assert st.startswith("parse_error") and not (tmp_path / "fo_20261127.parquet").exists()
    with pytest.raises(DV.BhavcopyError, match="schema changed"):
        DV.futures_from_bhavcopy("NIFTY", date(2026, 11, 30), tmp_path)


# ------------------------------------------------------------------ live futures from the bhavcopy
@pytest.mark.parametrize("chg,doi,want", [(1, 1, "long buildup"), (1, -1, "short covering"), (-1, 1, "short buildup"),
                                          (-1, -1, "long unwinding"), (0, 5, "flat"), (None, 5, None), (1, None, None)])
def test_buildup_rule(chg, doi, want):
    assert DV.buildup(chg, doi) == want


def test_futures_uses_previous_trading_day_and_skips_weekend(tmp_path, offline):
    # Thu 26 Nov and Fri 27 Nov cached; run on Mon 30 Nov -> uses Fri, change vs Thu
    _cache_day(tmp_path, date(2026, 11, 26), [_fut("2026-11-26", "2026-11-27", 25990, 100, 5),
                                              _fut("2026-11-26", "2026-12-29", 26029.4, 12500280, 489970)])
    _cache_day(tmp_path, date(2026, 11, 27), [_fut("2026-11-27", "2026-11-27", 25690, 50, -50),
                                              _fut("2026-11-27", "2026-12-29", 25699.3, 12294945, -205335, 25650.0)])
    f = DV.futures_from_bhavcopy("NIFTY", date(2026, 11, 30), tmp_path)
    assert f["source"] == "NSE F&O bhavcopy 2026-11-27"
    assert f["expiry"] == "29-Dec-2026"                       # 27-Nov expiry is before the run day: skipped
    assert f["change"] == pytest.approx(25699.3 - 26029.4) and f["chg_oi"] == -205335
    assert f["buildup"] == "long unwinding" and f["underlying"] == 25650.0
    assert offline == []                                      # weekend days are never requested


def test_futures_never_uses_same_day_file(tmp_path, offline):
    _cache_day(tmp_path, date(2026, 11, 26), [_fut("2026-11-26", "2026-12-29", 26029.4, 1, 1)])
    _cache_day(tmp_path, date(2026, 11, 27), [_fut("2026-11-27", "2026-12-29", 25699.3, 1, -1)])
    f = DV.futures_from_bhavcopy("NIFTY", date(2026, 11, 27), tmp_path)
    assert f["source"].endswith("2026-11-26")
    assert f["change"] is None and f["buildup"] is None and "previous day" in f["note"]   # 25th missing: said so


def test_futures_missing_raises_with_url(tmp_path, offline):
    with pytest.raises(DV.BhavcopyError, match="no F&O bhavcopy .*nsearchives"):
        DV.futures_from_bhavcopy("NIFTY", date(2026, 11, 30), tmp_path)
    days = {u.split("_F_")[0][-8:] for u in offline if "BhavCopy" in u}
    assert days == {"20261127", "20261126", "20261125", "20261124", "20261123"}   # 5 weekdays, weekends skipped


def test_futures_no_rows_for_symbol_raises(tmp_path, offline):
    _cache_day(tmp_path, date(2026, 11, 27), [_fut("2026-11-27", "2026-11-27", 25690, 50, -50)])   # only expired
    with pytest.raises(DV.BhavcopyError, match="no NIFTY futures rows"):
        DV.futures_from_bhavcopy("NIFTY", date(2026, 11, 30), tmp_path)


# ------------------------------------------------------------------ fixed part set
DROPPED = {"volume_profile", "vwap", "order_flow"}


def test_raw_mode_is_the_old_path(setup):  # noqa: F811
    root, cfg = setup
    cfg["scoring"]["mode"] = "raw"
    ctx = engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=False)
    for s in ("bull", "bear"):
        sc = ctx["sides"][s]["score"]
        assert sc["total"] == pytest.approx(sum(c["pts"] for c in sc["components"].values()), abs=0.11)
        assert sc["dropped"] == [] and "achievable_max" not in sc
        assert sc["available_max"] == sum(c["max"] for c in sc["components"].values() if c["available"])


def test_scaled_mode_fixed_parts_constant_max(setup):  # noqa: F811
    root, cfg = setup
    cfg["scoring"]["scaled"]["bands"] = {"weak": 40, "good": 50, "strong": 60}
    cfg["scoring"]["mode"] = "raw"
    raw = engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=False)
    cfg["scoring"]["mode"] = "scaled"
    new = engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=False)
    for s in ("bull", "bear"):
        r, n = raw["sides"][s]["score"], new["sides"][s]["score"]
        assert set(n["dropped"]) == DROPPED and n["achievable_max"] == 70
        assert "derivatives" in n["unavailable"]              # in the fixed set, no data today: flagged, max unchanged
        assert not DROPPED & set(n["unavailable"])            # dropped parts are not "unavailable", they're gone
        gone = sum(r["components"][p]["pts"] for p in DROPPED)
        assert n["raw_total"] == pytest.approx(r["total"] - gone, abs=0.11)
        assert n["total"] == pytest.approx(n["raw_total"] / 70 * 100, abs=0.06)


def test_scaled_mode_rejects_unknown_part(setup):  # noqa: F811
    root, cfg = setup
    cfg["scoring"]["mode"] = "scaled"
    cfg["scoring"]["scaled"]["bands"] = {"weak": 40, "good": 50, "strong": 60}
    cfg["scoring"]["scaled_parts"] = ["quant", "volume"]
    with pytest.raises(ValueError, match="unknown score parts"):
        engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=False)


def test_bad_mode_rejected(setup):  # noqa: F811
    root, cfg = setup
    cfg["scoring"]["mode"] = "rescaled"
    with pytest.raises(ValueError, match="scoring.mode"):
        engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=False)


# ------------------------------------------------------------------ step 3: rescale + thresholds
from types import SimpleNamespace  # noqa: E402

import yaml  # noqa: E402

from tech import nifty_options as NO, setups, tier1  # noqa: E402
from tests.test_integration import ROOT  # noqa: E402


def _cfg(mode="scaled", bands=None):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["scoring"]["mode"] = mode
    if bands is not None:
        cfg["scoring"]["scaled"]["bands"] = bands
    return cfg


def test_thresholds_raw_is_old_path():
    th = setups.thresholds(_cfg("raw"))
    assert (th["weak"], th["good"], th["strong"], th["gap"]) == (55, 70, 85, 10.0)
    assert setups.scale_factor(_cfg("raw")) == 1.0


def test_thresholds_scaled_gap_and_unset_bands():
    th = setups.thresholds(_cfg(bands={"weak": 41.2, "good": 50.0, "strong": 61.3}))
    assert th["gap"] == pytest.approx(10 * 100 / 70) and th["good"] == 50.0
    assert setups.scale_factor(_cfg()) == pytest.approx(100 / 70)
    with pytest.raises(ValueError, match="bands are not set"):
        setups.thresholds(_cfg(bands={"weak": None, "good": None, "strong": None}))


def _side(side, total, rr2=3.0):
    return {"setup": SimpleNamespace(side=side, rr=(2.0, rr2, 4.0), style="pullback"), "score": {"total": total},
            "sizing": {"ok": True}, "confirmed": True, "confirm_status": "ok"}


def _ctx(regime=1):
    return {"fresh": {"stale": False, "market": "closed"}, "regime": (regime, [])}


def test_decide_uses_scaled_bands_and_gap():
    cfg = _cfg(bands={"weak": 40, "good": 50, "strong": 60})
    d, why = setups.decide(_ctx(), _side("bull", 39), _side("bear", 10), cfg)
    assert d == "NO TRADE" and "score below 40" in why[-1]
    # other side >= weak and gap 12 < 14.29 (scaled gap) -> conflicting; raw gap 10 would not have caught it
    d, _ = setups.decide(_ctx(), _side("bull", 55), _side("bear", 43), cfg)
    assert d == "WAIT FOR CONFIRMATION"
    d, _ = setups.decide(_ctx(), _side("bull", 55), _side("bear", 30), cfg)
    assert d == "BUY"
    d, _ = setups.decide(_ctx(), _side("bull", 61), _side("bear", 30), cfg)
    assert d == "STRONG BUY"


def test_lean_margin_scaled():
    m = NO.MARGIN * setups.scale_factor(_cfg())
    assert NO.lean(60, 46.0, m)[0] == "BOTH"                 # gap 14 < 14.29
    assert NO.lean(60, 45.0, m)[0] == "CALL" and NO.lean(45, 60, m)[0] == "PUT"
    assert NO.lean(60, 50)[0] == "CALL"                       # raw default margin unchanged


def _cctx(bull, bear, decision="NO TRADE", rsi=55):
    return {"sides": {"bull": {"score": {"total": bull}}, "bear": {"score": {"total": bear}}},
            "decision": (decision, []), "quant": {"rsi": rsi}, "divergence": {}, "regime": (1, [])}


def test_confidence_scaled_base():
    cfg = _cfg(bands={"weak": 40, "good": 50, "strong": 60})
    c, why = NO.confidence(_cctx(50, 20, "BUY"), "CALL", cfg)    # base 6 at the act threshold, +1 BUY, cap 6
    assert c == 6 and "6 x 50" in why[0]
    c, _ = NO.confidence(_cctx(50, 20), "CALL", cfg)             # NO TRADE -1 -> 5
    assert c == 5
    c, _ = NO.confidence(_cctx(25, 20), "CALL", cfg)             # 3.0 - 1 = 2
    assert c == 2
    c, _ = NO.confidence(_cctx(50, 20), "CALL", _cfg("raw"))     # raw: 50/10 - 1 = 4 (old path)
    assert c == 4


def test_bands_from_scores_percentiles_and_checks():
    b = tier1.bands_from_scores(range(1, 1001), {"weak": 60, "good": 80, "strong": 95})
    assert b == {"weak": 600.4, "good": 800.2, "strong": 950.0}
    assert tier1.bands_from_scores(list(range(200)) + [None, float("nan")], {"weak": 50, "good": 50, "strong": 50})["good"] == 99.5
    with pytest.raises(ValueError, match="too few"):
        tier1.bands_from_scores(range(50), {"weak": 60, "good": 80, "strong": 95})
    with pytest.raises(ValueError, match="not ordered"):
        tier1.bands_from_scores(range(500), {"weak": 90, "good": 80, "strong": 95})


def test_holdout_guard():
    tier1.guard(date(2023, 2, 28))
    with pytest.raises(ValueError, match="holdout"):
        tier1.guard(date(2023, 3, 1))


# ------------------------------------------------------------------ step 5: validity helpers
import numpy as np  # noqa: E402


def test_forward_returns_from_last_known_close_and_cut_at_end():
    idx = pd.to_datetime(["2023-02-20", "2023-02-21", "2023-02-22", "2023-02-23", "2023-02-24", "2023-02-27",
                          "2023-02-28", "2023-03-01"])
    close = pd.Series([100, 101, 102, 103, 104, 105, 106, 999.0], index=idx)
    r = tier1.forward_returns(close, [date(2023, 2, 22), date(2023, 2, 27)], (1, 3), end=date(2023, 2, 28))
    assert r.loc[date(2023, 2, 22), "r1"] == pytest.approx(102 / 101 - 1)     # close D-1 -> close D
    assert r.loc[date(2023, 2, 22), "r3"] == pytest.approx(104 / 101 - 1)     # close D-1 -> close D+2
    assert r.loc[date(2023, 2, 27), "r1"] == pytest.approx(105 / 104 - 1)
    assert np.isnan(r.loc[date(2023, 2, 27), "r3"])                           # would need 1 Mar (holdout): NaN
    with pytest.raises(ValueError, match="holdout"):
        tier1.forward_returns(close, [date(2023, 2, 22)], (1,), end=date(2023, 3, 1))


def test_quintiles_equal_and_ordered():
    q = tier1.quintiles([5, 1, 4, 2, 3, 10, 9, 8, 7, 6, np.nan])
    assert q.value_counts().to_dict() == {1.0: 2, 2.0: 2, 3.0: 2, 4.0: 2, 5.0: 2} and np.isnan(q.iloc[-1])
    assert q.iloc[1] == 1 and q.iloc[5] == 5


def test_mbb_index_blocks_contiguous_and_length():
    ix = tier1.mbb_index(103, 10, np.random.default_rng(1))
    assert len(ix) == 103 and ix.min() >= 0 and ix.max() <= 102
    assert all(np.all(np.diff(ix[k:k + 10]) == 1) for k in range(0, 100, 10))


def test_top_minus_bottom_finds_signal_and_not_noise():
    rng = np.random.default_rng(0)
    q = np.tile([1, 2, 3, 4, 5], 200)
    noise = rng.normal(0, 0.01, len(q))
    sig = tier1.top_minus_bottom(noise + (q == 5) * 0.004 - (q == 1) * 0.004, q, n_boot=500)
    assert sig["estimate"] == pytest.approx(0.008, abs=0.003) and sig["ci95"][0] > 0 and sig["p_one_sided"] < 0.05
    null = tier1.top_minus_bottom(noise, q, n_boot=500)
    lo, hi = null["ci95"]
    assert lo < null["estimate"] < hi
    se = 0.01 * np.sqrt(2 / 200)                              # iid noise: width ~ 2 x 1.96 x SE
    assert 0.6 * 3.92 * se < hi - lo < 1.5 * 3.92 * se


def test_bucket_table_counts_means_hits():
    q = np.array([1, 1, 2, 2, 5, 5] * 10)
    v = np.array([-0.01, -0.02, 0.0, 0.01, 0.02, 0.03] * 10)
    t = tier1.bucket_table(v, q, block=3, n_boot=200).set_index("bucket")
    assert list(t.index) == [1, 2, 5] and t.loc[1, "n"] == 20
    assert t.loc[1, "mean_pct"] == pytest.approx(-1.5) and t.loc[5, "hit_rate_pct"] == 100 and t.loc[2, "hit_rate_pct"] == 50
