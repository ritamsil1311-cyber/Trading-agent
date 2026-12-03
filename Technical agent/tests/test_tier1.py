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
        assert n["total"] == pytest.approx(r["total"] - gone, abs=0.11)


def test_scaled_mode_rejects_unknown_part(setup):  # noqa: F811
    root, cfg = setup
    cfg["scoring"]["mode"] = "scaled"
    cfg["scoring"]["scaled_parts"] = ["quant", "volume"]
    with pytest.raises(ValueError, match="unknown score parts"):
        engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=False)


def test_bad_mode_rejected(setup):  # noqa: F811
    root, cfg = setup
    cfg["scoring"]["mode"] = "rescaled"
    with pytest.raises(ValueError, match="scoring.mode"):
        engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=False)
