from datetime import date

import numpy as np
import pandas as pd
import pytest

from tech.ingest import events as EV
from tech.ingest import iv as IV
from tech.ingest import nse as N
from tech.ingest import options_csv as OC
from tech.ingest.session import IST, merge_prev_day, normalise_labels, resample


def day_1m(d="2019-01-02", end_labelled=True, preopen=True):
    """375 one-minute bars like aeron7: END-labelled 09:16..15:30 (+ a 09:08 pre-open and 15:31 post-close print)."""
    base = pd.Timestamp(d)
    mins = pd.date_range(base + pd.Timedelta("09:16:00") if end_labelled else base + pd.Timedelta("09:15:00"), periods=375, freq="1min")
    px = 100 + np.arange(375) * 0.01
    df = pd.DataFrame({"Open": px, "High": px + 0.05, "Low": px - 0.05, "Close": px + 0.01, "Volume": 1.0, "OI": 0.0}, index=mins)
    if preopen:
        extra = pd.DataFrame({"Open": 99, "High": 99, "Low": 99, "Close": 99, "Volume": 0.0, "OI": 0.0},
                             index=[base + pd.Timedelta("09:08:00"), base + pd.Timedelta("15:31:00")])
        df = pd.concat([df, extra]).sort_index()
    return df


def test_end_labels_detected_and_shifted():
    out, info = normalise_labels(day_1m(), "auto")
    assert info["days_end_labelled"] == 1
    assert len(out) == 375
    assert out.index[0] == pd.Timestamp("2019-01-02 09:15", tz=IST)
    assert out.index[-1] == pd.Timestamp("2019-01-02 15:29", tz=IST)
    assert out["Open"].iloc[0] == 100            # the 09:16-stamped bar is the 09:15 bar; pre-open print dropped
    assert info["rows_outside_session_dropped"] == 2


def test_start_labels_detected():
    out, info = normalise_labels(day_1m(end_labelled=False, preopen=False), "auto")
    assert info["days_start_labelled"] == 1 and out.index[0].strftime("%H:%M") == "09:15" and len(out) == 375


@pytest.mark.parametrize("tf,first,last,n", [("5m", "09:15", "15:25", 75), ("15m", "09:15", "15:15", 25),
                                             ("1h", "09:15", "15:15", 7), ("4h", "09:15", "13:15", 2)])
def test_nse_bins(tf, first, last, n):
    b = resample(normalise_labels(day_1m(), "auto")[0], tf, 1)
    assert len(b) == n
    assert b.index[0].strftime("%H:%M") == first and b.index[-1].strftime("%H:%M") == last
    assert b["Bar_End"].iloc[-1].strftime("%H:%M") == "15:30"


def test_4h_bar_contents_and_ohlc():
    m = normalise_labels(day_1m(), "auto")[0]
    b = resample(m, "4h", 1)
    first = m.between_time("09:15", "13:14")
    assert b["Open"].iloc[0] == first["Open"].iloc[0] and b["Close"].iloc[0] == first["Close"].iloc[-1]
    assert b["High"].iloc[0] == first["High"].max() and b["Bars_In"].iloc[0] == 240 and b["Bars_In"].iloc[1] == 135


def test_5m_base_builds_1h_same_as_1m():
    m = normalise_labels(day_1m(), "auto")[0]
    via5 = resample(resample(m, "5m", 1)[["Open", "High", "Low", "Close", "Volume"]], "1h", 5)
    direct = resample(m, "1h", 1)
    pd.testing.assert_series_equal(via5["Close"], direct["Close"])


def test_prev_day_merge_never_uses_same_day():
    bars = pd.DataFrame(index=pd.DatetimeIndex([pd.Timestamp("2024-01-02 09:15", tz=IST), pd.Timestamp("2024-01-02 15:15", tz=IST),
                                                pd.Timestamp("2024-01-04 09:15", tz=IST)]))
    daily = pd.DataFrame({"Close": [10.0, 20.0, 30.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04"]))
    out = merge_prev_day(bars, daily, ["Close"], "v_")
    assert list(out["v_Close"]) == [10.0, 10.0, 20.0]       # Jan-02 bars see Jan-01; Jan-04 sees Jan-02 (Jan-03 missing)
    assert out["v_asof_date"].iloc[2] == pd.Timestamp("2024-01-02")


def test_iv_round_trip_and_bounds():
    S, K, T, r, q = 22000.0, 22200.0, 7 / 365, 0.065, 0.012
    for cp in ("CE", "PE"):
        p = IV.bs_price(S, K, T, r, q, 0.14, cp)
        assert IV.implied_vol(p, S, K, T, r, q, cp) == pytest.approx(14.0, abs=1e-4)
    assert np.isnan(IV.implied_vol(0.01, S, 21000, T, r, q, "CE"))            # below intrinsic
    assert IV.iv_reason(5, S, K, 0, r, q, "CE") == "expired"
    v, why = IV.iv_frame([IV.bs_price(S, K, T, r, q, 0.2, "PE"), -1], [S, S], [K, K], [T, T], ["PE", "PE"], r, q)
    assert v[0] == pytest.approx(20.0, abs=1e-4) and why[1] == "bad_input"


def test_contract_parsing():
    res = lambda y, m: date(2019, 12, 26) if (y, m) == (2019, 12) else None  # noqa: E731
    assert OC.parse_contract("NIFTY19DEC10000CE", res) == {"underlying": "NIFTY", "expiry": date(2019, 12, 26),
                                                           "strike": 10000.0, "type": "CE", "kind": "monthly"}
    assert OC.parse_contract("NIFTY2411821000PE", res)["expiry"] == date(2024, 1, 18)
    assert OC.parse_contract("NIFTY19O1711500CE", res)["expiry"] == date(2019, 10, 17)
    assert OC.parse_contract("NIFTY25JAN24C21000", res)["expiry"] == date(2024, 1, 25)
    assert OC.parse_contract("NIFTY25JAN24C21000", res)["type"] == "CE"
    assert OC.parse_contract("NIFTY20JAN12000CE", res) is None             # monthly with unknown expiry: rejected


LEGACY = """INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,
FUTIDX,NIFTY,31-Jan-2019,0,XX,10911.55,10938,10757,10830.85,10830.85,192190,1563572.89,24153525,807825,02-JAN-2019,
FUTIDX,BANKNIFTY,31-Jan-2019,0,XX,27410.3,27523,27175.1,27268.5,27268.5,169415,926319.26,1505340,-94820,02-JAN-2019,
OPTIDX,NIFTY,31-Jan-2019,10900,CE,190.5,201.85,117.2,151.1,151.1,124847,1035439.09,2023575,256425,02-JAN-2019,
OPTIDX,NIFTY,31-Jan-2019,10900,PE,199.9,256.65,162.3,217.2,217.2,73164,609158.88,1167300,-189750,02-JAN-2019,
"""


def test_bhavcopy_legacy_and_derivs():
    fo = N.parse_bhavcopy(LEGACY, ("NIFTY",))
    assert len(fo) == 3 and set(fo["Format"]) == {"legacy"}
    d = N.derivs_daily(fo)
    assert d["Futures_OI"].iloc[0] == 24153525
    assert d["PCR"].iloc[0] == pytest.approx(1167300 / 2023575)


def test_bhavcopy_udiff():
    cols = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,"
            "FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,"
            "TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4")
    row = "2025-11-03,2025-11-03,FO,NSE,IDO,1,,NIFTY,,2025-11-04,2025-11-04,25800,CE,NIFTY25N0425800CE,50,70,40,60.7,60,55,25763.35,60.7,11774700,100,8550945,1,1,F1,75,,,,,"
    fo = N.parse_bhavcopy(cols + "\n" + row + "\n", ("NIFTY",))
    assert fo["Underlying"].iloc[0] == 25763.35 and fo["Option_Type"].iloc[0] == "CE" and fo["Strike"].iloc[0] == 25800


def test_rule_expiries_and_holiday_shift():
    tdays = [d.date() for d in pd.bdate_range("2019-01-01", "2025-12-31")]
    tdays.remove(date(2019, 3, 28))                               # pretend the monthly Thursday is a holiday
    ts = set(tdays)
    assert EV.rule_monthly(2019, 3, ts, tdays[0], tdays[-1]) == date(2019, 3, 27)
    assert EV.rule_monthly(2025, 8, ts, tdays[0], tdays[-1]) == date(2025, 8, 28)   # last Thursday
    assert EV.rule_monthly(2025, 9, ts, tdays[0], tdays[-1]) == date(2025, 9, 30)   # last Tuesday after the switch
    wk = EV.rule_weekly(date(2019, 2, 1), date(2019, 2, 28), ts, tdays[0], tdays[-1])
    assert wk[0] == date(2019, 2, 14)                             # no NIFTY weeklies before 2019-02-11


def test_events_gap_flag_known_at_open():
    idx = pd.bdate_range("2024-01-01", periods=5)
    d = pd.DataFrame({"Open": [100, 100, 102.5, 101, 99], "High": 105, "Low": 95, "Close": [100, 101, 102, 100, 99]}, index=idx)
    ev, fl = EV.build(d, None)
    assert fl["is_gap_gt1pct"].tolist() == [False, False, True, False, False]   # +1.47% gap; -0.98% and -1.00% are not >1%
    assert set(ev.loc[ev.Event.str.startswith("gap"), "Known_Before_Open"]) == {False}


def test_bhavcopy_legacy_variants():
    v2008 = LEGACY.replace("OPTION_TYP", "OPTIONTYPE").replace("02-JAN-2019", "2-JAN-2019")
    assert N.parse_bhavcopy(v2008, ("NIFTY",))["Date"].iloc[0] == pd.Timestamp("2019-01-02")
    v2012 = LEGACY.replace("31-Jan-2019", "31-Jan-19").replace("02-JAN-2019", "02-JAN-19")
    fo = N.parse_bhavcopy(v2012, ("NIFTY",))
    assert fo["Expiry"].iloc[0] == pd.Timestamp("2019-01-31") and fo["Date"].notna().all()
