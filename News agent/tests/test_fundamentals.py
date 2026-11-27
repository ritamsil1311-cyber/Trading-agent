import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from collectors.base import IST, Item
from fundamentals import metrics
from fundamentals.metrics import add_peer_medians, reverse_dcf_growth, snapshot, statements, ttm_net_income
from fundamentals.shareholding import latest_qtr_id, parse, quarter_end
from store import db

FIX = Path(__file__).parent / "fixtures"
AS_OF = datetime(2026, 6, 15, 11, 0, tzinfo=IST)


def test_quarter_ids_map_to_dates_as_observed():
    assert quarter_end(131) == date(2026, 9, 30)
    assert quarter_end(130) == date(2026, 6, 30)
    assert quarter_end(128) == date(2025, 12, 31)
    assert quarter_end(127) == date(2025, 9, 30)
    assert latest_qtr_id(date(2026, 11, 26)) == 131
    assert latest_qtr_id(date(2026, 10, 10)) == 130     # Sep quarter not due until 21 days after


def test_parse_real_bse_shareholding_fixture():
    rec = parse(json.loads((FIX / "bse_shp_promoter_adaniports_q131.json").read_text()))
    assert rec["promoter_pct"] == 66.03
    assert rec["published_at"] == datetime(2026, 10, 10, 15, 51, 38, 617000, tzinfo=IST)
    assert rec["pledged_pct"] == 0.0            # Fld_IsPledge false -> 0, not unknown


def _conn():
    conn = db.connect(":memory:")
    conn.execute("INSERT INTO company_info VALUES ('ABC','Industrials','Machinery',NULL,NULL,NULL,'INR')")
    # FY2024..FY2026 annual statements (FY2026 filed by 2026-05-30)
    for fy, rev, ni, eq, debt, cash in [(2024, 1000, 100, 800, 400, 50), (2025, 1200, 130, 900, 380, 60),
                                        (2026, 1500, 180, 1050, 300, 90)]:
        end = date(fy, 3, 31)
        avail = (end + timedelta(days=60)).isoformat()
        for item, v in {"Total Revenue": rev, "Net Income": ni, "Operating Income": ni * 1.6, "EBIT": ni * 1.6,
                        "Interest Expense": 20, "Stockholders Equity": eq, "Total Debt": debt,
                        "Cash And Cash Equivalents": cash, "Total Assets": eq + debt + 200,
                        "Current Liabilities": 150, "Operating Cash Flow": ni * 1.1, "Free Cash Flow": ni * 0.7,
                        "Ordinary Shares Number": 10}.items():
            conn.execute("INSERT INTO financials VALUES (?,?,?,?,?,?,?)",
                         ("ABC", "annual", "x", end.isoformat(), avail, item, v * 1e7 if item != "Ordinary Shares Number" else v * 1e7))
    idx = pd.bdate_range("2023-01-01", "2026-12-31")
    db.upsert_prices(conn, "ABC", pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                                                "adj_close": 100.0, "volume": 1e6}, index=idx))
    conn.execute("INSERT INTO shareholding VALUES ('ABC',129,'2026-03-31','2026-04-15T10:00:00+05:30',60,0,0)")
    conn.execute("INSERT INTO shareholding VALUES ('ABC',125,'2025-03-31','2025-04-15T10:00:00+05:30',65,0,0)")
    for q, d in [(128, '2026-01-15'), (127, '2025-10-15'), (126, '2025-07-15')]:
        conn.execute("INSERT INTO shareholding VALUES ('ABC',?,?,?,62,0,0)", (q, str(quarter_end(q)), d + "T10:00:00+05:30"))
    return conn


def test_statements_respect_filing_lag():
    conn = _conn()
    assert statements(conn, "ABC", datetime(2026, 5, 1, tzinfo=IST), "annual").index[-1] == "2025-03-31"
    assert statements(conn, "ABC", AS_OF, "annual").index[-1] == "2026-03-31"


def test_snapshot_values():
    s = snapshot(_conn(), "ABC", AS_OF)
    assert s["revenue_cagr_3y_pct"] == pytest.approx(22.47, abs=0.01)     # 1000 -> 1500 over 2 years
    assert s["debt_to_equity"] == pytest.approx(300 / 1050, abs=0.01)
    assert s["interest_coverage"] == pytest.approx(180 * 1.6 / 20, abs=0.1)
    assert s["net_cash_cr"] == -210
    assert s["mcap_cr"] == 1000 and s["pe"] == pytest.approx(1000 / 180, abs=0.1)
    assert s["promoter_pct"] == 60 and s["promoter_change_4q_pp"] == -5
    assert isinstance(s["implied_fcf_growth_10y_pct"], float)


def test_snapshot_ignores_future_rows():
    clean = snapshot(_conn(), "ABC", AS_OF)
    conn = _conn()
    conn.execute("INSERT INTO financials VALUES ('ABC','annual','x','2027-03-31','2027-05-30','Net Income',-5e9)")
    conn.execute("INSERT INTO shareholding VALUES ('ABC',130,'2026-06-30','2026-07-15T10:00:00+05:30',10,90,90)")
    db.insert_items(conn, [Item(id="f", symbol="ABC", source="bse", published_at=AS_OF + timedelta(hours=1),
                                headline="Resignation of Statutory Auditor")])
    assert snapshot(conn, "ABC", AS_OF) == clean


def test_red_flags_from_filings():
    conn = _conn()
    db.insert_items(conn, [
        Item(id="1", symbol="ABC", source="bse", published_at=AS_OF - timedelta(days=30),
             headline="Resignation of Statutory Auditor M/s XYZ"),
        Item(id="2", symbol="ABC", source="bse", published_at=AS_OF - timedelta(days=10),
             headline="Disclosure of penalty imposed by GST authority"),
        Item(id="3", symbol="ABC", source="rss:x", published_at=AS_OF - timedelta(days=5),
             headline="Fraud rumours swirl", live_only=True),           # news is not a filing
        Item(id="4", symbol="ABC", source="bse", published_at=AS_OF - timedelta(days=400),
             headline="Resignation of Statutory Auditor (old)"),        # outside 12 months
    ])
    flags = metrics.red_flags(conn, "ABC", AS_OF)
    assert any(f.startswith("auditor_resignation x1") for f in flags)
    assert any(f.startswith("tax_or_penalty_order (minor) x1") for f in flags)
    assert not any(f.startswith("fraud") for f in flags)


def test_no_promoter_group_is_zero_not_missing():
    rec = parse({"Table": [{"Fld_AuthoriseDate": "2026-10-12T10:00:00", "Fld_IsPledge": False}],
                 "Table1": [{"Fld_Code": "A1", "Fld_TotalPercentageOf_A_B_C2": 0.0},
                            {"Fld_Code": "A2", "Fld_TotalPercentageOf_A_B_C2": 0.0}]})
    assert rec["promoter_pct"] == 0.0


def test_negative_avg_fcf_is_not_called_priced_for_perfection():
    conn = _conn()
    conn.execute("UPDATE financials SET value=-1e10 WHERE item='Free Cash Flow'")
    assert snapshot(conn, "ABC", AS_OF)["implied_fcf_growth_10y_pct"].startswith("n/a")


def test_data_quality_warning_only_in_live_window():
    conn = _conn()
    conn.execute("UPDATE company_info SET updated_at=?, yf_price_to_book=? WHERE symbol='ABC'",
                 (AS_OF.isoformat(), 5.0))
    assert "data_quality_warnings" in snapshot(conn, "ABC", AS_OF)
    assert "data_quality_warnings" not in snapshot(conn, "ABC", AS_OF + timedelta(days=60))


def test_reverse_dcf_recovers_known_growth():
    fcf0, r, gt, g = 100.0, 0.12, 0.05, 0.15
    pv, f = 0.0, fcf0
    for t in range(1, 11):
        f *= 1 + g
        pv += f / (1 + r) ** t
    ev = pv + f * (1 + gt) / (r - gt) / (1 + r) ** 10
    assert reverse_dcf_growth(ev, fcf0, r, gt) == pytest.approx(15.0, abs=0.01)
    assert reverse_dcf_growth(ev, -5, r, gt) is None


def test_ttm_prefers_four_newer_quarters():
    q = pd.DataFrame({"Net Income": [10, 20, 30, 40]},
                     index=["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31"])
    a = pd.DataFrame({"Net Income": [70]}, index=["2025-03-31"])
    assert ttm_net_income(q, a) == (100.0, "TTM to 2026-03-31")
    assert ttm_net_income(q.iloc[:3], a) == (70.0, "FY to 2025-03-31")


def test_peer_medians():
    snaps = [{"symbol": s, "sector": "X", "pe": pe, "pb": 2.0, "roe_pct": 10.0} for s, pe in
             [("A", 10.0), ("B", 20.0), ("C", 30.0)]]
    add_peer_medians(snaps)
    assert snaps[0]["peer_median_pe"] == 25.0 and snaps[0]["n_peers"] == 2


def test_analyze_rejects_snapshot_from_other_time():
    from analyze.analyzer import analyze
    with pytest.raises(ValueError, match="different as_of"):
        analyze(_conn(), None, "ABC", AS_OF, fundamentals={"as_of": "2020-01-01T00:00:00+00:00"})


@pytest.mark.parametrize("headline,flag", [
    ("Fitch Ratings has upgraded the Company's Long-Term Issuer Default Ratings (IDR)", None),
    ("Intimation of resignation of Non-Executive Non-Independent Director", None),
    ("Intimation under Regulation 30 of SEBI (Listing Obligations and Disclosure Requirements) Regulations, 2015 - order", None),
    ("The Board of Directors of ICICI Life Insurance Limited took on record resignation of its CEO", None),
    ("Resignation of Mr. X as Part-time Chairman of the Bank", "kmp_exit"),
    ("SEBI passes order imposing penalty on the Company", "regulator_action"),
    ("GST demand order along with penalty received", "tax_or_penalty_order"),
    ("Delay in payment of interest on NCDs", "default_or_delay"),
    # real Nifty 50 headlines, 2025-26
    ("Intimation under Regulation 30 of SEBI Listing Regulations - RBI Penalty", "regulator_action"),
    ("Receipt of approval from the Reserve Bank of India to HDFC bank Limited for making investment in IndusInd Bank", None),
    ("RBI Approval on Re-appointment of Subrat Mohanty as Executive Director of the Bank", None),
    ("Notice To Shareholders And Creditors In Accordance With NCLT Order Regarding Merger Of Inzpera", None),
    ("Approval Received By MUFG Bank Ltd From The Competition Commission Of India", None),
    ("Please find attached intimation under Regulation 30 of SEBI LODR w.r.t. to order received from Deputy Commissioner, Jaipur", "tax_or_penalty_order"),
    ("InterGlobe Aviation Limited has informed the Exchange regarding resignation of Chief Executive Officer", "kmp_exit"),
])
def test_red_flag_patterns_on_real_headlines(headline, flag):
    conn = _conn()
    db.insert_items(conn, [Item(id="h", symbol="ABC", source="bse", published_at=AS_OF - timedelta(days=3),
                                headline=headline)])
    flags = metrics.red_flags(conn, "ABC", AS_OF)
    if flag is None:
        assert flags == []
    else:
        assert len(flags) == 1 and flags[0].startswith(flag)


def test_usd_reporter_converted_only_when_numbers_confirm():
    conn = _conn()
    # label says USD but numbers are INR (the HCLTECH case): must stay INR
    conn.execute("UPDATE company_info SET financial_currency='USD' WHERE symbol='ABC'")
    idx = pd.bdate_range("2023-01-01", "2026-12-31")
    db.upsert_prices(conn, "INR=X", pd.DataFrame({"open": 88.0, "high": 88.0, "low": 88.0, "close": 88.0,
                                                   "adj_close": 88.0, "volume": 0.0}, index=idx))
    assert snapshot(conn, "ABC", AS_OF)["statements_currency"] == "INR"
    # now make the statements genuinely USD-sized (the INFY case): P/E must come out the same as INR
    inr_pe = snapshot(conn, "ABC", AS_OF)["pe"]
    conn.execute("UPDATE financials SET value=value/88.0 WHERE item NOT IN ('Ordinary Shares Number')")
    s = snapshot(conn, "ABC", AS_OF)
    assert s["statements_currency"].startswith("USD") and s["pe"] == pytest.approx(inr_pe, rel=0.01)
