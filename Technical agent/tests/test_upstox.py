"""Upstox read-only adapter: unit conversion to the NSE chain format, and fallback. No network."""
import pandas as pd

from tech import data as D, options as O, upstox as U

ROW = {"expiry": "2026-12-08", "strike_price": 25400.0, "underlying_spot_price": 25648.5,
       "call_options": {"instrument_key": "NSE_FO|42730",
                        "market_data": {"ltp": 355.0, "volume": 9404720, "oi": 510965.0, "bid_price": 352.9, "bid_qty": 780,
                                        "ask_price": 355.85, "ask_qty": 130, "prev_oi": 376610.0},
                        "option_greeks": {"iv": 15.4, "delta": 0.7288}},
       "put_options": {"instrument_key": "NSE_FO|42732",
                       "market_data": {"ltp": 65.9, "volume": 0, "oi": 4921995.0, "bid_price": 0, "bid_qty": 0,
                                       "ask_price": 65.75, "ask_qty": 1235, "prev_oi": 3264040.0},
                       "option_greeks": {"iv": 14.16}}}


def test_rows_convert_shares_to_contracts_and_nse_keys():
    (r,) = U.to_nse_rows([ROW], 65)
    assert r["expiryDate"] == "08-Dec-2026" and r["strikePrice"] == 25400.0
    ce = r["CE"]
    assert ce["openInterest"] == 510965 / 65 and ce["changeinOpenInterest"] == (510965 - 376610) / 65
    assert ce["totalTradedVolume"] == 9404720 / 65 and ce["impliedVolatility"] == 15.4
    ch = O.from_rows("NIFTY", [r], 25648.5, "08-Dec-2026", "03-Dec-2026 15:30:00", ["08-Dec-2026"])
    leg = ch["strikes"][25400.0]
    assert leg["CE"]["bid"] == 352.9 and leg["CE"]["oi"] == 7861
    assert leg["PE"]["bid"] is None                      # zero bid stays n/a, never LTP
    assert ch["timestamp"].startswith("2026-12-03T15:30")


def test_fetch_chain_falls_back_to_nse_when_upstox_unavailable(monkeypatch):
    monkeypatch.setattr(U, "use", lambda feature: False)
    monkeypatch.setattr(U, "chain", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call Upstox")))

    class FakeNSE:
        def get(self, path, params=None):
            if "contract-info" in path:
                return {"expiryDates": ["08-Dec-2026"]}
            return {"records": {"data": [{"strikePrice": 25400, "expiryDate": "08-Dec-2026",
                                          "CE": {"buyPrice1": 1, "sellPrice1": 2, "openInterest": 5}, "PE": None}],
                                "underlyingValue": 25648.5, "timestamp": "03-Dec-2026 15:30:00"}}
    ch = O.fetch_chain(FakeNSE(), "NIFTY", True)
    assert ch["source"] == "nse" and ch["strikes"][25400.0]["CE"]["ask"] == 2


def test_fetch_chain_uses_upstox_when_available(monkeypatch):
    monkeypatch.setattr(U, "use", lambda feature: True)
    monkeypatch.setattr(U, "chain", lambda symbol, expiry=None: {"symbol": symbol, "source": "upstox", "strikes": {}})
    assert O.fetch_chain(None, "NIFTY", True)["source"] == "upstox"


def test_intraday_bars_fall_back_to_yfinance_on_empty(monkeypatch):
    monkeypatch.setattr(U, "use", lambda feature: True)
    monkeypatch.setattr(U, "candles", lambda t, tf: None)
    called = {}

    class T:
        def __init__(self, t):
            called["t"] = t

        def history(self, **k):
            return pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [0]},
                                index=pd.DatetimeIndex(["2026-12-03 09:15"]))
    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", T)
    df = D.fetch("^NSEI", "15m")
    assert called["t"] == "^NSEI" and df.attrs["source"] == "yfinance" and len(df) == 1


def test_status_reports_expired_token(monkeypatch):
    import base64
    import json
    body = base64.urlsafe_b64encode(json.dumps({"exp": 1000}).encode()).decode().rstrip("=")
    monkeypatch.setattr(U, "_token", f"x.{body}.y")
    monkeypatch.setattr(U, "_cfg", {"enabled": True})
    ok, why = U.status()
    assert not ok and "expired" in why
