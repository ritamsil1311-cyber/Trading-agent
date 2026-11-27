"""Stop-loss on nifty-options paper orders: the bid at/below SL closes an OPEN order; above SL it stays open."""
from datetime import datetime
from pathlib import Path

import yaml

from tech import nifty_options as N

ROOT = Path(__file__).resolve().parents[1]


def _setup(tmp_path, monkeypatch, bid, spot=25900.0):
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["journal"]["db"] = str(tmp_path / "j.db")
    c = N.connect(cfg, tmp_path)
    c.execute("""INSERT INTO paper_orders (created_at, symbol, option_type, strike, expiry, lots, lot_size, quantity,
                 limit_price, u_stop, u_t1, time_stop, status, fill_price, stop_premium)
                 VALUES ('2026-11-27T08:45:00+05:30','NIFTY','CE',25900,'2026-12-08',1,65,65,325.6,25563,26284,
                 '2026-12-04T15:15:00+05:30','OPEN',325.6,195.36)""")
    c.commit(); c.close()
    chain = {"spot": spot, "strikes": {25900.0: {"CE": {"bid": bid, "ask": bid + 1}}}}
    monkeypatch.setattr(N.O, "fetch_chain", lambda *a, **k: chain)
    monkeypatch.setattr(N.D, "market_status", lambda now, cfg: "open")
    monkeypatch.setattr(N, "_nse", lambda cfg: None)
    return cfg


def test_stop_loss_closes(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch, bid=190.0)
    out = N.status(cfg, tmp_path)
    assert out[0]["status"] == "CLOSED" and "stop-loss" in out[0]["note"]
    row = N.connect(cfg, tmp_path).execute("SELECT exit_price, exit_reason, pnl_inr FROM paper_orders").fetchone()
    assert row["exit_price"] == 190.0 and row["exit_reason"].startswith("stop-loss")
    assert row["pnl_inr"] == round((190.0 - 325.6) * 65, 2)


def test_above_stop_stays_open(tmp_path, monkeypatch):
    cfg = _setup(tmp_path, monkeypatch, bid=250.0)
    assert N.status(cfg, tmp_path)[0]["status"] == "OPEN"


def test_sl_is_first_hit_of_estimate_and_cap():
    entry, est, pct = 325.6, 183.64, 40
    assert round(max(est, entry * (1 - pct / 100)), 2) == 195.36     # cap is tighter here


def test_gap_down_fill_rebases_stop(tmp_path, monkeypatch):
    """27 Nov 2026 bug: limit 325.6 filled at 256.85 after a gap; the old SL 293.04 sat above the fill and
    closed the order at once. The SL must be re-based 10% below the actual fill and the order stay OPEN."""
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["journal"]["db"] = str(tmp_path / "j.db")
    cfg["options"]["paper_stop_max_loss_pct"] = 10
    c = N.connect(cfg, tmp_path)
    c.execute("""INSERT INTO paper_orders (created_at, symbol, option_type, strike, expiry, lots, lot_size, quantity,
                 limit_price, u_stop, u_t1, time_stop, status, stop_premium, prem_stop_est)
                 VALUES ('2026-11-27T08:45:00+05:30','NIFTY','CE',25900,'2026-12-08',1,65,65,325.6,25563,26284,
                 '2026-12-04T15:15:00+05:30','PENDING',293.04,183.64)""")
    c.commit(); c.close()
    chain = {"spot": 25813.15, "strikes": {25900.0: {"CE": {"bid": 256.1, "ask": 256.85}}}}
    monkeypatch.setattr(N.O, "fetch_chain", lambda *a, **k: chain)
    monkeypatch.setattr(N.D, "market_status", lambda now, cfg: "open")
    monkeypatch.setattr(N, "_nse", lambda cfg: None)
    out = N.status(cfg, tmp_path)
    assert out[0]["status"] == "OPEN"
    row = N.connect(cfg, tmp_path).execute("SELECT fill_price, stop_premium FROM paper_orders").fetchone()
    assert row["fill_price"] == 256.85 and row["stop_premium"] == round(256.85 * 0.9, 2)


def _row(cfg, tmp_path, status, time_stop="2026-12-04T15:15:00+05:30", **extra):
    c = N.connect(cfg, tmp_path)
    cols = dict(created_at="2026-11-27T08:45:00+05:30", symbol="NIFTY", option_type="CE", strike=25900,
                expiry="2026-12-08", lots=1, lot_size=65, quantity=65, limit_price=325.6, u_stop=25563,
                u_t1=26284, time_stop=time_stop, status=status, stop_premium=293.04, prem_stop_est=183.64,
                confidence=1, verdict="SKIP" if status == "SKIPPED" else "PLACE", **extra)
    c.execute(f"INSERT INTO paper_orders ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", tuple(cols.values()))
    c.commit(); c.close()


def _env(tmp_path, monkeypatch, bid, ask, spot=25850.0, now=None):
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["journal"]["db"] = str(tmp_path / "j.db")
    cfg["options"]["paper_stop_max_loss_pct"] = 10
    chain = {"spot": spot, "strikes": {25900.0: {"CE": {"bid": bid, "ask": ask}}}}
    monkeypatch.setattr(N.O, "fetch_chain", lambda *a, **k: chain)
    monkeypatch.setattr(N.D, "market_status", lambda now, cfg: "open")
    monkeypatch.setattr(N, "_nse", lambda cfg: None)
    return cfg


def test_shadow_skip_fills_then_stops_out_without_touching_real_columns(tmp_path, monkeypatch):
    cfg = _env(tmp_path, monkeypatch, bid=300.0, ask=301.0)
    _row(cfg, tmp_path, "SKIPPED")
    out = N.status(cfg, tmp_path)
    assert out[0]["shadow"] and out[0]["status"] == "SKIPPED, shadow OPEN" and out[0]["note"].startswith("[shadow]")
    r = N.connect(cfg, tmp_path).execute("SELECT * FROM paper_orders").fetchone()
    assert r["status"] == "SKIPPED" and r["fill_price"] is None and r["pnl_inr"] is None      # real untouched
    assert r["shadow_fill_price"] == 301.0 and r["shadow_stop"] == round(301.0 * 0.9, 2)
    cfg = _env(tmp_path, monkeypatch, bid=260.0, ask=261.0)                                  # falls below SL
    N.status(cfg, tmp_path)
    r = N.connect(cfg, tmp_path).execute("SELECT * FROM paper_orders").fetchone()
    assert r["shadow_status"] == "CLOSED" and r["shadow_exit_reason"].startswith("stop-loss")
    assert r["shadow_pnl"] == round((260.0 - 301.0) * 65, 2)
    v = N.review(cfg, tmp_path)
    assert v["closed"][0]["kind"] == "shadow" and v["buckets"]["1-2"]["n"] == 1
    assert N.status(cfg, tmp_path) == []                                                     # nothing left to track


def test_unfilled_order_expires_at_time_stop(tmp_path, monkeypatch):
    cfg = _env(tmp_path, monkeypatch, bid=400.0, ask=401.0)                                  # ask above limit
    _row(cfg, tmp_path, "PENDING", time_stop="2026-01-01T15:15:00+05:30")                    # already past
    out = N.status(cfg, tmp_path)
    assert out[0]["status"] == "EXPIRED"
    r = N.connect(cfg, tmp_path).execute("SELECT status, exit_reason FROM paper_orders").fetchone()
    assert r["status"] == "EXPIRED" and "not filled" in r["exit_reason"]
