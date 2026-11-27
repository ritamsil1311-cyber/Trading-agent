"""Offline end-to-end: synthetic market data for every timeframe, mocked Claude, temp root."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tech import data, engine, journal, pipeline, report2
from tests.test_phase2 import FakeClient, daily_bars, verdict

ROOT = Path(__file__).parent.parent


def _intraday(freq: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end="2026-11-26", periods=40)
    idx = []
    for d in days:
        idx += list(pd.date_range(f"{d.date()} 09:15", f"{d.date()} 15:25", freq=freq, tz=data.IST))
    n = len(idx)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999, "close": c,
                         "volume": rng.integers(1e3, 1e4, n).astype(float)}, pd.DatetimeIndex(idx))


def fake_fetch(ticker: str, tf: str) -> pd.DataFrame:
    seed = sum(map(ord, ticker))
    d = daily_bars(2200, seed % 97, start="2018-01-01")
    if tf == "1d":
        return d
    if tf in ("1wk", "1mo"):
        g = d.resample("W" if tf == "1wk" else "MS")
        return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                             "close": g["close"].last(), "volume": g["volume"].sum()}).dropna()
    return _intraday({"1h": "60min", "15m": "15min", "5m": "5min"}[tf], seed)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    for sub in ("prompts", "symbols"):
        shutil.copytree(ROOT / sub, tmp_path / sub)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["derivatives"]["enabled"] = False
    cfg["history"]["pool"] = "self"
    cfg["probability"]["wf_test_points"] = 15
    cfg["probability"]["walk_forward_folds"] = 2
    cfg["ml"]["min_rows"] = 100
    monkeypatch.setattr(data, "fetch", fake_fetch)
    monkeypatch.setattr(engine, "_earnings_event", lambda *a, **k: (None, None))
    return tmp_path, cfg


def test_recommend_end_to_end_offline(setup):
    root, cfg = setup
    fc = FakeClient([json.dumps(verdict())])
    res = pipeline.run("RELIANCE", cfg, root, 500000, use_claude=True, claude_client=fc)
    assert not res.get("fatal")
    text = report2.render(res, cfg)
    for sec in "ABCDEFGHIJKL":
        assert f"## {sec}. " in text, sec
    assert res["claude"]["accepted"] and fc.calls == 1
    # Claude said WAIT: final can never be above WAIT
    assert res["final"][0] in ("WAIT FOR CONFIRMATION", "NO TRADE")
    # every Claude payload number came from Python: payload is pure JSON (serialisable, no NaN)
    json.dumps(res["payload"], allow_nan=False)
    # recorded as paper
    conn = journal.connect(cfg, root)
    row = conn.execute("SELECT * FROM recs").fetchone()
    assert row["mode"] == "paper" and row["instrument"] == "RELIANCE"
    # second run hits the Claude cache (same data => same payload)
    fc2 = FakeClient([])
    res2 = pipeline.run("RELIANCE", cfg, root, 500000, use_claude=True, claude_client=fc2, record=False)
    assert res2["claude"]["cached"] and fc2.calls == 0


def test_existing_analyze_command_still_works(setup, capsys):
    root, cfg = setup
    from tech import report
    ctx = engine.run("RELIANCE", cfg, root, 500000, with_derivs=False, with_backtest=True)
    text = report.render(ctx, cfg)
    for sec in "ABCDEFGH":
        assert f"## {sec}. " in text
