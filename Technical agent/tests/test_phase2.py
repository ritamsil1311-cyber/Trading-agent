import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from tech import (claude_engine, data, features as feat, journal, ml, optimizer, outcomes, probability,
                  similarity as sim)

ROOT = Path(__file__).parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def daily_bars(n=1600, seed=0, drift=0.0004, start="2019-01-01"):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.016, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.012, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.012, n))
    idx = pd.bdate_range(start, periods=n, tz=data.IST)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": rng.integers(1e5, 1e6, n).astype(float)}, idx)


# ---------------- features / outcomes ----------------

def test_features_are_point_in_time():
    df = daily_bars(900)
    full = feat.build(df, None, CFG)
    t = 700
    part = feat.build(df.iloc[: t + 1], None, CFG)
    a, b = full.loc[df.index[t], feat.FEATURES], part.iloc[-1][feat.FEATURES]
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, atol=1e-9)


def _bars(rows):
    idx = pd.bdate_range("2026-01-01", periods=len(rows), tz=data.IST)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def test_first_touch_targets_and_r():
    df = _bars([(100, 100, 100, 100), (100, 101.5, 99.5, 101), (101, 102.2, 100.5, 102), (102, 102, 101, 101.5)])
    atr = np.ones(len(df))
    o = outcomes.first_touch(df, np.array([0]), 1, 1.0, [1, 2, 3], 3, atr)
    r = o.iloc[0]
    assert r.t1 and r.t2 and not r.t3 and not r.stop_first
    assert r.bars_t1 == 1 and r.bars_t2 == 2
    assert r.r == pytest.approx(2.0)


def test_first_touch_same_bar_counts_stop_first():
    df = _bars([(100, 100, 100, 100), (100, 101.5, 98.5, 100), (100, 100, 100, 100), (100, 100, 100, 100)])
    o = outcomes.first_touch(df, np.array([0]), 1, 1.0, [1, 2, 3], 3, np.ones(len(df)))
    assert o.iloc[0].stop_first and not o.iloc[0].t1
    assert o.iloc[0].r == pytest.approx(-1.0)


def test_first_touch_unresolved_near_end():
    df = _bars([(100, 100, 100, 100)] * 5)
    o = outcomes.first_touch(df, np.array([3]), 1, 1.0, [1, 2, 3], 3, np.ones(5))
    assert not o.iloc[0].resolved


def test_label_fixed_tail_is_nan():
    df = daily_bars(100)
    y = outcomes.label_fixed(df, np.ones(100), 2, 1, 10, np.full(100, 1.0))
    assert np.isnan(y[-10:]).all() and not np.isnan(y[:-10]).any()


# ---------------- probability ----------------

def test_wilson_interval():
    lo, hi = probability.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


def test_summary_suppresses_small_samples():
    o = pd.DataFrame({"t1": [1, 0] * 5, "t2": [0] * 10, "t3": [0] * 10, "stop_first": [0, 1] * 5,
                      "bars_t1": [1.0] * 10, "bars_t2": [np.nan] * 10, "bars_t3": [np.nan] * 10,
                      "mfe_r": [1.0] * 10, "mae_r": [1.0] * 10, "r": [0.1] * 10, "ticker": ["A"] * 10,
                      "date": pd.date_range("2020-01-01", periods=10)})
    s = probability.summarise(o, CFG)
    assert s["n"] == 10 and not s["sufficient"] and s["p_t1"] is None and s["exp_r"] is None


# ---------------- similarity ----------------

def test_analogs_respect_cutoff_and_spacing():
    bars = {"A.NS": daily_bars(1200, 1), "B.NS": daily_bars(1200, 2)}
    pool = sim.build_pool(bars, None, CFG)
    table = pool.table()
    q = pool.feats["A.NS"].iloc[-1]
    cutoff = pool.feats["A.NS"].index[-300]
    an = sim.find(table, q, pool.feats["A.NS"].index[-1], 1, CFG, k=40, cutoff_bars_date=cutoff)
    assert len(an) > 0 and (an["date"] <= cutoff).all()
    for t, g in an.groupby("ticker"):
        p = np.sort(g["pos"].to_numpy())
        assert (np.diff(p) >= CFG["similarity"]["min_spacing_bars"]).all()


# ---------------- ML ----------------

def test_ml_split_is_time_ordered_with_embargo():
    dates = pd.bdate_range("2018-01-01", periods=1000)
    d = pd.DataFrame({"date": np.repeat(dates, 2), "y": 0})
    tr, va, te = ml.split(d, CFG, 10)
    assert tr["date"].max() < va["date"].min() < te["date"].min()
    gap1 = len(pd.bdate_range(tr["date"].max(), va["date"].min())) - 1
    gap2 = len(pd.bdate_range(va["date"].max(), te["date"].min())) - 1
    assert gap1 >= 10 and gap2 >= 10


def test_ml_on_pure_noise_falls_back_to_baseline_or_fails_test():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2015-01-01", periods=2000)
    d = pd.DataFrame({c: rng.normal(size=2000) for c in ml.X_COLS})
    d["date"], d["y"] = dates, (rng.random(2000) < 0.3).astype(float)
    r = ml.train_eval(d, CFG, 10)
    assert "error" not in r
    assert r["selected"] == "baseline" or not r["holds_on_test"]


# ---------------- Claude validation ----------------

PAYLOAD = {"instrument": "TEST", "current_price": 1396.2, "historical": {"bull": {"p_t1": 0.32, "n": 80}},
           "proposals": {"bull": {"stop": 1355.74}}}


def verdict(**over):
    s = {"assessment": "Weak.", "key_evidence": ["trend up"], "failure_modes": ["stop is close"]}
    v = {"decision": "WAIT", "side_considered": "bull", "confidence": "low", "summary": "Evidence is mixed.",
         "scenarios": {"bullish": s, "bearish": s, "neutral": s}, "conflicting_evidence": ["RSI is high"],
         "weak_hypotheses_challenged": [], "why_setup_may_fail": ["history is negative"],
         "historical_evidence_assessment": {"supports_trade": "no", "explanation": "Expected R is negative."},
         "missing_information": ["order flow"], "evidence": [{"claim": "T1 rate", "payload_fields": ["historical.bull.p_t1"]}],
         "agrees_with_python_decision": True, "disagreement_reason": ""}
    v.update(over)
    return v


def test_validate_accepts_clean_and_percent_of_payload_numbers():
    v = verdict(summary="T1 hit 32% of 80 analogs; stop 1355.74 is below price 1396.2.")
    res, problems = claude_engine.validate(json.dumps(v), PAYLOAD)
    assert res and not problems


def test_validate_rejects_invented_numbers():
    v = verdict(summary="Price could reach 1500 soon with 71% probability.")
    res, problems = claude_engine.validate(json.dumps(v), PAYLOAD)
    assert problems and "1500" in problems[0] and "71%" in problems[0]


def test_validate_rejects_bad_schema():
    v = verdict(decision="STRONG BUY")
    res, problems = claude_engine.validate(json.dumps(v), PAYLOAD)
    assert res is None and problems[0].startswith("schema")


def test_schema_is_strict():
    s = claude_engine._schema()
    assert s["additionalProperties"] is False and "decision" in s["required"]
    assert s["properties"]["scenarios"]["properties"]["bullish"]["additionalProperties"] is False


class FakeClient:
    def __init__(self, texts):
        self.texts, self.calls = list(texts), 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        assert kw["model"] == CFG["claude"]["model"]
        assert kw["output_config"]["format"]["type"] == "json_schema"
        assert "temperature" not in kw and "budget_tokens" not in json.dumps(kw.get("thinking", {}))
        self.calls += 1
        t = self.texts.pop(0)
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=1000, output_tokens=500, cache_read_input_tokens=0,
                                                     cache_creation_input_tokens=0),
                               model=kw["model"], stop_reason="end_turn", content=[SimpleNamespace(type="text", text=t)])


def _tmp_root(tmp_path):
    (tmp_path / "prompts").mkdir()
    shutil.copy(ROOT / "prompts" / "role.md", tmp_path / "prompts" / "role.md")
    return tmp_path


def test_assess_caches_and_retries_once(tmp_path):
    root = _tmp_root(tmp_path)
    bad = json.dumps(verdict(summary="Target 1777 likely."))
    good = json.dumps(verdict())
    fc = FakeClient([bad, good])
    out = claude_engine.assess(PAYLOAD, CFG, root, client=fc)
    assert out["accepted"] and fc.calls == 2 and out["attempts"] == 2
    fc2 = FakeClient([])
    again = claude_engine.assess(PAYLOAD, CFG, root, client=fc2)
    assert again["cached"] and fc2.calls == 0


def test_assess_rejects_after_two_failures(tmp_path):
    root = _tmp_root(tmp_path)
    bad = json.dumps(verdict(summary="Target 1777 likely."))
    out = claude_engine.assess(PAYLOAD, CFG, root, client=FakeClient([bad, bad]))
    assert not out["accepted"] and out["problems"]


# ---------------- decision rules ----------------

def test_claude_can_only_downgrade():
    acc = lambda d: {"accepted": True, "result": {"decision": d}}
    assert optimizer.combine("WAIT FOR CONFIRMATION", "bull", acc("BUY"))[0] == "WAIT FOR CONFIRMATION"
    assert optimizer.combine("BUY", "bull", acc("WAIT"))[0] == "WAIT FOR CONFIRMATION"
    assert optimizer.combine("BUY", "bull", acc("SELL"))[0] == "WAIT FOR CONFIRMATION"
    assert optimizer.combine("STRONG BUY", "bull", acc("BUY"))[0] == "BUY"
    assert optimizer.combine("BUY", "bull", {"accepted": False})[0] == "BUY"


def test_negative_expected_value_blocks_trade():
    ctx = {"decision": ("BUY", ["best side: bull at 80/100"])}
    opt = {"side": "bull", "qualified": False, "reasons": ["historical expected R -0.10 after costs is not positive"],
           "ml_note": None, "exp_r": -0.1}
    assert optimizer.python_decision(ctx, opt, {"validated": True})[0] == "NO TRADE"


def test_unvalidated_history_caps_at_wait():
    ctx = {"decision": ("BUY", ["best side: bull at 80/100"])}
    opt = {"side": "bull", "qualified": True, "reasons": [], "ml_note": None, "exp_r": 0.3}
    assert optimizer.python_decision(ctx, opt, {"validated": False})[0] == "WAIT FOR CONFIRMATION"
    assert optimizer.python_decision(ctx, opt, {"validated": True})[0] == "BUY"


# ---------------- journal ----------------

def _rec_row(conn, as_of, entry=100.0, stop=99.0, t=(101.0, 102.0, 103.0)):
    conn.execute("""INSERT INTO recs (created_at, as_of, instrument, yf, side, decision, actionable, entry, stop, t1, t2, t3,
                    p_t1, qty, segment, mode) VALUES ('2026-01-01T10:00', ?, 'X', 'X.NS', 'bull', 'BUY', 1, ?, ?, ?, ?, ?, 0.4, 10,
                    'equity_delivery', 'paper')""", (as_of, entry, stop, *t))
    conn.commit()


def test_journal_update_scores_outcomes(tmp_path):
    cfg = json.loads(json.dumps(CFG))
    cfg["journal"]["db"] = "j.db"
    cfg["history"]["cache_dir"] = "cache"
    conn = journal.connect(cfg, tmp_path)
    _rec_row(conn, "2026-01-01")
    rows = [(100, 100.2, 99.8, 100)] + [(100, 101.2, 99.6, 101), (101, 102.3, 100.8, 102)] + [(102, 102.5, 101.5, 102)] * 25
    bars = _bars(rows)
    res = journal.update(conn, cfg, tmp_path, fetch=lambda t, tf: bars)
    r = conn.execute("SELECT * FROM recs").fetchone()
    from tech import quant
    cost_r = quant.round_trip_pct(100.0, 10, "equity_delivery", cfg) / 100 * 100.0 / 1.0
    assert res["closed"] == 1 and r["outcome"] == "t2" and r["hit_t1"] == 1
    assert r["realized_r"] == pytest.approx(2.0 - cost_r, abs=1e-6)        # 2R gross, net of round-trip costs
    rep = journal.report(conn, "weekly")
    assert rep["overall_all"]["n"] == 1 and rep["overall_all"]["win_rate"] == 100


def test_journal_expires_unfilled(tmp_path):
    cfg = json.loads(json.dumps(CFG))
    cfg["journal"]["db"] = "j.db"
    cfg["history"]["cache_dir"] = "cache"
    conn = journal.connect(cfg, tmp_path)
    _rec_row(conn, "2026-01-01", entry=90.0, stop=89.0, t=(91, 92, 93))
    bars = _bars([(100, 100.5, 99.5, 100)] * 10)
    journal.update(conn, cfg, tmp_path, fetch=lambda t, tf: bars)
    assert conn.execute("SELECT status FROM recs").fetchone()["status"] == "expired"


def test_paper_mode_enforced():
    from tech import pipeline
    cfg = json.loads(json.dumps(CFG))
    cfg["mode"] = "live"
    with pytest.raises(RuntimeError):
        pipeline.run("X", cfg, ROOT, 100000)
