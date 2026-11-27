import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from extract.extractor import (LLMResult, amounts_in_text, blind_text, extract_text,
                               is_order_candidate, name_variants, order_pct, verify)
from extract.schema import Extraction, json_schema
from prices.fundamentals import revenue_as_of
from store import db

SRC = ("Bharat Electronics Limited (BEL) has secured orders worth Rs. 2,210 Crores from the Indian Army "
       "on 15th March 2024. The orders include radars and communication equipment.")

GOOD = {"symbol": "BEL", "event_type": "order_win",
        "numbers": {"order_value_cr": 2210, "revenue_cr": None, "profit_cr": None, "guidance": None,
                    "number_sources": ["Rs. 2,210 Crores"]},
        "sentiment": 1,
        "evidence_quote": "has secured orders worth Rs. 2,210 Crores from the Indian Army"}


class FakeLLM:
    model = "fake-model"
    def __init__(self, outputs):
        self.outputs = list(outputs); self.calls = []
    def complete(self, system, messages, schema):
        self.calls.append(messages)
        return LLMResult(text=self.outputs.pop(0), model="fake-model-2026")


def run(llm, conn=None, **kw):
    conn = conn or db.connect(":memory:")
    args = dict(symbol="BEL", headline="Press Release", category="Company Update", text=SRC,
                prompt_version="t1")
    args.update(kw)
    return extract_text(conn, llm, **args), conn


# ---- schema

def test_schema_accepts_good():
    assert Extraction.model_validate(GOOD).numbers.order_value_cr == 2210


@pytest.mark.parametrize("patch", [{"sentiment": 3}, {"event_type": "merger"}, {"extra": 1}])
def test_schema_rejects_bad(patch):
    with pytest.raises(ValidationError):
        Extraction.model_validate({**GOOD, **patch})


def test_json_schema_is_strict():
    s = json_schema()
    assert s["additionalProperties"] is False
    assert set(s["required"]) == set(s["properties"])
    assert s["properties"]["numbers"]["additionalProperties"] is False


# ---- extractor

def test_extract_ok_no_flags_and_model_version_recorded():
    res, _ = run(FakeLLM([json.dumps(GOOD)]))
    assert res.flags == []
    assert res.model == "fake-model-2026"


def test_retry_once_on_invalid_json_then_succeeds():
    llm = FakeLLM(["{not json", json.dumps(GOOD)])
    res, _ = run(llm)
    assert len(llm.calls) == 2 and "needed_retry" in res.flags
    assert llm.calls[1][-1]["role"] == "user" and "failed validation" in llm.calls[1][-1]["content"]


def test_second_failure_raises():
    with pytest.raises(Exception):
        run(FakeLLM(["{bad", json.dumps({**GOOD, "sentiment": 9})]))


def test_cache_prevents_second_call():
    llm = FakeLLM([json.dumps(GOOD)])
    _, conn = run(llm)
    res2, _ = run(llm, conn=conn)
    assert res2.cached and len(llm.calls) == 1


def test_hallucinated_number_is_flagged():
    bad = json.loads(json.dumps(GOOD))
    bad["numbers"]["order_value_cr"] = 3000
    bad["numbers"]["number_sources"] = ["Rs 3,000 crore"]
    res, _ = run(FakeLLM([json.dumps(bad)]))
    assert any(f.startswith("number_not_in_source:order_value_cr") for f in res.flags)
    assert any(f.startswith("number_source_not_verbatim") for f in res.flags)


def test_non_verbatim_evidence_flagged():
    res, _ = run(FakeLLM([json.dumps({**GOOD, "evidence_quote": "BEL won a big army deal"})]))
    assert "evidence_not_verbatim" in res.flags


def test_unit_conversion_lakh_and_million():
    vals = amounts_in_text("order of Rs 45,000 lakhs and USD 12 million")
    assert 450.0 in vals and any(abs(v - 1.2) < 1e-9 for v in vals)


def test_blind_mode_strips_names_and_dates():
    llm = FakeLLM([json.dumps({**GOOD, "symbol": "[COMPANY]",
                               "evidence_quote": "has secured orders worth Rs. 2,210 Crores from the Indian Army"})])
    res, _ = run(llm, blind=True, names=name_variants("Bharat Electronics Ltd", "BEL"))
    sent = llm.calls[0][0]["content"]
    assert "Bharat" not in sent and "BEL" not in sent
    assert "March" not in sent and "2024" not in sent
    assert "[COMPANY]" in sent and "[DATE]" in sent
    assert "2,210" in sent                     # amounts survive
    assert res.extraction.symbol == "BEL"      # restored after the call


def test_blind_text_examples():
    out = blind_text("Larsen & Toubro Limited: Q3 FY24 on 30/01/2024 and Jan 30, 2024.",
                     ["Larsen & Toubro", "LT"])
    assert "Larsen" not in out and "2024" not in out and "FY24" not in out


# ---- order % of revenue + point-in-time revenue

def test_order_pct_and_revenue_is_point_in_time():
    conn = db.connect(":memory:")
    conn.execute("INSERT INTO fundamentals VALUES ('BEL','2024-03-31','2024-05-30',19905.0)")
    conn.execute("INSERT INTO fundamentals VALUES ('BEL','2025-03-31','2025-05-30',23117.0)")
    t_before = datetime(2025, 5, 1, tzinfo=timezone.utc)
    t_after = datetime(2025, 6, 1, tzinfo=timezone.utc)
    assert revenue_as_of(conn, "BEL", t_before) == 19905.0     # FY25 not yet published
    assert revenue_as_of(conn, "BEL", t_after) == 23117.0
    ext = Extraction.model_validate(GOOD)
    assert order_pct(ext, 19905.0) == pytest.approx(11.1, abs=0.01)
    assert order_pct(ext, None) is None


def test_order_candidate_filter():
    assert is_order_candidate("Company Update / Award of Order / Receipt of Order", "x", "")
    assert is_order_candidate("Company Update / Press Release / Media Release", "Press release", SRC)
    assert not is_order_candidate("Others / Reg. 39 (3)", "Loss of share certificate", "")
