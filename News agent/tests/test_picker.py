import json

import pytest

from analyze.picker import Shortlist, pick, validate
from extract.extractor import LLMResult


def _a(sym):
    return {"symbol": sym, "lean": "neutral", "confidence": "low", "possibly_priced_in": False,
            "price_context": {"ret_5d_pct": 1.0, "ret_20d_pct": 2.0, "vol_5d_vs_20d": 1.0}, "n_items": 3,
            "bullish_factors": ["b"], "bearish_factors": ["x"], "unknowns": []}


def _sl(syms):
    return {"market_context": "m", "overall_note": "n", "picks": [
        {"rank": i + 1, "symbol": s, "thesis": "t", "catalysts": [], "risks": [], "possibly_priced_in": False,
         "conviction": "low", "evidence_strength": "weak"} for i, s in enumerate(syms)]}


class Seq:
    model = "seq"
    def __init__(self, outs):
        self.outs, self.calls = list(outs), 0
    def complete(self, system, messages, schema):
        self.calls += 1
        return LLMResult(json.dumps(self.outs.pop(0)), "seq-1")


U = [_a(s) for s in "ABCDEFG"]


@pytest.mark.parametrize("syms,msg", [(list("ABCD"), "expected 5"), (list("AABCD"), "duplicate"),
                                      (list("ABCDZ"), "not in the analysed universe")])
def test_validate_rejects(syms, msg):
    with pytest.raises(ValueError, match=msg):
        validate(Shortlist.model_validate(_sl(syms)), set("ABCDEFG"))


def test_pick_retries_once_on_hallucinated_symbol():
    llm = Seq([_sl(list("ABCDZ")), _sl(list("EDCBA"))])
    sl, model = pick(llm, U, "now")
    assert llm.calls == 2 and [p.symbol for p in sl.picks] == list("EDCBA") and model == "seq-1"
