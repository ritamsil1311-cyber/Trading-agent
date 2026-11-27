from types import SimpleNamespace

import pytest

from extract import extractor
from extract.extractor import GeminiLLM, make_llm


class Overloaded(Exception):
    code = 503


class FakeModels:
    def __init__(self, script):
        self.script, self.calls = list(script), []
    def generate_content(self, model, contents, config):
        self.calls.append(model)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return SimpleNamespace(text=step, model_version=model, prompt_feedback=None)


def _gemini(script, models=("big", "lite"), retries=1):
    g = GeminiLLM.__new__(GeminiLLM)
    g.client = SimpleNamespace(models=FakeModels(script))
    g.models, g.model, g.retries = list(models), "gemini:" + models[0], retries
    return g


def test_gemini_retries_then_falls_back_and_reports_model(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    g = _gemini([Overloaded(), Overloaded(), '{"ok": 1}'])
    res = g.complete("sys", [{"role": "user", "content": "hi"}], {"type": "object"})
    assert g.client.models.calls == ["big", "big", "lite"]
    assert res.model == "lite" and res.text == '{"ok": 1}'


def test_gemini_all_fail_raises(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    g = _gemini([Overloaded()] * 4)
    with pytest.raises(RuntimeError, match="all Gemini models failed"):
        g.complete("sys", [{"role": "user", "content": "hi"}], {})


def test_make_llm_rejects_unknown_provider():
    with pytest.raises(ValueError):
        make_llm({"provider": "nope"})


def test_openai_no_credits_becomes_quota_exhausted():
    import httpx
    import openai
    from extract.extractor import LLMQuotaExhausted, OpenAILLM
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(429, request=req, json={"error": {"code": "insufficient_quota",
                                                            "message": "You have no credits remaining."}})
    o = OpenAILLM.__new__(OpenAILLM)
    def boom(*a, **k):
        raise openai.RateLimitError("You have no credits remaining.", response=resp, body=None)
    o._complete = boom
    with pytest.raises(LLMQuotaExhausted):
        o.complete("s", [], {})
