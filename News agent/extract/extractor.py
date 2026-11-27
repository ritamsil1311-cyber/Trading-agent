"""Extraction agent: announcement text -> validated Extraction + verification flags."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from pydantic import ValidationError

from extract import prompts
from extract.schema import EventType, Extraction, json_schema
from store import db

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- LLM wrapper

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMRefusal(RuntimeError):
    pass


class LLMQuotaExhausted(RuntimeError):
    """Account has no credits/quota left. Not retryable: callers should stop the whole run."""


@dataclass
class LLMResult:
    text: str
    model: str


class LLM(Protocol):
    model: str
    def complete(self, system: str, messages: list[dict[str, Any]], schema: dict) -> LLMResult: ...


class AnthropicLLM:
    """Thin wrapper over the official SDK. JSON output is constrained with output_config.format."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        import os
        import anthropic
        key = os.environ.get("CLAUDE_API_KEY")   # the user's own key from .env; never another ambient credential
        if not key:
            raise RuntimeError("CLAUDE_API_KEY is not set in .env (News agent/.env or Trader/.env)")
        self.client = anthropic.Anthropic(api_key=key)
        self.model: str = cfg["model"]
        self.max_tokens: int = cfg["max_tokens"]
        self.effort: str = cfg["effort"]
        self.fallback: bool = bool(cfg.get("server_side_fallback", True))

    def complete(self, system: str, messages: list[dict[str, Any]], schema: dict) -> LLMResult:
        kwargs: dict[str, Any] = dict(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        if self.fallback:
            resp = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise LLMRefusal(str(getattr(resp, "stop_details", None)))
        if resp.stop_reason == "max_tokens":
            raise ValueError("response truncated at max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return LLMResult(text=text, model=resp.model)


class OpenAILLM:
    """OpenAI chat-completions with strict json_schema output. Reads OPENAI_API_KEY from the env."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        from openai import OpenAI
        self.client = OpenAI()
        self.model: str = cfg["openai_model"]

    def complete(self, system: str, messages: list[dict[str, Any]], schema: dict) -> LLMResult:
        import openai
        try:
            return self._complete(system, messages, schema)
        except openai.RateLimitError as e:
            # Observed 2026-11-26: HTTP 429 "You have no credits remaining" (code insufficient_quota).
            body = str(e).lower()
            if "insufficient_quota" in body or "no credits" in body or "exceeded your current quota" in body:
                raise LLMQuotaExhausted(f"OpenAI account has no credits left: {str(e)[:160]}") from e
            raise

    def _complete(self, system: str, messages: list[dict[str, Any]], schema: dict) -> LLMResult:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, *messages],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "output", "schema": schema, "strict": True}},
        )
        ch = r.choices[0]
        if getattr(ch.message, "refusal", None):
            raise LLMRefusal(ch.message.refusal)
        if ch.finish_reason == "length":
            raise ValueError("response truncated (finish_reason=length)")
        return LLMResult(text=ch.message.content or "", model=r.model)


class GeminiLLM:
    """Google Gemini via google-genai with JSON-schema output. Reads GEMINI_API_KEY from the env.

    Tries each model in `gemini_models` in order; a 503/429 (observed: "high demand") is retried
    with backoff before moving to the next model. LLMResult.model is the model that answered.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        import os

        from google import genai
        from google.genai import types
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=int(cfg.get("gemini_timeout_s", 90)) * 1000))
        self.models: list[str] = list(cfg["gemini_models"])
        self.model = "gemini:" + self.models[0]          # cache namespace
        self.retries: int = int(cfg.get("gemini_retries", 2))

    def complete(self, system: str, messages: list[dict[str, Any]], schema: dict) -> LLMResult:
        import time as _time

        from google.genai import errors, types
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in messages]
        conf = types.GenerateContentConfig(system_instruction=system,
                                           response_mime_type="application/json",
                                           response_json_schema=schema)
        last: Exception | None = None
        for model in self.models:
            for attempt in range(self.retries + 1):
                try:
                    r = self.client.models.generate_content(model=model, contents=contents, config=conf)
                except (errors.APIError, Exception) as e:   # includes client timeouts
                    last = e
                    if getattr(e, "code", None) in (429, 500, 503) and attempt < self.retries:
                        _time.sleep(4 * 2 ** attempt)
                        continue
                    log.warning("gemini %s failed (%s); trying next model", model, str(e)[:100])
                    break
                fb = getattr(r, "prompt_feedback", None)
                if fb is not None and getattr(fb, "block_reason", None):
                    raise LLMRefusal(str(fb.block_reason))
                return LLMResult(text=r.text or "", model=getattr(r, "model_version", None) or model)
        raise RuntimeError(f"all Gemini models failed: {self.models}") from last


def make_llm(cfg: dict[str, Any]) -> LLM:
    """cfg is the `llm` section of config.yaml; `provider` selects anthropic | openai | gemini."""
    provider = cfg.get("provider", "anthropic")
    if provider == "gemini":
        return GeminiLLM(cfg)
    if provider == "openai":
        return OpenAILLM(cfg)
    if provider == "anthropic":
        return AnthropicLLM(cfg)
    raise ValueError(f"unknown llm.provider {provider!r}")


# ---------------------------------------------------------------- blind mode

_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_PATTERNS = [
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?[\s\-./,]*{_MONTHS}[\s\-./,]*\d{{2,4}}\b",
    rf"\b{_MONTHS}[\s\-./]*\d{{1,2}}(?:st|nd|rd|th)?,?[\s\-./]*\d{{2,4}}\b",
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
    r"\b\d{4}-\d{2}-\d{2}\b",
    rf"\b{_MONTHS}[\s,]+\d{{4}}\b",
    r"\b(?:FY|Q[1-4]\s*FY)\s*'?\d{2,4}(?:\s*-\s*\d{2,4})?\b",
    r"\b(?:19|20)\d{2}\b",
]
_CORP_SUFFIX = r"(?:\s+(?:ltd\.?|limited|private|pvt\.?|india|inc\.?|corporation|corp\.?))*"


def blind_text(text: str, names: list[str]) -> str:
    """Replace company names/symbols with [COMPANY] and dates/years with [DATE]."""
    out = text
    for name in sorted({n for n in names if n and len(n) >= 2}, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(name)}{_CORP_SUFFIX}\b", "[COMPANY]", out, flags=re.I)
    for pat in _DATE_PATTERNS:
        out = re.sub(pat, "[DATE]", out, flags=re.I)
    return out


def name_variants(company_name: str, symbol: str) -> list[str]:
    base = re.sub(r"\b(ltd\.?|limited)\b", "", company_name, flags=re.I).strip(" .")
    acronym = "".join(w[0] for w in re.findall(r"[A-Za-z]+", base) if w[0].isupper())
    return [company_name, base, symbol] + ([acronym] if len(acronym) >= 3 else [])


# ---------------------------------------------------------------- verification

_UNIT_TO_CR = {"crore": 1.0, "crores": 1.0, "cr": 1.0, "cr.": 1.0, "crs": 1.0,
               "lakh": 0.01, "lakhs": 0.01, "lac": 0.01, "lacs": 0.01,
               "million": 0.1, "mn": 0.1, "billion": 100.0, "bn": 100.0}
_AMOUNT_RE = re.compile(
    r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(crores?|crs?\.?|lakhs?|lacs?|million|mn|billion|bn)?\b",
    re.I)


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def amounts_in_text(text: str) -> list[float]:
    """Every number in text, expressed in crore when a unit follows, plus the raw number itself."""
    vals: list[float] = []
    for m in _AMOUNT_RE.finditer(text):
        n = float(m.group(1).replace(",", ""))
        vals.append(n)
        unit = (m.group(2) or "").lower()
        if unit in _UNIT_TO_CR:
            vals.append(n * _UNIT_TO_CR[unit])
    return vals


def number_in_text(value: float, text: str, rel_tol: float = 0.005) -> bool:
    for v in amounts_in_text(text):
        if abs(v - value) <= max(rel_tol * abs(value), 0.01):
            return True
    return False


def verify(ext: Extraction, source_text: str) -> list[str]:
    flags: list[str] = []
    src = _norm_ws(source_text)
    if _norm_ws(ext.evidence_quote) not in src:
        flags.append("evidence_not_verbatim")
    for s in ext.numbers.number_sources:
        if _norm_ws(s) not in src:
            flags.append(f"number_source_not_verbatim:{s[:60]}")
    for fld in ("order_value_cr", "revenue_cr", "profit_cr"):
        v = getattr(ext.numbers, fld)
        if v is not None and not number_in_text(v, source_text):
            flags.append(f"number_not_in_source:{fld}={v}")
    return flags


# ---------------------------------------------------------------- core

@dataclass
class ExtractionOutcome:
    extraction: Extraction
    flags: list[str] = field(default_factory=list)
    model: str = ""
    order_pct_of_revenue: float | None = None
    cached: bool = False


def _cache_key(model: str, prompt_version: str, blind: bool, system: str, user: str) -> str:
    h = hashlib.sha256()
    for part in (model, prompt_version, str(blind), system, user):
        h.update(part.encode()); h.update(b"\x00")
    return h.hexdigest()


def _parse(text: str) -> Extraction:
    return Extraction.model_validate(json.loads(text))


def extract_text(conn: sqlite3.Connection, llm: LLM, *, symbol: str, headline: str, category: str,
                 text: str, prompt_version: str, blind: bool = False, names: list[str] | None = None,
                 max_chars: int = 60000) -> ExtractionOutcome:
    flags: list[str] = []
    if len(text) > max_chars:
        text = text[:max_chars]
        flags.append("source_truncated")
    sym_shown = symbol
    if blind:
        text = blind_text(text, (names or []) + [symbol])
        headline = blind_text(headline, (names or []) + [symbol])
        sym_shown = "[COMPANY]"
    user = prompts.USER_TEMPLATE.format(symbol=sym_shown, category=category or "-",
                                        headline=headline, text=text or "(no attachment text)")
    key = _cache_key(llm.model, prompt_version, blind, prompts.SYSTEM, user)
    cached = db.cache_get(conn, key)
    if cached:
        payload = json.loads(cached)
        ext = Extraction.model_validate(payload["extraction"])
        return ExtractionOutcome(ext, payload["flags"], payload["model"], cached=True)

    messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
    res = llm.complete(prompts.SYSTEM, messages, json_schema())
    try:
        ext = _parse(res.text)
    except (json.JSONDecodeError, ValidationError) as e:
        log.warning("extraction for %s failed validation, retrying once: %s", symbol, str(e)[:200])
        messages += [{"role": "assistant", "content": res.text or "(empty)"},
                     {"role": "user", "content": prompts.RETRY_NOTE.format(error=str(e)[:1500])}]
        res = llm.complete(prompts.SYSTEM, messages, json_schema())
        ext = _parse(res.text)   # second failure propagates to caller
        flags.append("needed_retry")
    if blind:
        ext.symbol = symbol
    flags += verify(ext, user)
    db.cache_put(conn, key, "extraction", llm.model, json.dumps(
        {"extraction": ext.model_dump(mode="json"), "flags": flags, "model": res.model}))
    return ExtractionOutcome(ext, flags, res.model)


def order_pct(ext: Extraction, revenue_cr: float | None) -> float | None:
    if ext.event_type != EventType.order_win or not ext.numbers.order_value_cr or not revenue_cr:
        return None
    return round(100.0 * ext.numbers.order_value_cr / revenue_cr, 2)


# ---------------------------------------------------------------- order-win pre-filter

ORDER_SUBCATS = ("award of order", "receipt of order", "bagging", "orders/contracts")
ORDER_KEYWORDS = re.compile(
    r"\b(order|orders|contract|letter of award|letter of acceptance|LoA|LOI|work order|bagged|secured|awarded)\b",
    re.I)


def is_order_candidate(category: str | None, headline: str, text: str) -> bool:
    """Cheap filter so we only spend LLM calls on likely order wins (milestone scope)."""
    cat = (category or "").lower()
    if any(k in cat for k in ORDER_SUBCATS):
        return True
    if ORDER_KEYWORDS.search(headline):
        return True
    if any(k in cat for k in ("press release", "general", "memorandum")):
        return bool(re.search(r"\b(order|contract)s?\b.{0,80}\b(worth|valued|value|crore|Rs|INR|₹)",
                              text[:6000], re.I | re.S))
    return False
