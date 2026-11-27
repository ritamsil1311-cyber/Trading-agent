"""Point-in-time analysis agent.

analyze(symbol, as_of) is pure with respect to time: every input passes through `gather()`, which
keeps only announcements with published_at < as_of and price bars whose session closed before as_of.
It never reads the clock. tests/test_no_lookahead.py proves future rows cannot change the prompt.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from analyze import prompts
from collectors.base import IST
from extract.extractor import LLM
from prices.loader import adjusted
from store import db

log = logging.getLogger(__name__)
MARKET_CLOSE = time(15, 30)


class LLMAnalysis(BaseModel):
    """What the model returns."""
    model_config = ConfigDict(extra="forbid")
    bullish_factors: list[str]
    bearish_factors: list[str]
    unknowns: list[str]
    lean: Literal["bullish", "bearish", "neutral"]
    confidence: Literal["low", "medium", "high"]
    possibly_priced_in: bool
    priced_in_reason: str
    fundamentals_view: Literal["strong", "adequate", "weak", "unknown"]
    valuation_view: Literal["cheap", "fair", "expensive", "unknown"]
    governance_view: Literal["clean", "watch", "concern", "unknown"]
    source_ids: list[int]


class Analysis(LLMAnalysis):
    symbol: str
    as_of: datetime
    price_context: dict[str, float | None]
    source_urls: list[str] = Field(default_factory=list)
    n_items: int = 0
    fundamentals: dict[str, Any] = Field(default_factory=dict)
    model: str = ""
    flags: list[str] = Field(default_factory=list)


def llm_schema() -> dict:
    arr = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object", "additionalProperties": False,
        "required": ["bullish_factors", "bearish_factors", "unknowns", "lean", "confidence",
                     "possibly_priced_in", "priced_in_reason", "fundamentals_view", "valuation_view",
                     "governance_view", "source_ids"],
        "properties": {
            "bullish_factors": arr, "bearish_factors": arr, "unknowns": arr,
            "lean": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "possibly_priced_in": {"type": "boolean"},
            "priced_in_reason": {"type": "string"},
            "fundamentals_view": {"type": "string", "enum": ["strong", "adequate", "weak", "unknown"]},
            "valuation_view": {"type": "string", "enum": ["cheap", "fair", "expensive", "unknown"]},
            "governance_view": {"type": "string", "enum": ["clean", "watch", "concern", "unknown"]},
            "source_ids": {"type": "array", "items": {"type": "integer"}},
        },
    }


# ------------------------------------------------------------------ point-in-time data

@dataclass
class Snapshot:
    items: list[sqlite3.Row]
    prices: pd.DataFrame


def bars_closed_before(df: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Keep daily bars whose session (date @ 15:30 IST) closed strictly before as_of."""
    if df.empty:
        return df
    as_of_ist = as_of.astimezone(IST)
    last_ok = as_of_ist.date() if as_of_ist.time() > MARKET_CLOSE else as_of_ist.date() - timedelta(days=1)
    return df[df.index <= pd.Timestamp(last_ok)]


def gather(conn: sqlite3.Connection, symbol: str, as_of: datetime, lookback_days: int,
           max_items: int) -> Snapshot:
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    items = db.get_announcements(conn, symbol=symbol, before=as_of,
                                 since=as_of - timedelta(days=lookback_days))
    items = sorted(items, key=lambda r: r["published_at"], reverse=True)[:max_items]
    prices = bars_closed_before(db.get_prices(conn, symbol), as_of)
    return Snapshot(items, prices)


def price_context(prices: pd.DataFrame) -> dict[str, float | None]:
    if len(prices) < 2:
        return {"last_close": None, "ret_5d_pct": None, "ret_20d_pct": None, "vol_5d_vs_20d": None}
    p = adjusted(prices)
    c, v = p["close"], p["volume"]

    def ret(n: int) -> float | None:
        return round(100 * (c.iloc[-1] / c.iloc[-1 - n] - 1), 2) if len(c) > n else None

    vol = round(float(v.iloc[-5:].mean() / v.iloc[-25:-5].mean()), 2) if len(v) >= 25 else None
    return {"last_close": round(float(c.iloc[-1]), 2), "ret_5d_pct": ret(5),
            "ret_20d_pct": ret(20), "vol_5d_vs_20d": vol}


def _fmt_items(items: list[sqlite3.Row]) -> str:
    lines = []
    for i, r in enumerate(items, 1):
        ts = datetime.fromisoformat(r["published_at"]).astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
        extra = (r["body"] or "").replace("\n", " ")[:200]
        src = r["source"] + (f" [{r['category']}]" if r["source"] == "bse" and r["category"] else "")
        lines.append(f"[{i}] {src} | {ts} | {r['headline'][:200]}" + (f" | {extra}" if extra else ""))
    return "\n".join(lines) or "(no items)"


def build_prompt(symbol: str, company: str, as_of: datetime, snap: Snapshot,
                 fundamentals_text: str = "(not loaded)") -> tuple[str, dict]:
    ctx = price_context(snap.prices)
    ctx_txt = "\n".join(f"- {k}: {v}" for k, v in ctx.items())
    if not snap.prices.empty:
        ctx_txt += f"\n- last session: {snap.prices.index[-1].date()}"
    user = prompts.USER_TEMPLATE.format(symbol=symbol, company=company,
                                        as_of=as_of.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
                                        price_context=ctx_txt, fundamentals=fundamentals_text,
                                        items=_fmt_items(snap.items))
    return user, ctx


# ------------------------------------------------------------------ main entry

def analyze(conn: sqlite3.Connection, llm: LLM, symbol: str, as_of: datetime, *,
            company: str = "", lookback_days: int = 21, max_items: int = 80,
            prompt_version: str = "v1", fundamentals: dict[str, Any] | None = None) -> Analysis:
    """`fundamentals`: a metrics.snapshot() taken at this same as_of (optionally with peer medians)."""
    from fundamentals.metrics import format_snapshot
    if fundamentals is not None and fundamentals.get("as_of") != as_of.isoformat():
        raise ValueError("fundamentals snapshot was taken at a different as_of")
    snap = gather(conn, symbol, as_of, lookback_days, max_items)
    ftxt = format_snapshot({k: v for k, v in fundamentals.items() if k != "as_of"}) if fundamentals else "(not loaded)"
    user, ctx = build_prompt(symbol, company, as_of, snap, ftxt)
    key = hashlib.sha256("\x00".join([llm.model, prompt_version, prompts.SYSTEM, user]).encode()).hexdigest()
    flags: list[str] = []
    cached = db.cache_get(conn, key)
    if cached:
        payload = json.loads(cached)
        out, model = LLMAnalysis.model_validate(payload["analysis"]), payload["model"]
    else:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": user}]
        res = llm.complete(prompts.SYSTEM, msgs, llm_schema())
        try:
            out = LLMAnalysis.model_validate_json(res.text)
        except ValidationError as e:
            log.warning("analysis %s invalid, retrying once: %s", symbol, str(e)[:200])
            msgs += [{"role": "assistant", "content": res.text or "(empty)"},
                     {"role": "user", "content": f"That failed validation: {str(e)[:1000]}. Return corrected JSON."}]
            res = llm.complete(prompts.SYSTEM, msgs, llm_schema())
            out = LLMAnalysis.model_validate_json(res.text)
            flags.append("needed_retry")
        model = res.model
        db.cache_put(conn, key, "analysis", llm.model,
                     json.dumps({"analysis": out.model_dump(), "model": model}))
    bad = [i for i in out.source_ids if not 1 <= i <= len(snap.items)]
    if bad:
        flags.append(f"invalid_source_ids:{bad}")
    urls = [snap.items[i - 1]["url"] for i in out.source_ids if 1 <= i <= len(snap.items)]
    return Analysis(**out.model_dump(), symbol=symbol, as_of=as_of, price_context=ctx,
                    source_urls=[u for u in urls if u], n_items=len(snap.items),
                    fundamentals=fundamentals or {}, model=model, flags=flags)
