"""Claude review of ACTIONABLE / CONDITIONAL signals. Claude can keep, add caution (ACTIONABLE -> CONDITIONAL)
or reject. It can never upgrade, change a number, or bypass validation. Replies with numbers that are not in
the payload are rejected (same check as Phase 2). Cached by payload hash."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tech import claude_engine as CE


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    signal_id: str
    verdict: Literal["KEEP", "CAUTION", "REJECT"]
    reasons: list[str]
    conflicting_evidence: list[str]
    bullish_case: str
    bearish_case: str


class Reviews(BaseModel):
    model_config = ConfigDict(extra="forbid")
    market_summary: str
    reviews: list[Review]


RULES = """You review trade signals produced by a Python engine. Python is authoritative for every number.
Use only numbers that appear in the payload. For each signal: compare the bullish and bearish case, list
conflicting evidence, and choose KEEP, CAUTION (needs more confirmation) or REJECT. You may never make a signal
less cautious. Return one review per signal_id in the payload."""


def _schema() -> dict:
    def strict(s):
        if isinstance(s, dict):
            if s.get("type") == "object" or "properties" in s:
                s["additionalProperties"] = False
                s["required"] = list(s.get("properties", {}))
            for v in list(s.values()):
                strict(v)
        elif isinstance(s, list):
            for v in s:
                strict(v)
        return s
    raw = Reviews.model_json_schema()
    defs = raw.pop("$defs", {})

    def inline(s):
        if isinstance(s, dict):
            if "$ref" in s:
                return inline(dict(defs[s["$ref"].split("/")[-1]]))
            return {k: inline(v) for k, v in s.items() if k != "title"}
        if isinstance(s, list):
            return [inline(x) for x in s]
        return s
    return strict(inline(raw))


def review(sigs: list[dict], mctx: dict | None, cfg: dict, root: Path, client=None) -> dict:
    target = [s for s in sigs if s["eligibility"] in ("ACTIONABLE", "CONDITIONAL")]
    payload = {"market_context": mctx, "signals": [{k: s[k] for k in ("signal_id", "instrument", "direction", "trading_style",
               "strategy", "eligibility", "entry", "stop_loss", "targets", "risk", "validation", "evidence", "confirmation_required")}
               for s in target]}
    payload = json.loads(json.dumps(payload, default=str))
    cc = cfg["claude"]
    key = hashlib.sha256(json.dumps([cc["model"], RULES, payload], sort_keys=True).encode()).hexdigest()[:20]
    cf = root / cc["cache_dir"] / f"sig_{key}.json"
    cf.parent.mkdir(parents=True, exist_ok=True)
    if cf.exists():
        res = json.loads(cf.read_text())
    else:
        res = {"accepted": False}
        if client is None:
            k = CE._key(root)
            if not k:
                res["problems"] = ["no Claude API key"]
                return _apply(sigs, res)
            import anthropic
            client = anthropic.Anthropic(api_key=k, timeout=600.0)
        resp = client.beta.messages.create(
            model=cc["model"], max_tokens=cc["max_tokens"], betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            thinking={"type": "adaptive"}, output_config={"effort": cc["effort"], "format": {"type": "json_schema", "schema": _schema()}},
            system=[{"type": "text", "text": (root / "prompts" / "role.md").read_text() + "\n\n" + RULES, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": json.dumps(payload, sort_keys=True)}])
        text = next((b.text for b in resp.content if b.type == "text"), "")
        if resp.stop_reason in ("refusal", "max_tokens"):
            res["problems"] = [f"stop_reason {resp.stop_reason}"]
        else:
            try:
                r = Reviews.model_validate_json(text).model_dump()
                bad = CE.unverified_numbers(r, payload)
                ids = {s["signal_id"] for s in target}
                if bad:
                    res["problems"] = ["numbers not in payload: " + ", ".join(bad[:10])]
                elif {x["signal_id"] for x in r["reviews"]} - ids:
                    res["problems"] = ["review for an unknown signal_id"]
                else:
                    res = {"accepted": True, "result": r}
            except Exception as e:
                res["problems"] = [f"schema: {e}"[:300]]
        if res.get("accepted"):
            cf.write_text(json.dumps(res))
    return _apply(sigs, res)


def _apply(sigs: list[dict], res: dict) -> dict:
    if not res.get("accepted"):
        for s in sigs:
            if s["eligibility"] in ("ACTIONABLE", "CONDITIONAL"):
                s["claude_review"] = {"status": "unavailable", "problems": res.get("problems", [])}
        return res
    by = {r["signal_id"]: r for r in res["result"]["reviews"]}
    for s in sigs:
        r = by.get(s["signal_id"])
        if not r:
            continue
        s["claude_review"] = {"status": "accepted", **r}
        if r["verdict"] == "REJECT":
            s["eligibility"] = "REJECTED"
            s["reasoning"].append("Claude review: REJECT (more cautious than Python; allowed)")
        elif r["verdict"] == "CAUTION" and s["eligibility"] == "ACTIONABLE":
            s["eligibility"] = "CONDITIONAL"
            s["confirmation_required"].append("Claude review flagged caution: re-check the conflicting evidence before entry")
    return res
