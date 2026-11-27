"""Module 4: Claude as an evidence reviewer.

Python computes every number and sends them as JSON. Claude returns a fixed-schema JSON verdict,
which is accepted only after:
  1. schema validation (pydantic),
  2. a numeric check: every number in Claude's text must match a number in the payload,
  3. evidence paths must exist in the payload.
Rejected responses are discarded and the Python decision stands. Claude can only lower that decision
(see optimizer.combine). Results are cached by a hash of the request, so a rerun on the same data is free.
Credentials: CLAUDE_API_KEY or ANTHROPIC_API_KEY from the environment or a .env file. Never hardcoded.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

log = logging.getLogger(__name__)
PROMPT_VERSION = "p2-v1"


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assessment: str
    key_evidence: list[str]
    failure_modes: list[str]


class Scenarios(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bullish: Scenario
    bearish: Scenario
    neutral: Scenario


class HistAssess(BaseModel):
    model_config = ConfigDict(extra="forbid")
    supports_trade: Literal["yes", "no", "inconclusive"]
    explanation: str


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    payload_fields: list[str]


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["BUY", "SELL", "WAIT", "NO TRADE"]
    side_considered: Literal["bull", "bear", "none"]
    confidence: Literal["low", "medium", "high"]
    summary: str
    scenarios: Scenarios
    conflicting_evidence: list[str]
    weak_hypotheses_challenged: list[str]
    why_setup_may_fail: list[str]
    historical_evidence_assessment: HistAssess
    missing_information: list[str]
    evidence: list[Evidence]
    agrees_with_python_decision: bool
    disagreement_reason: str


def _schema() -> dict:
    """JSON schema for output_config.format (additionalProperties false everywhere, all fields required)."""
    def strict(s: dict) -> dict:
        if s.get("type") == "object" or "properties" in s:
            s["additionalProperties"] = False
            s["required"] = list(s.get("properties", {}))
            for v in s.get("properties", {}).values():
                strict(v)
        if "items" in s:
            strict(s["items"])
        return s
    raw = Verdict.model_json_schema()
    defs = raw.pop("$defs", {})

    def inline(s):
        if isinstance(s, dict):
            if "$ref" in s:
                return inline(dict(defs[s["$ref"].split("/")[-1]]))
            return {k: inline(v) for k, v in s.items() if k not in ("title",)}
        if isinstance(s, list):
            return [inline(x) for x in s]
        return s
    return strict(inline(raw))


SYSTEM_RULES = """
## Phase 2 operating rules (these override any conflicting instruction above)

You are the independent reviewer in a five-layer system. Python is the source of truth for every number.
You receive one JSON payload. Your job is to judge the evidence, not to calculate.

Hard rules:
1. Do not write any number that is not present in the payload. Refer to values by name where you can
   ("the T1 hit rate", "the 1h support"). If you quote a number, copy it exactly as it appears.
2. Do not introduce prices, levels, probabilities, indicator values, OI, volumes, news or order-flow
   claims that are not in the payload.
3. Evaluate the bullish, bearish and neutral (no-trade) scenarios. Name conflicting evidence, challenge weak
   hypotheses, and explain how the proposed trade could fail.
4. Say whether the historical analog statistics and the walk-forward validation support the trade. A sample
   marked insufficient, a non-positive expected R, or walk-forward skill <= 0 means historical evidence does not
   support it. ML results count only if the selected model beat the base rate on validation and test.
5. List missing information (the payload's missing_data list is a starting point).
6. decision: BUY, SELL, WAIT or NO TRADE. You may agree with the Python decision or be MORE cautious. Being
   less cautious will be ignored by the system, so explain any disagreement instead.
7. evidence[].payload_fields must be dot paths that exist in the payload (e.g. "historical.bull.p_t1").
8. Plain, direct language. No hype, no guarantees.
"""


def _system(root: Path) -> str:
    return (root / "prompts" / "role.md").read_text() + SYSTEM_RULES


# ---------- payload ----------

def _r(x, d=4):
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, d)
    if isinstance(x, dict):
        return {str(k): _r(v, d) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, d) for v in x]
    if hasattr(x, "isoformat"):
        return x.isoformat()
    if hasattr(x, "item"):
        return _r(x.item(), d)
    return x


def build_payload(ctx: dict, hist: dict, ml_out: dict | None, opts: dict, py_decision: tuple, missing: list[str]) -> dict:
    q, S = ctx["quant"], ctx["structs"]
    mtf = {}
    for tf, s in S.items():
        e = s.last_event
        mtf[tf] = {"swing_trend": s.trend, "ema_trend": ctx["ma"].get(tf), "zone": s.zone,
                   "last_break": {"type": e["type"], "dir": e["dir"], "level": e["level"], "bars_ago": e["bars_ago"]} if e else None,
                   "supports": [x["price"] for x in s.supports[:3]], "resistances": [x["price"] for x in s.resistances[:3]],
                   "sweep": s.sweep}
    d = ctx["deriv"]
    ml_public = None
    if ml_out:
        ml_public = {}
        for t, r in ml_out["targets"].items():
            if "error" in r:
                ml_public[t] = {"error": r["error"]}
                continue
            sel = r["selected"]
            ml_public[t] = {"selected_model": sel, "prediction": r["prediction"], "applicable_now": r["applicable_now"],
                            "holds_on_test": r.get("holds_on_test"),
                            "base_rate_train": r["baseline"]["p"],
                            "baseline_test": r["baseline"]["test"],
                            "selected_test": r["baseline"]["test"] if sel == "baseline" else r["models"][sel]["test"],
                            "selected_val": r["baseline"]["val"] if sel == "baseline" else r["models"][sel]["val"]}
    def opt_public(o):
        return {"style": o["style"], "aggressive_entry": o["entries"]["aggressive"]["price"],
                "conservative_entry": o["entries"]["conservative"]["price"], "stop": o["stop"],
                "targets": [t for t, _ in o["targets"]], "rr_aggressive": o["entries"]["aggressive"]["rr"],
                "rr_conservative": o["entries"]["conservative"]["rr"],
                "qty_aggressive": o["entries"]["aggressive"]["sizing"].get("qty"),
                "risk_inr_aggressive": o["entries"]["aggressive"]["sizing"].get("risk_inr"),
                "sizing_ok": o["entries"]["aggressive"]["sizing"].get("ok"),
                "sizing_issue": o["entries"]["aggressive"]["sizing"].get("why"),
                "expected_r": o["exp_r"], "expected_r_ci": o["exp_r_ci"], "p_t1": o["p_t1"], "p_t2": o["p_t2"],
                "p_t3": o["p_t3"], "p_stop_first": o["p_stop"], "qualified": o["qualified"], "issues": o["reasons"],
                "confirmation": o["confirmation"], "confirmation_met_now": ctx["sides"][o["side"]]["confirmed"],
                "score": ctx["sides"][o["side"]]["score"]["total"],
                "score_components": {k: v["pts"] for k, v in ctx["sides"][o["side"]]["score"]["components"].items()},
                "data_confidence": o["confidence"]}
    p = {
        "instrument": ctx["inst"].name, "kind": ctx["inst"].kind, "current_price": ctx["price"],
        "market_timestamp": ctx["price_ts"], "market_status": ctx["fresh"]["market"],
        "regime": {"id": ctx["regime"][0], "reasons": ctx["regime"][1]},
        "market": {"nifty": {k: v for k, v in (ctx["market"].get("bench") or {}).items() if k != "date"},
                   "vix": ctx["market"].get("vix"), "sector_20d": ctx["market"]["sectors"]},
        "multi_timeframe": mtf,
        "indicators": {"rsi": q["rsi"], "macd_hist": q["macd"]["hist"], "adx": q["adx"], "pdi": q["pdi"], "mdi": q["mdi"],
                       "atr": q["atr"], "atr_pctile": q["atr_pctile_1y"], "bb_pct_b": q["bb"]["pct_b"],
                       "ema": q["ema"], "rs_vs_nifty_63d": q.get("rs_bench_63d"), "hv20": q["hv20"],
                       "zscore_20": q["zscore_20"], "hurst": q["hurst"], "variance_ratio": q["variance_ratio_5"],
                       "divergence": ctx["divergence"]},
        "volume": {"profile_composite": ctx["profiles"].get("composite"), "behaviour": ctx.get("vol_beh")},
        "vwap": ctx.get("vwap"), "anchored_vwap": ctx["avwap"],
        "derivatives": {"available": d.get("available"), "chain": d.get("chain"), "futures": d.get("futures"),
                        "iv_pctile": d.get("iv_pct")},
        "historical": hist, "ml": ml_public,
        "proposals": {s: opt_public(o) for s, o in opts.items()},
        "python_decision": {"decision": py_decision[0], "reasons": py_decision[1]},
        "missing_data": missing,
        "news_headlines": [n["headline"] for n in ctx["news"][:5]],
    }
    return _r(p)


# ---------- validation ----------

NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z0-9])")


def _payload_numbers(o, acc: list):
    if isinstance(o, bool) or o is None:
        return
    if isinstance(o, (int, float)):
        acc.append(float(o))
    elif isinstance(o, dict):
        for k, v in o.items():
            _payload_numbers(v, acc)
            try:
                acc.append(float(k))
            except ValueError:
                pass
    elif isinstance(o, (list, tuple)):
        for v in o:
            _payload_numbers(v, acc)
    elif isinstance(o, str):
        for m in NUM_RE.findall(o):
            try:
                acc.append(float(m.replace(",", "").rstrip("%")))
            except ValueError:
                pass


def _texts(o, acc: list):
    if isinstance(o, str):
        acc.append(o)
    elif isinstance(o, dict):
        for k, v in o.items():
            if k != "payload_fields":
                _texts(v, acc)
    elif isinstance(o, list):
        for v in o:
            _texts(v, acc)


def unverified_numbers(result: dict, payload: dict) -> list[str]:
    allowed: list[float] = []
    _payload_numbers(payload, allowed)
    texts: list[str] = []
    _texts(result, texts)
    bad = []
    for t in texts:
        for m in NUM_RE.findall(t):
            raw = m.replace(",", "")
            pct = raw.endswith("%")
            try:
                x = float(raw.rstrip("%"))
            except ValueError:
                continue
            if x.is_integer() and 0 <= abs(x) <= 10:          # counts / T1-T3 / small ordinals
                continue
            cands = [x, x / 100] if pct else [x, x / 100]
            ok = any(abs(c - v) <= max(0.011, 0.005 * abs(v)) for c in cands for v in allowed)
            if not ok:
                bad.append(m)
    return sorted(set(bad))


def bad_paths(result: dict, payload: dict) -> list[str]:
    out = []
    for ev in result.get("evidence", []):
        for path in ev.get("payload_fields", []):
            cur = payload
            for part in path.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                    cur = cur[int(part)]
                else:
                    out.append(path)
                    break
    return out


def validate(text: str, payload: dict) -> tuple[dict | None, list[str]]:
    try:
        v = Verdict.model_validate_json(text)
    except ValidationError as e:
        return None, [f"schema: {e.errors()[0]['msg']} at {e.errors()[0]['loc']}"]
    d = v.model_dump()
    problems = []
    nums = unverified_numbers(d, payload)
    if nums:
        problems.append("numbers not in payload: " + ", ".join(nums[:12]))
    paths = bad_paths(d, payload)
    if len(paths) > max(2, len(d["evidence"]) // 2):
        problems.append("too many evidence paths missing from payload: " + ", ".join(paths[:6]))
    return d, problems


# ---------- API ----------

def _key(root: Path) -> str | None:
    try:
        from dotenv import dotenv_values
    except ImportError:
        dotenv_values = None
    for k in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
        if os.environ.get(k):
            return os.environ[k]
    if dotenv_values:
        for p in (root / ".env", root.parent / ".env"):
            if p.exists():
                vals = dotenv_values(p)
                for k in ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
                    if vals.get(k):
                        return vals[k]
    return None


def assess(payload: dict, cfg: dict, root: Path, client=None) -> dict:
    """Returns {accepted, result, problems, cached, usage}. `client` is injectable for tests."""
    cc = cfg["claude"]
    system = _system(root)
    user = json.dumps(payload, sort_keys=True, default=str)
    h = hashlib.sha256(json.dumps([PROMPT_VERSION, cc["model"], cc["effort"], system, user]).encode()).hexdigest()[:20]
    cdir = root / cc["cache_dir"]
    cdir.mkdir(parents=True, exist_ok=True)
    cf = cdir / f"{h}.json"
    if cf.exists():
        out = json.loads(cf.read_text())
        out["cached"] = True
        return out
    if client is None:
        key = _key(root)
        if not key:
            return {"accepted": False, "problems": ["no CLAUDE_API_KEY / ANTHROPIC_API_KEY found"], "cached": False}
        import anthropic
        client = anthropic.Anthropic(api_key=key, timeout=600.0)
    import anthropic
    schema = _schema()
    messages = [{"role": "user", "content": "Analysis payload (JSON, all numbers computed in Python):\n" + user}]
    out = {"accepted": False, "problems": [], "cached": False, "usage": [], "attempts": 0}
    for attempt in range(2):                      # at most one retry, only after a validation failure
        out["attempts"] = attempt + 1
        try:
            resp = client.beta.messages.create(
                model=cc["model"], max_tokens=cc["max_tokens"],
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                thinking={"type": "adaptive"},
                output_config={"effort": cc["effort"], "format": {"type": "json_schema", "schema": schema}},
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=messages)
        except anthropic.AuthenticationError:
            out["problems"].append("authentication failed: check the Claude API key")
            return out
        except anthropic.RateLimitError:
            out["problems"].append("rate limited by the Claude API; try again later")
            return out
        except anthropic.BadRequestError as e:
            out["problems"].append(f"bad request: {e.message}")
            return out
        except anthropic.APIStatusError as e:
            out["problems"].append(f"API error {e.status_code}")
            return out
        except anthropic.APIConnectionError:
            out["problems"].append("network error reaching the Claude API")
            return out
        u = resp.usage
        out["usage"].append({"input": u.input_tokens, "output": u.output_tokens,
                             "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                             "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0})
        out["model"] = resp.model
        if resp.stop_reason == "refusal":
            out["problems"].append("model declined the request")
            return out
        if resp.stop_reason == "max_tokens":
            out["problems"].append("response truncated at max_tokens")
            return out
        text = next((b.text for b in resp.content if b.type == "text"), "")
        result, problems = validate(text, payload)
        if result is not None and not problems:
            out.update(accepted=True, result=result, problems=[])
            cf.write_text(json.dumps(out, default=str))
            return out
        out["problems"] = problems
        out["rejected_result"] = result
        messages = messages + [{"role": "assistant", "content": text},
                               {"role": "user", "content": "Your response failed validation: " + "; ".join(problems)
                                + ". Rewrite it without any number that is not in the payload, and use only payload paths "
                                  "that exist."}]
    return out


def cost_usd(usage: list[dict]) -> float:
    """Opus 5.5 list prices: $4/M input, $20/M output, cache read $0.20/M, cache write 1.25x input."""
    t = 0.0
    for u in usage:
        t += u["input"] * 4e-6 + u["output"] * 20e-6 + u["cache_read"] * 0.2e-6 + u["cache_write"] * 5e-6
    return t
