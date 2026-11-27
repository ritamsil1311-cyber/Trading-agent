"""Signal output contract v1.0 (pydantic models -> JSON Schema) and trade-plan logic validation.

Additions to the requested contract, all for downstream safety:
  execution_eligible           true only when every execution condition holds (see signals.execution_check)
  entry.level_status           PLANNED (market closed / not yet executable) | EXECUTABLE (market open, live price)
  entry.trigger_confirmed      whether the entry trigger has already been observed on live data
  status                       ACTIVE | EXPIRED | INVALIDATED
  instrument_type / lot_size   EQUITY | STOCK_FUTURE | INDEX_FUTURE and the exchange lot
  data / provenance            last bar timestamp, age, source of every price
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "1.0"
Eligibility = Literal["ACTIONABLE", "CONDITIONAL", "RESEARCH_ONLY", "REJECTED"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _iso_tz(v: str) -> str:
    dt = datetime.fromisoformat(v)
    if dt.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return v


class Entry(_M):
    type: Literal["RANGE", "LIMIT", "STOP_TRIGGER"]
    minimum: float
    maximum: float
    trigger: str
    level_status: Literal["PLANNED", "EXECUTABLE"]
    trigger_confirmed: bool


class StopLoss(_M):
    price: float
    basis: str


class Target(_M):
    level: int
    price: float


class RewardRisk(_M):
    target_1: float
    target_2: float
    target_3: float


class Risk(_M):
    risk_per_unit: float
    quantity: Optional[int]
    lot_size: Optional[int]
    lots: Optional[int]
    maximum_loss: Optional[float]
    estimated_costs: Optional[float]
    cost_per_unit: float
    capital_required: Optional[float]
    risk_budget: Optional[float]
    reward_risk: RewardRisk
    notes: list[str]


class Confidence(_M):
    score: Optional[int] = Field(ge=0, le=100)
    basis: str


class Validation(_M):
    strategy_validated: bool
    historical_sample_size: int
    walk_forward_status: Literal["PASS", "FAIL", "INSUFFICIENT"]
    out_of_sample_status: Literal["PASS", "FAIL", "INSUFFICIENT"]
    multiple_testing_status: Literal["PASS", "FAIL", "INSUFFICIENT"]
    expected_net_r: Optional[float]
    expected_net_r_ci: Optional[list[float]]
    source: str


class DataInfo(_M):
    last_bar: str
    timeframe: str
    age_minutes: float
    fresh: bool
    price_source: str

    _ts = field_validator("last_bar")(lambda cls, v: _iso_tz(v))


class Signal(_M):
    signal_id: str
    instrument: str
    exchange: Literal["NSE"]
    instrument_type: Literal["EQUITY", "STOCK_FUTURE", "INDEX_FUTURE"]
    direction: Literal["BUY", "SELL"]
    trading_style: Literal["INTRADAY", "BTST", "STBT", "SWING"]
    eligibility: Eligibility
    execution_eligible: bool
    execution_blockers: list[str]
    status: Literal["ACTIVE", "EXPIRED", "INVALIDATED"]
    strategy: str
    timeframe: str
    entry: Entry
    stop_loss: StopLoss
    targets: list[Target]
    risk: Risk
    holding_period: str
    confidence: Confidence
    validation: Validation
    confirmation_required: list[str]
    invalidation_conditions: list[str]
    expiry: str
    data: DataInfo
    evidence: dict
    reasoning: list[str]
    claude_review: Optional[dict]

    _exp = field_validator("expiry")(lambda cls, v: _iso_tz(v))


class Rejected(_M):
    instrument: str
    strategy: Optional[str]
    direction: Optional[str]
    trading_style: Optional[str]
    reason: str


class DataQuality(_M):
    status: Literal["PASS", "DEGRADED", "FAIL"]
    sources: list[dict]
    stale_data: list[str]
    missing_data: list[str]
    coverage: dict


class SignalReport(_M):
    schema_version: Literal["1.0"]
    agent: Literal["technical_agent"]
    generated_at: str
    market_status: Literal["OPEN", "CLOSED"]
    mode: Literal["paper_signal_only"]
    request: dict
    overall_decision: Literal["SIGNALS_AVAILABLE", "NO_TRADE"]
    data_quality: DataQuality
    market_context: Optional[dict]
    signals: list[Signal]
    rejected_candidates: list[Rejected]
    no_trade_reason: Optional[str]
    disclaimer: str

    _gen = field_validator("generated_at")(lambda cls, v: _iso_tz(v))


# ---------------- v1.1: options (backward compatible: equity-only output stays v1.0) ----------------

class OptionQuote(_M):
    bid: Optional[float]
    ask: Optional[float]
    ltp: Optional[float]
    spread_pct: Optional[float]
    oi: float
    volume: float
    iv: Optional[float]
    chain_timestamp: Optional[str]


class Greeks(_M):
    delta: float
    gamma: float
    theta_per_day: float
    vega_per_iv_pt: float
    bs_price: float


class OptionLeg(_M):
    option_type: Literal["CE", "PE"]
    view: Literal["BULLISH", "BEARISH"]
    strike: float
    expiry: str
    days_to_expiry: int
    lot_size: int
    selection: str
    quote: OptionQuote
    iv_rank: Optional[float]
    iv_rank_note: Optional[str]
    greeks: Greeks
    entry_premium: float
    entry_basis: str
    stop: dict
    targets_underlying: list[float]
    premium_estimates_at_targets: list[float]
    time_stop: str
    max_loss_per_lot: float
    costs_per_lot: dict
    stress: dict
    lots: Optional[int]
    quantity: Optional[int]
    maximum_loss: Optional[float]
    risk_budget: Optional[float]
    defined_risk: bool
    selection_log: list[str]
    sizing_note: Optional[str] = None
    underlying_signal_id: str
    snapshot_days: int
    option_layer_validated: bool

    _e = field_validator("expiry", "time_stop")(lambda cls, v: _iso_tz(v))


class Signal11(Signal):
    instrument_type: Literal["EQUITY", "STOCK_FUTURE", "INDEX_FUTURE", "FUTURE", "OPTION"]
    option: Optional[OptionLeg] = None


class SignalReport11(SignalReport):
    schema_version: Literal["1.1"]
    signals: list[Signal11]


def json_schema(version: str = "1.0") -> dict:
    s = (SignalReport11 if version == "1.1" else SignalReport).model_json_schema()
    s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    s["$id"] = f"technical_agent/signal_report_v{version}.json"
    return s


def write_schema(root: Path) -> list[Path]:
    out = []
    for v in ("1.0", "1.1"):
        p = root / "schemas" / f"signal_report_v{v}.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(json_schema(v), indent=2))
        out.append(p)
    return out


def validate_report(obj: dict) -> list[str]:
    """Both pydantic and jsonschema; returns a list of problems (empty = valid)."""
    import jsonschema
    errs = []
    ver = obj.get("schema_version", "1.0")
    try:
        (SignalReport11 if ver == "1.1" else SignalReport).model_validate(obj)
    except Exception as e:      # pydantic.ValidationError
        errs.append(f"pydantic: {str(e)[:500]}")
    v = jsonschema.Draft202012Validator(json_schema(ver))
    errs += [f"jsonschema: {e.message} at {list(e.path)}" for e in list(v.iter_errors(obj))[:10]]
    return errs


# ---------------- plan logic ----------------

def plan_problems(sig: dict, max_risk_inr: float | None, tol: float = 0.011) -> list[str]:
    """Logical consistency of one trade plan. Any problem => the signal must be REJECTED."""
    p = []
    e, sl, tg, rk = sig["entry"], sig["stop_loss"]["price"], [t["price"] for t in sig["targets"]], sig["risk"]
    buy = sig["direction"] == "BUY"
    lo, hi = e["minimum"], e["maximum"]
    vals = [lo, hi, sl, *tg, rk["risk_per_unit"]]
    if any(v is None or v != v or v <= 0 for v in vals):
        return ["non-positive or missing price"]
    if lo > hi:
        p.append("entry minimum above maximum")
    if len(tg) != 3 or [t["level"] for t in sig["targets"]] != [1, 2, 3]:
        p.append("targets must be levels 1, 2, 3")
    if buy:
        if not sl < lo:
            p.append("BUY stop must be below the entry range")
        if not (hi < tg[0] < tg[1] < tg[2]):
            p.append("BUY targets must be above entry and ascending")
    else:
        if not sl > hi:
            p.append("SELL stop must be above the entry range")
        if not (lo > tg[0] > tg[1] > tg[2]):
            p.append("SELL targets must be below entry and descending")
    ref = hi if buy else lo                      # worst-case fill inside the range
    rpu = abs(ref - sl)
    if abs(rpu - rk["risk_per_unit"]) > tol * max(1.0, rpu):
        p.append("risk_per_unit does not match worst-case entry to stop")
    for k, t in zip(("target_1", "target_2", "target_3"), tg):
        rr = abs(t - ref) / rpu if rpu else 0
        if abs(rr - rk["reward_risk"][k]) > 0.011:
            p.append(f"reward_risk.{k} inconsistent")
    if sig.get("instrument_type") == "OPTION":
        p += _option_problems(sig, max_risk_inr)
        return p
    q = rk["quantity"]
    if q is not None:
        if q <= 0:
            p.append("quantity must be positive")
        if rk["lot_size"] and q % rk["lot_size"]:
            p.append("quantity is not a multiple of the lot size")
        expect = q * rk["risk_per_unit"] + (rk["estimated_costs"] or 0)
        if rk["maximum_loss"] is None or abs(rk["maximum_loss"] - expect) > 0.011 * max(1.0, expect):
            p.append("maximum_loss must equal quantity x risk_per_unit + estimated costs")
        if max_risk_inr is not None and rk["maximum_loss"] is not None and rk["maximum_loss"] > max_risk_inr * 1.0001:
            p.append("maximum_loss exceeds the per-trade risk limit")
    return p


def _option_problems(sig: dict, max_risk_inr: float | None) -> list[str]:
    """Options are bought (direction BUY) for both CE and PE; premium stop below entry, premium targets above.
    Underlying levels must match the view: CE -> stop below / targets above; PE -> the mirror."""
    p = []
    o, rk = sig.get("option") or {}, sig["risk"]
    if sig["direction"] != "BUY":
        p.append("option signals are buy-only")
    if not o:
        return p + ["missing option block"]
    if (o["option_type"] == "CE") != (o["view"] == "BULLISH"):
        p.append("bullish view must buy CE and bearish view must buy PE")
    if o["quote"]["ask"] is None or abs(sig["entry"]["maximum"] - o["quote"]["ask"]) > 1e-6:
        p.append("entry premium must be the ASK quote")
    tu, su = o["targets_underlying"], o["stop"]["underlying"]
    if o["option_type"] == "CE" and not (su < tu[0] < tu[1] < tu[2]):
        p.append("CE: underlying stop must be below ascending underlying targets")
    if o["option_type"] == "PE" and not (su > tu[0] > tu[1] > tu[2]):
        p.append("PE: underlying stop must be above descending underlying targets")
    q = rk["quantity"]
    if q is not None:
        if q % o["lot_size"]:
            p.append("quantity is not a multiple of the lot size")
        expect = q * sig["entry"]["maximum"] + (rk["estimated_costs"] or 0)
        if rk["maximum_loss"] is None or abs(rk["maximum_loss"] - expect) > 0.011 * max(1.0, expect):
            p.append("option maximum_loss must equal quantity x premium + costs (defined risk)")
        if max_risk_inr is not None and rk["maximum_loss"] is not None and rk["maximum_loss"] > max_risk_inr * 1.0001:
            p.append("maximum_loss exceeds the per-trade risk limit")
    return p
