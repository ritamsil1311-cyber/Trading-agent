"""Stage 2: from many point-in-time per-stock analyses, rank the 5 with the strongest news-backed case.

Research shortlist only, not advice. The prompt forces the model to say when a pick has no real
company-specific catalyst instead of inventing one.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from extract.extractor import LLM

log = logging.getLogger(__name__)
N_PICKS = 5

SYSTEM = """You are a sceptical buy-side analyst building a research shortlist from Indian large caps.

You get one summary per stock, produced earlier from news and exchange filings up to the as-of time,
plus price context. Use ONLY these summaries. No outside knowledge, no assumptions about later events.

Pick exactly 5 stocks with the strongest positive, news-backed case for the next 1-4 weeks, ranked 1 (best) to 5.
Ranking rules, in order of importance:
1. Prefer a concrete company-specific catalyst (order win, earnings beat, guidance raise, approval,
   favourable ruling, deal clearly accretive) over sector moves, broker target changes, or price commentary.
2. Penalise news that already looks priced in (a large 5d/20d move matching the news).
3. Penalise unresolved bearish factors (regulatory, governance, legal, financing stress).
4. Quality and price: prefer fundamentals_view strong/adequate, valuation_view cheap/fair, and governance_view
   clean. Never rank a governance_view "concern" or fundamentals_view "weak" stock above one without those
   problems unless its catalyst is clearly larger; say so in the thesis. Treat "expensive" as a thin margin
   of safety and mention it in risks.
5. Prefer medium/high-confidence summaries over low-confidence ones.
For every pick, set evidence_strength honestly:
- "company_catalyst": a real company-specific positive in the items.
- "sector_or_momentum": mostly sector, flows, broker targets or momentum.
- "weak": little positive evidence; included only because you must return 5.
It is fine and expected for several picks to be "sector_or_momentum" or "weak" on a quiet news day.
In overall_note, say plainly how strong the shortlist is as a whole, and whether the honest answer is
that nothing stands out.
"""


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rank: int
    symbol: str
    thesis: str
    catalysts: list[str]
    risks: list[str]
    possibly_priced_in: bool
    conviction: Literal["low", "medium", "high"]
    evidence_strength: Literal["company_catalyst", "sector_or_momentum", "weak"]


class Shortlist(BaseModel):
    model_config = ConfigDict(extra="forbid")
    market_context: str
    picks: list[Pick]
    overall_note: str


def schema() -> dict:
    arr = {"type": "array", "items": {"type": "string"}}
    pick = {"type": "object", "additionalProperties": False,
            "required": ["rank", "symbol", "thesis", "catalysts", "risks", "possibly_priced_in",
                         "conviction", "evidence_strength"],
            "properties": {"rank": {"type": "integer"}, "symbol": {"type": "string"},
                           "thesis": {"type": "string"}, "catalysts": arr, "risks": arr,
                           "possibly_priced_in": {"type": "boolean"},
                           "conviction": {"type": "string", "enum": ["low", "medium", "high"]},
                           "evidence_strength": {"type": "string",
                                                 "enum": ["company_catalyst", "sector_or_momentum", "weak"]}}}
    return {"type": "object", "additionalProperties": False,
            "required": ["market_context", "picks", "overall_note"],
            "properties": {"market_context": {"type": "string"},
                           "picks": {"type": "array", "items": pick},
                           "overall_note": {"type": "string"}}}


def summarize(a: dict[str, Any]) -> str:
    pc = a["price_context"]
    lines = [f"## {a['symbol']} | lean={a['lean']} conf={a['confidence']} priced_in={a['possibly_priced_in']} "
             f"| 5d={pc.get('ret_5d_pct')}% 20d={pc.get('ret_20d_pct')}% vol5/20={pc.get('vol_5d_vs_20d')}x "
             f"| items={a['n_items']}",
             f"fundamentals={a.get('fundamentals_view', 'unknown')} valuation={a.get('valuation_view', 'unknown')} "
             f"governance={a.get('governance_view', 'unknown')}"]
    f = a.get("fundamentals") or {}
    keys = ["pe", "pe_hist_percentile", "peer_median_pe", "pb", "peg", "roe_pct", "roce_pct", "debt_to_equity",
            "interest_coverage", "revenue_cagr_3y_pct", "implied_fcf_growth_10y_pct", "promoter_pct",
            "promoter_change_4q_pp", "pledged_pct_of_promoter"]
    nums = [f"{k}={f[k]}" for k in keys if f.get(k) is not None]
    if nums:
        lines.append("  " + " ".join(nums))
    if f.get("red_flags_12m"):
        lines.append("  red flags: " + "; ".join(f["red_flags_12m"])[:300])
    lines += [f"+ {x}" for x in a["bullish_factors"][:6]]
    lines += [f"- {x}" for x in a["bearish_factors"][:6]]
    lines += [f"? {x}" for x in a["unknowns"][:3]]
    return "\n".join(lines)


def validate(sl: Shortlist, universe: set[str]) -> None:
    syms = [p.symbol for p in sl.picks]
    if len(syms) != N_PICKS:
        raise ValueError(f"expected {N_PICKS} picks, got {len(syms)}")
    if len(set(syms)) != N_PICKS:
        raise ValueError(f"duplicate picks: {syms}")
    unknown = [s for s in syms if s not in universe]
    if unknown:
        raise ValueError(f"picked symbols not in the analysed universe: {unknown}")


def pick(llm: LLM, analyses: list[dict[str, Any]], as_of_text: str) -> tuple[Shortlist, str]:
    universe = {a["symbol"] for a in analyses}
    user = (f"As of: {as_of_text}\nUniverse: {len(analyses)} Nifty 50 stocks.\n\n"
            + "\n\n".join(summarize(a) for a in sorted(analyses, key=lambda a: a["symbol"])))
    msgs: list[dict[str, Any]] = [{"role": "user", "content": user}]
    res = llm.complete(SYSTEM, msgs, schema())
    try:
        sl = Shortlist.model_validate_json(res.text)
        validate(sl, universe)
    except (ValidationError, ValueError) as e:
        log.warning("shortlist invalid, retrying once: %s", str(e)[:200])
        msgs += [{"role": "assistant", "content": res.text or "(empty)"},
                 {"role": "user", "content": f"Invalid: {str(e)[:800]}. Return exactly {N_PICKS} distinct "
                                             f"symbols from the universe, as JSON."}]
        res = llm.complete(SYSTEM, msgs, schema())
        sl = Shortlist.model_validate_json(res.text)
        validate(sl, universe)
    sl.picks.sort(key=lambda p: p.rank)
    return sl, res.model
