"""Market-level (NIFTY 50) news sentiment from live headlines. Research context only: no backtested edge.

Headlines: the general market RSS feeds (all entries, not just ones naming a stock) + Google News queries
about the index, flows and macro. LIVE-ONLY (feeds hold only recent items), so this is never backtested.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import feedparser

from collectors.base import IST
from collectors.rss import RSSCollector, _entry_time
from store import db

log = logging.getLogger(__name__)
PROMPT_VERSION = "market-v2"
QUERIES = ["Nifty 50", "Sensex Nifty today", "GIFT Nifty", "FII DII flows India", "RBI policy markets",
           "India VIX", "Wall Street stocks", "crude oil prices rupee"]

SYSTEM = """You are a markets news analyst for the Indian index NIFTY 50. You are given numbered headlines
(with source and time, IST). Judge the overall near-term (next 1-3 sessions) sentiment for NIFTY 50 using ONLY
these headlines. Do not use outside knowledge or invent facts or numbers. Older headlines (recap of a prior
session) matter less than fresh, forward-looking ones (global cues overnight, flows, policy, events).
Headlines about single stocks matter only if they say something about the broad market.
If the evidence is thin or mixed, say NEUTRAL with low confidence. Cite headline ids for every driver.
score is 1-10: 1 = strongly bearish, 5-6 = neutral, 10 = strongly bullish. Keep sentiment, score and nifty_bias
consistent (BEARISH 1-2, MILDLY_BEARISH 3-4, NEUTRAL 5-6, MILDLY_BULLISH 7-8, BULLISH 9-10; CALL if >=7, PUT if <=4)."""


def schema() -> dict:
    drv = {"type": "object", "additionalProperties": False, "required": ["id", "direction", "why"],
           "properties": {"id": {"type": "integer"}, "direction": {"type": "string", "enum": ["bullish", "bearish"]},
                          "why": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False,
            "required": ["sentiment", "score", "confidence", "nifty_bias", "summary", "drivers", "risk_events"],
            "properties": {
                "sentiment": {"type": "string", "enum": ["BULLISH", "MILDLY_BULLISH", "NEUTRAL", "MILDLY_BEARISH", "BEARISH"]},
                "score": {"type": "integer", "enum": list(range(1, 11))},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "nifty_bias": {"type": "string", "enum": ["CALL", "PUT", "NEUTRAL"]},
                "summary": {"type": "string"},
                "drivers": {"type": "array", "items": drv},
                "risk_events": {"type": "array", "items": {"type": "string"}}}}


def headlines(cfg: dict, hours: int = 36, limit: int = 80) -> list[dict]:
    rc = RSSCollector(cfg, [])
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    urls = [(n, u) for n, u in cfg["rss"]["feeds"].items()]
    urls += [("google_news", cfg["rss"]["google_news"].format(query=quote_plus(q))) for q in QUERIES]
    seen, out = set(), []
    for name, url in urls:
        c = rc._get(url)
        if c is None:
            continue
        for e in feedparser.parse(c).entries:
            pub, title = _entry_time(e), (e.get("title") or "").strip()
            if not pub or not title or pub < since:
                continue
            key = re.sub(r"[^a-z0-9 ]", "", title.lower().rsplit(" - ", 1)[0])[:90]
            if key in seen:
                continue
            seen.add(key)
            out.append({"source": name, "published": pub, "headline": title, "url": e.get("link")})
    out.sort(key=lambda x: x["published"], reverse=True)
    return out[:limit]


def analyze(conn, llm, cfg: dict, hours: int = 36) -> dict:
    items = headlines(cfg, hours)
    now = datetime.now(IST)
    res: dict[str, Any] = {"as_of": now.isoformat(timespec="seconds"), "n_headlines": len(items),
                           "sources": sorted({i["source"] for i in items}), "items": items}
    if len(items) < 5:
        res["error"] = f"only {len(items)} headlines in the last {hours}h: not enough to judge"
        return res
    lines = [f"[{n}] {i['published'].astimezone(IST):%d %b %H:%M} | {i['source']} | {i['headline']}"
             for n, i in enumerate(items, 1)]
    user = f"As of {now:%d %b %Y %H:%M} IST. Headlines from the last {hours} hours:\n" + "\n".join(lines)
    key = hashlib.sha256("\x00".join([llm.model, PROMPT_VERSION, SYSTEM, user]).encode()).hexdigest()
    cached = db.cache_get(conn, key)
    if cached:
        out = json.loads(cached)
    else:
        r = llm.complete(SYSTEM, [{"role": "user", "content": user}], schema())
        out = json.loads(r.text)
        out["model"] = r.model
        db.cache_put(conn, key, "market", llm.model, json.dumps(out))
    out["drivers"] = [d | {"headline": items[d["id"] - 1]["headline"], "source": items[d["id"] - 1]["source"]}
                      for d in out["drivers"] if 1 <= d["id"] <= len(items)]
    res.update(out)
    return res


def render(r: dict) -> str:
    L = [f"# NIFTY 50 news sentiment — {r['as_of'][:16].replace('T', ' ')} IST",
         f"{r['n_headlines']} headlines (last 36h) from {', '.join(r['sources']) or 'none'}", ""]
    if r.get("error"):
        return "\n".join(L + [f"ERROR: {r['error']}"])
    L += [f"## Sentiment: **{r['sentiment']}** (**{r['score']}/10**, 1 bearish … 10 bullish; confidence {r['confidence']})",
          f"News bias for options: **{r['nifty_bias']}**", "", r["summary"], "", "### Drivers"]
    for d in r["drivers"]:
        L.append(f"- {'▲' if d['direction'] == 'bullish' else '▼'} {d['why']} — _{d['headline']}_ ({d['source']})")
    if r["risk_events"]:
        L += ["", "### Risk events / watch"] + [f"- {x}" for x in r["risk_events"]]
    L += ["", f"Model: {r.get('model')}. Live headlines only; news sentiment has no validated edge in your backtests "
              "(0 of 117 news signals validated). Context, not a signal."]
    return "\n".join(L)
