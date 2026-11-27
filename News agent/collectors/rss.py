"""News RSS collector (Economic Times, Moneycontrol, Business Standard, Livemint, Google News).

LIVE-ONLY: these feeds carry only the latest few dozen items, so history can't be backfilled and
coverage is incomplete. Items are stored with live_only=1 and excluded from backtests.
"""
from __future__ import annotations

import calendar
import logging
import re
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import quote_plus

import feedparser

from collectors.base import Collector, CollectorBlocked, Item, PoliteClient

log = logging.getLogger(__name__)


def _entry_time(e: Any) -> datetime | None:
    st = e.get("published_parsed") or e.get("updated_parsed")
    return datetime.fromtimestamp(calendar.timegm(st), tz=timezone.utc) if st else None


def build_matchers(symbols: list[dict[str, str]]) -> list[tuple[str, re.Pattern[str]]]:
    """Per symbol: case-insensitive company-name match, case-sensitive match for short acronyms."""
    out = []
    for s in symbols:
        pats = []
        base = re.sub(r"\b(ltd\.?|limited)\b", "", s["company_name"], flags=re.I).strip()
        pats.append(rf"(?i:\b{re.escape(base)}\b)")
        for a in filter(None, (s.get("aliases") or "").split("|")):
            a = a.strip()
            pats.append(rf"\b{re.escape(a)}\b" if a.isupper() else rf"(?i:\b{re.escape(a)}\b)")
        out.append((s["symbol"], re.compile("|".join(pats))))
    return out


def parse_feed(content: bytes, feed_name: str, matchers: list[tuple[str, re.Pattern[str]]],
               force_symbol: str | None = None) -> list[Item]:
    items: list[Item] = []
    for e in feedparser.parse(content).entries:
        pub = _entry_time(e)
        title = (e.get("title") or "").strip()
        if not pub or not title:
            continue
        summary = re.sub(r"<[^>]+>", " ", e.get("summary") or "")
        summary = re.sub(r"\s+", " ", summary).strip()
        if force_symbol:
            hits = [force_symbol]
        else:
            hits = [sym for sym, rx in matchers if rx.search(title)]
        for sym in hits:
            items.append(Item(id=f"rss:{feed_name}:{sym}:{e.get('id') or e.get('link')}", symbol=sym,
                              source=f"rss:{feed_name}", published_at=pub, headline=title,
                              body=summary if summary != title else "", url=e.get("link"),
                              category="news", live_only=True))
    return items


class RSSCollector(Collector):
    source = "rss"
    live_only = True

    def __init__(self, cfg: dict[str, Any], symbols: list[dict[str, str]],
                 client: PoliteClient | None = None) -> None:
        self.cfg = cfg["rss"]
        self.symbols = symbols
        self.matchers = build_matchers(symbols)
        self.http = client or PoliteClient(
            cfg["http"], {"Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8"})

    def _get(self, url: str) -> bytes | None:
        try:
            return self.http.get(url).content
        except (CollectorBlocked, RuntimeError, Exception) as e:   # one dead feed shouldn't stop the rest
            log.warning("feed %s failed: %s", url, e)
            return None

    def fetch(self, symbol_or_all: str | None, since: date, until: date) -> list[Item]:
        syms = [s for s in self.symbols if symbol_or_all in (None, s["symbol"])]
        matchers = [m for m in self.matchers if m[0] in {s["symbol"] for s in syms}]
        items: list[Item] = []
        for name, url in self.cfg["feeds"].items():
            if (c := self._get(url)) is not None:
                items += parse_feed(c, name, matchers)
        for s in syms:
            raw = s.get("news_query") or f'"{re.sub(r"(?i)\b(ltd\.?|limited)\b", "", s["company_name"]).strip()}"'
            q = quote_plus(raw)
            if (c := self._get(self.cfg["google_news"].format(query=q))) is not None:
                items += parse_feed(c, "google_news", matchers, force_symbol=s["symbol"])
        items = [i for i in items if since <= i.published_at.date() <= until]
        log.info("RSS %s: %d items (live-only)", symbol_or_all or "ALL", len(items))
        return items
