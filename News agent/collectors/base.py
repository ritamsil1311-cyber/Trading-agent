"""Common collector interface, normalized item model, and a polite HTTP client."""
from __future__ import annotations

import hashlib
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


class CollectorBlocked(RuntimeError):
    """Raised when a source refuses access (403/401/bot wall). We stop rather than work around it."""


@dataclass
class Item:
    id: str
    symbol: str
    source: str
    published_at: datetime          # tz-aware, UTC
    headline: str
    body: str = ""
    url: str | None = None
    category: str | None = None
    live_only: bool = False
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    attachment_url: str | None = None

    @property
    def content_hash(self) -> str:
        # Attachment filename is part of identity: BSE has many distinct filings with identical
        # boilerplate headlines (e.g. Reg. 39(3) share-certificate notices) that differ only by PDF.
        att = (self.attachment_url or "").rsplit("/", 1)[-1]
        norm = re.sub(r"\s+", " ", f"{self.symbol}|{self.headline}|{self.body}|{att}".lower()).strip()
        return hashlib.sha256(norm.encode()).hexdigest()

    def __post_init__(self) -> None:
        if self.published_at.tzinfo is None:
            raise ValueError("published_at must be timezone-aware")
        self.published_at = self.published_at.astimezone(timezone.utc)


class Collector(ABC):
    source: str = "base"
    live_only: bool = False

    @abstractmethod
    def fetch(self, symbol_or_all: str | None, since: date, until: date) -> list[Item]:
        """Return normalized items published in [since, until]. symbol None means all."""


class PoliteClient:
    """httpx wrapper: browser-like headers, cookie session, per-host rate limit, retries w/ backoff.

    It never tries to defeat access controls: a 401/403 raises CollectorBlocked immediately.
    """

    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(self, cfg: dict[str, Any], extra_headers: dict[str, str] | None = None,
                 transport: httpx.BaseTransport | None = None) -> None:
        h = {
            "User-Agent": cfg["user_agent"],
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
        }
        h.update(extra_headers or {})
        self.client = httpx.Client(headers=h, timeout=cfg["timeout_s"], follow_redirects=True,
                                   transport=transport)
        self.max_retries: int = cfg["max_retries"]
        self.backoff: float = cfg["backoff_base_s"]
        self.min_interval: float = cfg["min_interval_s"]
        self._last: dict[str, float] = {}

    def _throttle(self, url: str) -> None:
        host = urlparse(url).netloc
        wait = self.min_interval - (time.monotonic() - self._last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.monotonic()

    def get(self, url: str, **kw: Any) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle(url)
            try:
                r = self.client.get(url, **kw)
            except httpx.TransportError as e:
                last_exc = e
                log.warning("GET %s failed (%s), attempt %d", url, e, attempt + 1)
            else:
                if r.status_code in (401, 403):
                    raise CollectorBlocked(
                        f"{urlparse(url).netloc} refused access (HTTP {r.status_code}). "
                        "Not retrying or working around it.")
                if r.status_code not in self.RETRY_STATUS:
                    r.raise_for_status()
                    return r
                last_exc = httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                log.warning("GET %s -> %d, attempt %d", url, r.status_code, attempt + 1)
            if attempt < self.max_retries:
                time.sleep(self.backoff * (2 ** attempt))
        raise RuntimeError(f"GET {url} failed after {self.max_retries + 1} attempts") from last_exc

    def close(self) -> None:
        self.client.close()
