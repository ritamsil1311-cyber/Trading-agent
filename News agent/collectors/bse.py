"""BSE corporate announcements collector.

Endpoint confirmed from the bseindia.com front-end bundle (see README "BSE endpoint notes"):
  GET {api_base}/AnnSubCategoryGetData/w?pageno=&strCat=-1&strPrevDate=YYYYMMDD
      &strScrip=<bse code>&strSearch=P&strToDate=YYYYMMDD&strType=C&subcategory=-1
Attachments: /xml-data/corpfiling/AttachLive/<ATTACHMENTNAME> (or AttachHis/ for older files).
"""
from __future__ import annotations

import io
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from collectors.base import IST, Collector, CollectorBlocked, Item, PoliteClient

log = logging.getLogger(__name__)


def parse_bse_time(s: str | None) -> datetime | None:
    """BSE timestamps are IST without offset, e.g. '2024-01-19T19:27:32.84'."""
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=IST)
        except ValueError:
            continue
    log.warning("unparseable BSE time %r", s)
    return None


PAGE_SIZE = 50  # observed: BSE returns 50 rows/page; Table1[0].ROWCNT is the total


def attachment_url(row: dict[str, Any], attach_live: str, attach_his: str) -> str | None:
    """Observed: PDFFLAG=1 files are only under AttachHis/ (AttachLive/ 404s); 0 => AttachLive/."""
    att = (row.get("ATTACHMENTNAME") or "").strip()
    if not att:
        return None
    return (attach_his if str(row.get("PDFFLAG")) == "1" else attach_live) + att


def parse_rows(payload: dict[str, Any], code_to_symbol: dict[str, str],
               attach_live: str, attach_his: str = "") -> list[Item]:
    out: list[Item] = []
    for row in payload.get("Table") or []:
        code = str(row.get("SCRIP_CD", "")).strip()
        symbol = code_to_symbol.get(code, code)
        # Dissemination time is when the market saw it; fall back to NEWS_DT.
        pub = parse_bse_time(row.get("DissemDT")) or parse_bse_time(row.get("NEWS_DT"))
        if pub is None:
            continue
        att_url = attachment_url(row, attach_live, attach_his or attach_live)
        # NEWSSUB is often boilerplate ("Announcement under Regulation 30 (LODR)-..."); HEADLINE is the
        # company's own one-liner. Keep both; the PDF text is appended to body later.
        sub = (row.get("NEWSSUB") or "").strip()
        head = (row.get("HEADLINE") or "").strip()
        cat = " / ".join(x.strip() for x in (row.get("CATEGORYNAME"), row.get("SUBCATNAME")) if x and x.strip())
        out.append(Item(
            id=f"bse:{row.get('NEWSID')}",
            symbol=symbol,
            source="bse",
            published_at=pub,
            headline=head or sub,
            body=sub if head and sub != head else "",
            url=att_url or row.get("NSURL"),
            category=cat or None,
            attachment_url=att_url,
        ))
    return out


def pdf_to_text(data: bytes, max_pages: int) -> str:
    import pdfplumber
    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages[:max_pages]:
            parts.append(page.extract_text() or "")
    return "\n".join(parts).strip()


class BSECollector(Collector):
    source = "bse"

    def __init__(self, cfg: dict[str, Any], symbols: dict[str, str],
                 client: PoliteClient | None = None) -> None:
        """symbols: NSE symbol -> BSE scrip code."""
        self.cfg = cfg["bse"]
        self.pdf_dir = Path(cfg["pdf_cache_dir"])
        self.symbols = symbols
        self.code_to_symbol = {v: k for k, v in symbols.items()}
        self.http = client or PoliteClient(
            cfg["http"], {"Referer": self.cfg["referer"], "Origin": self.cfg["referer"].rstrip("/")})

    def _page(self, code: str, start: date, end: date, page: int) -> dict[str, Any]:
        params = dict(pageno=page, strCat=-1, strPrevDate=start.strftime("%Y%m%d"), strScrip=code,
                      strSearch="P", strToDate=end.strftime("%Y%m%d"), strType="C", subcategory=-1)
        r = self.http.get(self.cfg["api_base"] + self.cfg["announcements_path"], params=params)
        if "json" not in r.headers.get("content-type", ""):
            raise CollectorBlocked(f"BSE returned non-JSON ({r.headers.get('content-type')})")
        return r.json()

    def fetch(self, symbol_or_all: str | None, since: date, until: date) -> list[Item]:
        codes = ([self.symbols[symbol_or_all]] if symbol_or_all else [""])
        items: list[Item] = []
        for code in codes:
            start = since
            while start <= until:
                end = min(until, start + timedelta(days=self.cfg["chunk_days"] - 1))
                page = 1
                while True:
                    payload = self._page(code, start, end, page)
                    rows = parse_rows(payload, self.code_to_symbol, self.cfg["attach_live"],
                                      self.cfg["attach_his"])
                    items.extend(rows)
                    total = int((payload.get("Table1") or [{}])[0].get("ROWCNT", 0) or 0)
                    if not rows or page * PAGE_SIZE >= total:
                        break
                    page += 1
                start = end + timedelta(days=1)
        log.info("BSE %s %s..%s: %d items", symbol_or_all or "ALL", since, until, len(items))
        return items

    def attach_text(self, item: Item) -> str:
        """Download the PDF attachment (cached on disk) and return its text. '' on failure."""
        if not item.attachment_url or not self.cfg.get("download_pdfs", True):
            return ""
        name = item.attachment_url.rsplit("/", 1)[-1]
        path = self.pdf_dir / name
        if not path.exists():
            data = None
            primary = item.attachment_url
            alt = [b + name for b in (self.cfg["attach_his"], self.cfg["attach_live"])
                   if b + name != primary]
            for url in [primary, *alt]:
                try:
                    r = self.http.get(url)
                    if r.content[:4] == b"%PDF":
                        data = r.content
                        break
                except (CollectorBlocked, RuntimeError, httpx.HTTPError) as e:
                    log.warning("attachment %s: %s", url, e)
            if data is None:
                return ""
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        try:
            return pdf_to_text(path.read_bytes(), self.cfg["max_pdf_pages"])
        except Exception as e:  # pdfplumber raises a variety of parser errors
            log.warning("pdf parse failed for %s: %s", name, e)
            return ""
