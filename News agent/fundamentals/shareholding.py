"""Promoter holding and pledges from BSE shareholding-pattern filings.

Endpoint (found in bseindia.com's front-end bundle, tested 2026-11-26):
  GET {api_base}/Corp_shpPromoterNGroup_ng/w?SCRIPCODE=<code>&QtrCode=<qtr_id>
Table[0].Fld_AuthoriseDate is when the filing was published (IST); Table1 rows are categories,
row Fld_Code == "STA1A2" is the promoter-group total (A = A1 + A2).
Quarter ids are sequential: observed 131 = Sep 2026, 130 = Jun 2026, 127 = Sep 2025.
"""
from __future__ import annotations

import logging
import sqlite3
from calendar import monthrange
from datetime import date, datetime
from typing import Any

from collectors.base import IST, CollectorBlocked, PoliteClient
from collectors.bse import parse_bse_time

log = logging.getLogger(__name__)
REF_QTR, REF_YEAR, REF_MONTH = 131, 2026, 9
PROMOTER_TOTAL = "STA1A2"


def quarter_end(qtr_id: int) -> date:
    m = REF_YEAR * 12 + (REF_MONTH - 1) - 3 * (REF_QTR - qtr_id)
    y, mo = divmod(m, 12)
    return date(y, mo + 1, monthrange(y, mo + 1)[1])


def latest_qtr_id(today: date) -> int:
    """Most recent quarter whose end is at least 21 days before today (LODR Reg 31 deadline)."""
    q = REF_QTR + 8
    while (today - quarter_end(q)).days < 21:
        q -= 1
    return q


def parse(payload: dict[str, Any]) -> dict[str, Any] | None:
    head = (payload.get("Table") or [{}])[0]
    pub = parse_bse_time(head.get("Fld_AuthoriseDate"))
    rows = payload.get("Table1") or []
    tot = next((r for r in rows if r.get("Fld_Code") == PROMOTER_TOTAL), None)
    if pub is None:
        return None
    if tot is None:
        # Observed (HDFC Bank): no promoter group -> only zero A1/A2 rows, no STA1A2 total.
        a_rows = [r for r in rows if str(r.get("Fld_Code", "")).startswith("A")]
        if a_rows and all(not r.get("Fld_TotalPercentageOf_A_B_C2") for r in a_rows):
            return {"published_at": pub, "promoter_pct": 0.0, "pledged_pct": 0.0, "encumbered_pct": 0.0}
        return None
    pct = tot.get("Fld_TotalPercentageOf_A_B_C2")
    pledged = tot.get("Fld_PledgeEncumberedPercentage")
    enc = tot.get("Fld_TotalencumberedPercentage")
    # When the company reports no pledge, BSE leaves these null; the header flag confirms.
    if pledged is None and head.get("Fld_IsPledge") is False:
        pledged = 0.0
    if enc is None and not any(head.get(k) for k in ("Fld_IsPledge", "Fld_IsNDU", "Fld_IsOtherEncumbrances")):
        enc = 0.0
    return {"published_at": pub, "promoter_pct": pct, "pledged_pct": pledged, "encumbered_pct": enc}


class ShareholdingLoader:
    def __init__(self, cfg: dict[str, Any], client: PoliteClient | None = None) -> None:
        self.base = cfg["bse"]["api_base"]
        self.http = client or PoliteClient(
            cfg["http"], {"Referer": cfg["bse"]["referer"], "Origin": cfg["bse"]["referer"].rstrip("/")})

    def fetch(self, code: str, qtr_id: int) -> dict[str, Any] | None:
        r = self.http.get(self.base + "/Corp_shpPromoterNGroup_ng/w",
                          params={"SCRIPCODE": code, "QtrCode": str(qtr_id)})
        if "json" not in r.headers.get("content-type", ""):
            return None
        return parse(r.json())

    def load(self, conn: sqlite3.Connection, symbol: str, code: str, n_quarters: int, today: date) -> int:
        if not code:
            return 0
        last = latest_qtr_id(today)
        known = {r[0] for r in conn.execute("SELECT qtr_id FROM shareholding WHERE symbol=?", (symbol,))}
        n = 0
        for q in range(last, last - n_quarters, -1):
            if q in known:
                continue
            try:
                rec = self.fetch(code, q)
            except CollectorBlocked:
                raise
            except Exception as e:
                log.warning("shareholding %s q%d: %s", symbol, q, e)
                continue
            if rec is None:
                continue
            conn.execute("INSERT OR REPLACE INTO shareholding VALUES (?,?,?,?,?,?,?)",
                         (symbol, q, quarter_end(q).isoformat(), rec["published_at"].astimezone(IST).isoformat(),
                          rec["promoter_pct"], rec["pledged_pct"], rec["encumbered_pct"]))
            n += 1
        conn.commit()
        return n


def as_of_rows(conn: sqlite3.Connection, symbol: str, as_of: datetime) -> list[sqlite3.Row]:
    """Shareholding filings published strictly before as_of, newest first."""
    rows = conn.execute("SELECT * FROM shareholding WHERE symbol=? ORDER BY qtr_id DESC", (symbol,)).fetchall()
    return [r for r in rows if datetime.fromisoformat(r["published_at"]) < as_of]
