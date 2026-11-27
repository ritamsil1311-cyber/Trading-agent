"""F&O lot sizes from NSE's public fo_mktlots.csv (downloaded to symbols/fo_mktlots.csv).

The first expiry column is the near month. Missing symbol => not in F&O => no futures sizing (shorts impossible
beyond intraday cash).
"""
from __future__ import annotations

import csv
from pathlib import Path

import httpx

URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
INDEX_NAMES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}


def load(root: Path, ua: str, refresh: bool = False) -> dict:
    p = root / "symbols" / "fo_mktlots.csv"
    if refresh or not p.exists():
        try:
            r = httpx.get(URL, headers={"User-Agent": ua}, timeout=20, follow_redirects=True)
            if r.status_code == 200 and "SYMBOL" in r.text[:200].upper():
                p.write_text(r.text)
        except httpx.HTTPError:
            pass
    if not p.exists():
        return {"lots": {}, "near_month": None, "source": None}
    rows = list(csv.reader(p.open()))
    head = [h.strip() for h in rows[0]]
    near = head[2] if len(head) > 2 else None
    lots = {}
    for r in rows[1:]:
        if len(r) < 3:
            continue
        sym, v = r[1].strip(), r[2].strip()
        if sym and sym.upper() != "SYMBOL" and v.isdigit():
            lots[sym] = int(v)
    return {"lots": lots, "near_month": near, "source": URL, "file_mtime": p.stat().st_mtime}
