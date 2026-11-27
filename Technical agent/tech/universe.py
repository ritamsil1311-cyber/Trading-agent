"""Stock universes. Historical index membership is NOT available from free sources, so every universe
here is TODAY's list (survivorship-biased); audit.py measures how large that bias is.

nifty50  : symbols/nifty50.csv (shipped)
nifty500 : NSE's public constituent CSV, downloaded once to symbols/nifty500.csv; falls back to nifty50
liquid   : nifty500 filtered by 20-day median traded value (scanner)
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

import httpx

log = logging.getLogger(__name__)
NIFTY500_URLS = ["https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
                 "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"]


def _read(p: Path) -> list[dict]:
    with p.open() as fh:
        return [{"symbol": r["Symbol"].strip(), "industry": r.get("Industry", "").strip(),
                 "company": r.get("Company Name", "").strip()} for r in csv.DictReader(fh)]


def nifty500(root: Path, ua: str) -> list[dict] | None:
    p = root / "symbols" / "nifty500.csv"
    if p.exists():
        return _read(p)
    for url in NIFTY500_URLS:
        try:
            r = httpx.get(url, headers={"User-Agent": ua}, timeout=20, follow_redirects=True)
            if r.status_code == 200 and "Symbol" in r.text[:300]:
                p.write_text(r.text)
                return _read(p)
        except httpx.HTTPError as e:
            log.info("nifty500 list %s failed: %s", url, e)
    return None


def get(name: str, root: Path, cfg: dict) -> tuple[list[dict], str]:
    """Returns (members, note)."""
    n50 = _read(root / "symbols" / "nifty50.csv")
    if name == "nifty50":
        return n50, "today's Nifty 50 (survivorship-biased)"
    lst = nifty500(root, cfg["derivatives"]["user_agent"])
    if not lst:
        return n50, "Nifty 500 list unavailable; fell back to today's Nifty 50"
    return lst, "today's Nifty 500 (survivorship-biased, but not selected on large-cap success)"


def tickers(members: list[dict]) -> list[str]:
    return [f"{m['symbol']}.NS" for m in members]


def industry_map(members: list[dict]) -> dict[str, str]:
    return {f"{m['symbol']}.NS": m["industry"] for m in members}
