import json
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest

from collectors.base import CollectorBlocked, Item, PoliteClient
from collectors.bse import BSECollector, parse_bse_time, parse_rows
from store import db

FIX = Path(__file__).parent / "fixtures"
LIVE = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"
HIS = "https://www.bseindia.com/xml-data/corpfiling/AttachHis/"
HTTP_CFG = dict(user_agent="test", timeout_s=5, max_retries=2, backoff_base_s=0, min_interval_s=0)


def load(name):
    return json.loads((FIX / name).read_text())


def test_parse_bse_time_is_ist():
    dt = parse_bse_time("2024-03-28T16:09:17.493")
    assert dt.utcoffset().total_seconds() == 5.5 * 3600
    assert dt.astimezone(timezone.utc).hour == 10


def test_parse_rows_real_fixture():
    items = parse_rows(load("bse_bel_2024q1_p1.json"), {"500049": "BEL"}, LIVE, HIS)
    assert len(items) == 24
    it = items[0]
    assert it.symbol == "BEL" and it.source == "bse"
    assert it.published_at.tzinfo is not None
    assert it.published_at == datetime(2024, 3, 28, 10, 39, 17, 493000, tzinfo=timezone.utc)
    assert it.category == "Insider Trading / SAST / Closure of Trading Window"
    # PDFFLAG=1 -> AttachHis (observed: AttachLive 404s for these)
    assert it.attachment_url.startswith(HIS)
    assert all(i.id.startswith("bse:") for i in items)


def test_dedupe_keeps_distinct_filings_with_same_headline():
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    a = Item(id="1", symbol="X", source="bse", published_at=t, headline="Loss of certificate",
             attachment_url=HIS + "a.pdf")
    b = Item(id="2", symbol="X", source="bse", published_at=t, headline="Loss of certificate",
             attachment_url=HIS + "b.pdf")
    c = Item(id="3", symbol="X", source="rss", published_at=t, headline="Loss of  CERTIFICATE",
             attachment_url=HIS + "a.pdf")
    conn = db.connect(":memory:")
    assert db.insert_items(conn, [a, b, c]) == 2      # c is a re-post of a (case/space-insensitive)


def test_naive_published_at_rejected():
    with pytest.raises(ValueError):
        Item(id="1", symbol="X", source="bse", published_at=datetime(2024, 1, 1), headline="h")


def _client(handler):
    return PoliteClient(HTTP_CFG, transport=httpx.MockTransport(handler))


def test_client_raises_blocked_on_403_without_retry():
    calls = []
    def h(req):
        calls.append(1); return httpx.Response(403, text="Access Denied")
    with pytest.raises(CollectorBlocked):
        _client(h).get("https://api.example.com/x")
    assert len(calls) == 1


def test_client_retries_5xx_then_succeeds():
    seq = iter([503, 503, 200])
    def h(req):
        return httpx.Response(next(seq), json={"ok": True})
    assert _client(h).get("https://api.example.com/x").json() == {"ok": True}


def test_bse_fetch_paginates_using_rowcnt():
    p1 = load("bse_reliance_2024h1_p2.json")         # 50 rows, ROWCNT 194
    pages = {1: p1, 2: p1, 3: p1, 4: {"Table": p1["Table"][:44], "Table1": p1["Table1"]}}
    seen = []
    def h(req):
        pg = int(req.url.params["pageno"]); seen.append(pg)
        return httpx.Response(200, json=pages[pg])
    cfg = {"bse": dict(api_base="https://api.bseindia.com/BseIndiaAPI/api",
                       announcements_path="/AnnSubCategoryGetData/w", attach_live=LIVE, attach_his=HIS,
                       referer="https://www.bseindia.com/", chunk_days=365, max_pdf_pages=5),
           "pdf_cache_dir": "/tmp/unused", "http": HTTP_CFG}
    col = BSECollector(cfg, {"RELIANCE": "500325"}, client=_client(h))
    items = col.fetch("RELIANCE", date(2024, 1, 1), date(2024, 6, 30))
    assert seen == [1, 2, 3, 4]
    assert len(items) == 194


def test_bse_non_json_is_treated_as_blocked():
    def h(req):
        return httpx.Response(200, text="<html>bot wall</html>", headers={"content-type": "text/html"})
    cfg = {"bse": dict(api_base="https://x", announcements_path="/a", attach_live=LIVE, attach_his=HIS,
                       referer="https://www.bseindia.com/", chunk_days=365, max_pdf_pages=5),
           "pdf_cache_dir": "/tmp/unused", "http": HTTP_CFG}
    with pytest.raises(CollectorBlocked):
        BSECollector(cfg, {"A": "1"}, client=_client(h)).fetch("A", date(2024, 1, 1), date(2024, 1, 2))
