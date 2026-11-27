from pathlib import Path

from collectors.rss import build_matchers, parse_feed

FIX = Path(__file__).parent / "fixtures"
SYMS = [{"symbol": "BEL", "company_name": "Bharat Electronics", "aliases": "BEL|Bharat Electronics"},
        {"symbol": "LT", "company_name": "Larsen & Toubro", "aliases": "L&T|Larsen"},
        {"symbol": "ITC", "company_name": "ITC", "aliases": "ITC"}]


def test_google_news_fixture_forced_symbol_live_only():
    items = parse_feed((FIX / "google_news_bel.xml").read_bytes(), "google_news",
                       build_matchers(SYMS), force_symbol="BEL")
    assert len(items) > 10
    assert all(i.live_only and i.symbol == "BEL" and i.source == "rss:google_news" for i in items)
    assert all(i.published_at.tzinfo is not None for i in items)


def test_general_feed_parses_and_matches_only_named_companies():
    items = parse_feed((FIX / "et_markets.xml").read_bytes(), "economic_times", build_matchers(SYMS))
    for i in items:
        assert i.symbol in {"BEL", "LT", "ITC"} and i.live_only


def test_matchers_word_boundaries_and_case():
    m = dict(build_matchers(SYMS))
    assert m["LT"].search("L&T bags mega order")
    assert m["BEL"].search("Bharat Electronics shares rise")
    assert not m["BEL"].search("Isabel said")             # word boundary
    assert not m["BEL"].search("bel air")                 # acronyms are case-sensitive
    assert not m["ITC"].search("switch")
