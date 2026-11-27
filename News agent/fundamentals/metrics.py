"""Point-in-time fundamentals, valuation and governance snapshot.

Every number in snapshot(conn, symbol, as_of) uses only rows that were public before as_of:
statements by available_from, shareholding by published_at, filings by published_at, prices by
sessions closed before as_of. Nothing here reads the clock.
"""
from __future__ import annotations

import logging
import re
import sqlite3
import statistics
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from fundamentals.shareholding import as_of_rows
from store import db

log = logging.getLogger(__name__)
CR = 1e7  # INR per crore

ITEMS = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "op_income": ["Operating Income", "EBIT"],
    "ebit": ["EBIT", "Operating Income"],
    "net_income": ["Net Income Common Stockholders", "Net Income"],
    "interest": ["Interest Expense", "Interest Expense Non Operating"],
    "equity": ["Stockholders Equity", "Common Stock Equity"],
    "debt": ["Total Debt"],
    "cash": ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"],
    "assets": ["Total Assets"],
    "cur_liab": ["Current Liabilities"],
    "ocf": ["Operating Cash Flow"],
    "fcf": ["Free Cash Flow"],
    "shares": ["Ordinary Shares Number", "Share Issued"],
    "capex": ["Capital Expenditure"],
}

# Serious flags first. Patterns were tuned on real Nifty 50 filings (2025-11..2026-11) after false positives:
# tax demand orders read as "regulator action", "Issuer Default Rating upgraded" read as "default",
# "Non-Independent Director" read as "independent director", and the LODR boilerplate every filing
# carries ("SEBI (Listing Obligations ...) Regulations") read as SEBI action.
RED_FLAGS = {
    "auditor_resignation": r"resignation of (the )?(statutory |secretarial )?auditor|auditors?\b.{0,30}resign",
    "default_or_delay": r"(?<!no )(?<!nil )\bdefault(?! rating)(?!s? rating)\b(?!.{0,15}\b(rating|IDR)\b)|delay in (payment|servicing)|non[- ]payment of",
    "regulator_action": r"\b(SEBI|RBI|Reserve Bank|SFIO|Enforcement Directorate|NCLT|CCI)\b.{0,80}\b(order|penalt|show[- ]cause|direction|restrain|debar|ban|adjudicat|investigat)",
    "fraud_or_forensic": r"\bfraud\b|forensic",
    "rating_downgrade": r"downgrad|rating watch with negative|outlook.{0,20}negative",
    "kmp_exit": r"resign\w*.{0,60}\b(chief financial officer|CFO|chief executive|CEO|managing director|whole[- ]time director|chairman|chairperson|(?<!non[- ])independent director)\b",
    "promoter_encumbrance": r"creation of pledge|invocation of pledge|pledge of shares|encumbrance by promoter",
    "tax_or_penalty_order": (r"show[- ]cause|penalt|demand order|adjudicat|tax demand|"
                             r"order\b.{0,30}\b(Deputy|Assistant|Joint|Additional|Principal)?\s*Commissioner|"
                             r"\b(GST|income[- ]tax|customs|excise)\b.{0,40}\border"),   # usually minor
}
MINOR_FLAGS = {"tax_or_penalty_order"}
BOILERPLATE = re.compile(
    r"SEBI \(Listing Obligations and Disclosure Requirements\),? Regulations,? 2015|Regulation 30 \(LODR\)|"
    r"Regulations? \d+[\w() ,]*? of (the )?(\(?'?)SEBI\b[^|]{0,40}?(Regulations?|LODR)?|"
    r"\bLODR\b|SEBI \(Substantial Acquisition of Shares (and|&) Takeovers\) Regulations,? 2011|"
    r"SEBI \(Prohibition of Insider Trading\) Regulations,? 2015", re.I)
# A regulator or tribunal *approving* something (an appointment, an investment, a merger scheme,
# a resolution plan) is routine, not a red flag. Observed on HDFCBANK, AXISBANK, CIPLA, RELIANCE, SHRIRAMFIN.
BENIGN_REGULATOR = re.compile(
    r"\b(approv\w*|accorded|no[- ]objection|sanction\w*)\b|\b(scheme|merger|amalgamation|arrangement|"
    r"resolution plan|demerger)\b", re.I)
SUBSIDIARY = re.compile(r"\b(subsidiary|subsidiaries)\b|board of directors of [A-Z][\w&. ]+(Limited|Ltd)", re.I)


# ------------------------------------------------------------------ data access (point-in-time)

def statements(conn: sqlite3.Connection, symbol: str, as_of: datetime, freq: str) -> pd.DataFrame:
    """Wide frame (index=period_end ascending, columns=item) of rows filed before as_of."""
    rows = conn.execute(
        "SELECT period_end, item, value FROM financials WHERE symbol=? AND freq=? AND available_from < ?",
        (symbol, freq, as_of.date().isoformat())).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["period_end", "item", "value"])
    return df.pivot_table(index="period_end", columns="item", values="value", aggfunc="last").sort_index()


NON_MONEY = {"Ordinary Shares Number", "Share Issued", "Basic Average Shares", "Diluted Average Shares",
             "Treasury Shares Number", "Tax Rate For Calcs"}
FX_SYMBOL = "INR=X"   # yfinance USD/INR


def fx_at(conn: sqlite3.Connection, day: str) -> float | None:
    row = conn.execute("SELECT close FROM prices WHERE symbol=? AND date<=? ORDER BY date DESC LIMIT 1",
                       (FX_SYMBOL, day)).fetchone()
    return float(row["close"]) if row else None


def to_inr(df: pd.DataFrame, conn: sqlite3.Connection) -> pd.DataFrame:
    out = df.copy()
    for end in out.index:
        rate = fx_at(conn, end)
        if rate is None:
            raise ValueError(f"no USD/INR rate on or before {end}; load {FX_SYMBOL} prices")
        money = [c for c in out.columns if c not in NON_MONEY and not c.endswith("EPS")]
        out.loc[end, money] = out.loc[end, money] * rate
    return out


def reporting_currency(conn: sqlite3.Connection, symbol: str, a: pd.DataFrame, price: float | None) -> str:
    """'USD' only if yfinance labels it non-INR AND the numbers confirm it.

    Observed 2026-11-26: INFY is labelled USD and is USD; HCLTECH is labelled USD but reports INR.
    Test: price-to-sales is implausible as reported (>50x) but plausible after FX conversion.
    """
    row = conn.execute("SELECT financial_currency FROM company_info WHERE symbol=?", (symbol,)).fetchone()
    if not row or row["financial_currency"] in (None, "INR") or a.empty or not price:
        return "INR"
    rev, sh = last(col(a, "revenue")), last(col(a, "shares"))
    rate = fx_at(conn, a.index[-1])
    if not rev or not sh or not rate or rev <= 0:
        return "INR"
    ps_raw, ps_fx = price * sh / rev, price * sh / (rev * rate)
    return "USD" if ps_raw > 50 and 0.1 <= ps_fx <= 50 else "INR"


def col(df: pd.DataFrame, key: str) -> pd.Series:
    for name in ITEMS[key]:
        if name in df.columns and df[name].notna().any():
            return df[name]
    return pd.Series(dtype=float)


def last(s: pd.Series) -> float | None:
    s = s.dropna()
    return float(s.iloc[-1]) if len(s) else None


def is_financial(conn: sqlite3.Connection, symbol: str) -> bool:
    row = conn.execute("SELECT sector FROM company_info WHERE symbol=?", (symbol,)).fetchone()
    return bool(row and row["sector"] == "Financial Services")


def sector_of(conn: sqlite3.Connection, symbol: str) -> str | None:
    row = conn.execute("SELECT sector FROM company_info WHERE symbol=?", (symbol,)).fetchone()
    return row["sector"] if row else None


def industry_of(conn: sqlite3.Connection, symbol: str) -> str | None:
    row = conn.execute("SELECT industry FROM company_info WHERE symbol=?", (symbol,)).fetchone()
    return row["industry"] if row else None


def price_before(conn: sqlite3.Connection, symbol: str, as_of: datetime) -> tuple[float | None, str | None]:
    from analyze.analyzer import bars_closed_before
    px = bars_closed_before(db.get_prices(conn, symbol), as_of)
    if px.empty:
        return None, None
    return float(px["close"].iloc[-1]), px.index[-1].date().isoformat()


# ------------------------------------------------------------------ calculations

def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None or x != x else round(float(x), nd)


def cagr(s: pd.Series, years: int) -> float | None:
    s = s.dropna()
    if len(s) < years + 1:
        years = len(s) - 1
    if years < 2:
        return None
    a, b = float(s.iloc[-1 - years]), float(s.iloc[-1])
    if a <= 0 or b <= 0:
        return None
    return 100 * ((b / a) ** (1 / years) - 1)


def ttm_net_income(q: pd.DataFrame, a: pd.DataFrame) -> tuple[float | None, str]:
    """Trailing-12-month net income from the last 4 quarters if they are newer than the last annual."""
    qni = col(q, "net_income").dropna() if not q.empty else pd.Series(dtype=float)
    ani = col(a, "net_income").dropna() if not a.empty else pd.Series(dtype=float)
    if len(qni) >= 4:
        ends = pd.to_datetime(qni.index[-4:])
        contiguous = all(70 <= (ends[i + 1] - ends[i]).days <= 100 for i in range(3))
        newer = ani.empty or ends[-1] > pd.Timestamp(ani.index[-1])
        if contiguous and newer:
            return float(qni.iloc[-4:].sum()), f"TTM to {ends[-1].date()}"
    if len(ani):
        return float(ani.iloc[-1]), f"FY to {ani.index[-1]}"
    return None, "none"


def reverse_dcf_growth(ev: float, fcf0: float, r: float, g_term: float, years: int = 10) -> float | None:
    """FCF growth rate (yrs 1-10) that makes the DCF equal today's enterprise value."""
    if fcf0 <= 0 or ev <= 0:
        return None

    def value(g: float) -> float:
        pv, f = 0.0, fcf0
        for t in range(1, years + 1):
            f *= 1 + g
            pv += f / (1 + r) ** t
        return pv + f * (1 + g_term) / (r - g_term) / (1 + r) ** years

    lo, hi = -0.5, 1.0
    if value(lo) > ev:
        return lo * 100
    if value(hi) < ev:
        return None   # implies >100%/yr: effectively "priced for perfection"
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if value(mid) < ev else (lo, mid)
    return 100 * (lo + hi) / 2


def pe_history(conn: sqlite3.Connection, symbol: str, as_of: datetime, usd: bool = False) -> list[float]:
    """Month-end P/E using, at each month end, only the annual net income/shares filed by then."""
    px = db.get_prices(conn, symbol, until_date=(as_of.date() - timedelta(days=1)).isoformat())
    if px.empty:
        return []
    rows = conn.execute(
        "SELECT period_end, available_from, item, value FROM financials "
        "WHERE symbol=? AND freq='annual' AND item IN (%s)" % ",".join("?" * (len(ITEMS["net_income"]) + len(ITEMS["shares"]))),
        (symbol, *ITEMS["net_income"], *ITEMS["shares"])).fetchall()
    out = []
    for d, close in px["close"].resample("ME").last().dropna().items():
        avail = [r for r in rows if r["available_from"] < d.date().isoformat()]
        if not avail:
            continue
        latest_end = max(r["period_end"] for r in avail)
        vals = {r["item"]: r["value"] for r in avail if r["period_end"] == latest_end}
        ni = next((vals[i] for i in ITEMS["net_income"] if i in vals), None)
        sh = next((vals[i] for i in ITEMS["shares"] if i in vals), None)
        if ni and sh and ni > 0:
            if usd:
                rate = fx_at(conn, latest_end)
                if not rate:
                    continue
                ni *= rate
            out.append(close * sh / ni)
    return out


def red_flags(conn: sqlite3.Connection, symbol: str, as_of: datetime, days: int = 365) -> list[str]:
    items = db.get_announcements(conn, symbol=symbol, before=as_of, since=as_of - timedelta(days=days))
    hits: dict[str, list[str]] = {}
    for r in items:
        if r["source"] != "bse":
            continue
        text = BOILERPLATE.sub(" ", f"{r['category'] or ''} | {r['headline']} | {(r['body'] or '')[:300]}")
        for name, pat in RED_FLAGS.items():
            if name == "kmp_exit" and SUBSIDIARY.search(text):
                continue
            if name == "regulator_action" and BENIGN_REGULATOR.search(text):
                continue
            if re.search(pat, text, re.I):
                hits.setdefault(name, []).append(f"{r['published_at'][:10]}: {r['headline'][:90]}")
                break   # one flag per filing, most serious first
    return [f"{k}{' (minor)' if k in MINOR_FLAGS else ''} x{len(v)} (latest {v[-1]})" for k, v in hits.items()]


# ------------------------------------------------------------------ snapshot

def snapshot(conn: sqlite3.Connection, symbol: str, as_of: datetime, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    cfg = cfg or {}
    a = statements(conn, symbol, as_of, "annual")
    q = statements(conn, symbol, as_of, "quarterly")
    fin = is_financial(conn, symbol)
    missing: list[str] = []
    price, px_date = price_before(conn, symbol, as_of)
    currency = reporting_currency(conn, symbol, a, price)
    if currency == "USD":
        a = to_inr(a, conn)
        q = to_inr(q, conn) if not q.empty else q
    s: dict[str, Any] = {"symbol": symbol, "as_of": as_of.isoformat(), "sector": sector_of(conn, symbol),
                         "industry": industry_of(conn, symbol), "financial_sector": fin,
                         "statements_currency": "USD (converted to INR at period-end FX)" if currency == "USD" else "INR"}

    # --- 1. health
    rev, ni = col(a, "revenue"), col(a, "net_income")
    s["annual_years"] = int(len(rev.dropna()))
    s["revenue_cagr_3y_pct"] = _r(cagr(rev, 3))
    s["net_margin_pct"] = _r(100 * last(ni) / last(rev)) if last(rev) and last(ni) is not None else None
    s["profitable_years"] = f"{int((ni.dropna() > 0).sum())}/{len(ni.dropna())}" if len(ni.dropna()) else None
    eq, assets = col(a, "equity").dropna(), col(a, "assets").dropna()
    s["roe_pct"] = _r(100 * last(ni) / eq.iloc[-2:].mean()) if len(eq) and last(ni) is not None else None
    if fin:
        s["roa_pct"] = _r(100 * last(ni) / assets.iloc[-2:].mean()) if len(assets) and last(ni) is not None else None
    else:
        op = col(a, "op_income")
        margins = (100 * op / rev).dropna()
        s["op_margin_pct"] = _r(last(margins))
        s["op_margin_3y_avg_pct"] = _r(margins.iloc[-3:].mean()) if len(margins) else None
        s["op_margin_trend_pp"] = _r(margins.iloc[-1] - margins.iloc[-3]) if len(margins) >= 3 else None
        debt, cash = last(col(a, "debt")), last(col(a, "cash"))
        s["debt_to_equity"] = _r(debt / last(eq)) if debt is not None and len(eq) else None
        ebit, intr = last(col(a, "ebit")), last(col(a, "interest"))
        s["interest_coverage"] = _r(ebit / abs(intr), 1) if ebit is not None and intr else None
        s["net_cash_cr"] = _r(((cash or 0) - (debt or 0)) / CR, 0) if cash is not None or debt is not None else None
        cl = last(col(a, "cur_liab"))
        s["roce_pct"] = _r(100 * ebit / (last(assets) - cl)) if ebit is not None and cl and len(assets) else None
        ocf = last(col(a, "ocf"))
        s["ocf_to_net_income"] = _r(ocf / last(ni)) if ocf is not None and last(ni) else None
        s["fcf_cr"] = _r(last(col(a, "fcf")) / CR, 0) if last(col(a, "fcf")) is not None else None
        fcf3 = col(a, "fcf").dropna().iloc[-3:]
        s["fcf_3y_avg_cr"] = _r(fcf3.mean() / CR, 0) if len(fcf3) else None
        capex = last(col(a, "capex"))
        s["capex_to_ocf_pct"] = _r(100 * abs(capex) / ocf, 0) if capex is not None and ocf and ocf > 0 else None

    # --- 2. valuation
    shares = last(col(q, "shares")) if not q.empty and last(col(q, "shares")) else last(col(a, "shares"))
    earn, basis = ttm_net_income(q, a)
    s["price"], s["price_date"], s["earnings_basis"] = _r(price), px_date, basis
    mcap = price * shares if price and shares else None
    s["mcap_cr"] = _r(mcap / CR, 0) if mcap else None
    s["pe"] = _r(mcap / earn, 1) if mcap and earn and earn > 0 else None
    s["pb"] = _r(mcap / last(eq), 2) if mcap and len(eq) else None
    eps_g = cagr(ni, 3)
    s["eps_cagr_3y_pct"] = _r(eps_g)
    s["peg"] = _r(s["pe"] / eps_g, 2) if s["pe"] and eps_g and eps_g > 0 else None
    hist = pe_history(conn, symbol, as_of, usd=(currency == "USD"))
    if s["pe"] and len(hist) >= 12:
        s["pe_hist_median"] = _r(statistics.median(hist), 1)
        s["pe_hist_percentile"] = _r(100 * sum(h <= s["pe"] for h in hist) / len(hist), 0)
        s["pe_hist_months"] = len(hist)
    else:
        missing.append("P/E history (<12 months of point-in-time data)")
    if not fin and mcap and s.get("fcf_3y_avg_cr") is not None:
        # Base on 3-year average FCF so one heavy-capex year doesn't dominate.
        base = s["fcf_3y_avg_cr"] * CR
        if base <= 0:
            s["implied_fcf_growth_10y_pct"] = "n/a (3y avg FCF <= 0: heavy capex or weak cash flow)"
        else:
            ev = mcap - (s.get("net_cash_cr") or 0) * CR
            g = reverse_dcf_growth(ev, base, cfg.get("discount_rate", 0.12), cfg.get("terminal_growth", 0.05))
            s["implied_fcf_growth_10y_pct"] = _r(g, 1) if g is not None else ">100 (priced for perfection)"

    # --- 3. governance & ownership
    sh = as_of_rows(conn, symbol, as_of)
    if sh:
        s["promoter_pct"] = _r(sh[0]["promoter_pct"])
        s["shareholding_quarter"] = sh[0]["quarter_end"]
        s["pledged_pct_of_promoter"] = _r(sh[0]["pledged_pct"])
        s["encumbered_pct_of_promoter"] = _r(sh[0]["encumbered_pct"])
        if len(sh) >= 5 and sh[4]["promoter_pct"] is not None and sh[0]["promoter_pct"] is not None:
            s["promoter_change_4q_pp"] = _r(sh[0]["promoter_pct"] - sh[4]["promoter_pct"])
    else:
        missing.append("shareholding pattern")
    s["red_flags_12m"] = red_flags(conn, symbol, as_of, cfg.get("red_flag_days", 365))
    if sh and sh[0]["promoter_pct"] == 0:
        s["promoter_note"] = "no promoter group (widely held)"
    warn = data_quality(conn, symbol, as_of, s)
    if warn:
        s["data_quality_warnings"] = warn
    if s["annual_years"] == 0:
        missing.append("financial statements")
    s["not_covered"] = missing + ["management pay & capital-allocation track record",
                                  "related-party transaction detail", "competitive moat"]
    return s


def data_quality(conn: sqlite3.Connection, symbol: str, as_of: datetime, s: dict[str, Any]) -> list[str]:
    """Live-only cross-check of our statement-derived ratios against yfinance's own current ratios.

    Skipped unless as_of is within 7 days of when those ratios were fetched, so backtests never use them.
    """
    row = conn.execute("SELECT updated_at, yf_price_to_book, yf_roe FROM company_info WHERE symbol=?",
                       (symbol,)).fetchone()
    if not row or not row["updated_at"]:
        return []
    if abs((datetime.fromisoformat(row["updated_at"]) - as_of).days) > 7:
        return []
    out = []
    if row["yf_price_to_book"] and s.get("pb") and abs(s["pb"] / row["yf_price_to_book"] - 1) > 0.25:
        out.append(f"P/B from statements {s['pb']} vs yfinance summary {round(row['yf_price_to_book'], 2)}: "
                   "book value data disagree, treat P/B and ROE as uncertain")
    if row["yf_roe"] and s.get("roe_pct") and abs(s["roe_pct"] / (100 * row["yf_roe"]) - 1) > 0.25:
        out.append(f"ROE from statements {s['roe_pct']}% vs yfinance summary {round(100 * row['yf_roe'], 1)}%")
    return out


def add_peer_medians(snaps: list[dict[str, Any]]) -> None:
    """Attach same-sector medians (within the analysed universe) to each snapshot, in place."""
    def group(s: dict[str, Any]) -> list[dict[str, Any]]:
        ind = [p for p in snaps if p["symbol"] != s["symbol"] and s.get("industry") and p.get("industry") == s["industry"]]
        if len(ind) >= 2:
            s["peer_group"] = f"industry: {s['industry']}"
            return ind
        s["peer_group"] = f"sector: {s.get('sector')}"
        return [p for p in snaps if p["symbol"] != s["symbol"] and p.get("sector") == s.get("sector")]

    for s in snaps:
        peers = group(s)
        s["n_peers"] = len(peers)
        s["peers"] = ",".join(p["symbol"] for p in peers)[:120]
        for k in ("pe", "pb", "roe_pct"):
            vals = [p[k] for p in peers if isinstance(p.get(k), (int, float)) and p[k] > 0]
            s[f"peer_median_{k}"] = _r(statistics.median(vals), 1) if len(vals) >= 2 else None


def format_snapshot(s: dict[str, Any]) -> str:
    """Compact text block for the LLM prompt."""
    skip = {"symbol", "as_of", "not_covered", "red_flags_12m"}
    kv = [f"{k}={v}" for k, v in s.items() if k not in skip and v is not None]
    lines = ["; ".join(kv)]
    lines.append("red flags (BSE filings, 12m): " + ("; ".join(s["red_flags_12m"]) or "none found"))
    lines.append("not covered by data: " + "; ".join(s["not_covered"]))
    return "\n".join(lines)
