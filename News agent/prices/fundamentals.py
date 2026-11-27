"""Annual revenue from yfinance, stored point-in-time (FY end + reporting lag)."""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta

log = logging.getLogger(__name__)
REPORTING_LAG_DAYS = 60   # SEBI LODR: annual results within 60 days of FY end


def load_revenue(conn: sqlite3.Connection, symbol: str, suffix: str = ".NS") -> int:
    import yfinance as yf
    try:
        inc = yf.Ticker(symbol + suffix).income_stmt
    except Exception as e:   # yfinance raises many types on scrape failures
        log.warning("income_stmt %s failed: %s", symbol, e)
        return 0
    if inc is None or inc.empty or "Total Revenue" not in inc.index:
        log.warning("no Total Revenue for %s", symbol)
        return 0
    n = 0
    for col, val in inc.loc["Total Revenue"].items():
        if val != val:   # NaN
            continue
        fy_end = col.date()
        conn.execute("INSERT OR REPLACE INTO fundamentals VALUES (?,?,?,?)",
                     (symbol, fy_end.isoformat(),
                      (fy_end + timedelta(days=REPORTING_LAG_DAYS)).isoformat(), float(val) / 1e7))
        n += 1
    conn.commit()
    return n


def revenue_as_of(conn: sqlite3.Connection, symbol: str, as_of: datetime) -> float | None:
    """Latest annual revenue (crore) that was public before as_of."""
    row = conn.execute(
        "SELECT revenue_cr FROM fundamentals WHERE symbol=? AND available_from < ? "
        "ORDER BY fy_end DESC LIMIT 1", (symbol, as_of.date().isoformat())).fetchone()
    return row["revenue_cr"] if row else None
