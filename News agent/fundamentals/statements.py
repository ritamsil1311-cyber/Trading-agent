"""Financial statements and sector info from yfinance, stored point-in-time."""
from __future__ import annotations

import logging
import math
import sqlite3
from datetime import timedelta

from store.db import utcnow_iso

log = logging.getLogger(__name__)

# SEBI LODR: quarterly results within 45 days of quarter end; annual (Q4) within 60 days.
LAG_DAYS = {"annual": 60, "quarterly": 45}


def _store(conn: sqlite3.Connection, symbol: str, freq: str, statement: str, df) -> int:
    if df is None or getattr(df, "empty", True):
        return 0
    rows = []
    for col in df.columns:
        end = col.date()
        avail = (end + timedelta(days=LAG_DAYS[freq])).isoformat()
        for item, val in df[col].items():
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            rows.append((symbol, freq, statement, end.isoformat(), avail, str(item), float(val)))
    conn.executemany("INSERT OR REPLACE INTO financials VALUES (?,?,?,?,?,?,?)", rows)
    return len(rows)


def load(conn: sqlite3.Connection, symbol: str, suffix: str = ".NS") -> int:
    import yfinance as yf
    tk = yf.Ticker(symbol + suffix)
    n = 0
    try:
        for freq, (inc, bs, cf) in {
            "annual": (tk.income_stmt, tk.balance_sheet, tk.cashflow),
            "quarterly": (tk.quarterly_income_stmt, tk.quarterly_balance_sheet, tk.quarterly_cashflow),
        }.items():
            n += _store(conn, symbol, freq, "income", inc)
            n += _store(conn, symbol, freq, "balance", bs)
            n += _store(conn, symbol, freq, "cashflow", cf)
    except Exception as e:   # yfinance scraping raises many exception types
        log.warning("statements %s failed: %s", symbol, e)
    try:
        info = tk.info or {}
        conn.execute("INSERT OR REPLACE INTO company_info VALUES (?,?,?,?,?,?,?)",
                     (symbol, info.get("sector"), info.get("industry"), utcnow_iso(),
                      info.get("priceToBook"), info.get("returnOnEquity"), info.get("financialCurrency")))
    except Exception as e:
        log.warning("info %s failed: %s", symbol, e)
    conn.commit()
    log.info("statements %s: %d line items", symbol, n)
    return n
