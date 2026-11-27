"""NSE event calendar (no paid news APIs).

Expiries: ACTUAL dates from the F&O bhavcopy wherever it was fetched (monthly = index-futures expiries, weekly =
other option expiries). Outside bhavcopy coverage a RULE calendar is used and labelled Source='rule':
  monthly = last Thursday (last Tuesday for expiries on/after 2025-09-01), weekly NIFTY from 2019-02-11 every
  Thursday (Tuesday from 2025-09-01); a holiday moves the expiry to the previous trading day.
RBI MPC and Union Budget dates are SEED lists typed from memory and marked Verified=False: check them against
rbi.org.in / indiabudget.gov.in before relying on them. RBI dates after 2025-12 are not included.
Gap days are computed from official daily NIFTY: |Open_t / Close_{t-1} - 1| > 1% (known at 09:15 on day t).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

TUESDAY_FROM = date(2025, 9, 1)
WEEKLY_FROM = date(2019, 2, 11)

RBI_MPC_SEED = [  # decision-announcement days; includes off-cycle 2020-03-27, 2020-05-22, 2022-05-04
    "2016-10-04", "2016-12-07", "2017-02-08", "2017-04-06", "2017-06-07", "2017-08-02", "2017-10-04", "2017-12-06",
    "2018-02-07", "2018-04-05", "2018-06-06", "2018-08-01", "2018-10-05", "2018-12-05", "2019-02-07", "2019-04-04",
    "2019-06-06", "2019-08-07", "2019-10-04", "2019-12-05", "2020-02-06", "2020-03-27", "2020-05-22", "2020-08-06",
    "2020-10-09", "2020-12-04", "2021-02-05", "2021-04-07", "2021-06-04", "2021-08-06", "2021-10-08", "2021-12-08",
    "2022-02-10", "2022-04-08", "2022-05-04", "2022-06-08", "2022-08-05", "2022-09-30", "2022-12-07", "2023-02-08",
    "2023-04-06", "2023-06-08", "2023-08-10", "2023-10-06", "2023-12-08", "2024-02-08", "2024-04-05", "2024-06-07",
    "2024-08-08", "2024-10-09", "2024-12-06", "2025-02-07", "2025-04-09", "2025-06-06", "2025-08-06", "2025-10-01",
    "2025-12-05"]
BUDGET_SEED = {  # date -> note
    "2008-02-29": "", "2009-02-16": "interim", "2009-07-06": "", "2010-02-26": "", "2011-02-28": "", "2012-03-16": "",
    "2013-02-28": "", "2014-02-17": "interim", "2014-07-10": "", "2015-02-28": "Saturday session", "2016-02-29": "",
    "2017-02-01": "", "2018-02-01": "", "2019-02-01": "interim", "2019-07-05": "", "2020-02-01": "Saturday session",
    "2021-02-01": "", "2022-02-01": "", "2023-02-01": "", "2024-02-01": "interim", "2024-07-23": "",
    "2025-02-01": "Saturday session", "2026-02-01": "Sunday"}


def _expiry_weekday(d: date) -> int:
    return 1 if d >= TUESDAY_FROM else 3


def _prev_trading(d: date, tdays: set, lo: date, hi: date) -> tuple[date, bool]:
    """Move back to a trading day. Outside the known calendar no adjustment is possible (flag False)."""
    if not (lo <= d <= hi):
        return d, False
    while d not in tdays and d >= lo:
        d -= timedelta(days=1)
    return d, True


def rule_monthly(y: int, m: int, tdays: set, lo: date, hi: date) -> date:
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    wd = _expiry_weekday(last)
    d = last - timedelta(days=(last.weekday() - wd) % 7)
    if d.weekday() != _expiry_weekday(d):      # month straddling the switch
        d = last - timedelta(days=(last.weekday() - _expiry_weekday(d)) % 7)
    return _prev_trading(d, tdays, lo, hi)[0]


def rule_weekly(start: date, end: date, tdays: set, lo: date, hi: date) -> list[date]:
    out, d = [], max(start, WEEKLY_FROM)
    while d <= end:
        if d.weekday() == _expiry_weekday(d):
            out.append(_prev_trading(d, tdays, lo, hi)[0])
        d += timedelta(days=1)
    return out


def expiry_calendar(tdays: list[date], derivs: pd.DataFrame | None) -> pd.DataFrame:
    """-> DataFrame[Date, Kind(monthly|weekly), Source(bhavcopy|rule)] over the trading-day range."""
    ts = set(tdays)
    lo, hi = min(tdays), max(tdays)
    rows = []
    cov_lo = cov_hi = None
    if derivs is not None and len(derivs):
        cov_lo, cov_hi = derivs.index.min().date(), derivs.index.max().date()
        fut = {date.fromisoformat(x) for s in derivs["Fut_Expiries"].dropna() for x in s.split(",")}
        opt = {date.fromisoformat(x) for s in derivs["Opt_Expiries"].dropna() for x in s.split(",")}
        for d in sorted(opt | fut):
            if cov_lo <= d <= cov_hi:
                rows.append((d, "monthly" if d in fut else "weekly", "bhavcopy"))
    def covered(d):
        return cov_lo is not None and cov_lo <= d <= cov_hi
    y, m = lo.year, lo.month
    while date(y, m, 1) <= hi:
        d = rule_monthly(y, m, ts, lo, hi)
        if not covered(d) and lo <= d <= hi:
            rows.append((d, "monthly", "rule"))
        y, m = y + (m == 12), m % 12 + 1
    monthly_rule = {r[0] for r in rows if r[1] == "monthly"}
    for d in rule_weekly(lo, hi, ts, lo, hi):
        if not covered(d) and d not in monthly_rule:
            rows.append((d, "weekly", "rule"))
    cal = pd.DataFrame(rows, columns=["Date", "Kind", "Source"]).drop_duplicates("Date").sort_values("Date")
    return cal.reset_index(drop=True)


def build(daily_nifty: pd.DataFrame, derivs: pd.DataFrame | None, gap_threshold: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (events long table, per-trading-day flags). daily_nifty: official NIFTY daily OHLC indexed by date."""
    tdays = [d.date() for d in pd.DatetimeIndex(daily_nifty.index)]
    cal = expiry_calendar(tdays, derivs)
    ev = [dict(Date=r.Date, Event=f"{r.Kind}_expiry", Detail="", Source=r.Source, Verified=r.Source == "bhavcopy",
               Known_Before_Open=True) for r in cal.itertuples()]
    td = set(tdays)
    for s in RBI_MPC_SEED:
        d = date.fromisoformat(s)
        if d in td:
            ev.append(dict(Date=d, Event="rbi_mpc", Detail="policy decision", Source="seed", Verified=False, Known_Before_Open=True))
    for s, note in BUDGET_SEED.items():
        d = date.fromisoformat(s)
        if d in td:
            ev.append(dict(Date=d, Event="union_budget", Detail=note, Source="seed", Verified=False, Known_Before_Open=True))
    dn = daily_nifty.sort_index()
    gap = dn["Open"] / dn["Close"].shift(1) - 1
    for ts, g in gap[gap.abs() > gap_threshold + 1e-12].items():
        ev.append(dict(Date=ts.date(), Event="gap_up" if g > 0 else "gap_down", Detail=f"{g * 100:+.2f}%",
                       Source="nse_daily", Verified=True, Known_Before_Open=False))   # known at the 09:15 open
    events = pd.DataFrame(ev).sort_values(["Date", "Event"]).reset_index(drop=True)

    idx = pd.DatetimeIndex(dn.index).normalize()
    flags = pd.DataFrame(index=idx)
    dset = {k: set(cal.loc[cal.Kind == k, "Date"]) for k in ("weekly", "monthly")}
    days = [d.date() for d in idx]
    flags["is_weekly_expiry"] = [d in dset["weekly"] for d in days]
    flags["is_monthly_expiry"] = [d in dset["monthly"] for d in days]
    flags["is_expiry"] = flags["is_weekly_expiry"] | flags["is_monthly_expiry"]
    dd = np.array(days, dtype="datetime64[D]")
    flags["next_expiry"] = _next_on_or_after(dset["weekly"] | dset["monthly"], dd)
    tpos = pd.Series(np.arange(len(dd)), index=pd.to_datetime(dd))
    flags["trading_days_to_expiry"] = [tpos.get(pd.Timestamp(n), np.nan) - i if not pd.isna(n) else np.nan
                                       for i, n in enumerate(flags["next_expiry"])]
    nm = _next_on_or_after(dset["monthly"], dd)
    flags["monthly_expiry_week"] = [(not pd.isna(n)) and n.isocalendar()[:2] == pd.Timestamp(d).isocalendar()[:2]
                                    for d, n in zip(days, nm)]
    flags["is_rbi_mpc"] = [d in {date.fromisoformat(s) for s in RBI_MPC_SEED} for d in days]
    flags["is_budget"] = [d in {date.fromisoformat(s) for s in BUDGET_SEED} for d in days]
    flags["gap_pct"] = (gap * 100).to_numpy()
    flags["is_gap_gt1pct"] = (gap.abs() > gap_threshold + 1e-12).to_numpy()
    src = dict(zip(cal.Date, cal.Source))
    flags["expiry_source"] = [src.get(n.date()) if not pd.isna(n) else None for n in flags["next_expiry"]]
    return events, flags


def _next_on_or_after(dates: set, dd: np.ndarray) -> pd.DatetimeIndex:
    arr = np.array(sorted(dates), dtype="datetime64[D]")
    if len(arr) == 0:
        return pd.DatetimeIndex([pd.NaT] * len(dd))
    pos = np.searchsorted(arr, dd, side="left")
    vals = arr[np.minimum(pos, len(arr) - 1)].astype("datetime64[ns]")
    return pd.DatetimeIndex(np.where(pos < len(arr), vals, np.datetime64("NaT", "ns")))


def monthly_expiry_resolver(cal: pd.DataFrame):
    m = cal[cal.Kind == "monthly"].copy()
    m["ym"] = [(d.year, d.month) for d in m.Date]
    lookup = dict(zip(m.ym, m.Date))
    return lambda y, mo: lookup.get((y, mo))
