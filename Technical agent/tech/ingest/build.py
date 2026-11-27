"""Orchestration: fetch -> align -> merge -> write Parquet (+CSV) and a coverage/reconciliation report.

Outputs (under cfg.ingest.out_dir, default data/ingest/):
  daily/<SERIES>.parquet          official NSE daily OHLC(V) per series, yfinance only where NSE is missing (src col)
  daily/derivs.parquet            front-month futures close/OI, PCR (all active strikes) and PCR_near, expiries
  fo_cache/fo_YYYYMMDD.parquet    parsed NIFTY futures+options rows of each day's bhavcopy
  options/daily_chain_YYYY.parquet  EOD option chain with computed IV
  options/chain_<tf>.parquet      intraday option bars (only where free 1-min option CSVs exist) with IV
  bars/nifty_<tf>.parquet         the aligned multi-timeframe table (5m/15m/1h/4h)
  events.csv, day_flags.parquet, coverage.json

Intraday source priority per series and DATE (never mixed within a day):
  aeron7 1-min  >  user 1-min CSVs (cfg.ingest.intraday_csvs)  >  yfinance 5m  >  yfinance 1h
A non-spot series with no intraday source on a date gets the PREVIOUS trading day's daily OHLC (src='daily_t-1').
NIFTY spot is never filled from daily data: no intraday spot = no bar.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import events as EV
from . import intraday as ID
from . import iv as IV
from . import nse as N
from . import options_csv as OC
from . import yfsrc as Y
from .session import IST, TF_MIN, merge_prev_day, resample

log = logging.getLogger(__name__)
OHLC = ["Open", "High", "Low", "Close"]


class Paths:
    def __init__(self, root: Path, cfg: dict):
        ic = cfg["ingest"]
        self.out = (root / ic["out_dir"]).resolve()
        self.daily, self.fo, self.intr = self.out / "daily", self.out / "fo_cache", self.out / "intraday"
        self.opt, self.bars = self.out / "options", self.out / "bars"
        self.aeron7 = (root / ic["aeron7_dir"]).resolve()
        for p in (self.daily, self.fo, self.intr, self.opt, self.bars):
            p.mkdir(parents=True, exist_ok=True)


def _d(s) -> date:
    return s if isinstance(s, date) else date.fromisoformat(str(s))


# ================================================================================================ daily
def fetch_daily(cfg: dict, P: Paths, start: date, end: date) -> dict:
    rep = {}
    for name, spec in cfg["ingest"]["series"].items():
        f = P.daily / f"{name}.parquet"
        old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        s0 = start if old.empty else max(start, (old.index.max() - pd.Timedelta(days=10)).date())
        if spec["nse"] == "INDIA VIX":
            nse, notes = N.vix_daily(s0, end)
        else:
            nse, notes = N.index_daily(spec["nse"], s0, end)
        if not nse.empty:
            nse["src"] = "nse"
        base = pd.concat([f for f in (old[old.src == "nse"] if not old.empty else old, nse) if len(f)]) \
            if (len(old) or len(nse)) else pd.DataFrame(columns=OHLC + ["src"])
        base = base[~base.index.duplicated(keep="last")].sort_index()
        yfd = Y.daily(spec["yf"]) if spec.get("yf") else pd.DataFrame()
        xc = {}
        if not yfd.empty:
            yfd = yfd[(yfd.index.date >= start) & (yfd.index.date <= end)]
            both = base.join(yfd[["Close"]].rename(columns={"Close": "yfClose"}), how="inner")
            diff = (both["yfClose"] / both["Close"] - 1).abs() * 100
            xc = {"overlap_days": int(len(both)), "median_abs_diff_pct": round(float(diff.median()), 4) if len(diff) else None,
                  "days_diff_gt_0.5pct": int((diff > 0.5).sum())}
            fill = yfd[~yfd.index.isin(base.index)].copy()
            if spec["nse"] != "INDIA VIX" and len(base):
                fill = fill[(fill.index > base.index.min())]          # only fill holes inside NSE coverage
            fill["src"] = "yfinance"
            base = pd.concat([base, fill[base.columns.intersection(fill.columns)]]).sort_index()
        if len(base):
            base = base[(base.index.date >= start) & (base.index.date <= end)]
        merged = pd.concat([old, base])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        now = datetime.now(IST)
        if now.hour < 16:                                   # today's bar is still forming: never store it
            merged = merged[merged.index.date < now.date()]
        bad = merged[(merged[OHLC] <= 0).any(axis=1) | (merged["High"] < merged["Low"])]
        merged[OHLC] = merged[OHLC].where(merged[OHLC] > 0)  # NSE publishes 0 for missing O/H/L on some days

        merged.to_parquet(f)
        rep[name] = {"rows": len(merged), "from": str(merged.index.min().date()) if len(merged) else None,
                     "to": str(merged.index.max().date()) if len(merged) else None,
                     "src_counts": merged["src"].value_counts().to_dict() if len(merged) else {},
                     "bad_price_rows": int(len(bad)), "open_equals_prev_close_days":
                     int((merged["Open"] == merged["Close"].shift(1)).sum()) if len(merged) else 0,
                     "yf_crosscheck": xc, "notes": notes}
    return rep


def load_daily(P: Paths, name: str) -> pd.DataFrame:
    f = P.daily / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


# ================================================================================================ F&O
def fetch_fo(cfg: dict, P: Paths, start: date, end: date) -> dict:
    nifty = load_daily(P, "NIFTY")
    if nifty.empty:
        raise RuntimeError("fetch daily first: the trading calendar comes from official NIFTY daily data")
    days = [d.date() for d in nifty.index if start <= d.date() <= end]
    st = N.fetch_bhavcopy(days, P.fo, tuple(cfg["ingest"]["fo_symbols"]), cfg["ingest"]["bhavcopy_workers"])
    return {"requested_days": len(days), "downloaded": len(st["ok"]), "cached": len(st["cached"]),
            "missing": len(st["missing"]), "missing_dates_sample": [str(d) for d in st["missing"][:20]],
            "parse_errors": st["parse_error"][:50], "parse_error_count": len(st["parse_error"])}


def _chain_year(args) -> tuple[int, int, dict]:
    year, fo_dir, out_f, spot_close, r, q = args
    fo = N.load_bhavcopy(Path(fo_dir), date(year, 1, 1), date(year, 12, 31))
    x = fo[(fo.Instrument == "OPT") & (fo.Symbol == "NIFTY")].copy()
    if x.empty:
        return year, 0, {}
    sc = pd.Series(spot_close)
    sc.index = pd.to_datetime(sc.index)
    x["Spot"] = x["Underlying"]
    x["Spot_src"] = np.where(x["Underlying"].notna(), "bhavcopy_underlying", "nse_index_close")
    miss = x["Spot"].isna()
    x.loc[miss, "Spot"] = x.loc[miss, "Date"].map(sc)
    x["Timestamp"] = (x["Date"] + pd.Timedelta(hours=15, minutes=30)).dt.tz_localize(IST)
    x["T_years"] = IV.years_to_expiry(x["Timestamp"], x["Expiry"])
    x["IV"], why = IV.iv_frame(x["Close"], x["Spot"], x["Strike"], x["T_years"], x["Option_Type"], r, q)
    x["IV_reason"] = why
    x["Stale"] = x["Volume"].fillna(0) <= 0
    cols = ["Timestamp", "Date", "Expiry", "Strike", "Option_Type", "Open", "High", "Low", "Close", "Settle", "Volume",
            "OI", "Chg_OI", "Spot", "Spot_src", "T_years", "IV", "IV_reason", "Stale", "Format"]
    x[cols].to_parquet(out_f, index=False)
    return year, len(x), x["IV_reason"].fillna("ok").value_counts().to_dict()


def build_fo(cfg: dict, P: Paths, workers: int = 4) -> dict:
    fo = N.load_bhavcopy(P.fo)
    if fo.empty:
        return {"error": "no bhavcopy cached"}
    dv = N.derivs_daily(fo, "NIFTY")
    dv.to_parquet(P.daily / "derivs.parquet")
    nifty = load_daily(P, "NIFTY")
    spot = {str(k.date()): float(v) for k, v in nifty["Close"].items()}
    r, q = cfg["ingest"]["risk_free_rate"], cfg["ingest"]["dividend_yield"]
    years = sorted(fo["Date"].dt.year.unique())
    jobs = []
    for y in years:
        out_f = P.opt / f"daily_chain_{y}.parquet"
        newest = max((f.stat().st_mtime for f in P.fo.glob(f"fo_{y}*.parquet")), default=0)
        if out_f.exists() and out_f.stat().st_mtime >= newest:
            continue
        jobs.append((int(y), str(P.fo), str(out_f), {k: v for k, v in spot.items() if k.startswith(str(y))}, r, q))
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for y, n, why in ex.map(_chain_year, jobs):
            res[y] = {"rows": n, "iv_status": why}
    return {"derivs_days": len(dv), "derivs_from": str(dv.index.min().date()), "derivs_to": str(dv.index.max().date()),
            "pcr_missing_days": int(dv["PCR"].isna().sum()), "chain_years_rebuilt": res,
            "volume_unit": "contracts", "oi_unit": "shares"}


# ================================================================================================ intraday
def fetch_intraday(cfg: dict, P: Paths) -> dict:
    ic = cfg["ingest"]
    syms = [s["aeron7"] for s in ic["series"].values() if s.get("aeron7")] + [ic["futures_aeron7"]]
    rep = {"aeron7_head": ID.sparse_fetch(P.aeron7, syms, ic.get("aeron7_options", False))}
    for name, spec in ic["series"].items():
        if spec.get("yf"):
            for iv_ in ("5m", "1h"):
                _, rep[f"yf_{name}_{iv_}"] = Y.intraday(name, spec["yf"], iv_, P.intr)
    return rep


def _aeron7_1m(P: Paths, sym: str) -> tuple[pd.DataFrame, dict]:
    head = subprocess.run(["git", "-C", str(P.aeron7), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    f, meta = P.intr / f"aeron7_{sym}.parquet", P.intr / f"aeron7_{sym}.json"
    if f.exists() and meta.exists() and json.loads(meta.read_text()).get("head") == head:
        return pd.read_parquet(f), json.loads(meta.read_text())["info"]
    df, info = ID.load_aeron7(P.aeron7, sym)
    if len(df):
        df.to_parquet(f)
        meta.write_text(json.dumps({"head": head, "info": info}, default=str))
    return df, info


def _user_1m(cfg: dict, series: str) -> tuple[pd.DataFrame, list]:
    frames, infos = [], []
    for spec in cfg["ingest"].get("intraday_csvs") or []:
        if spec.get("series") != series:
            continue
        for p in sorted(Path(x) for x in glob.glob(os.path.expanduser(spec["glob"]))):
            d, i = ID.load_generic_1m(p, spec.get("label", "auto"))
            frames.append(d)
            infos.append(i)
    return (pd.concat(frames).sort_index() if frames else pd.DataFrame()), infos


def _series_sources(cfg: dict, P: Paths, name: str, spec: dict, sym_override: str | None = None) -> tuple[list, dict]:
    """-> [(src_name, base_minutes, frame)] in priority order, info."""
    out, info = [], {}
    a = sym_override or spec.get("aeron7")
    if a and P.aeron7.exists():
        d, info["aeron7"] = _aeron7_1m(P, a)
        if len(d):
            out.append(("aeron7_1m", 1, d))
    if sym_override is None:
        d, info["user_csv"] = _user_1m(cfg, name)
        if len(d):
            out.append(("csv_1m", 1, d))
        for iv_, bm in (("5m", 5), ("1h", 60)):
            f = P.intr / f"yf_{name}_{iv_}.parquet"
            if f.exists():
                d = pd.read_parquet(f)
                d["OI"] = np.nan
                out.append((f"yf_{iv_}", bm, d))
    return out, info


def _tf_from_sources(sources: list, tf: str, now: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for p, (src, bm, d) in enumerate(sources):
        if TF_MIN[tf] % bm:
            continue
        b = resample(d, tf, bm)
        b["src"], b["_p"] = src, p
        frames.append(b)
    if not frames:
        return pd.DataFrame()
    allb = pd.concat(frames)
    allb = allb[allb["Bar_End"] <= now]                                  # never keep an in-progress bar
    day = pd.DatetimeIndex(allb.index).normalize()
    best = pd.Series(allb["_p"].to_numpy(), index=day).groupby(level=0).min()
    allb = allb[allb["_p"].to_numpy() == best.reindex(day).to_numpy()]
    return allb.drop(columns="_p").sort_index()


def _recon(bars: pd.DataFrame, daily: pd.DataFrame) -> pd.Series:
    """% diff of the day's last intraday close vs the official daily close (quality label, uses end-of-day data)."""
    if bars.empty or daily.empty:
        return pd.Series(dtype=float)
    last = bars.groupby(pd.DatetimeIndex(bars.index).tz_localize(None).normalize())["Close"].last()
    off = daily["Close"].reindex(last.index)
    return (last / off - 1) * 100


# ================================================================================================ options intraday
def build_option_bars(cfg: dict, P: Paths, spot_bars: dict, cal: pd.DataFrame) -> tuple[dict, dict]:
    ic = cfg["ingest"]
    resolver = EV.monthly_expiry_resolver(cal)
    frames, infos = [], []
    if ic.get("aeron7_options") and P.aeron7.exists():
        files = sorted(p for p in P.aeron7.rglob("NIFTY[0-9]*.csv") if "NSE_OPT_1MIN" in str(p.parent))
        d, i = OC.load_option_sources(files, "NIFTY", resolver, "end", "aeron7")
        frames.append(d)
        infos.append({"source": "aeron7", "files": len(files), "rows": len(d),
                      "errors": [x for x in i if x.get("error") or x.get("reason")][:10], "full_chain": False})
    full_chain_src = set()
    for spec in ic.get("option_csvs") or []:
        g = Path(spec["glob"]).expanduser()
        files = sorted(g.parent.glob(g.name))
        d, i = OC.load_option_sources(files, spec.get("underlying", "NIFTY"), resolver, spec.get("label", "auto"), spec["source"])
        frames.append(d)
        if spec.get("full_chain"):
            full_chain_src.add(spec["source"])
        infos.append({"source": spec["source"], "files": len(files), "rows": len(d), "full_chain": bool(spec.get("full_chain")),
                      "errors": [x for x in i if x.get("error")][:10]})
    frames = [f for f in frames if len(f)]
    out, pcr = {}, {}
    if not frames:
        return {"sources": infos, "note": "no intraday option CSVs available"}, pcr
    one = pd.concat(frames)
    r, q = ic["risk_free_rate"], ic["dividend_yield"]
    for tf in ic["timeframes"]:
        b = resample(one, tf, 1, by=["Source", "Expiry", "Strike", "Option_Type"])
        spot = spot_bars.get(tf)
        b["Spot"] = spot["Close"].reindex(b.index).to_numpy() if spot is not None and len(spot) else np.nan
        b["T_years"] = IV.years_to_expiry(pd.Series(b["Bar_End"].to_numpy()), pd.Series(b["Expiry"].to_numpy()))
        b["IV"], why = IV.iv_frame(b["Close"], b["Spot"], b["Strike"], b["T_years"], b["Option_Type"], r, q)
        b["IV_reason"] = why
        b.index.name = "Timestamp"
        b.reset_index().to_parquet(P.opt / f"chain_{tf}.parquet", index=False)
        out[tf] = {"rows": len(b), "from": str(b.index.min()), "to": str(b.index.max()),
                   "iv_status": pd.Series(why).fillna("ok").value_counts().to_dict()}
        fc = b[b["Source"].isin(full_chain_src) & (b["OI"] > 0)]
        if len(fc):
            p = fc.pivot_table(index=fc.index, columns="Option_Type", values="OI", aggfunc="sum")
            pcr[tf] = (p.get("PE") / p.get("CE")).rename("PCR")
    return {"sources": infos, "timeframes": out}, pcr


# ================================================================================================ bars
def build_bars(cfg: dict, P: Paths, write_csv: bool = False) -> dict:
    ic = cfg["ingest"]
    now = pd.Timestamp(datetime.now(IST))
    daily = {n: load_daily(P, n) for n in ic["series"]}
    if daily["NIFTY"].empty:
        raise RuntimeError("no official NIFTY daily data: run `ingest fetch --what daily` first")
    dv_f = P.daily / "derivs.parquet"
    derivs = pd.read_parquet(dv_f) if dv_f.exists() else None
    events, flags = EV.build(daily["NIFTY"], derivs, ic["gap_threshold"])
    events.to_csv(P.out / "events.csv", index=False)
    flags.to_parquet(P.out / "day_flags.parquet")
    cal = EV.expiry_calendar([d.date() for d in daily["NIFTY"].index], derivs)
    rep = {"events": events["Event"].value_counts().to_dict(),
           "expiry_source_counts": cal["Source"].value_counts().to_dict(), "series": {}, "timeframes": {}}

    srcs = {}
    for name, spec in ic["series"].items():
        srcs[name], rep["series"][name] = _series_sources(cfg, P, name, spec)
    fut_src, rep["series"]["FUTURES"] = _series_sources(cfg, P, "FUTURES", {}, ic["futures_aeron7"])

    spot_bars = {tf: _tf_from_sources(srcs["NIFTY"], tf, now) for tf in ic["timeframes"]}
    rep["options_intraday"], pcr_intra = build_option_bars(cfg, P, spot_bars, cal)

    for tf in ic["timeframes"]:
        sp = spot_bars[tf]
        if sp.empty:
            rep["timeframes"][tf] = {"rows": 0, "note": "no intraday NIFTY spot source covers this timeframe"}
            continue
        out = sp[["Open", "High", "Low", "Close", "Volume", "Bar_End", "Bars_In", "src"]].rename(
            columns={"src": "Spot_src", "Bars_In": "Spot_Bars_In"})
        rc = _recon(sp, daily["NIFTY"])
        bd = pd.DatetimeIndex(out.index).tz_localize(None).normalize()
        out["Spot_recon_diff_pct"] = rc.reindex(bd).to_numpy()
        out["Spot_recon_flag"] = np.abs(out["Spot_recon_diff_pct"]) > ic["recon_tolerance_pct"]
        tfrep = {"spot_src": out["Spot_src"].value_counts().to_dict()}
        for name in [n for n in ic["series"] if n != "NIFTY"]:
            pre = f"{name}_"
            ib = _tf_from_sources(srcs[name], tf, now)
            cols = OHLC + ([] if name == "VIX" else ["Volume"])
            j = ib[cols + ["src"]].rename(columns={c: pre + c for c in cols} | {"src": pre + "src"}) if len(ib) else \
                pd.DataFrame(index=out.index, columns=[pre + c for c in cols] + [pre + "src"])
            out = out.join(j, how="left")
            have = set(pd.DatetimeIndex(ib.index).tz_localize(None).normalize()) if len(ib) else set()
            nointra = ~pd.Series(bd).isin(have).to_numpy()
            out.loc[~nointra & out[pre + "src"].isna().to_numpy(), pre + "src"] = "intraday_bar_missing"
            if not daily[name].empty:
                prev = merge_prev_day(out[[]], daily[name], [c for c in cols if c in daily[name].columns], "_d_")
                for c in cols:
                    if f"_d_{c}" in prev:
                        out.loc[nointra, pre + c] = prev.loc[nointra, f"_d_{c}"].to_numpy()
                out.loc[nointra, pre + "src"] = np.where(prev["_d_asof_date"].notna()[nointra], "daily_t-1", "missing")
            else:
                out.loc[nointra, pre + "src"] = "missing"
            tfrep[pre + "src"] = out[pre + "src"].value_counts(dropna=False).to_dict()
            if len(ib) and not daily[name].empty:
                r2 = _recon(ib, daily[name])
                tfrep[pre + "recon_median_abs_pct"] = round(float(r2.abs().median()), 4) if len(r2.dropna()) else None
        # futures: intraday front-month (aeron7 _F1) else bhavcopy t-1
        fb = _tf_from_sources(fut_src, tf, now)
        out["Futures_Close"] = fb["Close"].reindex(out.index) if len(fb) else np.nan
        out["Futures_OI"] = fb["OI"].where(fb["OI"] > 0).reindex(out.index) if len(fb) else np.nan
        out["Futures_src"] = np.where(out["Futures_Close"].notna(), "intraday_F1", None)
        out["Futures_OI_src"] = np.where(out["Futures_OI"].notna(), "intraday_F1", None)
        if derivs is not None:
            prev = merge_prev_day(out[[]], derivs, ["Futures_Close", "Futures_OI", "PCR", "PCR_near"], "_v_")
            fhave = set(pd.DatetimeIndex(fb.index).tz_localize(None).normalize()) if len(fb) else set()
            nofut = ~pd.Series(bd).isin(fhave).to_numpy()
            out.loc[nofut, "Futures_Close"] = prev.loc[nofut, "_v_Futures_Close"].to_numpy()
            out.loc[nofut, "Futures_src"] = "bhavcopy_t-1"
            fill_oi = out["Futures_OI"].isna().to_numpy()
            out.loc[fill_oi, "Futures_OI"] = prev.loc[fill_oi, "_v_Futures_OI"].to_numpy()
            out.loc[fill_oi, "Futures_OI_src"] = "bhavcopy_t-1"
            out["PCR"] = prev["_v_PCR"].to_numpy()
            out["PCR_near"] = prev["_v_PCR_near"].to_numpy()
            out["PCR_src"] = np.where(out["PCR"].notna(), "bhavcopy_t-1", "missing")
            out["Derivs_asof_date"] = prev["_v_asof_date"].to_numpy()
        else:
            out["PCR"], out["PCR_near"], out["PCR_src"] = np.nan, np.nan, "missing"
        if tf in pcr_intra:
            pi = pcr_intra[tf].reindex(out.index)
            m = pi.notna().to_numpy()
            out.loc[m, "PCR"] = pi[m].to_numpy()
            out.loc[m, "PCR_src"] = "intraday_full_chain"
        for c in ("Futures_src", "Futures_OI_src"):
            out[c] = out[c].fillna("missing")
        fl = flags.reindex(bd)
        for c in flags.columns:
            out[c] = fl[c].to_numpy()
        out.index.name = "Timestamp"
        f = P.bars / f"nifty_{tf}.parquet"
        out.reset_index().to_parquet(f, index=False)
        if write_csv:
            out.reset_index().to_csv(P.bars / f"nifty_{tf}.csv", index=False)
        days = pd.Series(bd).nunique()
        tfrep.update(rows=len(out), days=int(days), first=str(out.index.min()), last=str(out.index.max()), file=str(f),
                     futures_src=out["Futures_src"].value_counts().to_dict(),
                     futures_oi_src=out["Futures_OI_src"].value_counts().to_dict(),
                     pcr_src=out["PCR_src"].value_counts().to_dict(),
                     spot_recon_days_flagged=int(out.groupby(bd)["Spot_recon_flag"].first().sum()),
                     spot_recon_median_abs_pct=round(float(rc.abs().median()), 4) if len(rc.dropna()) else None,
                     spot_recon_by_year={str(y): round(float(v), 4) for y, v in rc.abs().groupby(rc.index.year).median().items()},
                     partial_bars=int((out["Spot_Bars_In"] < out["Spot_Bars_In"].groupby(out.index.time).transform("median")).sum()))
        rep["timeframes"][tf] = tfrep
    return rep


def write_report(P: Paths, rep: dict) -> Path:
    f = P.out / "coverage.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(rep)
    old["updated_at"] = datetime.now(IST).isoformat(timespec="seconds")
    f.write_text(json.dumps(old, indent=2, default=str))
    return f
