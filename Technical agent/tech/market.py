"""Phase 5 market intelligence: breadth, sector rotation, relative strength, regime transitions.

Everything is computed as a daily point-in-time panel (row = date, uses closes up to that date), so the same
series feed both today's report and the historical incremental-value tests.

Coverage caveat on every output: the universe is TODAY's Nifty 500 (no historical membership in free data),
so historical breadth is computed over survivors and reads stronger than the true market did. Sectors are
equal-weight groups of those members by NSE industry, not official sector indices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tech import indicators as ind
from tech import strategies as S

LOOKS = (5, 20, 60, 120)


@dataclass
class Panel:
    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    bench: pd.DataFrame          # Nifty 50 OHLCV
    cap_index: pd.DataFrame | None   # ^CRSLDX (Nifty 500, cap-weighted) if available
    industry: dict[str, str]
    as_of: pd.Timestamp


def build_panel(bars: dict[str, pd.DataFrame], industry: dict[str, str]) -> Panel:
    bench = bars["^NSEI"]
    idx = bench.index
    stocks = {t: d for t, d in bars.items() if not t.startswith("^") and t in industry and len(d) > 60}

    def mat(col):
        return pd.DataFrame({t: d[col] for t, d in stocks.items()}).reindex(idx)
    return Panel(mat("close"), mat("high"), mat("low"), mat("volume"), bench, bars.get("^CRSLDX"),
                 {t: industry[t] for t in stocks}, idx[-1])


# ---------------- breadth ----------------

def breadth(p: Panel) -> pd.DataFrame:
    c = p.close
    have = c.notna()
    n = have.sum(1)
    chg = c.diff()
    adv, dec = (chg > 0).sum(1), (chg < 0).sum(1)
    out = pd.DataFrame({"members_with_data": n, "advancers": adv, "decliners": dec,
                        "ad_ratio": adv / dec.replace(0, np.nan), "ad_line": (adv - dec).cumsum()}, index=c.index)
    for w in (20, 50, 100, 200):
        ma = c.rolling(w, min_periods=w).mean()
        valid = ma.notna() & have
        out[f"pct_above_{w}"] = ((c > ma) & valid).sum(1) / valid.sum(1).replace(0, np.nan) * 100
    hi = p.high.rolling(252, min_periods=200).max()
    lo = p.low.rolling(252, min_periods=200).min()
    out["new_52w_highs"] = (p.high >= hi).sum(1)
    out["new_52w_lows"] = (p.low <= lo).sum(1)
    ew_ret = c.pct_change(fill_method=None).where(have).mean(1)
    out["ew_index"] = (1 + ew_ret.fillna(0)).cumprod()
    out["nifty"] = p.bench["close"]
    if p.cap_index is not None:
        out["nifty500_cap"] = p.cap_index["close"].reindex(c.index)
    for w in (20, 60):
        out[f"ew_minus_cap_{w}d_pct"] = (out["ew_index"].pct_change(w) - (out.get("nifty500_cap", out["nifty"])).pct_change(w)) * 100
    out["breadth_roc_10d"] = out["pct_above_50"].diff(10)
    out["breadth_trend"] = np.sign(out["pct_above_50"].rolling(20).mean().diff(5))
    nh = out["nifty"].rolling(60).max()
    # bearish divergence: index at/near a 60d high while % above 50 DMA is >= 10 points below its value 20 days ago
    out["bear_divergence"] = (out["nifty"] >= 0.99 * nh) & (out["pct_above_50"] <= out["pct_above_50"].shift(20) - 10)
    nl = out["nifty"].rolling(60).min()
    out["bull_divergence"] = (out["nifty"] <= 1.01 * nl) & (out["pct_above_50"] >= out["pct_above_50"].shift(20) + 10)
    return out


# ---------------- sectors ----------------

def sector_panel(p: Panel) -> dict[str, pd.DataFrame]:
    """Equal-weight sector indices from members; RS vs Nifty; RRG-style quadrant per date."""
    c = p.close
    r = c.pct_change(fill_method=None)
    groups = pd.Series(p.industry)
    nifty = p.bench["close"]
    ew_all = (1 + r.mean(1).fillna(0)).cumprod()          # equal-weight universe: the yardstick for rotation quadrants
    out = {}
    for sec, members in groups.groupby(groups).groups.items():
        cols = list(members)
        if len(cols) < 3:
            continue
        idx = (1 + r[cols].mean(1).fillna(0)).cumprod()
        d = pd.DataFrame({"index": idx, "members": c[cols].notna().sum(1)}, index=c.index)
        for w in LOOKS:
            d[f"ret_{w}"] = idx.pct_change(w) * 100
            d[f"rs_{w}"] = (idx.pct_change(w) - nifty.pct_change(w)) * 100
            d[f"rs_ew_{w}"] = (idx.pct_change(w) - ew_all.pct_change(w)) * 100
        for w in (50, 200):
            ma = c[cols].rolling(w, min_periods=w).mean()
            valid = ma.notna()
            d[f"pct_above_{w}"] = ((c[cols] > ma) & valid).sum(1) / valid.sum(1).replace(0, np.nan) * 100
        # quadrant vs the equal-weight universe (vs Nifty, a cap-weighted rally can mark every sector "lagging")
        rs_ratio = d["rs_ew_60"]
        rs_mom = rs_ratio.diff(20)
        d["quadrant"] = np.select([(rs_ratio > 0) & (rs_mom > 0), (rs_ratio > 0) & (rs_mom <= 0),
                                   (rs_ratio <= 0) & (rs_mom > 0)], ["leading", "weakening", "improving"], "lagging")
        d.loc[rs_ratio.isna() | rs_mom.isna(), "quadrant"] = None
        out[sec] = d
    return out


def sector_snapshot(sp: dict[str, pd.DataFrame], at: pd.Timestamp | None = None) -> pd.DataFrame:
    rows = []
    for sec, d in sp.items():
        x = d.loc[:at].iloc[-1] if at is not None else d.iloc[-1]
        prev = d.loc[:at].iloc[-21] if len(d.loc[:at]) > 21 else x
        rows.append({"sector": sec, "members": int(x["members"]), **{f"ret_{w}": x[f"ret_{w}"] for w in LOOKS},
                     **{f"rs_{w}": x[f"rs_{w}"] for w in LOOKS}, **{f"rs_ew_{w}": x[f"rs_ew_{w}"] for w in LOOKS},
                     "pct_above_50": x["pct_above_50"],
                     "pct_above_200": x["pct_above_200"], "quadrant": x["quadrant"], "quadrant_20d_ago": prev["quadrant"]})
    return pd.DataFrame(rows).sort_values("rs_ew_60", ascending=False)


def leadership_change(sp: dict[str, pd.DataFrame], top: int = 3, lag: int = 20) -> dict:
    now = sector_snapshot(sp)
    rank_now = now.nlargest(top, "rs_ew_60")["sector"].tolist()
    d0 = next(iter(sp.values())).index
    prev_snap = sector_snapshot(sp, d0[-1 - lag])
    rank_prev = prev_snap.nlargest(top, "rs_ew_60")["sector"].tolist()
    return {"top_now": rank_now, "top_20d_ago": rank_prev, "new_leaders": [s for s in rank_now if s not in rank_prev],
            "lost_leadership": [s for s in rank_prev if s not in rank_now], "changed": set(rank_now) != set(rank_prev)}


# ---------------- relative strength ----------------

def rs_table(p: Panel, sp: dict[str, pd.DataFrame], min_traded_value: float) -> pd.DataFrame:
    """Latest per-stock relative strength with drawdown and liquidity filters."""
    c, v = p.close, p.volume
    nifty = p.bench["close"]
    rows = []
    for t in c.columns:
        s = c[t].dropna()
        if len(s) < 260:
            continue
        sec = p.industry.get(t)
        sec_idx = sp[sec]["index"] if sec in sp else None
        r = s.pct_change()
        tv = float((s * v[t].reindex(s.index)).tail(20).median())
        e50 = ind.ema(s, 50)
        row = {"ticker": t, "sector": sec, "close": float(s.iloc[-1]), "traded_value": tv}
        for w in (20, 60, 120):
            row[f"rs_nifty_{w}"] = float((s.iloc[-1] / s.iloc[-1 - w] - nifty.iloc[-1] / nifty.loc[:s.index[-1]].iloc[-1 - w]) * 100)
            if sec_idx is not None:
                si = sec_idx.loc[:s.index[-1]]
                row[f"rs_sector_{w}"] = float((s.iloc[-1] / s.iloc[-1 - w] - si.iloc[-1] / si.iloc[-1 - w]) * 100)
        vol120 = r.tail(120).std() * np.sqrt(252)
        row["vol_adj_mom_120"] = float((s.iloc[-1] / s.iloc[-121] - 1) / vol120) if vol120 > 0 else None
        row["trend_consistency_120"] = float((s.tail(120) > e50.tail(120)).mean() * 100)
        vol = v[t].reindex(s.index)
        row["rel_volume_20"] = float(vol.iloc[-1] / vol.tail(21).iloc[:-1].mean()) if vol.tail(21).iloc[:-1].mean() > 0 else None
        w252 = s.tail(252)
        row["max_dd_252_pct"] = float((w252 / w252.cummax() - 1).min() * 100)
        row["liquid"] = tv >= min_traded_value
        rows.append(row)
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["rs_rank_60"] = d["rs_nifty_60"].rank(pct=True) * 100
    d["composite_rs"] = (d[["rs_nifty_20", "rs_nifty_60", "rs_nifty_120"]].rank(pct=True).mean(1) * 0.6
                         + d["vol_adj_mom_120"].rank(pct=True) * 0.2 + d["trend_consistency_120"].rank(pct=True) * 0.2) * 100
    return d.sort_values("composite_rs", ascending=False)


def rs_rank_panel(p: Panel, w: int = 63) -> pd.DataFrame:
    """Point-in-time cross-sectional percentile of w-day return minus Nifty's (for historical tests)."""
    rel = p.close.pct_change(w, fill_method=None).sub(p.bench["close"].pct_change(w), axis=0)
    return rel.rank(axis=1, pct=True) * 100


# ---------------- regime transitions ----------------

NAMES = {1: "bull", 2: "bear", 3: "sideways", 4: "expansion", 5: "compression", 7: "uncertain"}


def regime_panel(p: Panel, br: pd.DataFrame, sp: dict[str, pd.DataFrame]) -> pd.DataFrame:
    f = S.frame(p.bench)
    d = pd.DataFrame({"regime": f["regime"], "adx": f["adx"], "atr_rank": f["atr_rank"]}, index=f.index)
    d["regime_name"] = d["regime"].map(NAMES)
    d["trend_strengthening"] = f["adx"].diff(10) > 3
    d["trend_weakening"] = f["adx"].diff(10) < -3
    d["breadth_deteriorating"] = br["breadth_roc_10d"] <= -10
    d["breadth_recovering"] = br["breadth_roc_10d"] >= 10
    d["vol_expanding"] = (f["atr_rank"] >= 70) & (f["atr_rank"].diff(10) > 15)
    lead = pd.DataFrame({s: x["quadrant"].isin(["leading"]) for s, x in sp.items()})
    d["leading_sectors"] = lead.sum(1)
    d["leadership_deteriorating"] = d["leading_sectors"] <= d["leading_sectors"].shift(20) - 2
    # confidence: share of the last 10 sessions in the current regime (persistence)
    d["regime_confidence"] = d["regime"].rolling(10).apply(lambda w: (w == w[-1]).mean() * 100, raw=True)
    d["transition"] = d["regime"] != d["regime"].shift(20)
    return d


def detection_delay(reg: pd.Series, window: int = 21) -> dict:
    """How late is the real-time regime vs an ex-post (hindsight) label? Ex-post = modal regime in a centred
    window (uses FUTURE data, so it is only a yardstick; never used as a signal)."""
    r = reg.dropna().astype(int)
    expost = r.rolling(window, center=True).apply(lambda w: pd.Series(w).mode().iloc[0], raw=True)
    changes = expost[(expost != expost.shift(1)) & expost.notna() & expost.shift(1).notna()]
    lags = []
    for d, newr in changes.items():
        i = r.index.get_loc(d)
        future = r.iloc[i:i + 60]
        hit = np.flatnonzero(future.to_numpy() == newr)
        lags.append(int(hit[0]) if len(hit) else 60)
    agree = float((r == expost).mean() * 100)
    return {"transitions": len(lags), "median_delay_sessions": float(np.median(lags)) if lags else None,
            "mean_delay_sessions": float(np.mean(lags)) if lags else None, "agreement_with_hindsight_pct": agree}


def snapshot(bars: dict[str, pd.DataFrame], industry: dict[str, str], cfg: dict) -> dict:
    p = build_panel(bars, industry)
    br = breadth(p)
    sp = sector_panel(p)
    reg = regime_panel(p, br, sp)
    rs = rs_table(p, sp, cfg.get("scanner", {}).get("min_traded_value_inr", 2e8))
    last = br.iloc[-1]
    expected = len(industry)
    cov = float(last["members_with_data"] / expected * 100) if expected else 0
    conf = "High" if cov >= 95 else "Medium" if cov >= 80 else "Low"
    return {"as_of": str(p.as_of.date()), "coverage": {"members_today": int(last["members_with_data"]), "universe": expected,
                                                      "pct": cov, "confidence": conf,
                                                      "note": "today's Nifty 500 members (survivorship); EW industry groups, not official sector indices"},
            "panel": p, "breadth": br, "sectors": sp, "sector_table": sector_snapshot(sp), "leadership": leadership_change(sp),
            "regime": reg, "delay": detection_delay(reg["regime"]), "rs": rs}
