"""Event-study backtester for BSE news signals.

Question answered: after a news signal, does the stock beat (a) Nifty and (b) the SAME stock on random
dates in the same period, after costs, on data the signal was not tuned on?

Design (all choices fixed up front, nothing is fitted to the evaluation set):
* Prices are split/dividend adjusted. Abnormal return = stock return - Nifty 50 return, same window.
* Two entry conventions, both holding N sessions:
    open      : buy the entry-session OPEN, sell the close of session entry+N-1   (reaction not seen)
    next_open : buy the NEXT session's open, sell the close of session entry+N    (used by "follow"
                signals, which first observe the entry-session close. NSE's close is a 30-minute
                VWAP, so buying "at the close" is not a fill you can count on)
* Matched random control: for every (symbol, split) we draw as many random sessions of the same stock,
  away from that signal's events, `random_seeds` times. This absorbs the stock's own drift, which matters
  because today's index members are survivors (measured +8-19 pp/yr in the technical agent).
* Overlapping events of the same signal and stock are dropped (an event within N sessions of the
  previous kept one), so observations are closer to independent.
* Discovery on the tune period with Benjamini-Hochberg across every (signal, horizon) cell; the side
  (long/short) is fixed in tune and confirmed one-sided on the untouched holdout.
"""
from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.events import entry_index, load_events
from prices.loader import adjusted
from store import db

log = logging.getLogger(__name__)
HIST = 61          # sessions of history required before an entry (60-day baselines + 1)


# ------------------------------------------------------------------ costs

def round_trip_cost_pct(cfg_bt: dict) -> float:
    """Delivery round trip as % of notional, including slippage on both sides."""
    c = cfg_bt["costs"]
    notional = float(cfg_bt.get("notional_inr", 100000))
    brk = min(notional * c["brokerage_pct"] / 100, c["brokerage_max_inr"]) / notional * 100
    sebi = c["sebi_per_crore_inr"] / 1e7 * 100
    gst = c["gst_pct"] / 100 * (brk + c["exchange_txn_pct"] + sebi)
    side = brk + c["stt_pct"] + c["exchange_txn_pct"] + sebi + gst + cfg_bt["slippage_pct"]
    return 2 * side + c["stamp_duty_buy_pct"]


# ------------------------------------------------------------------ price panel

@dataclass
class SymbolPanel:
    dates: pd.DatetimeIndex
    o: np.ndarray
    c: np.ndarray
    no: np.ndarray     # Nifty open/close on the same dates
    nc: np.ndarray
    adv_ok: np.ndarray  # 20-session average traded value (to i-1) above the floor
    sigma: np.ndarray   # std of daily abnormal close-to-close returns over i-60..i-1


def build_panel(conn: sqlite3.Connection, symbols: list[str], benchmark: str,
                min_adv_inr: float, until: str | None = None) -> dict[str, SymbolPanel]:
    """`until` (YYYY-MM-DD, inclusive) truncates prices, so every trade must also exit by then."""
    bench = db.get_prices(conn, benchmark, until_date=until)
    if bench.empty:
        raise RuntimeError(f"no prices for benchmark {benchmark}; run backfill or load it first")
    bench = adjusted(bench)
    out: dict[str, SymbolPanel] = {}
    for s in symbols:
        raw = db.get_prices(conn, s, until_date=until)
        if len(raw) < HIST + 25:
            log.warning("skipping %s: only %d price rows", s, len(raw))
            continue
        p = adjusted(raw).join(bench[["open", "close"]].add_prefix("n_"), how="inner")
        p = p[(p["open"] > 0) & (p["close"] > 0)]
        value = (raw["close"] * raw["volume"]).reindex(p.index)
        adv = value.rolling(20, min_periods=20).mean().shift(1)
        ar = p["close"].pct_change() - p["n_close"].pct_change()
        sigma = ar.rolling(60, min_periods=40).std().shift(1)
        out[s] = SymbolPanel(p.index, p["open"].to_numpy(), p["close"].to_numpy(),
                             p["n_open"].to_numpy(), p["n_close"].to_numpy(),
                             (adv >= min_adv_inr).to_numpy(), sigma.to_numpy())
    return out


def forward(panel: SymbolPanel, idx: np.ndarray, n: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(raw return %, abnormal return %) for entries at idx. Caller guarantees bounds."""
    if mode == "open":
        r = panel.c[idx + n - 1] / panel.o[idx] - 1
        rn = panel.nc[idx + n - 1] / panel.no[idx] - 1
    elif mode == "next_open":
        r = panel.c[idx + n] / panel.o[idx + 1] - 1
        rn = panel.nc[idx + n] / panel.no[idx + 1] - 1
    else:
        raise ValueError(mode)
    return 100 * r, 100 * (r - rn)


def eligible(panel: SymbolPanel, n: int, mode: str) -> np.ndarray:
    """Boolean mask of sessions that can be an entry for horizon n."""
    last = len(panel.dates) - (n if mode == "next_open" else n - 1)
    m = np.zeros(len(panel.dates), bool)
    m[HIST:max(HIST, last)] = True
    return m & panel.adv_ok


# ------------------------------------------------------------------ signals

@dataclass
class Signal:
    name: str
    mode: str                                  # open | next_open
    entries: dict[str, np.ndarray] = field(default_factory=dict)   # symbol -> sorted entry indices


def build_signals(events: pd.DataFrame, panels: dict[str, SymbolPanel], cfg_bt: dict) -> list[Signal]:
    """Class events ('open'), a filing-intensity 'trending' signal, and reaction-conditioned
    'follow' variants (|entry-session abnormal move| >= k sigma, split by direction)."""
    tcfg = cfg_bt.get("trending", {})
    win, mult, min_n = int(tcfg.get("window", 3)), float(tcfg.get("ratio", 3.0)), int(tcfg.get("min_filings", 3))
    k = float(cfg_bt.get("follow_sigma", 1.5))
    exclude = set(cfg_bt.get("exclude_classes", ["routine"]))

    by_cls: dict[str, dict[str, set[int]]] = {}
    trending: dict[str, np.ndarray] = {}
    for s, panel in panels.items():
        ev = events[events["symbol"] == s]
        if ev.empty:
            continue
        idx = entry_index(ev["published_at"], panel.dates)
        ev = ev.assign(i=idx)[idx >= 0]
        for cls, g in ev.groupby("cls"):
            if cls in exclude:
                continue
            by_cls.setdefault(cls, {})[s] = set(g["i"].tolist())
        material = ev[~ev["cls"].isin(exclude)]
        counts = np.bincount(material["i"].to_numpy(), minlength=len(panel.dates)).astype(float)
        recent = pd.Series(counts).rolling(win, min_periods=win).sum()
        base = pd.Series(counts).shift(win).rolling(60, min_periods=60).sum() / 60 * win
        hit = (recent >= min_n) & (recent >= mult * base.clip(lower=1 / 60))
        trending[s] = np.flatnonzero(hit.to_numpy())

    signals = [Signal(f"{cls}", "open", {s: np.array(sorted(v)) for s, v in d.items()})
               for cls, d in sorted(by_cls.items())]
    signals.append(Signal("TRENDING", "open", trending))
    signals.append(Signal("ANY_NEWS", "open", {
        s: np.array(sorted(set().union(*[by_cls[c].get(s, set()) for c in by_cls]))) for s in panels
        if any(s in by_cls[c] for c in by_cls)}))

    follow: list[Signal] = []
    for sig in signals:
        up, dn = Signal(f"{sig.name}|up", "next_open"), Signal(f"{sig.name}|down", "next_open")
        for s, idx in sig.entries.items():
            p = panels[s]
            idx = idx[(idx >= HIST) & (idx < len(p.dates))]
            ar = 100 * ((p.c[idx] / p.c[idx - 1] - 1) - (p.nc[idx] / p.nc[idx - 1] - 1))
            thr = 100 * k * p.sigma[idx]
            ok = np.isfinite(thr)
            up.entries[s] = idx[ok & (ar >= thr)]
            dn.entries[s] = idx[ok & (ar <= -thr)]
        follow += [up, dn]
    return signals + follow


def non_overlapping(idx: np.ndarray, n: int) -> np.ndarray:
    keep, last = [], -10**9
    for i in idx:
        if i >= last + n:
            keep.append(i)
            last = i
    return np.array(keep, dtype=int)


# ------------------------------------------------------------------ evaluation

@dataclass
class Cell:
    signal: str
    n_hold: int
    split: str
    n: int
    mean_raw: float        # gross raw return %
    mean_net: float        # raw - round trip cost %
    hit_net: float         # share of trades with net return > 0
    mean_abn: float
    rand_abn: float        # mean abnormal return of matched random sessions
    excess: float          # mean_abn - rand_abn  (percentage points)
    ci_lo: float           # 95% bootstrap CI of excess, resampling entry dates
    ci_hi: float
    p_two: float
    p_long: float          # P(random >= event)
    p_short: float         # P(random <= event)
    move_ratio: float      # mean |abn| event / random
    dates: int = 0         # distinct entry dates
    net_drop_long: float = float("nan")    # long net % after removing the stock that contributed most
    net_drop_short: float = float("nan")   # short net % after removing the most negative stock


def evaluate(signals: list[Signal], panels: dict[str, SymbolPanel], cfg_bt: dict,
             tune_until: pd.Timestamp, seed: int = 7) -> list[Cell]:
    cost = round_trip_cost_pct(cfg_bt)
    seeds = int(cfg_bt.get("random_seeds", 200))
    rng = np.random.default_rng(seed)
    min_n = int(cfg_bt.get("min_events", 30))
    cells: list[Cell] = []
    for sig in signals:
        for n in cfg_bt["hold_days"]:
            per_split: dict[str, dict[str, list]] = {"tune": {}, "holdout": {}}
            for s, raw_idx in sig.entries.items():
                p = panels[s]
                ok = eligible(p, n, sig.mode)
                idx = non_overlapping(np.asarray(raw_idx, int)[ok[np.asarray(raw_idx, int)]]
                                      if len(raw_idx) else np.array([], int), n)
                if not len(idx):
                    continue
                near = np.zeros(len(p.dates), bool)
                for i in raw_idx:
                    near[max(0, i - n):i + n + 1] = True
                pool_mask = ok & ~near
                is_tune = p.dates <= tune_until
                for split, smask in (("tune", is_tune), ("holdout", ~is_tune)):
                    e = idx[smask[idx]]
                    pool = np.flatnonzero(pool_mask & smask)
                    if len(pool) < 20:
                        # Stocks that file this event constantly have almost no quiet sessions. Never drop
                        # their events (that selects on the control, and those names can be the losers):
                        # fall back to all of the stock's sessions in the split. This biases excess toward 0.
                        pool = np.flatnonzero(ok & smask)
                    if not len(e) or len(pool) < 5:
                        continue
                    raw, abn = forward(p, e, n, sig.mode)
                    draws = rng.choice(pool, size=(seeds, len(e)), replace=True)
                    _, rabn = forward(p, draws.ravel(), n, sig.mode)
                    d = per_split[split]
                    d.setdefault("raw", []).append(raw)
                    d.setdefault("abn", []).append(abn)
                    d.setdefault("dates", []).append(p.dates[e].to_numpy())
                    d.setdefault("sym", []).append(np.full(len(e), s, dtype=object))
                    d.setdefault("rand", []).append(rabn.reshape(seeds, len(e)))
            for split, d in per_split.items():
                if not d:
                    continue
                raw = np.concatenate(d["raw"]); abn = np.concatenate(d["abn"])
                if len(abn) < min_n:
                    continue
                rand = np.concatenate(d["rand"], axis=1)          # seeds x n
                rand_means = rand.mean(axis=1)
                mu_r = float(rand_means.mean())
                ev = float(abn.mean())
                lo, hi = _cluster_ci(abn - mu_r, np.concatenate(d["dates"]), rng)
                cells.append(Cell(
                    sig.name, n, split, len(abn), float(raw.mean()), float(raw.mean() - cost),
                    float((raw - cost > 0).mean()), ev, mu_r, ev - mu_r, lo, hi,
                    float((np.abs(rand_means - mu_r) >= abs(ev - mu_r)).mean()),
                    float((rand_means >= ev).mean()), float((rand_means <= ev).mean()),
                    float(np.abs(abn).mean() / max(np.abs(rand).mean(), 1e-9)),
                    len(np.unique(np.concatenate(d["dates"]))),
                    *_drop_top(raw, np.concatenate(d["sym"]), cost)))
    return cells


def _drop_top(raw: np.ndarray, sym: np.ndarray, cost: float) -> tuple[float, float]:
    """Net mean with the single best (long) / worst (short) contributing stock removed."""
    tot = pd.Series(raw).groupby(sym).sum()
    lo = raw[sym != tot.idxmax()]
    sh = raw[sym != tot.idxmin()]
    return (float(lo.mean() - cost) if len(lo) else float("nan"),
            float(-sh.mean() - cost) if len(sh) else float("nan"))


def _cluster_ci(x: np.ndarray, dates: np.ndarray, rng: np.random.Generator,
                reps: int = 2000) -> tuple[float, float]:
    """95% CI of mean(x), resampling whole entry dates (same-day events share market shocks)."""
    codes, uniq = pd.factorize(dates)
    sums = np.bincount(codes, weights=x)
    cnts = np.bincount(codes).astype(float)
    pick = rng.integers(0, len(uniq), size=(reps, len(uniq)))
    means = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    if not len(p):
        return p
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def verdicts(cells: list[Cell], cfg_bt: dict, cost: float) -> pd.DataFrame:
    """Join tune and holdout cells and decide. A cell is VALIDATED only if it is discovered in tune
    (BH q < q_max, side fixed there) and the holdout confirms the same side: one-sided p < 0.05, the
    excess CI excludes zero, and the trade is profitable after costs on that side."""
    q_max = float(cfg_bt.get("bh_q", 0.10))
    df = pd.DataFrame([c.__dict__ for c in cells])
    if df.empty:
        return df
    t = df[df.split == "tune"].set_index(["signal", "n_hold"])
    h = df[df.split == "holdout"].set_index(["signal", "n_hold"])
    t = t.assign(q=bh_qvalues(t["p_two"].to_numpy()))
    j = t.add_suffix("_t").rename(columns={"q_t": "q"}).join(h.add_suffix("_h"), how="left")
    side = np.where(j["excess_t"] > 0, "long", "short")
    j["side"] = side
    p_h = np.where(side == "long", j["p_long_h"], j["p_short_h"])
    j["p_h_side"] = p_h
    ci_ok = np.where(side == "long", j["ci_lo_h"] > 0, j["ci_hi_h"] < 0)
    # short side earns -raw and pays the same cost (needs F&O / intraday; delivery shorts are not allowed)
    net_side = np.where(side == "long", j["mean_net_h"], -j["mean_raw_h"] - cost)
    j["net_side_h"] = net_side
    j["net_drop_h"] = np.where(side == "long", j["net_drop_long_h"], j["net_drop_short_h"])
    disc = j["q"] < q_max
    conf = j["n_h"].fillna(0).ge(int(cfg_bt.get("min_events", 30))) & (p_h < 0.05) & ci_ok & (net_side > 0)
    robust = j["net_drop_h"] > 0     # one stock must not carry the result
    j["verdict"] = np.select([disc & conf & robust, disc & conf, disc & j["n_h"].notna(), disc],
                             ["VALIDATED", "FRAGILE", "FAILED_HOLDOUT", "NO_HOLDOUT"], "NOT_DISCOVERED")
    return j.reset_index()


def run(conn: sqlite3.Connection, symbols: list[str], cfg: dict,
        until: str | None = None) -> tuple[pd.DataFrame, dict]:
    bt = cfg["backtest"]
    tune_until = pd.Timestamp(bt.get("tune_until") or "2025-06-30")
    panels = build_panel(conn, symbols, cfg["prices"]["benchmark"], float(bt["min_avg_daily_value_inr"]), until)
    events = load_events(conn, list(panels))
    if until:
        # filings after the last session's close can't be traded inside the window
        cutoff = pd.Timestamp(until).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
        events = events[events["published_at"] < cutoff.tz_convert("UTC")]
    # stocks whose filing history doesn't start until after the window would only add noise
    panels = {s: p for s, p in panels.items() if s in set(events["symbol"])}
    signals = build_signals(events, panels, bt)
    cells = evaluate(signals, panels, bt, tune_until)
    cost = round_trip_cost_pct(bt)
    meta = {"symbols": len(panels), "filings": len(events),
            "first": str(events["published_at"].min().date()), "last": str(events["published_at"].max().date()),
            "tune_until": str(tune_until.date()), "cost_pct": round(cost, 3), "signals": len(signals),
            "cells_tested": int(sum(1 for c in cells if c.split == "tune"))}
    return verdicts(cells, bt, cost), meta
