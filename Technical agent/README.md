# Technical agent

Multi-timeframe technical / liquidity / volume / derivatives analysis for NSE stocks and NIFTY, BANKNIFTY, FINNIFTY.
It follows the role spec in `prompts/role.md`: the A–H report, three scenarios, a 100-point score, 0.5% risk sizing and a final decision.

```
.venv/bin/python cli.py analyze RELIANCE --equity 500000
.venv/bin/python cli.py analyze NIFTY BANKNIFTY --equity 1000000 --no-backtest
.venv/bin/python cli.py analyze TCS --equity 500000 --llm        # OpenAI write-up of the computed report (key from .env or ../News agent/.env)
.venv/bin/python cli.py backtest RELIANCE TCS INFY --shorts
.venv/bin/python -m pytest -q
```

Status (2026-12-03): research and paper mode only. Nothing places real orders. No strategy, score or option rule
has passed an out-of-sample test (see Tier 1 and the replay below), so every output is research, not a trade call.

| Module | What it does |
|---|---|
| tech/data.py | yfinance 1mo/1wk/1d (split-adjusted), 1h/15m/5m from Upstox when available (else yfinance), session-aligned 4h, IST timestamps, freshness |
| tech/structure.py | swings (with confirmation bar), HH/HL, BOS/CHoCH, S/R, equal highs/lows, sweeps, FVGs, order-block candidates, premium/discount |
| tech/volume.py | volume profile (POC/VAH/VAL/HVN/LVN), session and anchored VWAP, volume behaviour |
| tech/derivatives.py | option chain from Upstox, else NSE (PCR, OI walls, writing, ATM IV, skew), futures OI buildup and basis from the NSE F&O bhavcopy, IV percentile from stored snapshots |
| tech/upstox.py | Upstox read-only market data: option chain with bid/ask, intraday bars. Falls back to NSE / yfinance on any failure |
| tech/futvol.py | NIFTY volume from its futures (Upstox 5m bars + bhavcopy daily totals), so the index gets volume profile, VWAP and an order-flow proxy |
| tech/quant.py | indicators, statistics, regime (1–7), cost model, a daily backtest with no look-ahead |
| tech/setups.py | scenarios, scoring, sizing, decision |
| tech/report.py | A–H report |

Data limits (reported in every run; a missing part scores 0 and weights are not redistributed):
- **Order flow:** there is no real bid/ask delta, CVD, footprint or depth. For NIFTY, `order_flow` is a proxy:
  close location × volume on front-month futures bars (Upstox). Stocks use their own 5m bars.
- **Index volume:** Yahoo index volume is zero. With Upstox on, NIFTY volume comes from its futures, so the live
  score is out of 100. Without Upstox it is capped at 70. The extra 30 points (volume profile, VWAP, order-flow
  proxy) are **unvalidated**: expired futures intraday bars need Upstox Plus, so they can't be backtested.
- **Futures OI** comes from the NSE F&O bhavcopy (a read failure raises BhavcopyError). Gamma exposure is not computed.
- **IV percentile** appears after 20 daily runs (stored in data/derivatives.db). Upstox IV is Upstox's own
  calculation; history before 2026-12-03 is NSE's, so IV rank mixes the two sources for a while.

The backtest covers only the daily rule, in-sample, on current index members. It is not evidence for the full score.

## Phase 2: AI + quantitative hybrid (paper mode only)

```
.venv/bin/python cli.py recommend RELIANCE --equity 500000            # analogs + probabilities + ML, A–L report, journaled
.venv/bin/python cli.py recommend RELIANCE --equity 500000 --claude   # + Claude review (~$0.2 per new call, cached)
.venv/bin/python cli.py journal update                                # score recorded recommendations against later prices
.venv/bin/python cli.py journal report --period monthly
```

| Layer | Module |
|---|---|
| 1 Market data | data.py, history.py (pooled 10y daily, cached in data/cache/daily) |
| 2 Technical/quant | structure, indicators, volume, derivatives, quant, features.py (point-in-time daily features) |
| 3 History + ML | similarity.py (analogs), outcomes.py, probability.py (Wilson CIs, bootstrap E[R], walk-forward), ml.py |
| 4 AI reasoning | claude_engine.py: JSON payload in, schema-validated verdict out, invented-number check, cache |
| 5 Decision + risk | optimizer.py (entries, sizing, EV gate, decision), setups.py |
| Journal / report | journal.py (data/journal.db), report2.py (A–L) |

Rules built into the code:
- Python computes every number. Claude can only lower the decision; any Claude reply with a number that isn't in the payload is rejected, retried once, then dropped.
- No trade is allowed if expected R ≤ 0 after costs, or if fewer than 30 analogs are found. BUY/SELL also needs walk-forward skill ≥ 0.02 over the base rate.
- ML: data is split by date (train → validation → test) with a gap between each period. Models are chosen on validation only and used only if they also beat the base rate on test.
- `mode: paper` is enforced. There is no code that places orders.
- Claude key: `CLAUDE_API_KEY` or `ANTHROPIC_API_KEY` in the environment, `Technical agent/.env` or `Trader/.env`.
- XGBoost needs `brew install libomp`. Without it, sklearn gradient boosting stands in.

## Phase 4: strategy discovery (research only, paper mode)

```
.venv/bin/python cli.py phase4 --equity 500000   # audit, survivorship, 7 families, mean reversion, calibration, walk-forward, scan, dashboard
.venv/bin/python cli.py scan --equity 500000     # scanner only
.venv/bin/python cli.py journal dashboard        # predicted vs actual (needs >= 30 independent observations)
```
Modules: universe.py (Nifty 50 / Nifty 500 lists), audit.py, strategies.py (families A–F + simulator), research.py
(bootstrap, Holm, walk-forward, sensitivity, portfolio limits, rotation G), meanrev.py, calibration.py, scanner.py, phase4.py.

A family is "validated" only if its pre-registered canonical variant passes Holm-adjusted significance, a
selection-aware walk-forward, parameter sensitivity, the most recent 2 years and a portfolio with exposure limits,
on both Nifty 50 and Nifty 500. Result as of 2026-11-26: none validated, so the scanner returns NO TRADE. The
best lead, mean reversion on an ATR extension below EMA20 with stock and Nifty above EMA200, fails the
selection-aware walk-forward. It is now forward-tested in the journal as "FORWARD TEST" rows, which are never
actionable.

## Phase 5: machine-readable signal generation (signal planning only)

```
.venv/bin/python cli.py generate-signals --universe nifty500 --style swing --json [--out signals.json] [--capital 1000000] [--claude]
.venv/bin/python cli.py generate-signals --universe nifty50  --style intraday --json
.venv/bin/python cli.py generate-signals --universe indices  --style intraday --json
.venv/bin/python cli.py signal-schema          # JSON Schema; a copy is in schemas/signal_report_v1.0.json
```
Exit codes: 0 ok (including NO_TRADE), 1 unexpected error (an error JSON, never a partial plan), 2 data quality FAIL, 3 output failed schema validation.

- Eligibility: ACTIONABLE only for a Phase 4–validated family that fired on the last completed bar, with a consistent plan and passing risk sizing. CONDITIONAL covers a validated family whose setup is still forming. Everything else is RESEARCH_ONLY or REJECTED.
- `execution_eligible` is true only when the signal is ACTIONABLE, the market is open, the trigger has been confirmed on live bars, data quality is PASS, the signal hasn't expired and sizing is complete. With the market closed, every level is PLANNED.
- Capital must be set explicitly (`signals.capital_inr` or `--capital`); without it no quantity is computed. Lot sizes come from NSE's fo_mktlots.csv (symbols/), not from config.
- No order-execution, broker, dashboard or portfolio code exists.

## P10: options (CE and PE, buy-only, research only)

```
.venv/bin/python cli.py chain NIFTY --expiry nearest --strikes 10        # CE | strike | PE table (also inside analyze/recommend)
.venv/bin/python cli.py chain-snapshot                                   # store today's chains (data/options.db)
.venv/bin/python cli.py generate-signals --universe indices --style intraday --instrument both --json   # schema v1.1
.venv/bin/python cli.py symmetry                                         # bullish (CE) vs bearish (PE) validation
```
- A bullish view buys a CE and a bearish view buys a PE. There is no option selling. Entries are priced at the ASK; a missing bid/ask shows n/a and is never filled from LTP.
- Expiry: the first one with at least `min_dte` days left (swing 7, BTST 3, intraday 0). Strike: ATM or 1 ITM with |delta| in 0.40–0.60, closest to 0.50. Strikes are rejected on spread %, OI, volume or IV rank. Every step is written to `selection_log`.
- Defined risk: max loss = premium × quantity + costs; lots = floor(budget / max loss per lot). Costs include STT on the sell premium, exchange charges, SEBI fee, GST, stamp duty, brokerage and slippage (at least half the spread). A stress test reruns them with spread ×2 and costs ×1.5.
- Freshness: during market hours, a chain older than 15 minutes is a data FAIL. With the market closed, the last session's chain is used for planning only.
- Every option signal is RESEARCH_ONLY: there are no free historical option chains, and no bullish or bearish family is validated.
- Equity-only output stays schema v1.0; option output is v1.1 (adds `option` and the OPTION type).
- The chain comes from Upstox when available (bid/ask; OI and volume converted from shares to contracts), else NSE.
- To build snapshot history, run daily after the close (not installed automatically):
  `45 15 * * 1-5 cd "/Users/supriti/Desktop/Trader/Technical agent" && .venv/bin/python cli.py chain-snapshot >> data/snapshot.log 2>&1`

## Market regime gate (`regime`)

```
.venv/bin/python cli.py regime [--json]       # ALLOW / RESTRICT / CASH posture for new long risk
.venv/bin/python cli.py regime --backfill-oi  # NSE participant-wise OI history (once; then daily top-up)
.venv/bin/python cli.py regime --test         # does the pre-registered posture help MR-extension / the families?
```
- Composite of trend (25), breadth (30), volatility (20) and distribution days (25). ≥ 60 → ALLOW, < 35 → CASH,
  in between → RESTRICT (exposure 100 / 50 / 0%). Thresholds are pre-registered in config.yaml (`regime_gate`).
- It is a ceiling on new risk, never a buy signal: in generate-signals it can only downgrade.
- FII/Client/Pro futures positioning and FII/DII cash flows are reported, not scored (sign unknown / no history).
- Caveat: breadth uses today's Nifty 500 members (survivorship), so past postures lean towards ALLOW.

## Data ingest pipeline (`ingest`)

```
.venv/bin/python cli.py ingest all            # or daily | fo | intraday | build  [--start --end --csv --workers]
```
Writes aligned 5m/15m/1h/4h Parquet to data/ingest/. Sources: NSE index and India VIX (nselib, chunked), the NSE F&O
bhavcopy (legacy and UDiFF, 2008 onwards, cached in data/ingest/fo_cache), aeron7 1-minute data (2008 to Feb 2023)
and yfinance 5m/1h. Units: volume in contracts, OI in shares, IV in %.
Gaps: no intraday spot Mar–Dec 2023, no 5m/15m Mar 2023 to Aug 2026. RBI and Budget dates are unverified seed lists.

## NIFTY premarket options (`nifty-options`, paper only)

```
.venv/bin/python cli.py nifty-options --capital 500000 [--news-json f.json] [--html page.html]
.venv/bin/python cli.py nifty-options --status   # mark open paper orders to the live chain, apply stops
.venv/bin/python cli.py nifty-options --review   # outcomes of every recommendation (real + shadow) by confidence
./scripts/install_schedule.sh [--remove]         # launchd: premarket 08:45, status every 15 min 09:20–15:20, weekdays
```
- NIFTY only. Leans CALL, PUT or BOTH from bull − bear scenario scores, gives a technical confidence of 1–10 and
  records a paper order in journal.db (`paper_orders`). Below 6 the order is SKIPPED; held legs are not stacked.
- `scripts/premarket.sh` first runs the News agent (`cli.py market --json`, NIFTY sentiment 1–10, Claude with
  `CLAUDE_API_KEY`) and folds it in with a pre-registered matrix:
  CALL: news 1–3 −2, 4–6 0, 7–10 +1. PUT: news 1–3 +1, 4–6 0, 7–10 −2. BOTH: 0.
  A bonus is dropped when news confidence is low. Combined confidence is clamped to 1–6 (unvalidated cap).
  The result goes to data/premarket/<date>.html and a notification.
- Stops: exit when the bid falls 10% below entry (`options.paper_stop_max_loss_pct`), or NIFTY crosses its stop.
  The stop is re-based on the actual fill. Unfilled orders expire at the time stop.
- SKIPPED recommendations are tracked as shadow trades under the same rules, so `--review` can compare
  confidence bands.

## Historical replay of nifty-options (tech/replay.py)

Runs the unchanged production `recommend()` and status step on as-of data from data/ingest (no look-ahead).
Option bid/ask are an assumed spread around the bhavcopy close. Intraday premiums are modelled with Black-Scholes
at the previous day's contract IV. There is no news history, so it uses the technical-only path.
Lot size is the one valid at the time.

Result, 2019-02-11 to 2023-02-28 (1,004 days):
- Old thresholds: NO TRADE every day (best score 53.5 of a nominal 100), 0 placed orders.
- Shadow trades (1,032 fills, 1 lot each): −₹67k at a 1% spread (CE −₹163k, PE +₹96k, mostly 2022), and negative
  on both sides at a 4.8% spread. 65% of exits were the 10% premium stop.
- **CE: not validated. PE: fragile.** Everything stays RESEARCH_ONLY. Stop/target sweeps run afterwards were
  overfitting and are not used.

## Tier 1: making the NIFTY score testable (2026-12-03)

`scoring.mode: raw | scaled` in config.yaml (live default: raw). Scaled mode uses a fixed set of 6 parts (max 70)
on every day, rescales to 100, and uses percentile bands set once on 2019-02-11 to 2020-12-31 and then frozen
(weak 57.3, good 62.6, strong 69.9). Code: tech/tier1.py; analysis: `scripts/tier1_validity.py`.
**2023-03-01 onwards is a reserved holdout**: tech/tier1.py refuses to read it.

Pre-registered primary test (top vs bottom quintile of bull − bear margin, 3-day NIFTY return, 10-day block
bootstrap, 2,000 resamples), evaluation period 2021 to Feb 2023, 534 days:
**Q5 − Q1 = −0.48%, 95% CI [−1.12%, +0.09%], p 0.956. The score does not predict NIFTY.**
Exploratory cuts (1d/5d, score buckets, shadow P&L by confidence) show no consistent pattern either.
Scaled replay at a 1% spread: 87 placed, +₹30k (PF 1.36), almost all of it in the tuning years. At a 4.8% spread:
−₹49k. All three allowed replays have been used; no more runs on this history.

## Upstox (read-only market data)

```
.venv/bin/python cli.py upstox                  # token, expiry, one live NIFTY quote + chain (never prints the token)
```
- Credentials: `UPSTOX_ACCESS_TOKEN` in the environment, `Technical agent/.env` or `Trader/.env` (git-ignored).
  An extended token is read-only and lasts about a year; a normal token expires daily around 03:30 IST.
- Used for the option chain, 1h/15m/5m bars and NIFTY futures volume (config `upstox:`). Daily/weekly/monthly
  bars stay on yfinance.
- Market data only: no orders and no account calls (those need a static IP). Replay and tests never call Upstox.

## Index-options risk gate (spec v7, not implemented)

Decision rules for NIFTY / BANKNIFTY single-leg option buys from the 08:45 IST premarket run. This is a written
spec only: no code implements it yet, and it is meant to run as Python, with an LLM at most explaining the result.
**Current output: SKIP every day**, because Gate D fails (the Tier 1 score did not predict NIFTY, and no option
strategy has passed an out-of-sample test after costs).

**Missing data.** If any input needed for a gate, strike, sizing or exit is missing → SKIP (DATA MISSING). Required:
open-position status, event calendar through the exit date, engine raw output, validation status (with asset and
entry/exit horizon), Bull/Bear scores, previous spot close, EMA20/50/200, ADX, ATR14, capital (₹), lot size, expiry
calendar, and option chain strike/delta/ask. If a penalty input is missing (Brent, USD/INR, FII+DII flow, 20-session
MACD histogram) → apply the penalty. Missing data never helps a trade. Nothing is guessed or backfilled.

**Hard gates (in order; any TRUE → SKIP, no strikes or sizing):**

| Gate | SKIP when |
|---|---|
| A No stacking | an index option position is already open (limit 1) |
| B Event risk | RBI MPC, Union Budget, US FOMC/NFP between today and the time-exit date |
| C Engine | upstream engine raw decision is NO TRADE |
| D Validation | the pre-registered out-of-sample 95% CI for this exact strategy crosses zero, shows negative drift, or ignores option friction (theta, spread, costs) |
| E Trend | CALL needs Spot > EMA50 > EMA200, EMA20 > EMA50, ADX ≥ 25. PUT needs Spot < EMA50 < EMA200, EMA20 < EMA50, ADX ≥ 25. Anything else fails |

**Score (base 6.0, must equal 6.0).** |Bull − Bear| ≥ 25 → 6.0, otherwise 0.0. Penalties of −1.5 each:
- CALL: Brent > $95 or USD/INR > 92.50.
- PUT: FII+DII net flow > ₹0 and GIFT Nifty > +0.75%.
- Stall: ADX ≥ 35 and |ΔMACD_hist over 3 sessions| ≤ 0.15 × (20-session hist max − min).

So execution requires a gap ≥ 25 and no penalties. Narrow gaps are SKIP: range trading is not validated.

**Not allowed:** buying a call and a put together (straddle/strangle); credit spreads, iron condors and calendars
(not validated).

**Contract and size (08:45, a conditional plan only):**
- Holding period: N trading days, equal to the validated test horizon (enter at Day 1 open, exit at Day N close).
- Expiry: the nearest one at least 2 trading days after the time-exit date.
- Strike: argmin over K of | |delta_K| − 0.50 |.
- Lots: floor(2% of capital / (ask × lot size)). If that is < 1 → SKIP. Never round up to 1 lot.

**09:15 recheck before sending the order (otherwise ABORT):**
- CALL: abort if open ≤ previous close − 1.5×ATR14. PUT: abort if open ≥ previous close + 1.5×ATR14.
- Abort if the live ask is more than 10% above the 08:45 ask.
- Recalculate lots at the live ask; abort if < 1.

**Exits:**
- Entry is a limit order at the live ask.
- Stop: underlying crosses previous close ∓ 1.5×ATR14. This needs a broker GTT or an intraday monitor.
- Time exit: 100% at 15:20 on Day N.
- No profit targets, so live trades match the fixed-horizon test.

**Open decisions before implementing:**
1. Stop: use the index 1.5×ATR level or a flat −20% option stop, not "either". The backtest behind Gate D must use the same stop.
2. Unfilled entry: e.g. cancel and SKIP if not filled by 09:20; consider entering at 09:20 instead of 09:15:00.
3. Broker: check whether SL-M orders are allowed on index options, or only SL-Limit, and what happens if a stop doesn't fill.
4. Scope: NIFTY only, or BANKNIFTY too (monthly expiries only, so higher premiums).
5. Event window: say whether the start and end days are included.

**How to pass Gate D:** the 2023-03-01+ holdout has already been used by the Tier 1 test, so it can't validate this
spec. Use a forward paper run of exactly these rules, or data not yet touched. The Upstox module is read-only, so
there is no order code.
