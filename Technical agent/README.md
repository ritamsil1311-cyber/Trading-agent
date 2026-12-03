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

| Module | What it does |
|---|---|
| tech/data.py | yfinance 1mo/1wk/1d/1h/15m/5m, session-aligned 4h, IST timestamps, freshness |
| tech/structure.py | swings (with confirmation bar), HH/HL, BOS/CHoCH, S/R, equal highs/lows, sweeps, FVGs, order-block candidates, premium/discount |
| tech/volume.py | volume profile (POC/VAH/VAL/HVN/LVN), session and anchored VWAP, volume behaviour |
| tech/derivatives.py | NSE option chain (PCR, OI walls, writing, ATM IV, skew), futures OI buildup and basis, IV percentile from stored snapshots |
| tech/quant.py | indicators, statistics, regime (1–7), cost model, a daily backtest with no look-ahead |
| tech/setups.py | scenarios, scoring, sizing, decision |
| tech/report.py | A–H report |

What it can't do with free data (reported in every run, scored 0, weights not redistributed):
- **Order flow** (bid/ask, delta, CVD, footprint, depth): needs a broker or exchange feed.
- **Index volume** on Yahoo is zero, so indices get no volume profile or VWAP. That caps their score at 70.
- **Futures OI** from NSE is best-effort. Gamma exposure is not computed.
- **IV percentile** appears after 20 daily runs (stored in data/derivatives.db).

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
- To build snapshot history, run daily after the close (not installed automatically):
  `45 15 * * 1-5 cd "/Users/supriti/Desktop/Trader/Technical agent" && .venv/bin/python cli.py chain-snapshot >> data/snapshot.log 2>&1`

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
