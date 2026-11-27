# News agent — Indian equities news-signal research tool

> **Not financial advice.** This is a research tool. Backtest results describe the past under
> simplifying assumptions and **do not predict future returns**. Do not trade real money on its output.

Collects corporate announcements (BSE first), extracts structured facts with an LLM, and
(later steps) runs a strictly point-in-time analyzer and a cost-aware backtester.

## Status

| Step | State |
|---|---|
| 1. Collectors | BSE and RSS news done (RSS is live-only). NSE not built yet |
| 2. Prices | Done (yfinance, cached in SQLite) + annual revenue, stored point-in-time |
| 3. Extraction | Done, unit-tested with a fake LLM. Not yet run on real filings |
| 4. Analyzer | Done: news + point-in-time fundamentals, no-look-ahead tests pass. Providers: anthropic, openai, gemini |
| 5. Backtester | Done (`backtest`): event study on BSE filings. **First run (2026-11-26): no validated news edge** |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env          # ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY (never commit it)
python -m pytest
```

If you move this folder, use `python -m pip` / `python -m pytest`: the scripts in `.venv/bin` hard-code the old path.

```bash
```

All tunable settings (model name, rate limits, costs, thresholds) are in `config.yaml`.

## Commands

```bash
# Historical BSE announcements + order-candidate PDFs + daily prices + Nifty 50 + annual revenue
python cli.py backfill --symbols symbols/liquid30.csv --from 2023-11-01 --to 2026-11-26
python cli.py backfill --symbols symbols/liquid30.csv --from 2023-11-01 --skip-announcements  # prices only

# Live poll: recent BSE filings + news headlines (news is live-only, never backtested)
python cli.py collect --symbols symbols/trending6.csv --days 21 --print

# Point-in-time news analysis (default as-of = now)
python cli.py analyze --symbols symbols/trending6.csv --json-out reports/analysis.json
python cli.py analyze TATASTEEL --symbols symbols/trending6.csv --as-of 2026-11-20T11:00

# Same analysis on identical inputs across providers (llm.compare_providers)
python cli.py compare --symbols symbols/trending6.csv

# Research shortlist: analyse all Nifty 50, then each picker model ranks exactly 5
python cli.py collect --symbols symbols/nifty50.csv --days 21
python cli.py pick --symbols symbols/nifty50.csv --pick-providers openai gemini

# LLM extraction (milestone: order-win candidates only; --all to drop the filter)
python cli.py extract --limit 20 --latest --json-out reports/extract_sample.json
python cli.py extract --symbol BEL --blind        # blind mode: names and dates stripped before sending
```

The symbols file is CSV: `symbol,bse_code,company_name`.

## Fundamentals layer (`fundamentals/`)

Point-in-time snapshot per stock, sent to the analyzer next to the news:

| Checklist area | Metrics | Source | Visible from |
|---|---|---|---|
| Revenue & profitability | revenue 3y CAGR, operating margin (latest, 3y avg, trend), net margin, profitable years | yfinance statements | FY end + 60 d / quarter end + 45 d |
| Balance sheet | debt/equity, interest cover, net cash | yfinance balance sheet | same |
| Capital efficiency | ROE, ROCE (ROA for financials), OCF/net income, FCF, capex/OCF, sector-peer medians | computed | same |
| Valuation | P/E (TTM if 4 newer quarters, else FY), P/B, PEG, P/E percentile vs own history, peer medians | our prices × statements | last closed session |
| Margin of safety | reverse DCF: 10-yr FCF growth implied by today's EV (3y-avg FCF, r=12%, g∞=5%) | computed | same |
| Ownership | promoter %, 4-quarter change, % of promoter shares pledged/encumbered | BSE `Corp_shpPromoterNGroup_ng` | BSE publication time |
| Red flags | auditor/KMP exits, defaults, regulator action, fraud/forensic, downgrades, pledge activity | regex over 12 m of BSE filing headlines | `published_at` |

Banks and other financials skip debt ratios and ROCE and use ROE, ROA and P/B instead.
**Not covered (no reliable data):** management pay and capital-allocation track record, related-party detail,
accounting-anomaly forensics beyond OCF/NI, competitive moat. The analyzer is told to treat these as unknowns.
Technicals are deferred.

```bash
python cli.py fundamentals --load            # fetch for symbols/nifty50.csv, then print the scorecard
python cli.py fundamentals HINDALCO BEL      # scorecard only (peer medians use the whole file)
```

Data caveats:
* yfinance returns the latest (possibly restated) statements, not as originally reported, and only ~4-5 years.
* Book value for some banks disagrees with yfinance's own summary (HDFC Bank: P/B 1.62 from statements vs 2.18).
  In live mode, gaps over 25% are flagged as `data_quality_warnings`. That check never runs on past dates.
* Companies without a promoter group (e.g. HDFC Bank) show promoter_pct 0 with a note.

## Backtester (`backtest/`)

```bash
python cli.py backtest --symbols symbols/backtest_universe.csv        # Nifty 50 + liquid30
python cli.py backtest --symbols symbols/backtest_universe.csv --all  # every (signal, horizon) cell
```

Event study of BSE filings, no LLM. LLM leans are not backtested because the models were trained on
2021-2026 and would carry hindsight.

* **Signals:** each filing class (`results`, `order_win`, `acquisition`, `credit_rating`, ...; see
  `backtest/events.py`), `ANY_NEWS`, and `TRENDING`, which flags a burst of material filings (at least 3 in 3
  sessions and at least 3x the 60-session rate). `TRENDING` stands in for "trending" because Google News has
  no history. Each also has `|up`/`|down` variants, where the entry session moved at least 1.5 sigma vs Nifty.
* **Timing:** entry is the first session that opens after BSE dissemination. `|up`/`|down` signals buy the
  next session's open after the reaction day. Holds are 1/5/10/20 sessions. Round-trip delivery cost
  including slippage is 0.42%.
* **Control:** the same stock on random dates in the same split, away from the events (200 draws).
  This absorbs survivor drift.
* **Validation:** discovery uses the tune split (to 2024-12-31) with Benjamini-Hochberg q < 0.10. The
  holdout (2025 onward) must confirm the same side: p < 0.05, the CI excludes 0, profitable after costs,
  and still profitable after removing the best single stock (otherwise the cell is `FRAGILE`).
* **Data gap:** BSE blocked the 2021 backfill partway through. About 20 stocks have history from
  2021-2023, and the rest start in Nov 2025.

## Data model

SQLite at `data/trader.db`: `announcements`, `extractions`, `prices`, `fundamentals`, `llm_cache`.
`published_at` (when BSE disseminated it, stored in UTC) is separate from `fetched_at`. Items are
de-duplicated by `content_hash` = symbol + headline + body + attachment filename.

## BSE endpoint notes (observed 2026-11-26, not assumed)

* The endpoint name was taken from bseindia.com's own front-end JS bundle:
  `GET https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w`
  with `pageno, strCat=-1, strPrevDate=YYYYMMDD, strToDate=YYYYMMDD, strScrip=<BSE code>,
  strSearch=P, strType=C, subcategory=-1`.
* It returns `{"Table": [...rows], "Table1": [{"ROWCNT": total}]}` with **50 rows per page**.
* A 1-year date window returns the same rows as 30-day windows, so we query one year at a time.
* Timestamps (`DissemDT`, `NEWS_DT`) are IST without an offset. We use `DissemDT` as `published_at`.
* Attachments: rows with `PDFFLAG=1` are served only from `/xml-data/corpfiling/AttachHis/`
  (`AttachLive/` returns 404 for them). `PDFFLAG=0` uses `AttachLive/`.
* Access: Akamai sits in front of the API. Requests work with ordinary browser headers
  (`User-Agent`, `Referer`, `Origin`, `Accept-Language`). Leave out `Origin` or `Accept-Language`
  and you get a 403 or an empty body. Command-line curl got 403 even with those headers, while
  Python httpx got 200. A 401/403 raises `CollectorBlocked` and the run stops. No workarounds are used.
* Many order wins (e.g. BEL) are filed as generic "Press Release / Media Release" with
  boilerplate headlines, so the PDF text matters. Subcategory
  `Award of Order / Receipt of Order` exists for companies that use it.

## Extraction

* Output is constrained to a strict JSON schema (`output_config.format`) and then validated again
  with pydantic. On failure it retries once with the validation error, and a second failure is logged and skipped.
* Every amount is checked against the source text, with unit conversion (crore/lakh/million/billion).
  `number_sources` and `evidence_quote` must appear verbatim. Anything that fails is **flagged**, not dropped.
* `order_pct_of_last_fy_revenue` uses the latest fiscal-year revenue that was public before the
  announcement (FY end + 60 days reporting lag). Revenue comes from yfinance and covers 4 fiscal years only.
* Each row stores the model id that actually answered. Responses are cached in `llm_cache`, keyed by
  model + prompt version + blind flag + full input, so re-runs cost nothing.
* Server-side refusal fallback is on by default (`llm.server_side_fallback`). If the primary model's
  safety classifier declines, the API re-runs the request on a fallback model, and the stored
  `model_version` shows which model answered.

## Known limitations

* Moneycontrol's RSS feeds respond but are stale: the newest item was from April 2024 when tested on 2026-11-26.
  Google News sometimes rate-limits (HTTP 429). The client backs off and retries.
* Gemini (tested 2026-11-26): `gemini-2.5-*` return 404 (closed to new users), the newest Flash models
  returned 503 "high demand" on every call, and only the `*-flash-lite` models answered. The client falls back
  through `llm.gemini_models` and records which model answered, so check that before comparing with GPT-5.5.
* `symbols/nifty50.csv` maps tickers to BSE codes by ISIN using BSE's own scrip list. BSE Ltd isn't BSE-listed, so it gets news only.
* Default is headlines only (`bse.pdf_download: none`). Generic headlines like "Press Release" carry little information.

* The milestone downloads PDFs only for order-like categories/headlines (`bse.pdf_download: candidates`).
  Set it to `all` for full coverage (much slower: about 1 request/second).
* The order-win pre-filter is keyword based and can miss oddly worded filings.
* yfinance data can have gaps and occasional bad prints. Survivorship bias: the 30-stock list is
  *today's* liquid names.
* Blind mode strips names and dates using regex. It is not perfect anonymisation: product names, project
  names and amounts can still identify a company.
* BSE timestamps are dissemination times. Some filings disseminate after market hours. The backtester
  (to be built) will always enter at the next session open.
