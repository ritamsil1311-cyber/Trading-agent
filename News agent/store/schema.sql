CREATE TABLE IF NOT EXISTS announcements (
    id            TEXT PRIMARY KEY,           -- source-specific id, prefixed with source
    symbol        TEXT NOT NULL,
    source        TEXT NOT NULL,              -- bse | nse | rss:<feed>
    published_at  TEXT NOT NULL,              -- ISO8601 UTC: when the item became public
    fetched_at    TEXT NOT NULL,              -- ISO8601 UTC: when we downloaded it
    headline      TEXT NOT NULL,
    body          TEXT,
    url           TEXT,
    content_hash  TEXT NOT NULL UNIQUE,
    category      TEXT,
    live_only     INTEGER NOT NULL DEFAULT 0  -- 1 for RSS: no reliable history, never backtest
);
CREATE INDEX IF NOT EXISTS ix_ann_symbol_pub ON announcements(symbol, published_at);

CREATE TABLE IF NOT EXISTS extractions (
    item_id         TEXT NOT NULL REFERENCES announcements(id),
    event_type      TEXT NOT NULL,
    numbers_json    TEXT NOT NULL,
    sentiment       INTEGER NOT NULL,
    evidence_quote  TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    blind           INTEGER NOT NULL DEFAULT 0,
    prompt_version  TEXT NOT NULL,
    flags_json      TEXT NOT NULL DEFAULT '[]',
    raw_json        TEXT NOT NULL,
    PRIMARY KEY (item_id, model_version, blind, prompt_version)
);

CREATE TABLE IF NOT EXISTS prices (
    symbol     TEXT NOT NULL,
    date       TEXT NOT NULL,   -- YYYY-MM-DD trading date (IST)
    open       REAL, high REAL, low REAL, close REAL,
    adj_close  REAL,
    volume     REAL,
    PRIMARY KEY (symbol, date)
);

-- Generic LLM response cache keyed by hash(model, prompt_version, input). Re-runs never re-spend.
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key   TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    model       TEXT NOT NULL,
    response    TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

-- Annual revenue (INR crore) by fiscal-year end. available_from = FY end + reporting lag,
-- so point-in-time lookups never see a figure before it could have been published.
CREATE TABLE IF NOT EXISTS fundamentals (
    symbol          TEXT NOT NULL,
    fy_end          TEXT NOT NULL,
    available_from  TEXT NOT NULL,
    revenue_cr      REAL,
    PRIMARY KEY (symbol, fy_end)
);

-- Financial statement line items (long format), INR. available_from = period end + filing deadline.
-- Note: yfinance serves the latest (possibly restated) figures, not as-originally-reported.
CREATE TABLE IF NOT EXISTS financials (
    symbol          TEXT NOT NULL,
    freq            TEXT NOT NULL,          -- annual | quarterly
    statement       TEXT NOT NULL,          -- income | balance | cashflow
    period_end      TEXT NOT NULL,
    available_from  TEXT NOT NULL,
    item            TEXT NOT NULL,
    value           REAL,
    PRIMARY KEY (symbol, freq, statement, period_end, item)
);

CREATE TABLE IF NOT EXISTS company_info (
    symbol    TEXT PRIMARY KEY,
    sector    TEXT,
    industry  TEXT,
    updated_at TEXT,
    -- yfinance's own *current* ratios. Used ONLY as a live data-quality cross-check, never as an input,
    -- because they are today's values and would leak into backtests.
    yf_price_to_book REAL,
    yf_roe REAL,
    financial_currency TEXT     -- yfinance label; UNRELIABLE (HCLTECH says USD, reports INR) so we verify
);

-- BSE shareholding pattern, promoter group. published_at = Fld_AuthoriseDate (IST) as UTC ISO.
CREATE TABLE IF NOT EXISTS shareholding (
    symbol           TEXT NOT NULL,
    qtr_id           INTEGER NOT NULL,
    quarter_end      TEXT NOT NULL,
    published_at     TEXT NOT NULL,
    promoter_pct     REAL,
    pledged_pct      REAL,      -- % of promoter shares pledged
    encumbered_pct   REAL,      -- % of promoter shares encumbered (pledge + NDU + other)
    PRIMARY KEY (symbol, qtr_id)
);
