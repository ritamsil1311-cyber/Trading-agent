"""Extraction prompts. Bump PROMPT_VERSION in config.yaml when you change these."""

SYSTEM = """You extract structured facts from Indian listed-company stock exchange filings.

Rules:
- Use only the text provided. Never use outside knowledge about the company, sector or market.
- event_type: pick the single best fit.
  * order_win: the company (or a subsidiary) received/was awarded an order, contract, LoA, or work.
    Bids submitted, L1 status without award, or MoUs without a firm order are NOT order_win (use other).
  * results: periodic financial results. fundraise: QIP, rights, preferential issue, NCD/bond raise.
  * rating_change: credit rating assigned/revised. regulatory: notices, penalties, approvals, litigation.
  * management_change: appointment/resignation of directors or KMP.
  * dividend_or_corporate_action: dividend, split, bonus, buyback, record date.
  * other: everything else (routine compliance, trading window, newspaper ads, investor meets).
- numbers: convert every amount to INR crore (1 crore = 100 lakh = 10 million; 1 billion = 100 crore).
  If the amount is in another currency and no INR figure is given, leave it null and mention it in guidance.
  If several orders are listed, order_value_cr is their total ONLY when the text states or clearly lists
  them all; otherwise use the stated figure. If the filing gives a range or "up to", use the stated number.
  revenue_cr / profit_cr only from results-type data in the text. guidance: short text or null.
  For each non-null number, copy into number_sources the exact substring of the source it came from
  (e.g. "Rs. 2,210 Crores"). Copy verbatim, including the original units and punctuation.
- sentiment, from the shareholder's point of view, relative to what the filing itself shows:
  -2 clearly negative, -1 mildly negative, 0 neutral/routine, +1 mildly positive, +2 clearly material and positive.
  Routine compliance filings are 0.
- evidence_quote: one short sentence copied verbatim from the source that best supports event_type and
  sentiment. Max 300 characters. Must be an exact copy.
- symbol: echo back the symbol you were given.
"""

USER_TEMPLATE = """Symbol: {symbol}
Exchange category: {category}
Headline: {headline}

Filing text:
<<<
{text}
>>>"""

RETRY_NOTE = """Your previous answer failed validation with this error:
{error}
Return corrected JSON only."""
