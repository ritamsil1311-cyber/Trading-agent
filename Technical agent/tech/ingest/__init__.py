"""Free-data ingestion + NSE multi-timeframe alignment (research data only; nothing here trades).

Modules
  session     09:15-anchored bins, 1-min label normalisation, strict t-1 daily merge
  iv          Black-Scholes (with dividend yield) + brentq implied volatility
  nse         NSE index / VIX daily (nselib, chunked) and F&O bhavcopy (NSE archives, both formats)
  yfsrc       yfinance daily + recent intraday (accumulates locally across runs)
  intraday    aeron7/nifty-banknifty-intraday-data loader (sparse git fetch) + generic 1-min CSV loader
  options_csv expired-options CSV parser (Kaggle / Shoonya / aeron7 filename contracts)
  events      expiry / RBI MPC / Union Budget / >1% gap calendar
  build       orchestration, coverage + reconciliation report

Units (as NSE publishes them): option/futures Volume = contracts, OI = shares (units), IV = annualised %.
Timestamps: bar START in Asia/Kolkata; every bar also carries Bar_End. Use a bar only after Bar_End.
"""
