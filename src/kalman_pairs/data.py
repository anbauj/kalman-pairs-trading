"""Price data: Yahoo Finance download with a local CSV cache, plus a synthetic
pair whose true hedge ratio is known (used to verify the filter)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_prices(tickers: list[str], start: str, end: str,
                cache_dir: str | Path = "data", refresh: bool = False) -> pd.DataFrame:
    """Dividend/split-adjusted daily closes, one column per ticker."""
    cache = Path(cache_dir) / f"{'_'.join(tickers)}_{start}_{end}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    import yfinance as yf  # imported lazily so tests run offline

    raw = yf.download(list(tickers), start=start, end=end,
                      auto_adjust=True, progress=False)["Close"]
    df = raw[list(tickers)].dropna()
    if df.empty:
        raise RuntimeError(f"No price data returned for {tickers}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


def simulate_pair(n: int = 2500, seed: int = 7, break_at: int | None = 1250,
                  break_size: float = 0.35) -> pd.DataFrame:
    """A cointegrated pair whose hedge ratio drifts AND jumps.

    log x : random walk, 1% daily vol
    beta_t: 1.0 + slow sine drift + small random walk + a step at `break_at`
    spread: Ornstein-Uhlenbeck (AR(1), phi=0.97 -> half-life ~23 days)
            plus white measurement noise (bid/ask bounce, closing-print noise)
    log y = 0.5 + beta_t * log x + spread
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    log_x = np.log(50.0) + np.cumsum(rng.normal(0, 0.01, n))
    beta = 1.0 + 0.25 * np.sin(2 * np.pi * t / 900) + np.cumsum(rng.normal(0, 0.002, n))
    if break_at is not None:
        beta[break_at:] += break_size
    spread = np.zeros(n)
    eps = rng.normal(0, 0.01, n)
    for i in range(1, n):
        spread[i] = 0.97 * spread[i - 1] + eps[i]
    spread = spread + rng.normal(0, 0.006, n)
    log_y = 0.5 + beta * log_x + spread
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.DataFrame({"y": np.exp(log_y), "x": np.exp(log_x),
                         "true_beta": beta, "true_spread": spread}, index=idx)
