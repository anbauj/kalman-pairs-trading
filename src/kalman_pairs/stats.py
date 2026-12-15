"""Statistical diagnostics for a candidate pair."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint


def engle_granger(y: pd.Series, x: pd.Series) -> dict:
    """Engle-Granger cointegration test (H0: NO cointegration)."""
    t, p, _ = coint(y, x)
    return {"eg_tstat": float(t), "eg_pvalue": float(p)}


def adf(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller on a spread (H0: unit root / not mean-reverting)."""
    s = series.dropna()
    with warnings.catch_warnings():  # statsmodels 0.15 return-type deprecation notice
        warnings.simplefilter("ignore", FutureWarning)
        t, p, *_ = adfuller(s, autolag="AIC")
    return {"adf_tstat": float(t), "adf_pvalue": float(p)}


def half_life(spread: pd.Series) -> float:
    """Mean-reversion half-life in days from an AR(1) fit: ds_t = a + b*s_{t-1}."""
    s = spread.dropna()
    lag = s.shift(1).iloc[1:]
    ds = s.diff().iloc[1:]
    X = np.column_stack([lag.to_numpy(), np.ones(len(lag))])
    (b, _), *_ = np.linalg.lstsq(X, ds.to_numpy(), rcond=None)
    return float(-np.log(2) / b) if b < 0 else float("inf")
