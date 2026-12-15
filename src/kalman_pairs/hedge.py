"""Hedge-ratio estimators and the common z-score every method is traded on.

The experiment is controlled: all methods are traded with the SAME signal
(`hedged_zscore`) and the SAME rules; the only thing that differs is the
hedge-ratio series beta_t.  Every function uses only information available
at the close of day t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class HedgeEstimate:
    beta: pd.Series
    alpha: pd.Series
    label: str

    def spread(self, y: pd.Series, x: pd.Series) -> pd.Series:
        return (y - self.beta * x - self.alpha).rename("spread")


def static_ols(y: pd.Series, x: pd.Series, train_end) -> HedgeEstimate:
    """FIXED hedge ratio: one OLS regression on the training window, frozen after."""
    ytr, xtr = y.loc[:train_end], x.loc[:train_end]
    X = np.column_stack([xtr.to_numpy(), np.ones(len(xtr))])
    (beta, alpha), *_ = np.linalg.lstsq(X, ytr.to_numpy(), rcond=None)
    return HedgeEstimate(beta=pd.Series(beta, y.index, name="beta"),
                         alpha=pd.Series(alpha, y.index, name="alpha"),
                         label="Static OLS")


def rolling_ols(y: pd.Series, x: pd.Series, window: int = 120) -> HedgeEstimate:
    """Rolling-window OLS (trailing, inclusive of today): beta = Cov(y,x)/Var(x)."""
    beta = y.rolling(window).cov(x) / x.rolling(window).var()
    alpha = y.rolling(window).mean() - beta * x.rolling(window).mean()
    return HedgeEstimate(beta=beta.rename("beta"), alpha=alpha.rename("alpha"),
                         label=f"Rolling OLS ({window}d)")


def hedged_zscore(y: pd.Series, x: pd.Series, beta: pd.Series, window: int) -> pd.Series:
    """How stretched is TODAY's hedged portfolio relative to its own recent history?

    At the close of t we hold (or would hold) the portfolio  P_s = y_s - beta_t * x_s.
    We z-score today's value against that same portfolio's values over the
    trailing `window` days, using rolling moments so it is O(n):

        mean = m_y - beta_t * m_x
        var  = v_y + beta_t^2 * v_x - 2 * beta_t * c_xy

    For a constant beta this is the classic Bollinger-band pairs z-score.
    Re-pricing the history at today's beta (rather than averaging spreads
    built with old betas) keeps a moving hedge ratio from creating fake
    signals.  The intercept drops out - the rolling mean plays its role.
    """
    my, mx = y.rolling(window).mean(), x.rolling(window).mean()
    vy, vx = y.rolling(window).var(), x.rolling(window).var()
    c = y.rolling(window).cov(x)
    num = (y - my) - beta * (x - mx)
    var = (vy + beta ** 2 * vx - 2.0 * beta * c).clip(lower=1e-12)
    return (num / np.sqrt(var)).rename("z")
