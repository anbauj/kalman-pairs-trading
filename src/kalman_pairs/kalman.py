"""Kalman filter for a time-varying hedge ratio.

Model (state space, all in log prices):

    observation:  y_t = beta_t * x_t + alpha_t + v_t,      v_t ~ N(0, V_e)
    state:        [beta_t, alpha_t] = [beta_{t-1}, alpha_{t-1}] + w_t,
                  w_t ~ N(0, W),   W = delta / (1 - delta) * I

`delta` controls how fast the hedge ratio is allowed to drift:
    delta -> 0     : beta is (almost) constant -> converges to recursive OLS
    delta large    : beta chases every wiggle   -> spread becomes noise

The filter is strictly causal: the forecast error e_t uses only the state
estimated from data up to t-1, so nothing here looks into the future.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

LOG_2PI = np.log(2.0 * np.pi)


@dataclass(frozen=True)
class KalmanParams:
    delta: float = 1e-4   # state (hedge-ratio) drift
    obs_var: float = 1e-3  # observation noise variance V_e


@dataclass
class KalmanOutput:
    beta: pd.Series            # filtered beta_{t|t}  (known at the close of day t)
    alpha: pd.Series           # filtered alpha_{t|t}
    beta_prior: pd.Series      # predicted beta_{t|t-1} (used to form e_t)
    innovation: pd.Series      # e_t = y_t - (beta_{t|t-1} x_t + alpha_{t|t-1})
    innovation_var: pd.Series  # Q_t = Var(e_t)
    zscore: pd.Series          # e_t / sqrt(Q_t)  -> the trading signal
    params: KalmanParams


def _run_filter(y: np.ndarray, x: np.ndarray, delta: float, obs_var: float,
                p0: float = 10.0):
    """Core recursion, written with explicit 2x2 algebra for speed.

    Returns arrays (beta, alpha, beta_prior, e, Q).
    """
    n = len(y)
    w = delta / (1.0 - delta)
    b, a = 0.0, 0.0                    # diffuse start; burn-in absorbs it
    p00, p01, p11 = p0, 0.0, p0        # state covariance P (symmetric)

    beta = np.empty(n)
    alpha = np.empty(n)
    beta_prior = np.empty(n)
    err = np.empty(n)
    qvar = np.empty(n)

    for t in range(n):
        xt = x[t]
        # --- predict: random-walk state, so mean is unchanged, covariance grows
        r00, r01, r11 = p00 + w, p01, p11 + w
        # --- forecast y_t from information up to t-1
        yhat = b * xt + a
        rf0 = r00 * xt + r01           # R @ F,  F = [x_t, 1]
        rf1 = r01 * xt + r11
        q = xt * rf0 + rf1 + obs_var   # F R F' + V_e
        e = y[t] - yhat
        beta_prior[t] = b
        err[t] = e
        qvar[t] = q
        # --- update with the Kalman gain
        k0, k1 = rf0 / q, rf1 / q
        b += k0 * e
        a += k1 * e
        p00 = r00 - k0 * k0 * q
        p01 = r01 - k0 * k1 * q
        p11 = r11 - k1 * k1 * q
        beta[t] = b
        alpha[t] = a

    return beta, alpha, beta_prior, err, qvar


def kalman_hedge(y: pd.Series, x: pd.Series,
                 params: KalmanParams = KalmanParams()) -> KalmanOutput:
    """Run the filter over aligned log-price series y (dependent) and x."""
    if not y.index.equals(x.index):
        raise ValueError("y and x must share the same index")
    beta, alpha, beta_prior, e, q = _run_filter(
        y.to_numpy(float), x.to_numpy(float), params.delta, params.obs_var)
    idx = y.index
    return KalmanOutput(
        beta=pd.Series(beta, idx, name="beta"),
        alpha=pd.Series(alpha, idx, name="alpha"),
        beta_prior=pd.Series(beta_prior, idx, name="beta_prior"),
        innovation=pd.Series(e, idx, name="innovation"),
        innovation_var=pd.Series(q, idx, name="innovation_var"),
        zscore=pd.Series(e / np.sqrt(q), idx, name="z"),
        params=params,
    )


def log_likelihood(y: np.ndarray, x: np.ndarray, delta: float, obs_var: float,
                   burn_in: int = 60) -> float:
    """Gaussian prediction-error log-likelihood (ignoring the burn-in)."""
    _, _, _, e, q = _run_filter(y, x, delta, obs_var)
    e, q = e[burn_in:], q[burn_in:]
    return float(-0.5 * np.sum(LOG_2PI + np.log(q) + e * e / q))


def fit_params(y: pd.Series, x: pd.Series, burn_in: int = 60,
               bounds=((-9.0, -2.0), (-7.0, -1.0))) -> KalmanParams:
    """Estimate (delta, obs_var) by maximum likelihood.

    Call this on the TRAINING window only, then run `kalman_hedge` on the
    full sample with the fitted parameters; the test period never influences
    the parameters.  Search is in log10 space: coarse grid, then L-BFGS-B.
    """
    yv, xv = y.to_numpy(float), x.to_numpy(float)

    def nll(p):
        return -log_likelihood(yv, xv, 10 ** p[0], 10 ** p[1], burn_in)

    grid = [(d, v) for d in np.linspace(*bounds[0], 8)
            for v in np.linspace(*bounds[1], 7)]
    start = min(grid, key=nll)
    res = minimize(nll, np.array(start), method="L-BFGS-B", bounds=bounds)
    best = res.x if res.fun <= nll(start) else np.array(start)
    return KalmanParams(delta=float(10 ** best[0]), obs_var=float(10 ** best[1]))
