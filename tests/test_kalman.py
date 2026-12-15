import numpy as np
import pandas as pd
import pytest

from kalman_pairs.data import simulate_pair
from kalman_pairs.hedge import rolling_ols, static_ols
from kalman_pairs.kalman import KalmanParams, fit_params, kalman_hedge


@pytest.fixture(scope="module")
def sim():
    df = simulate_pair(n=2000, seed=1)
    return df, np.log(df["y"]), np.log(df["x"])


def test_kalman_tracks_true_beta_better_than_fixed(sim):
    df, y, x = sim
    params = fit_params(y.iloc[:800], x.iloc[:800])
    k = kalman_hedge(y, x, params)
    s = static_ols(y, x, y.index[799])
    truth = df["true_beta"].iloc[800:]
    rmse_k = np.sqrt(((k.beta.iloc[800:] - truth) ** 2).mean())
    rmse_s = np.sqrt(((s.beta.iloc[800:] - truth) ** 2).mean())
    assert rmse_k < 0.5 * rmse_s
    assert rmse_k < 0.15


def test_kalman_is_causal(sim):
    """Changing the future must not change anything already computed."""
    _, y, x = sim
    p = KalmanParams(1e-5, 1e-4)
    a = kalman_hedge(y, x, p)
    y2 = y.copy()
    y2.iloc[1500:] += 0.3
    b = kalman_hedge(y2, x, p)
    pd.testing.assert_series_equal(a.beta.iloc[:1500], b.beta.iloc[:1500])
    pd.testing.assert_series_equal(a.zscore.iloc[:1500], b.zscore.iloc[:1500])
    assert not np.allclose(a.beta.iloc[1500:], b.beta.iloc[1500:])


def test_tiny_delta_converges_to_ols():
    """With delta -> 0 and a constant true beta, the filter is recursive least squares."""
    rng = np.random.default_rng(0)
    n = 3000
    x = pd.Series(np.cumsum(rng.normal(0, 0.02, n)) + 3.0)
    y = 1.3 * x + 0.2 + pd.Series(rng.normal(0, 0.01, n))
    k = kalman_hedge(y, x, KalmanParams(delta=1e-12, obs_var=1e-4))
    beta_ols = np.polyfit(x, y, 1)[0]
    assert abs(k.beta.iloc[-1] - beta_ols) < 1e-2
    assert abs(k.beta.iloc[-1] - 1.3) < 2e-2


def test_zscore_is_standardised_after_burn_in(sim):
    _, y, x = sim
    k = kalman_hedge(y, x, fit_params(y.iloc[:800], x.iloc[:800]))
    # simulate_pair puts a hedge-ratio jump at t=1250; check calm regimes on both sides
    assert 0.8 < k.zscore.iloc[200:800].std() < 1.2      # in-sample
    assert 0.8 < k.zscore.iloc[1350:].std() < 1.4        # out-of-sample, post-break


def test_structural_break_shows_up_in_zscore(sim):
    _, y, x = sim
    k = kalman_hedge(y, x, fit_params(y.iloc[:800], x.iloc[:800]))
    assert k.zscore.iloc[1245:1300].abs().max() > 5 * k.zscore.iloc[200:800].std()


def test_rolling_ols_matches_lstsq(sim):
    _, y, x = sim
    w = 120
    r = rolling_ols(y, x, w)
    t = 900
    ys, xs = y.iloc[t - w + 1:t + 1], x.iloc[t - w + 1:t + 1]
    beta, alpha = np.polyfit(xs, ys, 1)
    assert r.beta.iloc[t] == pytest.approx(beta, rel=1e-8)
    assert r.alpha.iloc[t] == pytest.approx(alpha, rel=1e-6)
