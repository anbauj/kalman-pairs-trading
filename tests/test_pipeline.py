import numpy as np
import pandas as pd
import pytest

from kalman_pairs.data import simulate_pair
from kalman_pairs.hedge import hedged_zscore
from kalman_pairs.pipeline import METHODS, StudyConfig, run_pair, synthetic_study


def test_hedged_zscore_equals_bollinger_for_constant_beta():
    rng = np.random.default_rng(3)
    n, w, b = 400, 50, 0.8
    x = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 3)
    y = b * x + pd.Series(rng.normal(0, 0.02, n))
    spread = y - b * x
    expected = (spread - spread.rolling(w).mean()) / spread.rolling(w).std()
    got = hedged_zscore(y, x, pd.Series(b, x.index), w)
    pd.testing.assert_series_equal(got.iloc[w:], expected.iloc[w:], check_names=False, rtol=1e-6)


def test_hedged_zscore_is_causal():
    df = simulate_pair(n=600, seed=2)
    y, x = np.log(df["y"]), np.log(df["x"])
    beta = pd.Series(1.0, y.index)
    a = hedged_zscore(y, x, beta, 40)
    y2 = y.copy(); y2.iloc[400:] += 1.0
    b = hedged_zscore(y2, x, beta, 40)
    pd.testing.assert_series_equal(a.iloc[:400], b.iloc[:400])


@pytest.fixture(scope="module")
def synthetic_result():
    sim = simulate_pair(n=1500, seed=4)
    cfg = StudyConfig(y="y", x="x", train_end=str(sim.index[699].date()), burn_in=100)
    return run_pair(cfg, prices=sim[["y", "x"]])


def test_pipeline_runs_offline_and_reports_all_methods(synthetic_result):
    r = synthetic_result
    assert set(r["metrics"]) == set(METHODS)
    test_start = pd.Timestamp(r["diagnostics"]["test_start"])
    for m in METHODS:
        bt = r["tests"][m]
        assert bt.index[0] == test_start           # only out-of-sample days are reported
        assert np.isfinite(bt["net"]).all()


def test_nothing_after_train_end_changes_fitted_choices(synthetic_result):
    """Scramble the test period: Kalman params, window and lookback must be identical."""
    sim = simulate_pair(n=1500, seed=4)[["y", "x"]].copy()
    sim.iloc[700:, 0] *= np.exp(np.random.default_rng(9).normal(0, 0.05, 800)).cumprod()
    cfg = StudyConfig(y="y", x="x", train_end=str(sim.index[699].date()), burn_in=100)
    r2 = run_pair(cfg, prices=sim)
    d1, d2 = synthetic_result["diagnostics"], r2["diagnostics"]
    for k in ("kalman_delta", "kalman_obs_var", "rolling_window", "signal_lookback", "static_beta"):
        assert d1[k] == d2[k], k


def test_synthetic_study_kalman_tracks_truth_best():
    s = synthetic_study(n=1500, train_n=600)
    assert s["beta_rmse"]["Kalman"] < s["beta_rmse"]["Static OLS"]
    assert s["beta_rmse"]["Kalman"] < s["beta_rmse"]["Rolling OLS"]
