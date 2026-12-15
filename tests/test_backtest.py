import numpy as np
import pandas as pd
import pytest

from kalman_pairs.backtest import hold_beta_at_entry, run_backtest
from kalman_pairs.metrics import count_trades, performance
from kalman_pairs.signals import positions_from_z

IDX = pd.bdate_range("2020-01-01", periods=6)


def test_hysteresis_rules():
    z = pd.Series([0.0, 2.5, 1.0, 0.4, -2.2, -0.3], IDX)
    pos = positions_from_z(z, entry=2.0, exit=0.5)
    assert pos.tolist() == [0, -1, -1, 0, 1, 0]


def test_positions_inactive_before_start():
    z = pd.Series([3.0, 3.0, 0.0, 3.0, 3.0, 0.0], IDX)
    pos = positions_from_z(z, active_from=IDX[3])
    assert pos.tolist() == [0, 0, 0, -1, -1, 0]


def test_returns_use_previous_day_weights():
    """Position taken at close of t must earn t+1's return, never t's."""
    py = pd.Series([100, 110, 121, 121, 121, 121.0], IDX)
    px = pd.Series([100, 100, 100, 100, 100, 100.0], IDX)
    pos = pd.Series([0, 1, 1, 0, 0, 0.0], IDX)
    beta = pd.Series(1.0, IDX)
    bt = run_backtest(py, px, pos, beta, cost_bps=0)
    # entered at close of day 1 -> no PnL from the day-1 jump, +10% * 0.5 weight on day 2
    assert bt["gross"].iloc[1] == 0.0
    assert bt["gross"].iloc[2] == pytest.approx(0.5 * 0.10)


def test_costs_charged_on_turnover():
    py = pd.Series(100.0, IDX)
    px = pd.Series(100.0, IDX)
    pos = pd.Series([0, 1, 1, 0, 0, 0.0], IDX)
    bt = run_backtest(py, px, pos, pd.Series(1.0, IDX), cost_bps=10)
    # enter: |0.5|+|0.5| = 1.0 turnover; exit: same -> 2 x 10bp
    assert bt["cost"].sum() == pytest.approx(2 * 10 / 1e4)
    assert bt["net"].sum() == pytest.approx(-2 * 10 / 1e4)


def test_changing_beta_creates_turnover_only_when_rebalancing_daily():
    py = pd.Series(100.0, IDX)
    px = pd.Series(100.0, IDX)
    pos = pd.Series([1, 1, 1, 1, 1, 1.0], IDX)
    beta = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4, 1.5], IDX)
    daily = run_backtest(py, px, pos, beta, cost_bps=5, rebalance="daily")
    entry = run_backtest(py, px, pos, beta, cost_bps=5, rebalance="entry")
    assert daily["turnover"].iloc[1:].sum() > 0
    assert entry["turnover"].iloc[1:].sum() == pytest.approx(0)


def test_hold_beta_resets_on_new_trade():
    pos = pd.Series([1, 1, 0, -1, -1, 0.0], IDX)
    beta = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], IDX)
    assert hold_beta_at_entry(pos, beta).tolist() == [1, 1, 3, 4, 4, 6]


def test_trade_count_and_metrics():
    pos = pd.Series([0, 1, 1, -1, 0, 1.0], IDX)
    assert count_trades(pos) == 3
    bt = pd.DataFrame({"net": [0.01, -0.005, 0.01, 0.0, 0.002, 0.003],
                       "position": pos.values, "turnover": 0.0, "cost": 0.0}, index=IDX)
    m = performance(bt)
    assert m["MaxDD"] == pytest.approx(-0.005)
    assert m["Sharpe"] > 0
