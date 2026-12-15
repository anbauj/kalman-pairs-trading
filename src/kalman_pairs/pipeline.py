"""End-to-end study: fixed vs rolling vs Kalman hedge ratio, out of sample.

Protocol (identical for every method, so the comparison is fair):
  1. Split the sample at `train_end`.  Nothing after it is used to choose
     anything - not the hedge ratio, not a window, not a Kalman parameter.
  2. Hedge ratio beta_t - the ONLY thing that differs between methods:
       Static OLS  : one regression on the training window, frozen.
       Rolling OLS : trailing-window regression; window picked by training
                     Sharpe (the baseline gets its best in-sample shot).
       Kalman      : 2-state filter, (delta, V_e) fitted by maximum likelihood
                     on training data - a statistical criterion, not a trading one.
  3. Signal: `hedged_zscore` with lookback L = training half-life of the
     static spread (clipped to [20, 250] days).  Same L, same entry/exit
     thresholds, same costs, same execution (close t -> returns t+1) for all.
  4. Report the test period only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .data import load_prices, simulate_pair
from .hedge import hedged_zscore, rolling_ols, static_ols
from .kalman import fit_params, kalman_hedge
from .metrics import performance
from .signals import positions_from_z
from .stats import adf, engle_granger, half_life

METHODS = ("Static OLS", "Rolling OLS", "Kalman")


@dataclass
class StudyConfig:
    y: str = "EWA"
    x: str = "EWC"
    start: str = "2006-01-01"
    end: str = "2026-12-01"
    train_end: str = "2015-12-31"
    entry: float = 2.0
    exit: float = 0.5
    cost_bps: float = 5.0
    rebalance: str = "daily"          # or "entry" (freeze beta during a trade)
    roll_grid: tuple = (60, 120, 250, 500)
    burn_in: int = 250                # days skipped at the start of training evaluation
    stress_window: tuple = ("2020-02-15", "2020-04-30")  # COVID crash: re-run stats without it
    label: str = field(default="")

    def __post_init__(self):
        self.roll_grid = tuple(self.roll_grid)
        self.stress_window = tuple(self.stress_window)
        if not self.label:
            self.label = f"{self.y} / {self.x}"


def _backtest(z, beta, py, px, lo, hi, cfg: StudyConfig, cost_bps=None, rebalance=None):
    pos = positions_from_z(z, cfg.entry, cfg.exit, active_from=lo)
    bt = run_backtest(py, px, pos, beta,
                      cfg.cost_bps if cost_bps is None else cost_bps,
                      rebalance or cfg.rebalance)
    return bt.loc[lo:hi]


def _sharpe(bt) -> float:
    s = performance(bt)["Sharpe"]
    return float(s) if np.isfinite(s) else -np.inf


def run_pair(cfg: StudyConfig, prices: pd.DataFrame | None = None) -> dict:
    """Run the full protocol for one pair. `prices` may be passed in (columns cfg.y, cfg.x)."""
    if prices is None:
        prices = load_prices([cfg.y, cfg.x], cfg.start, cfg.end)
    py, px = prices[cfg.y], prices[cfg.x]
    y, x = np.log(py), np.log(px)
    idx = y.index
    train_end = pd.Timestamp(cfg.train_end)
    test_start = idx[idx > train_end][0]
    train_eval_start = idx[min(cfg.burn_in, len(idx) - 1)]

    # --- signal lookback from the training data only -----------------------
    st = static_ols(y, x, train_end)
    static_spread = st.spread(y, x)
    hl_train = half_life(static_spread.loc[:train_end])
    lookback = int(np.clip(round(hl_train), 20, 250)) if np.isfinite(hl_train) else 250

    def z_for(beta):
        return hedged_zscore(y, x, beta, lookback)

    # --- hedge ratios ---------------------------------------------------------
    roll_scores = {}
    for w in cfg.roll_grid:
        b = rolling_ols(y, x, w).beta
        roll_scores[w] = _sharpe(_backtest(z_for(b), b, py, px, train_eval_start, train_end, cfg))
    best_w = max(roll_scores, key=roll_scores.get)
    ro = rolling_ols(y, x, best_w)

    kp = fit_params(y.loc[:train_end], x.loc[:train_end])
    ka = kalman_hedge(y, x, kp)

    betas = {"Static OLS": st.beta, "Rolling OLS": ro.beta, "Kalman": ka.beta}
    zscores = {m: z_for(b) for m, b in betas.items()}

    # --- out-of-sample backtests ---------------------------------------------
    tests, metrics, train_metrics = {}, {}, {}
    for m in METHODS:
        bt = _backtest(zscores[m], betas[m], py, px, test_start, None, cfg)
        tests[m] = bt
        metrics[m] = performance(bt)
        metrics[m]["GrossSharpe"] = performance(bt, "gross")["Sharpe"]
        train_metrics[m] = performance(
            _backtest(zscores[m], betas[m], py, px, train_eval_start, train_end, cfg))

    # --- is the result driven by one event? drop the stress window and re-measure
    s0, s1 = (pd.Timestamp(d) for d in cfg.stress_window)
    stress = {}
    for m in METHODS:
        bt = tests[m]
        mask = (bt.index >= s0) & (bt.index <= s1)
        if mask.any():
            stress[m] = {"window_return": float((1 + bt.loc[mask, "net"]).prod() - 1),
                         **performance(bt.loc[~mask])}

    # --- ablation: the textbook Kalman signal, z = e_t / sqrt(Q_t) -------------
    innov_bt = _backtest(ka.zscore, ka.beta, py, px, test_start, None, cfg)
    ablation = {"Kalman (innovation z)": performance(innov_bt)}

    diag = {
        **engle_granger(y.loc[:train_end], x.loc[:train_end]),
        "static_spread_adf_train_p": adf(static_spread.loc[:train_end])["adf_pvalue"],
        "static_spread_adf_test_p": adf(static_spread.loc[test_start:])["adf_pvalue"],
        "static_half_life_train": hl_train,
        "static_half_life_test": half_life(static_spread.loc[test_start:]),
        "signal_lookback": lookback,
        "kalman_delta": kp.delta,
        "kalman_obs_var": kp.obs_var,
        "rolling_window": best_w,
        "rolling_train_sharpes": roll_scores,
        "static_beta": float(st.beta.iloc[0]),
        "train_start": str(idx[0].date()),
        "test_start": str(test_start.date()),
        "test_end": str(idx[-1].date()),
    }

    return {
        "config": asdict(cfg), "diagnostics": diag,
        "metrics": metrics, "train_metrics": train_metrics, "ablation": ablation,
        "ex_stress": stress,
        "tests": tests, "prices": prices[[cfg.y, cfg.x]],
        "betas": betas, "zscores": zscores, "kalman": ka,
    }


def cost_sensitivity(result: dict, costs=(0, 2, 5, 10, 20)) -> pd.DataFrame:
    """Test-period Sharpe of each method as one-way trading costs rise."""
    cfg = StudyConfig(**result["config"])
    py, px = result["prices"][cfg.y], result["prices"][cfg.x]
    test_start = pd.Timestamp(result["diagnostics"]["test_start"])
    rows = {c: {m: performance(_backtest(result["zscores"][m], result["betas"][m], py, px,
                                         test_start, None, cfg, cost_bps=c))["Sharpe"]
                for m in METHODS}
            for c in costs}
    out = pd.DataFrame(rows).T
    out.index.name = "cost_bps"
    return out


def rebalance_comparison(result: dict) -> dict:
    """Kalman with daily hedge updates vs hedge frozen at trade entry."""
    cfg = StudyConfig(**result["config"])
    py, px = result["prices"][cfg.y], result["prices"][cfg.x]
    test_start = pd.Timestamp(result["diagnostics"]["test_start"])
    return {mode: performance(_backtest(result["zscores"]["Kalman"], result["betas"]["Kalman"],
                                        py, px, test_start, None, cfg, rebalance=mode))
            for mode in ("daily", "entry")}


def synthetic_study(seed: int = 7, n: int = 2500, train_n: int = 1000) -> dict:
    """Known-truth check: how closely does each method track the TRUE hedge ratio?"""
    sim = simulate_pair(n=n, seed=seed)
    y, x = np.log(sim["y"]), np.log(sim["x"])
    train_end = sim.index[train_n - 1]
    test = sim.index[train_n:]
    st = static_ols(y, x, train_end)
    ro = rolling_ols(y, x, 120)
    ka = kalman_hedge(y, x, fit_params(y.loc[:train_end], x.loc[:train_end]))
    betas = {"Static OLS": st.beta, "Rolling OLS": ro.beta, "Kalman": ka.beta}
    truth = sim["true_beta"]
    rmse = {m: float(np.sqrt(((b - truth).loc[test] ** 2).mean())) for m, b in betas.items()}
    return {"betas": betas, "true_beta": truth, "beta_rmse": rmse,
            "train_end": str(train_end.date()), "break_date": str(sim.index[n // 2].date())}
