"""Vectorised daily backtest of a two-leg spread position.

Sizing: the spread in LOG prices is  log y - beta * log x,  so one unit of
spread is $1 of y against $beta of x.  We scale to $1 of gross exposure:

    w_y = +s / (1 + |beta|),     w_x = -s * beta / (1 + |beta|)

Returns are therefore returns on gross capital.  Weights decided at the close
of t earn the asset returns of t+1 (no look-ahead).  Costs are charged on
every change in weights - including the daily hedge-ratio adjustments a
time-varying beta forces on you, which is the main hidden cost of Kalman.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def hold_beta_at_entry(position: pd.Series, beta: pd.Series) -> pd.Series:
    """Freeze the hedge ratio for the life of each trade (no intra-trade rebalancing)."""
    pos, b = position.to_numpy(), beta.to_numpy()
    out = b.copy()
    for t in range(1, len(pos)):
        if pos[t] != 0 and pos[t] == pos[t - 1]:
            out[t] = out[t - 1]
    return pd.Series(out, beta.index, name="beta_used")


def run_backtest(price_y: pd.Series, price_x: pd.Series, position: pd.Series,
                 beta: pd.Series, cost_bps: float = 5.0,
                 rebalance: str = "daily") -> pd.DataFrame:
    """Simulate the strategy.

    cost_bps : one-way cost per $ traded, in basis points (commission + half-spread + slippage)
    rebalance: "daily" -> hedge follows beta every day; "entry" -> beta frozen at trade entry
    """
    if rebalance not in ("daily", "entry"):
        raise ValueError("rebalance must be 'daily' or 'entry'")
    b = beta.ffill().fillna(0.0)
    if rebalance == "entry":
        b = hold_beta_at_entry(position, b)
    s = position.fillna(0.0)
    denom = 1.0 + b.abs()
    w_y = s / denom
    w_x = -s * b / denom

    r_y = price_y.pct_change().fillna(0.0)
    r_x = price_x.pct_change().fillna(0.0)
    gross = w_y.shift(1).fillna(0.0) * r_y + w_x.shift(1).fillna(0.0) * r_x

    turnover = (w_y.diff().abs() + w_x.diff().abs())
    turnover.iloc[0] = abs(w_y.iloc[0]) + abs(w_x.iloc[0])
    cost = turnover * cost_bps / 1e4
    net = gross - cost
    return pd.DataFrame({
        "position": s, "beta_used": b, "w_y": w_y, "w_x": w_x,
        "gross": gross, "cost": cost, "turnover": turnover, "net": net,
    })
