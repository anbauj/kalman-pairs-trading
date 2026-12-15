"""Performance statistics on daily returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def drawdown(returns: pd.Series) -> pd.Series:
    equity = (1.0 + returns).cumprod()
    return equity / equity.cummax() - 1.0


def count_trades(position: pd.Series) -> int:
    """Number of trade entries (flat->in, or a direct flip long<->short)."""
    p = position.to_numpy()
    prev = np.concatenate([[0.0], p[:-1]])
    return int(np.sum((p != 0) & (p != prev)))


def performance(bt: pd.DataFrame, col: str = "net") -> dict:
    r = bt[col]
    n = len(r)
    years = n / TRADING_DAYS
    sd = r.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    equity_end = float((1.0 + r).prod())
    cagr = equity_end ** (1.0 / years) - 1.0 if years > 0 and equity_end > 0 else np.nan
    mdd = float(drawdown(r).min())
    trades = count_trades(bt["position"])
    in_mkt = int((bt["position"] != 0).sum())
    return {
        "CAGR": cagr,
        "Vol": sd * np.sqrt(TRADING_DAYS),
        "Sharpe": r.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else np.nan,
        "Sortino": r.mean() / downside * np.sqrt(TRADING_DAYS) if downside > 0 else np.nan,
        "MaxDD": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Trades": trades,
        "AvgHoldDays": in_mkt / trades if trades else np.nan,
        "Exposure": in_mkt / n if n else np.nan,
        "TurnoverPerYr": bt["turnover"].sum() / years if years > 0 else np.nan,
        "CostDrag": bt["cost"].sum() / years if years > 0 else np.nan,
    }
