"""Turn a z-scored spread into a position with entry/exit hysteresis."""
from __future__ import annotations

import numpy as np
import pandas as pd


def positions_from_z(z: pd.Series, entry: float = 2.0, exit: float = 0.5,
                     stop: float | None = None,
                     active_from=None) -> pd.Series:
    """Mean-reversion rules on the spread y - beta*x - alpha.

    z >  +entry  -> short the spread (-1): sell y, buy beta units of x
    z <  -entry  -> long the spread  (+1): buy y, sell beta units of x
    hold until z reverts inside +/-exit (or breaches +/-stop, if given).

    The value at date t is the position decided at the close of t; the
    backtester applies it to returns from t+1 onward.
    """
    if exit >= entry:
        raise ValueError("exit threshold must be below entry threshold")
    zv = z.to_numpy(float)
    start = 0 if active_from is None else int(z.index.searchsorted(pd.Timestamp(active_from)))
    pos = np.zeros(len(zv))
    cur = 0
    for t in range(start, len(zv)):
        zt = zv[t]
        if np.isnan(zt):
            cur = 0
        elif cur == 0:
            if zt > entry:
                cur = -1
            elif zt < -entry:
                cur = 1
        elif cur == 1:
            if zt >= -exit or (stop is not None and zt < -stop):
                cur = 0
        else:  # cur == -1
            if zt <= exit or (stop is not None and zt > stop):
                cur = 0
        pos[t] = cur
    return pd.Series(pos, z.index, name="position")
