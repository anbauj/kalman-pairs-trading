"""Pairs trading with a Kalman-filter hedge ratio vs fixed and rolling OLS."""
from .kalman import KalmanParams, fit_params, kalman_hedge

__all__ = ["KalmanParams", "fit_params", "kalman_hedge"]
__version__ = "1.0.0"
