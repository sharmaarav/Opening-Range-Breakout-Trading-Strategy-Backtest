# src/indicators.py
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_vol_5m(bars: pd.DataFrame, lookback_bars: int = 78) -> pd.Series:
    """
    Rolling volatility proxy from 5-min close-to-close log returns.
    Returns a Series aligned to bars index (same length).
    """
    close = bars["close"].astype(float)
    r = np.log(close).diff()
    vol = r.rolling(lookback_bars, min_periods=max(10, lookback_bars // 3)).std()
    return vol


def inv_sqrt_volume(bars: pd.DataFrame, lookback_bars: int = 20) -> pd.Series:
    """
    1/sqrt(volume) proxy, optionally smoothed.
    """
    v = bars["volume"].astype(float).replace(0.0, np.nan)
    v_smooth = v.rolling(lookback_bars, min_periods=max(5, lookback_bars // 2)).mean()
    inv = 1.0 / np.sqrt(v_smooth)
    return inv