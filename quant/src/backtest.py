# src/backtest.py
from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(trades_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Long-only, one trade max per day.
    Returns:
      daily_returns: indexed by date
      equity_curve: indexed by date (starts at 1.0)
    """
    if trades_df is None or trades_df.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    t = trades_df.copy()
    t["date"] = pd.to_datetime(t["date"])
    t = t.sort_values("date")

    # Simple trade return
    t["ret"] = (t["exit_px"].astype(float) / t["entry_px"].astype(float)) - 1.0

    daily = t.groupby("date")["ret"].mean()  # should be 1 trade, but safe
    equity = (1.0 + daily).cumprod()
    return daily, equity