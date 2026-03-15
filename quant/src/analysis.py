# src/analysis.py
from __future__ import annotations

import numpy as np
import pandas as pd


def make_regimes(daily_returns: pd.Series, vol_lookback_days: int = 20) -> pd.DataFrame:
    """
    Create daily metrics + volatility regimes (quartiles).
    Regime based on rolling std of daily returns.
    """
    df = pd.DataFrame({"ret": daily_returns}).copy()
    df["vol"] = df["ret"].rolling(vol_lookback_days, min_periods=max(5, vol_lookback_days // 2)).std()

    # Quartiles on available vol values
    df["vol_q"] = pd.qcut(df["vol"].dropna(), 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    df["vol_q"] = df["vol_q"].astype("object")
    return df


def summarise_by_regime(daily_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise returns by regime.
    """
    df = daily_metrics_df.dropna(subset=["vol_q"]).copy()
    out = df.groupby("vol_q").agg(
        n_days=("ret", "count"),
        mean_ret=("ret", "mean"),
        vol=("ret", "std"),
        win_rate=("ret", lambda x: float((x > 0).mean())),
        worst_day=("ret", "min"),
        best_day=("ret", "max"),
    )
    # rough Sharpe (daily) -> avoid over-selling; this is just for internal comparison
    out["sharpe_like"] = out["mean_ret"] / out["vol"]
    return out.sort_index()

