# src/execution.py
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import rolling_vol_5m, inv_sqrt_volume


def compute_cost_bps(
    bars: pd.DataFrame,
    ts: pd.Timestamp,
    c0_bps: float = 1.0,
    k_sigma: float = 8000.0,
    k_inv_sqrt_vol: float = 30.0,
    vol_lookback: int = 78,
    vol_smooth: int = 20,
) -> float:
    """
    Cost model (bps per side):
      cost = c0 + k_sigma * sigma + k_inv_sqrt_vol * (1/sqrt(volume_smooth))

    Notes:
    - sigma is rolling std of 5-min log returns (unitless)
    - k_sigma scales sigma to bps. Default chosen so costs are "sane-ish" for equities,
      but you MUST sanity-check.
    """
    # Ensure sorted and indexed
    b = bars.sort_values("timestamp").copy()
    b = b.set_index(pd.to_datetime(b["timestamp"]))

    # Compute proxies
    sigma = rolling_vol_5m(b.reset_index(drop=True), lookback_bars=vol_lookback)
    invv = inv_sqrt_volume(b.reset_index(drop=True), lookback_bars=vol_smooth)

    # Align to b's index position
    b = b.reset_index(drop=True)
    b["sigma"] = sigma.values
    b["inv_sqrt_vol"] = invv.values

    # Find closest bar at or before ts
    ts = pd.to_datetime(ts)
    idx = b[b["timestamp"] <= ts].index
    if len(idx) == 0:
        return float(c0_bps)

    i = int(idx.max())
    s = b.loc[i, "sigma"]
    inv = b.loc[i, "inv_sqrt_vol"]

    s = 0.0 if (s is None or np.isnan(s)) else float(s)
    inv = 0.0 if (inv is None or np.isnan(inv)) else float(inv)

    cost = float(c0_bps + k_sigma * s + k_inv_sqrt_vol * inv)
    return max(cost, 0.0)


def apply_execution(
    trades_df: pd.DataFrame,
    bars_df: pd.DataFrame,
    model: str = "fantasy",
    **cost_kwargs,
) -> pd.DataFrame:
    """
    Apply execution assumptions to raw trade prices.
    Produces: entry_px, exit_px, entry_cost_bps, exit_cost_bps
    """
    if trades_df is None or trades_df.empty:
        return pd.DataFrame()

    out = trades_df.copy()

    if model not in {"fantasy", "slippage"}:
        raise ValueError("model must be 'fantasy' or 'slippage'")

    out["entry_px"] = out["entry_px_raw"].astype(float)
    out["exit_px"] = out["exit_px_raw"].astype(float)
    out["entry_cost_bps"] = 0.0
    out["exit_cost_bps"] = 0.0

    if model == "fantasy":
        return out

    # Slippage model: apply costs on entry and exit
    for sym, sub in out.groupby("symbol", sort=False):
        bars_sym = bars_df[bars_df["symbol"] == sym].copy()
        if bars_sym.empty:
            continue

        for idx, row in sub.iterrows():
            entry_ts = row["entry_ts"]
            exit_ts = row["exit_ts"]

            c_entry = compute_cost_bps(bars_sym, entry_ts, **cost_kwargs)
            c_exit = compute_cost_bps(bars_sym, exit_ts, **cost_kwargs)

            entry_px = float(row["entry_px_raw"]) * (1.0 + c_entry / 10_000.0)  # buy worse
            exit_px = float(row["exit_px_raw"]) * (1.0 - c_exit / 10_000.0)     # sell worse

            out.loc[idx, "entry_cost_bps"] = c_entry
            out.loc[idx, "exit_cost_bps"] = c_exit
            out.loc[idx, "entry_px"] = entry_px
            out.loc[idx, "exit_px"] = exit_px

    return out