# src/strategy_orb.py
from __future__ import annotations

import pandas as pd


def compute_opening_range(df_day, n_bars):
    if len(df_day) < n_bars:
        raise ValueError("Not enough bars in day to compute opening range.")

    opening = df_day.iloc[:n_bars]
    orh = float(opening["high"].max())
    orl = float(opening["low"].min())
    return orh, orl


def generate_signals(bars: pd.DataFrame, n_bars: int = 6) -> pd.DataFrame:
    """
    Long-only ORB:
    - Compute ORH/ORL from first n_bars each day
    - Enter long when close > ORH (first time after opening range window)
    - Exit at last bar of day (EOD close)
    Returns one row per day *where a trade occurs*.
    """
    if bars.empty:
        return pd.DataFrame()

    bars = bars.sort_values(["symbol", "timestamp"]).copy()

    # Group by symbol + date
    bars["date"] = pd.to_datetime(bars["timestamp"]).dt.tz_convert("America/New_York").dt.date

    trades = []
    for (sym, d), day in bars.groupby(["symbol", "date"], sort=True):
        day = day.sort_values("timestamp").reset_index(drop=True)
        if len(day) < (n_bars + 1):
            continue

        orh, orl = compute_opening_range(day, n_bars=n_bars)

        # Search for breakout after the opening window
        after = day.iloc[n_bars:].copy()
        hits = after[after["close"] > orh]

        if hits.empty:
            continue  # no trade that day

        entry_row = hits.iloc[0]
        exit_row = day.iloc[-1]

        trades.append(
            {
                "symbol": sym,
                "date": d,
                "orh": orh,
                "orl": orl,
                "entry_ts": entry_row["timestamp"],
                "entry_px_raw": float(entry_row["close"]),
                "exit_ts": exit_row["timestamp"],
                "exit_px_raw": float(exit_row["close"]),
            }
        )

    return pd.DataFrame(trades)