# src/data.py
from __future__ import annotations

import pandas as pd
import yfinance as yf


def load_bars(symbol: str, start: str, end: str, interval: str = "5m") -> pd.DataFrame:
    """
    Load OHLCV bars for a symbol using yfinance.
    Returns columns: timestamp, open, high, low, close, volume
    timestamp is timezone-aware (America/New_York).
    """
    df = yf.download(
        tickers=symbol,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
        prepost=True,  # we'll filter to RTH ourselves
        threads=True
    )
    
    import pandas as pd

    if isinstance(df.columns, pd.MultiIndex):
        # Common patterns: columns like ('Open','SPY') or ('SPY','Open')
        # Try to select the ticker level safely.
        if symbol in df.columns.get_level_values(-1):
            df = df.xs(symbol, axis=1, level=-1)
        elif symbol in df.columns.get_level_values(0):
            df = df.xs(symbol, axis=1, level=0)
        else:
            # Fallback: just drop one level
            df.columns = df.columns.droplevel(0)
    
    if df is None or df.empty:
        raise ValueError(f"No data returned for {symbol}. Try different dates or interval.")

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        df.index = df.index.tz_convert("America/New_York")

    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )

    out = df[["open", "high", "low", "close", "volume"]].copy()
    out = out.reset_index().rename(columns={"Datetime": "timestamp", "index": "timestamp"})
    out["symbol"] = symbol
    out = out[["symbol", "timestamp", "open", "high", "low", "close", "volume"]].dropna()

    return out

def filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    if "timestamp" not in df.columns:
        raise ValueError("Expected a 'timestamp' column.")

    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        raise ValueError("timestamp must be timezone-aware. Convert to America/New_York.")

    local = ts.dt.tz_convert("America/New_York")
    t = local.dt.time

    rth = (t >= pd.to_datetime("09:30").time()) & (t < pd.to_datetime("16:00").time())
    out = df.loc[rth].copy()

    out["date"] = local.dt.date
    out["weekday"] = local.dt.weekday
    out = out[out["weekday"] < 5].drop(columns=["weekday"])

    return out