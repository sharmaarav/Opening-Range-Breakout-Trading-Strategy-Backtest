# run_pipeline.py
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.data import load_bars, filter_rth
from src.strategy_orb import generate_signals
from src.execution import apply_execution
from src.backtest import run_backtest
from src.analysis import make_regimes, summarise_by_regime


def main():
    symbols = ["SPY", "QQQ"]
    start = "2026-01-01"
    end   = "2026-02-16"

    # 1) Load + filter
    bars_all = []
    for s in symbols:
        b = load_bars(s, start=start, end=end, interval="5m")
        b = filter_rth(b)
        bars_all.append(b)
    bars = pd.concat(bars_all, ignore_index=True)

    # 2) Signals
    trades_raw = generate_signals(bars, n_bars=6)  # 30 mins opening range on 5m bars

    # 3) Execute under two models
    trades_fantasy = apply_execution(trades_raw, bars, model="fantasy")
    trades_slip = apply_execution(trades_raw, bars, model="slippage")

    # 4) Backtest
    r0, eq0 = run_backtest(trades_fantasy)
    r1, eq1 = run_backtest(trades_slip)

    print("\n--- Trades ---")
    print(f"Trades (raw): {len(trades_raw)} | fantasy eq end: {eq0.iloc[-1] if len(eq0) else 'n/a'} | slippage eq end: {eq1.iloc[-1] if len(eq1) else 'n/a'}")

    # 5) Regimes + summary (slippage)
    metrics = make_regimes(r1)
    summ = summarise_by_regime(metrics)
    print("\n--- Regime Summary (slippage) ---")
    print(summ)

    # 6) Plot equity curves
    plt.figure()
    if len(eq0): plt.plot(eq0.index, eq0.values, label="fantasy")
    if len(eq1): plt.plot(eq1.index, eq1.values, label="slippage")
    plt.title("ORB Long-Only (5m) — Equity Curve")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()