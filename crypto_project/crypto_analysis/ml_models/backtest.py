import pandas as pd
import numpy as np
from crypto_analysis.ml_models.predictions import make_predictions

COMMISSION = 0.001
SLIPPAGE = 0.0005
STOP_LOSS = 0.01
TAKE_PROFIT = 0.02
LOOKBACK = 48
HORIZON = "1h"

history = pd.read_csv("historical_data.csv")

balance = 1.0
position = None
entry_price = 0
equity_curve = []
trades = []

RETRAIN_INTERVAL = 1000

for i in range(LOOKBACK, len(history) - 1):
    window = history.iloc[i - LOOKBACK : i + 1].copy()
    current_price = window["close_price"].iloc[-1]
    date = window["date"].iloc[-1]
    if i % RETRAIN_INTERVAL == 0 and i > LOOKBACK:
        print(f"Retraining models at step {i} (date={date})...")
    results = make_predictions(window, lookback=LOOKBACK)
    signal = results[HORIZON]["signal"]
    confidence = results[HORIZON]["confidence"]
    position_size = min(1.0, max(0.0, confidence))
    if position is None and signal in ["LONG", "SHORT"]:
        position = signal
        entry_price = current_price * (
            1 + SLIPPAGE if position == "LONG" else 1 - SLIPPAGE
        )
        entry_index = i
        entry_position_size = position_size
        trades.append(
            {
                "entry_time": date,
                "type": position,
                "entry_price": entry_price,
                "position_size": entry_position_size,
            }
        )
    elif position is not None:
        price_change = (
            (current_price - entry_price) / entry_price
            if position == "LONG"
            else (entry_price - current_price) / entry_price
        )
        stop_loss_hit = price_change <= -STOP_LOSS
        take_profit_hit = price_change >= TAKE_PROFIT
        exit = False
        if stop_loss_hit or take_profit_hit:
            exit = True
            exit_reason = "SL" if stop_loss_hit else "TP"
        elif (signal == "LONG" and position == "SHORT") or (
            signal == "SHORT" and position == "LONG"
        ):
            exit = True
            exit_reason = "reverse"
        if exit:
            exit_price = current_price * (
                1 - SLIPPAGE if position == "LONG" else 1 + SLIPPAGE
            )
            pnl = (
                (exit_price - entry_price) / entry_price
                if position == "LONG"
                else (entry_price - exit_price) / entry_price
            )
            pnl -= 2 * COMMISSION
            balance *= 1 + pnl * entry_position_size
            trades[-1].update(
                {
                    "exit_time": date,
                    "exit_price": exit_price,
                    "pnl": pnl,
                    "exit_reason": exit_reason,
                }
            )
            position = None
            entry_price = 0
            entry_position_size = 0
    equity_curve.append({"date": date, "balance": balance})

if position is not None:
    final_price = history["close_price"].iloc[-1]
    exit_price = final_price * (1 - SLIPPAGE if position == "LONG" else 1 + SLIPPAGE)
    pnl = (
        (exit_price - entry_price) / entry_price
        if position == "LONG"
        else (entry_price - exit_price) / entry_price
    )
    pnl -= 2 * COMMISSION
    balance *= 1 + pnl
    trades[-1].update(
        {
            "exit_time": history["date"].iloc[-1],
            "exit_price": exit_price,
            "pnl": pnl,
            "exit_reason": "final",
        }
    )
    position = None

equity_df = pd.DataFrame(equity_curve)
trades_df = pd.DataFrame(trades)

total_return = balance - 1.0
max_drawdown = (equity_df["balance"].cummax() - equity_df["balance"]).max() / equity_df[
    "balance"
].cummax().max()
num_trades = len(trades_df)
win_rate = (trades_df["pnl"] > 0).mean() if num_trades > 0 else 0

print(f"Total return: {total_return*100:.2f}%")
print(f"Max drawdown: {max_drawdown*100:.2f}%")
print(f"Number of trades: {num_trades}")
print(f"Win rate: {win_rate*100:.2f}%")

trades_df.to_csv("backtest_trades.csv", index=False)
equity_df.to_csv("backtest_equity.csv", index=False)
