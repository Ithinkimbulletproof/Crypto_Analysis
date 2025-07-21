from django.core.management.base import BaseCommand
import pandas as pd
import numpy as np
import ta
import os
import sys
from collections import defaultdict
import traceback

from crypto_analysis.ml_models.predictions import make_predictions

# --- ГИПЕРПАРАМЕТРЫ БЭКТЕСТА ---
DEFAULT_COMMISSION = 0.001
DEFAULT_SLIPPAGE = 0.0005
ATR_PERIOD = 14
ATR_SL_MULTIPLIER = 2.0
ATR_TP_MULTIPLIER = 4.0
RISK_PER_TRADE = 0.02
DEFAULT_LOOKBACK = 48
MODEL_DIR = "models"


def run_single_backtest(
    currency,
    horizon,
    lookback,
    commission,
    slippage,
    atr_period,
    atr_sl_multiplier,
    atr_tp_multiplier,
    risk_per_trade,
    stdout,
    style
):
    history_file = os.path.join("data_exports", f"unified_data_{currency}.csv")
    if not os.path.exists(history_file):
        stdout.write(style.ERROR(f"Файл с данными не найден: {history_file}"))
        return

    history = pd.read_csv(history_file)
    if len(history) < lookback:
        stdout.write(style.WARNING(f"Недостаточно данных для бэктеста {currency} (нужно {lookback}, есть {len(history)})"))
        return

    balance = 1.0
    position = None
    entry_price = 0
    stop_loss_price = 0
    take_profit_price = 0
    equity_curve = []
    trades = []

    for i in range(lookback, len(history) - 1):
        window = history.iloc[i - lookback : i + 1].copy()
        current_price = window["close_price"].iloc[-1]
        date = window["date"].iloc[-1]

        atr_value = ta.volatility.average_true_range(
            high=window["high_price"],
            low=window["low_price"],
            close=window["close_price"],
            window=atr_period
        ).iloc[-1]

        results = make_predictions(window, lookback=lookback, horizons=[horizon], currency=currency)
        signal = results[horizon]["signal"]
        confidence = results[horizon]["confidence"]

        if position is None and signal in ["LONG", "SHORT"] and atr_value > 0:
            position = signal
            entry_price = current_price * (1 + slippage if position == "LONG" else 1 - slippage)

            if position == "LONG":
                stop_loss_price = entry_price - (atr_value * atr_sl_multiplier)
                take_profit_price = entry_price + (atr_value * atr_tp_multiplier)
            else:
                stop_loss_price = entry_price + (atr_value * atr_sl_multiplier)
                take_profit_price = entry_price - (atr_value * atr_tp_multiplier)

            stop_loss_distance_pct = abs(entry_price - stop_loss_price) / entry_price
            if stop_loss_distance_pct > 0:
                position_size = (risk_per_trade / stop_loss_distance_pct) * confidence
                entry_position_size = min(1.0, max(0.0, position_size))
            else:
                entry_position_size = 0

            if entry_position_size > 0:
                trades.append({
                    "entry_time": date, "type": position, "entry_price": entry_price,
                    "position_size": entry_position_size, "stop_loss_price": stop_loss_price,
                    "take_profit_price": take_profit_price,
                })
            else:
                position = None

        elif position is not None:
            if position == "LONG":
                stop_loss_hit = current_price <= stop_loss_price
                take_profit_hit = current_price >= take_profit_price
            else:
                stop_loss_hit = current_price >= stop_loss_price
                take_profit_hit = current_price <= take_profit_price
            
            exit_condition = stop_loss_hit or take_profit_hit or \
                             (signal == "LONG" and position == "SHORT") or \
                             (signal == "SHORT" and position == "LONG")

            if exit_condition:
                exit_price = current_price * (1 - slippage if position == "LONG" else 1 + slippage)
                pnl = ((exit_price - entry_price) / entry_price if position == "LONG" else (entry_price - exit_price) / entry_price)
                pnl -= 2 * commission
                equity_to_risk = balance * trades[-1]['position_size']
                balance += pnl * equity_to_risk
                
                if stop_loss_hit: exit_reason = "SL"
                elif take_profit_hit: exit_reason = "TP"
                else: exit_reason = "reverse"

                trades[-1].update({
                    "exit_time": date, "exit_price": exit_price,
                    "pnl": pnl, "exit_reason": exit_reason,
                })
                position = None
        
        equity_curve.append({"date": date, "balance": balance})

    if position is not None:
        final_price = history["close_price"].iloc[-1]
        exit_price = final_price * (1 - slippage if position == "LONG" else 1 + slippage)
        pnl = ((exit_price - entry_price) / entry_price if position == "LONG" else (entry_price - exit_price) / entry_price)
        pnl -= 2 * commission
        equity_to_risk = balance * trades[-1]['position_size']
        balance += pnl * equity_to_risk
        trades[-1].update({
            "exit_time": history["date"].iloc[-1], "exit_price": exit_price,
            "pnl": pnl, "exit_reason": "final",
        })

    equity_df = pd.DataFrame(equity_curve)
    trades_df = pd.DataFrame(trades)
    
    total_return = (balance - 1.0) * 100
    max_drawdown = ((equity_df["balance"].cummax() - equity_df["balance"]).max() / equity_df["balance"].cummax().max()) * 100
    num_trades = len(trades_df)
    win_rate = (trades_df["pnl"] > 0).mean() * 100 if num_trades > 0 else 0
    
    stdout.write(f"Общий доход: {total_return:.2f}%")
    stdout.write(f"Макс. просадка: {max_drawdown:.2f}%")
    stdout.write(f"Кол-во сделок: {num_trades}")
    stdout.write(f"Процент побед: {win_rate:.2f}%")

    os.makedirs("backtest_results", exist_ok=True)
    results_path = f"backtest_results/trades_{currency}_{horizon}.csv"
    trades_df.to_csv(results_path, index=False)
    stdout.write(style.SUCCESS(f"Результаты сохранены в {results_path}"))


class Command(BaseCommand):
    help = 'Запускает бэктестирование торговой стратегии.'

    def add_arguments(self, parser):
        parser.add_argument('currency', nargs='?', type=str, default=None, help='Валюта для теста (например, BTC_USDT).')
        parser.add_argument('--horizon', type=str, default=None, help='Горизонт для теста (например, 1h).')
        
    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS("🚀 Запуск бэктестирования..."))

        available_models = defaultdict(set)
        if os.path.exists(MODEL_DIR):
            for filename in os.listdir(MODEL_DIR):
                if "_meta.json" in filename and filename.startswith("stacking_"):
                    try:
                        parts = filename.replace("_meta.json", "").replace("stacking_", "").split("_")
                        horizon, currency = parts[0], "_".join(parts[1:])
                        if currency and horizon:
                            available_models[currency].add(horizon)
                    except IndexError:
                        continue
        
        if not available_models:
            self.stdout.write(self.style.ERROR(f"Не найдено моделей в '{MODEL_DIR}'."))
            return

        target_currency = options['currency']
        target_horizon = options['horizon']

        models_to_run = defaultdict(set)
        if target_currency:
            if target_currency not in available_models:
                self.stdout.write(self.style.ERROR(f"Модели для {target_currency} не найдены."))
                return
            if target_horizon:
                if target_horizon not in available_models[target_currency]:
                    self.stdout.write(self.style.ERROR(f"Горизонт {target_horizon} не найден для {target_currency}."))
                    return
                models_to_run[target_currency].add(target_horizon)
            else:
                models_to_run[target_currency] = available_models[target_currency]
        else:
            models_to_run = available_models

        for currency, horizons in sorted(models_to_run.items()):
            for horizon in sorted(list(horizons)):
                self.stdout.write(self.style.SUCCESS(f"\n--- Бэктест для {currency} ({horizon}) ---"))
                try:
                    run_single_backtest(
                        currency=currency,
                        horizon=horizon,
                        lookback=DEFAULT_LOOKBACK,
                        commission=DEFAULT_COMMISSION,
                        slippage=DEFAULT_SLIPPAGE,
                        atr_period=ATR_PERIOD,
                        atr_sl_multiplier=ATR_SL_MULTIPLIER,
                        atr_tp_multiplier=ATR_TP_MULTIPLIER,
                        risk_per_trade=RISK_PER_TRADE,
                        stdout=self.stdout,
                        style=self.style
                    )
                except Exception as e:
                    self.stdout.write(self.style.ERROR(f"Ошибка: {e}"))
                    traceback.print_exc()
        
        self.stdout.write(self.style.SUCCESS("\n✅ Бэктестирование завершено.")) 