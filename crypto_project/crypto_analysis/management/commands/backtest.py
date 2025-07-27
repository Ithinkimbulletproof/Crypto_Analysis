import logging
from django.core.management.base import BaseCommand
import pandas as pd
import numpy as np
import ta
import os
from collections import defaultdict
import traceback

# --- Импорты моделей и утилит ---
from crypto_analysis.ml_models.predictions import (
    load_model_and_transformer,
    make_predictions,
)

# --- Константы для бэктестирования ---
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
):
    # --- Загрузка и подготовка исторических данных ---
    history_file = os.path.join("data_exports", f"unified_data_{currency}.csv")
    if not os.path.exists(history_file):
        logging.error(f"Файл с данными не найден: {history_file}")
        return

    history = pd.read_csv(history_file)
    if np.issubdtype(history["date"].dtype, np.number):
        history["date"] = pd.to_datetime(history["date"], unit="s")
    else:
        history["date"] = pd.to_datetime(history["date"])
        
    if len(history) < lookback:
        logging.warning(f"Недостаточно данных для бэктеста {currency} (нужно {lookback}, есть {len(history)})")
        return

    # --- Загрузка обученных моделей и трансформеров ---
    # Модели загружаются один раз перед началом бэктеста для повышения эффективности.
    try:
        models, transformers = load_model_and_transformer(currency, horizon=horizon)
    except Exception as e:
        logging.error(f"Не удалось загрузить модели для {currency} ({horizon}): {e}")
        return

    # --- Инициализация переменных бэктеста ---
    balance = 1.0  # Начальный баланс
    position = None  # Текущая позиция (LONG, SHORT, None)
    entry_price = 0  # Цена открытия позиции
    stop_loss_price = 0  # Уровень стоп-лосса
    take_profit_price = 0  # Уровень тейк-профита
    equity_curve = []  # Список для отслеживания изменения баланса со временем
    trades = []  # Список для записи деталей каждой сделки

    # --- Основной цикл бэктестирования ---
    # Итерация по историческим данным, симулирующая торговлю шаг за шагом.
    for i in range(lookback, len(history) - 1):
        window = history.iloc[i - lookback : i + 1].copy() # Окно данных для предсказания
        current_price = window["close_price"].iloc[-1] # Текущая цена закрытия
        date = window["date"].iloc[-1] # Текущая дата/время

        # --- Расчет ATR (Average True Range) для динамического SL/TP ---
        # ATR используется для определения волатильности и установки адаптивных уровней защиты.
        atr_value = ta.volatility.average_true_range(
            high=window["high_price"],
            low=window["low_price"],
            close=window["close_price"],
            window=atr_period
        ).iloc[-1]

        # --- Получение предсказания от модели ---
        # Модель прогнозирует следующее движение (LONG, SHORT, HOLD).
        results = make_predictions(
            window, lookback=lookback, loaded_models=models, loaded_transformers=transformers, currency=currency, horizons_to_predict=[horizon]
        )
        signal = results[horizon]["signal"]
        confidence = results[horizon]["confidence"]

        # --- Логика открытия позиции ---
        # Открытие позиции происходит, если нет открытой позиции и модель дает сигнал LONG или SHORT.
        if position is None and signal in ["LONG", "SHORT"] and atr_value > 0:
            position = signal
            # Корректировка цены входа с учетом проскальзывания
            entry_price = current_price * (1 + slippage if position == "LONG" else 1 - slippage)

            # Расчет уровней стоп-лосса и тейк-профита на основе ATR
            if position == "LONG":
                stop_loss_price = entry_price - (atr_value * atr_sl_multiplier)
                take_profit_price = entry_price + (atr_value * atr_tp_multiplier)
            else:
                stop_loss_price = entry_price + (atr_value * atr_sl_multiplier)
                take_profit_price = entry_price - (atr_value * atr_tp_multiplier)

            # Расчет размера позиции на основе риска на сделку и уверенности модели
            stop_loss_distance_pct = abs(entry_price - stop_loss_price) / entry_price
            if stop_loss_distance_pct > 0:
                position_size = (risk_per_trade / stop_loss_distance_pct) * confidence
                entry_position_size = min(1.0, max(0.0, position_size))
            else:
                entry_position_size = 0

            # Добавление информации об открытой сделке
            if entry_position_size > 0:
                trades.append({
                    "entry_time": date, "type": position, "entry_price": entry_price,
                    "position_size": entry_position_size, "stop_loss_price": stop_loss_price,
                    "take_profit_price": take_profit_price,
                })
            else:
                position = None # Если размер позиции равен 0, то позиция не открывается

        # --- Логика закрытия позиции ---
        # Закрытие позиции происходит по стоп-лоссу, тейк-профиту или при сигнале разворота.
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
                # Расчет цены выхода с учетом проскальзывания
                exit_price = current_price * (1 - slippage if position == "LONG" else 1 + slippage)
                # Расчет PnL (Profit and Loss) и учет комиссии
                pnl = ((exit_price - entry_price) / entry_price if position == "LONG" else (entry_price - exit_price) / entry_price)
                pnl -= 2 * commission # Комиссия за вход и выход
                
                # Обновление баланса с учетом PnL
                equity_to_risk = balance * trades[-1]['position_size']
                balance += pnl * equity_to_risk
                
                # Определение причины выхода
                if stop_loss_hit: exit_reason = "SL"
                elif take_profit_hit: exit_reason = "TP"
                else: exit_reason = "reverse"

                # Обновление информации о закрытой сделке
                trades[-1].update({
                    "exit_time": date, "exit_price": exit_price,
                    "pnl": pnl, "exit_reason": exit_reason,
                })
                position = None # Сброс позиции

        # --- Отслеживание кривой эквити ---
        # Запись текущего баланса и даты для построения кривой доходности.
        equity_curve.append({"date": date, "balance": balance})

    # --- Закрытие последней открытой позиции (если есть) ---
    # Обработка ситуации, когда бэктест заканчивается с открытой позицией.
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

    # --- Расчет и вывод метрик производительности ---
    equity_df = pd.DataFrame(equity_curve)
    trades_df = pd.DataFrame(trades)
    
    total_return = (balance - 1.0) * 100 # Общая доходность
    # Максимальная просадка (Max Drawdown)
    max_drawdown = ((equity_df["balance"].cummax() - equity_df["balance"]).max() / equity_df["balance"].cummax().max()) * 100
    num_trades = len(trades_df) # Общее количество сделок
    win_rate = (trades_df["pnl"] > 0).mean() * 100 if num_trades > 0 else 0 # Процент прибыльных сделок
    
    logging.info(f"Общий доход: {total_return:.2f}%")
    logging.info(f"Макс. просадка: {max_drawdown:.2f}%")
    logging.info(f"Кол-во сделок: {num_trades}")
    logging.info(f"Процент побед: {win_rate:.2f}%")

    # --- Сохранение результатов бэктеста ---
    os.makedirs("backtest_results", exist_ok=True)
    results_path = f"backtest_results/trades_{currency}_{horizon}.csv"
    trades_df.to_csv(results_path, index=False)
    logging.info(f"Результаты сохранены в {results_path}")


class Command(BaseCommand):
    # --- Описание команды для Django ---
    help = 'Запускает бэктестирование торговой стратегии.'

    def add_arguments(self, parser):
        # --- Определение аргументов командной строки ---
        # Позволяет пользователю задавать валюту и горизонт для бэктеста.
        parser.add_argument('currency', nargs='?', type=str, default=None, help='Валюта для теста (например, BTC_USDT).')
        parser.add_argument('--horizon', type=str, default=None, help='Горизонт для теста (например, 1h).')
        
    def handle(self, *args, **options):
        logging.info("🚀 Запуск бэктестирования...")

        # --- Поиск доступных моделей для бэктеста ---
        # Сканирование директории моделей для определения, какие стэкинг-модели доступны.
        available_models = defaultdict(set)
        if os.path.exists(MODEL_DIR):
            for filename in os.listdir(MODEL_DIR):
                if "_meta.json" in filename and filename.startswith("stacking_"):
                    try:
                        # Извлечение горизонта и валюты из имени файла метаданных
                        parts = filename.replace("_meta.json", "").replace("stacking_", "").split("_")
                        horizon, currency = parts[0], "_".join(parts[1:])
                        if currency and horizon:
                            available_models[currency].add(horizon)
                    except IndexError:
                        continue # Пропустить файлы с некорректным форматом имени
        
        if not available_models:
            logging.error(f"Не найдено моделей в '{MODEL_DIR}'.")
            return

        # --- Определение моделей для запуска на основе аргументов пользователя ---
        # Фильтрация доступных моделей в соответствии с запросом пользователя.
        target_currency = options['currency']
        target_horizon = options['horizon']

        models_to_run = defaultdict(set)
        if target_currency:
            if target_currency not in available_models:
                logging.error(f"Модели для {target_currency} не найдены.")
                return
            if target_horizon:
                if target_horizon not in available_models[target_currency]:
                    logging.error(f"Горизонт {target_horizon} не найден для {target_currency}.")
                    return
                models_to_run[target_currency].add(target_horizon)
            else:
                models_to_run[target_currency] = available_models[target_currency]
        else:
            models_to_run = available_models # Если не указаны конкретные, запускаем все доступные

        # --- Запуск бэктеста для каждой выбранной модели ---
        # Итерация по всем выбранным комбинациям валюты и горизонта и запуск run_single_backtest.
        for currency, horizons in sorted(models_to_run.items()):
            for horizon in sorted(list(horizons)):
                logging.info(f"\n--- Бэктест для {currency} ({horizon}) ---")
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
                    )
                except Exception as e:
                    logging.error(f"Ошибка: {e}")
                    traceback.print_exc() # Вывод полного трейсбэка для отладки
        
        logging.info("\n✅ Бэктестирование завершено.")
