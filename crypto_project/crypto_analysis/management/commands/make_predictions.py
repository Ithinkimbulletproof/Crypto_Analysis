import logging
import time
import os
import pandas as pd
import numpy as np
from django.core.management.base import BaseCommand
from django.core.management import call_command
from crypto_analysis.ml_models.predictions import make_predictions
from crypto_analysis.management.commands.backtest import DEFAULT_LOOKBACK


class Command(BaseCommand):
    # --- Описание команды для Django ---
    help = "Получение торговых сигналов: python manage.py make_predictions [currency] [--horizon 1h|24h]"

    def add_arguments(self, parser):
        parser.add_argument('currency', nargs='?', type=str, default=None, 
                          help='Валюта (например, BTC_USDT). Если не указана, покажет все.')
        parser.add_argument('--horizon', type=str, default=None,
                          help='Горизонт: 1h или 24h. Если не указан, покажет оба.')
        parser.add_argument('--no-prepare', action='store_true',
                          help='Не вызывать prepare_data перед предсказанием (использовать уже загруженные данные).')

    def handle(self, *args, **options):
        # --- Инициализация и настройка ---
        logging.info("🚀 Запуск создания предсказаний...")
        start_time = time.time()

        DATA_DIR = "data_exports"
        PREDICTIONS_DIR = "predictions"
        os.makedirs(PREDICTIONS_DIR, exist_ok=True)

        # Предзагрузка данных: обновление БД и CSV перед предсказанием
        if not options.get('no_prepare', False):
            logging.info("Обновление данных (prepare_data)...")
            try:
                call_command('prepare_data')
            except Exception as e:
                logging.warning(f"prepare_data завершился с ошибкой: {e}. Используем имеющиеся данные.")
        else:
            logging.info("Пропуск prepare_data (--no-prepare).")

        try:
            # --- Поиск и обработка файлов с унифицированными данными ---
            # Проверяем наличие файлов, созданных на шаге prepare_data.
            unified_files = [f for f in os.listdir(DATA_DIR) if f.startswith("unified_data_") and f.endswith(".csv")]
            if not unified_files:
                logging.error(f"Не найдены файлы с данными в '{DATA_DIR}'. Сначала запустите 'prepare_data'.")
                return

            # Извлекаем названия валют из имен файлов
            all_currencies = sorted(set(f.replace("unified_data_", "").replace(".csv", "") for f in unified_files))
            
            # Фильтруем по указанной валюте
            target_currency = options.get('currency')
            if target_currency:
                # Заменяем / на _ если нужно
                target_currency = target_currency.replace("/", "_")
                if target_currency not in all_currencies:
                    logging.error(f"Валюта {target_currency} не найдена. Доступные: {', '.join(all_currencies)}")
                    return
                currencies = [target_currency]
            else:
                currencies = all_currencies
            
            target_horizon = options.get('horizon')
            if target_horizon and target_horizon not in ['1h', '24h']:
                logging.error(f"Неверный горизонт: {target_horizon}. Используйте: 1h или 24h")
                return

            # --- Цикл по каждой валюте для создания предсказаний ---
            for currency in currencies:
                try:
                    logging.info(f"\nПредсказания для {currency}...")

                    # Загрузка унифицированных данных для текущей валюты
                    df_unified = pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                    
                    # Преобразование колонки 'date' в формат datetime
                    if np.issubdtype(df_unified["date"].dtype, np.number):
                        df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
                    else:
                        df_unified["date"] = pd.to_datetime(df_unified["date"])

                    # --- Проверка достаточности данных и генерация предсказаний ---
                    if len(df_unified) >= DEFAULT_LOOKBACK:
                        # Берем последнее окно данных, необходимое для предсказания
                        window = df_unified.tail(DEFAULT_LOOKBACK)
                        
                        # Предвычисление ADX для синхронизации с бэктестом (оптимизация)
                        precomputed_adx = None
                        if 'high_price' in df_unified.columns and 'low_price' in df_unified.columns and len(df_unified) >= 20:
                            try:
                                import ta
                                adx_indicator = ta.trend.ADXIndicator(
                                    df_unified['high_price'], df_unified['low_price'], 
                                    df_unified['close_price'], window=14
                                )
                                adx_series = adx_indicator.adx()
                                precomputed_adx = adx_series.iloc[-1] if len(adx_series) > 0 else None
                            except Exception:
                                precomputed_adx = None
                        
                        # Вызов основной функции для создания предсказаний
                        horizons_to_predict = [target_horizon] if target_horizon else None
                        results = make_predictions(
                            window, lookback=DEFAULT_LOOKBACK, 
                            currency=currency,
                            horizons_to_predict=horizons_to_predict,
                            precomputed_adx=precomputed_adx  # Передаем предвычисленный ADX
                        )
                    else:
                        logging.warning(f"   Недостаточно данных для предсказания для {currency}. Пропускаем.")
                        continue

                    # --- Логирование и сохранение результатов предсказаний ---
                    from crypto_analysis.management.commands.backtest import (
                        ADAPTIVE_SL_MULTIPLIERS, ADAPTIVE_TP_MULTIPLIERS,
                        ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX,
                        ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX,
                        MAX_HOLDING_PERIODS,
                    )

                    for horizon, res in results.items():
                        signal = res['signal']
                        confidence = res['confidence']
                        signal_strength = res.get('signal_strength', 'unknown')
                        proba = res.get('probabilities', [0, 0, 0])
                        
                        # Получаем ADX значение из результатов
                        adx_value = res.get('adx_value', None)
                        adx_text = f"{adx_value:.1f}" if adx_value is not None and not pd.isna(adx_value) else "N/A"
                        
                        # Простой вывод для торговли
                        if signal == "HOLD":
                            logging.info(f"\n{'='*60}")
                            logging.info(f"📊 {currency} ({horizon})")
                            logging.info(f"{'='*60}")
                            logging.info(f"❌ НЕТ СИГНАЛА (HOLD)")
                            logging.info(f"   Вероятности: SHORT={proba[0]:.1%}, HOLD={proba[1]:.1%}, LONG={proba[2]:.1%}")
                            logging.info(f"   ADX: {adx_text} {'(тренд слабый, ADX < 25)' if adx_value is not None and not pd.isna(adx_value) and adx_value < 25 else ''}")
                            logging.info(f"{'='*60}\n")
                        else:
                            # Адаптивные SL/TP через ATR
                            atr_value = res.get('atr_value')
                            current_price = float(window['close_price'].iloc[-1])
                            
                            if atr_value and atr_value > 0 and current_price > 0:
                                sl_mult = ADAPTIVE_SL_MULTIPLIERS.get(signal_strength, 2.0)
                                tp_mult = ADAPTIVE_TP_MULTIPLIERS.get(signal_strength, 1.5)
                                sl_pct = max(ADAPTIVE_SL_MIN, min(ADAPTIVE_SL_MAX, (atr_value * sl_mult) / current_price)) * 100
                                tp_pct = max(ADAPTIVE_TP_MIN, min(ADAPTIVE_TP_MAX, (atr_value * tp_mult) / current_price)) * 100
                            else:
                                # Fallback если ATR недоступен
                                sl_pct = 2.0
                                tp_pct = 1.5

                            if signal_strength == "very_strong":
                                strength_emoji = "🔥🔥🔥"
                                strength_text = "ОЧЕНЬ СИЛЬНЫЙ (3 модели)"
                            elif signal_strength == "strong":
                                strength_emoji = "🔥🔥"
                                strength_text = "СИЛЬНЫЙ (2 модели)"
                            else:  # weak
                                strength_emoji = "🔥"
                                strength_text = "СЛАБЫЙ (1 модель)"
                            
                            # Получаем максимальное время удержания из констант
                            max_holding = MAX_HOLDING_PERIODS.get(horizon, 24)
                            
                            logging.info(f"\n{'='*60}")
                            logging.info(f"📊 {currency} ({horizon})")
                            logging.info(f"{'='*60}")
                            logging.info(f"✅ СИГНАЛ: {signal} {strength_emoji}")
                            logging.info(f"   Сила: {strength_text}")
                            logging.info(f"   Уверенность: {confidence:.1%}")
                            logging.info(f"   Вероятности: SHORT={proba[0]:.1%}, HOLD={proba[1]:.1%}, LONG={proba[2]:.1%}")
                            logging.info(f"   ADX: {adx_text} {'✅ (тренд сильный)' if adx_value is not None and not pd.isna(adx_value) and adx_value >= 25 else '⚠️ (тренд слабый)' if adx_value is not None and not pd.isna(adx_value) else ''}")
                            logging.info(f"")
                            logging.info(f"💡 РЕКОМЕНДАЦИИ (адаптивные ATR):")
                            logging.info(f"   Стоп-лосс: {sl_pct:.1f}%")
                            logging.info(f"   Тейк-профит: {tp_pct:.1f}%")
                            logging.info(f"   Макс. удержание: {max_holding} свечей ({horizon})")
                            logging.info(f"{'='*60}\n")

                    # Преобразование результатов в DataFrame и сохранение в CSV
                    df_pred = pd.DataFrame([{"currency": currency, "horizon": h, **res} for h, res in results.items()])
                    df_pred.to_csv(os.path.join(PREDICTIONS_DIR, f"predictions_{currency}.csv"), index=False)

                except Exception as e:
                    # Обработка ошибок для конкретной валюты
                    logging.error(f"   Ошибка предсказания для {currency}: {e}")

            # --- Завершение работы и вывод общего времени выполнения ---
            total_time = time.time() - start_time
            logging.info(f"\n✅ Предсказания для всех валют созданы за {total_time:.2f} сек!")

        except Exception as e:
            # Обработка критических ошибок на уровне всей команды
            logging.error(f"Критическая ошибка: {e}")
