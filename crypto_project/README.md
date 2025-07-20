# Crypto Prediction Project

## Описание

Многофункциональная система для прогнозирования цен криптовалют с использованием современных ML-моделей, технических индикаторов, прокси-метрик и ансамблей. Поддерживает rolling-корреляции с внешними активами, автоматический подбор гиперпараметров, анализ важности признаков и интерпретируемость моделей.

---

## Основные возможности
- **Загрузка и агрегация рыночных данных** (криптовалюты, индексы, золото, DXY, NASDAQ и др.)
- **Расчёт технических индикаторов** (RSI, MACD, SMA, EMA, Bollinger Bands, ADX, и др.)
- **Rolling-корреляции** между активами (BTC-ETH, BTC-SPX, BTC-GOLD и др.)
- **Прокси-метрики**: Fear & Greed Index, Google Trends (шаблон), on-chain-метрики (шаблон)
- **Модели**: XGBoost, LightGBM, CatBoost, GRU (с attention), N-BEATS, Temporal Fusion Transformer (TFT), stacking-ансамбль
- **Автоматический подбор гиперпараметров** (Optuna)
- **Анализ важности признаков** (feature importance, permutation importance, attention weights, stacking weights)
- **Валидация без утечек** (TimeSeriesSplit, holdout)
- **Оптимизированная обработка данных** (быстрые операции с pandas, правильное масштабирование)

---

## Структура проекта
- `crypto_analysis/fetching/` — загрузка рыночных и внешних данных (ccxt, yfinance, Fear & Greed Index)
- `crypto_analysis/preprocess/` — агрегация, расчёт rolling-корреляций, подготовка признаков
- `crypto_analysis/ml_models/` — модели, обучение, stacking, гиперпараметры, анализ важности
- `crypto_analysis/management/commands/` — Django management-команды для пайплайна
- `data_exports/` — подготовленные агрегированные данные (unified_data_*.csv)
- `models/` — сохранённые обученные модели
- `predictions/` — предсказания для всех валют и горизонтов (predictions_*.csv)
- `backtest_results/` — результаты бэктеста (equity, trades, метрики)
- `requirements.txt` — зависимости
- `manage.py` — запуск Django-команд

---

## Быстрый старт

1. **Установите зависимости**
   ```bash
   pip install -r requirements.txt
   ```
   
   **Важные зависимости:**
   - PyTorch Forecasting (для TFT)
   - PyTorch Lightning
   - Darts (для N-BEATS)
   - Optuna (для гиперпараметров)
   - ccxt, yfinance (для данных)

2. **Настройте .env** (пример):
   ```
   CRYPTOPAIRS=BTC/USDT,ETH/USDT
   ```

3. **Полный пайплайн (3 шага):**
   
   1. **Подготовка данных**
      ```bash
      python manage.py prepare_data
      ```
      - Сырые данные скачиваются, рассчитываются индикаторы, агрегируются в `data_exports/unified_data_*.csv`.
   2. **Обучение моделей**
      ```bash
      python manage.py train_models
      ```
      - Модели обучаются на подготовленных данных, сохраняются в папку `models/`.
   3. **Создание предсказаний**
      ```bash
      python manage.py make_predictions
      ```
      - Для каждой валюты и горизонта создаются файлы с предсказаниями в папке `predictions/`.

4. **Бэктест (walk-forward анализ)**
   - Запустите скрипт `backtest.py`:
     ```bash
     python crypto_analysis/ml_models/backtest.py
     ```
   - Результаты (equity curve, сделки) сохраняются в папку `backtest_results/`.

---

## Модели и их особенности

### Градиентные бустинги (XGBoost, LightGBM, CatBoost)
- Быстрое обучение и предсказание
- Встроенный анализ важности признаков
- Поддержка A/B тестирования для выбора признаков

### Нейронные сети (GRU, N-BEATS, TFT)
- **GRU**: с attention механизмом, подходит для временных рядов
- **N-BEATS**: архитектура без использования внешних признаков
- **TFT**: Temporal Fusion Transformer - современная архитектура для мультивременных рядов
  - Поддерживает статические и временные признаки
  - Интерпретируемость через attention weights
  - Эффективная обработка пропущенных значений

### Stacking-ансамбль
- Комбинирует все модели для улучшения точности
- Автоматический подбор весов мета-модели
- Анализ вклада каждой модели

---

## Структура хранения результатов
- **data_exports/** — подготовленные агрегированные данные (unified_data_*.csv)
- **models/** — обученные модели
- **predictions/** — предсказания для всех валют и горизонтов (predictions_*.csv)
- **backtest_results/** — результаты бэктеста (equity, trades, метрики)

---

## Советы по ресурсам
- Для ноутбуков с 8 ГБ VRAM и 16+ ГБ RAM: используйте batch_size=32–128, lookback=24–48, n_trials Optuna=30–50
- **TFT**: требует больше ресурсов, рекомендуется batch_size=16-64, max_epochs=10-20 для CV, 50-100 для финальной модели
- Следите за VRAM/RAM (nvidia-smi, диспетчер задач)
- При ошибках Out of Memory уменьшайте batch_size, lookback, число признаков

---

## Расширение
- Добавляйте новые прокси-метрики (Google Trends, on-chain) по аналогии с FEAR_GREED
- Легко интегрируются новые модели и признаки
- Для on-chain данных рекомендуется использовать внешние сервисы (Glassnode, CoinMetrics)

---

## Контакты и поддержка
- Вопросы по коду: [ваш email или Telegram]
- Pull requests и баг-репорты приветствуются! 