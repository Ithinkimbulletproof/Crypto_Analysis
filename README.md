# Crypto Prediction Project

## Описание

Многофункциональная система для прогнозирования цен криптовалют с использованием современных ML-моделей, технических индикаторов, прокси-метрик и ансамблей. Поддерживает rolling-корреляции с внешними активами, автоматический подбор гиперпараметров, анализ важности признаков и интерпретируемость моделей.

---

## Основные возможности
- **Загрузка и агрегация рыночных данных** (криптовалюты, индексы, золото, DXY, NASDAQ и др.)
- **Расчёт технических индикаторов** (RSI, MACD, SMA, EMA, Bollinger Bands, ADX, и др.)
- **Rolling-корреляции** между активами (BTC-ETH, BTC-SPX, BTC-GOLD и др.)
- **Прокси-метрики**: Fear & Greed Index, Google Trends (шаблон), on-chain-метрики (шаблон)
- **Модели**: XGBoost, LightGBM, CatBoost, GRU (с attention), N-BEATS, stacking-ансамбль
- **Автоматический подбор гиперпараметров** (Optuna)
- **Анализ важности признаков** (feature importance, permutation importance, attention weights, stacking weights)
- **Валидация без утечек** (TimeSeriesSplit, holdout)

---

## Структура проекта
- `crypto_analysis/fetching/` — загрузка рыночных и внешних данных (ccxt, yfinance, Fear & Greed Index)
- `crypto_analysis/preprocess/` — агрегация, расчёт rolling-корреляций, подготовка признаков
- `crypto_analysis/ml_models/` — модели, обучение, stacking, гиперпараметры, анализ важности
- `crypto_analysis/models.py` — Django-модели для хранения данных
- `requirements.txt` — зависимости
- `manage.py` — запуск Django-команд

---

## Быстрый старт

1. **Установите зависимости**
   ```bash
   pip install -r requirements.txt
   ```
2. **Настройте .env** (пример):
   ```
   CRYPTOPAIRS=BTC/USDT,ETH/USDT
   ```
3. **Соберите данные**
   - Криптовалюты: через команды Django или напрямую через data_fetcher.py
   - Внешние активы: используйте функцию fetch_and_store_external_assets
   - Fear & Greed Index: используйте fetch_and_store_fear_greed_index
4. **Рассчитайте индикаторы**
   ```bash
   python manage.py calculate_indicators
   ```
5. **Постройте unified dataframe**
   - Используйте build_unified_dataframe из data_aggregator.py
6. **Обучите модели**
   - Через train_models.py или management command
   - Поддерживаются XGBoost, LightGBM, CatBoost, GRU (attention), N-BEATS, stacking
7. **Подберите гиперпараметры (опционально)**
   - Используйте optuna_xgb_tune и аналоги для других моделей
8. **Анализируйте важность признаков**
   - plot_feature_importance, permutation_importance_pytorch, plot_attention_weights, plot_stacking_meta_weights

---

## Советы по ресурсам
- Для ноутбуков с 8 ГБ VRAM и 16+ ГБ RAM: используйте batch_size=32–128, lookback=24–48, n_trials Optuna=30–50
- Следите за VRAM/RAM (nvidia-smi, диспетчер задач)
- При ошибках Out of Memory уменьшайте batch_size, lookback, число признаков

---

## Расширение
- Добавляйте новые прокси-метрики (Google Trends, on-chain) по аналогии с FEAR_GREED
- Легко интегрируются новые модели и признаки

---

## Контакты и поддержка
- Вопросы по коду: [ваш email или Telegram]
- Pull requests и баг-репорты приветствуются! 
