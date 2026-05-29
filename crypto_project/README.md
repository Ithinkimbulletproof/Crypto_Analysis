# Crypto Prediction Project

## Описание

Многофункциональная система для прогнозирования цен криптовалют с использованием современных ML-моделей (XGBoost, LightGBM, CatBoost) и стекинг-ансамблей. Проект построен на Django (django-extensions) и использует конвейер (pipeline) из management-команд для каждого этапа работы: от подготовки данных до бэктестирования, создания предсказаний и **автоматической торговли на Bybit**.

**Рабочий каталог Django-приложения — `crypto_project/`** (там же `manage.py`, `requirements.txt`, `.env`). Команды вида `python manage.py …` нужно выполнять **из `crypto_project`**, если не указано иное.

**Система поддерживает реальную торговлю на Bybit (USDT Perpetual)** через API: рыночные ордера, SL/TP на бирже, мониторинг деградации моделей, пауза торговли при критической просадке и возобновление после обновления моделей. Также поддерживается фоновый сбор ликвидаций Bybit через WebSocket.

**База данных:** PostgreSQL (настройки `DB_*` в `.env`).

---

## Основные возможности
- **Агрегация данных**: Загрузка рыночных данных (цены, объемы), технических индикаторов и внешних метрик (традиционные активы: SP500, NASDAQ, DOW, GOLD, OIL). Загрузка рынка — `crypto_analysis/fetching/data_fetcher.py`, агрегация — `preprocess/data_aggregator.py`.
- **Продвинутые модели**: Градиентный бустинг (XGBoost, LightGBM, CatBoost), многоуровневый стекинг, **HMM-режимы** (`ml_models/hmm_regime.py`) в пайплайне обучения и предсказаний.
- **Автоматический подбор гиперпараметров**: Optuna (`hyperparams_tuner.py`).
- **Умный бэктест**: Реалистичная симуляция с учётом:
  - Комиссий futures (taker): **0.055%** на сторону сделки (как в `strategy_config.TAKER_FEE`; на вход и выход — две стороны)
  - Funding Rate (по умолчанию 0.01% каждые 8 ч; LONG платит, SHORT получает — см. конфиг)
  - Проскальзывания (~0.02%)
  - **Адаптивных SL/TP** по ATR × множитель (границы 0.5–5% SL, 0.3–8% TP)
  - Портфельного режима: несколько позиций (по одной на монету)
- **Три уровня силы сигналов** (по числу согласных базовых моделей): слабый, сильный, очень сильный. Для горизонта **24h** в live и бэктесте допускаются **сильный и очень сильный** (настраивается в `strategy_config.py`: `MIN_STRENGTH_FOR_LONG_24H` / `MIN_STRENGTH_FOR_SHORT_24H`).
- В live SL/TP дополнительно **калибруются по истории** (`adaptive_sl_tp.py`, `adaptive_controller.py`), есть **meta-фильтр** по истории попыток (`signal_quality_gate.py`) и калибровка уверенности (`confidence_calibrator.py`).
- **Параллельные стратегии**: симуляция и запуск **Funding Rate Farming** и **Grid Trading** (`grid_trading.py`, `grid_backtest.py`); включение live-режимов — переменные `SIGNAL_ENABLED_LIVE` и `GRID_ENABLED_LIVE`.
- **Журнал попыток**: `predictions/prediction_attempts.csv` — запись сигналов и последующей валидации; команды анализа и пересборки (см. ниже).
- **Расширенная аналитика**: Статистика по силе сигналов, ADX, удержанию, рекомендации в отчёте бэктеста.

---

## Структура проекта

### Корень репозитория
- `crypto_project/` — Django-проект: **здесь выполнять все `manage.py` команды**
- `deploy/` — systemd, `setup_server.sh`, `manage_server.sh` (в юните указан путь `.../Crypto_Analysis/crypto_project`)

### Внутри `crypto_project/`
- `manage.py`, `requirements.txt`, `crypto_project/settings.py`
- `crypto_analysis/management/commands/` — основные команды:
  - `prepare_data.py`, `train_models.py`, `backtest.py`, `make_predictions.py`, `live_monitor.py`
  - `collect_liquidations.py` — WebSocket-сбор ликвидаций Bybit в БД (`LiquidationData`)
  - `analyze_prediction_attempts.py` — отчёт по `prediction_attempts.csv` (качество сигналов, опция `--daily`)
  - `rebuild_prediction_attempts.py` — пересборка `prediction_attempts.csv` из истории за N дней
  - `delete_all_data.py`, `close_grid.py` — сброс данных/моделей; **аварийное закрытие grid** (отмена лимиток, продажа инвентаря в USDT, сводка в Telegram)
- `crypto_analysis/trading/` — исполнение и логика стратегий:
  - `strategy_config.py` — **единый источник констант** для backtest / live / make_predictions (комиссии, фильтры, пути `DATA_DIR`, `MODEL_DIR`, `PREDICTIONS_DIR`)
  - `bybit_executor.py`, `telegram_notifier.py`, `performance_monitor.py`
  - `adaptive_sl_tp.py`, `regime_detector.py`, `coin_filters.py`, `strategy_utils.py`
  - `grid_trading.py`, `grid_backtest.py`, `trade_journal.py`
- `crypto_analysis/ml_models/` — `train_models.py`, `predictions.py`, `feature_engineering.py`, `advanced_stacking.py`, `hyperparams_tuner.py`, `hmm_regime.py`, др.
- `crypto_analysis/preprocess/` — `data_aggregator.py`, `data_preprocessing.py`
- `crypto_analysis/fetching/` — `data_fetcher.py`, `liquidation_collector.py`
- `data_exports/` — подготовленные датасеты
- `models/` — обученные модели (`.pkl`, метаданные)
- `predictions/` — CSV (в т.ч. `prediction_attempts.csv`)
- `latest_predictions/` — JSON с последними предсказаниями

---

## ML: целевая переменная (target)

Задаётся в **`crypto_analysis/ml_models/train_models.py`** при обучении (функция `train_all_models`).

### Классы и горизонт
- **Три класса:** `0` = SHORT, `1` = HOLD, `2` = LONG — многоклассовая классификация для `XGBClassifier` / `LGBMClassifier` / `CatBoostClassifier` и стекинга.
- **Горизонт:** для `24h` используется path simulation по будущим барам с ограничением удержания (`MAX_HOLDING_PERIODS`).

### Dual-Regime target (активен по умолчанию)
В `train_models.py` используется гибридная схема:
- **Trending regime (ADX > 25):** path-aware симуляция сделки (SL/TP/trailing, комиссии, проскальзывание), выбор между LONG/SHORT по лучшему положительному PnL.
- **Ranging regime (ADX <= 25):** mean-reversion target (RSI + Bollinger + возврат к SMA20 в ограниченном окне).
- Если ни один сценарий не даёт валидного положительного исхода — класс `HOLD`.

`target` **не входит** в матрицу признаков: при сборке `X` колонки `target`, `date`, служебные поля и `trend_strength` / `market_regime` отбрасываются (см. `drop` в `train_models.py`).

---

## ML: признаки (features)

### Сырые и агрегированные данные
Перед обучением в датасете уже есть результат **`prepare_data` / `data_aggregator`**: OHLCV по паре, при необходимости **внешние ряды** (индексы, золото, нефть и т.д., см. `data_aggregator.py`), **Fear & Greed** и производные (лаги, rolling), склейка по времени. Эти колонки попадают в `df_processed` и дальше в feature engineering.

### Инженерия признаков
Класс **`FeatureEngineer`** в **`crypto_analysis/ml_models/feature_engineering.py`**, метод `engineer_features` — последовательно:

| Блок | Содержание |
|------|------------|
| Цена и объём | Лаги close/volume (1, 3, 6, 12, 24 ч), pct_change и log-return на разных окнах |
| Скользящие | SMA/EMA 5–50, отношения цены к MA, кроссы MA |
| Волатильность | Rolling std, нормировка на цену, spread high–low, **ATR(14)** и `atr_norm` |
| Объём | **OBV**, наклон OBV, объём к SMA20 |
| Индикаторы | **RSI**, **MACD**, **Bollinger** (полосы, позиция, ширина), **Stochastic** |
| Режим рынка | Сила/направление тренда, `is_trending` / `is_flat`, режимы волатильности |
| Время | Час, день недели, sin/cos кодирование, выходные, causal **hourly_avg_return** |
| Момент | ROC, ускорение цены, несколько окон RSI, баланс накопленного импульса |
| Нормализация | Отношения ключевых уровней к цене, z-score для RSI/MACD/bb_position |
| Взаимодействия | RSI×MACD×тренд, перекупленность/перепроданность, дивергенция OBV/цены, композитный «сигнал силы» и др. |
| Деривативы / funding | funding rate (z-score, streak, expected cost), OI-изменения, long/short imbalance, funding-as-signal (Фаза 2.2) |
| Ликвидации (2.1a) | `liq_*`: 24h объём, z-score, cascade risk score, squeeze-флаги, whale-события |
| Orderbook (2.1b) | `ob_*`: spread z-score, imbalance top1/5/10, microprice bias, pressure score |
| On-chain (2.1e) | `onchain_*`: exchange netflow, MVRV z-score, NUPL зоны, активные адреса |
| Sentiment (2.1d / 3.3) | `sentiment_*`: aggregate score, news-объём, FinBERT-сентимент (z-score, velocity) |
| Cross-asset (2.1c) | `cross_*`: BTC dominance, ETH/BTC, VIX z-score, risk-on/off режим |
| Real MTF (3.1) | `mtf_*`: настоящие 4h/1d OHLC-индикаторы + consensus (без look-ahead) |
| Fractional diff (3.0) | `fracdiff_*`: стационарные ряды с сохранением памяти |

После генерации: `inf`/`nan` чистятся, числовые колонки **ffill/bfill** (кроме `target` и служебных).

> **Покрытие фич гарантируется** командой `audit_feature_coverage` (Фаза 3.5.1):
> реестр `ml_models/feature_registry.py` — единый источник истины, какие фичи обязаны
> доходить до обучения. Внешние блоки (liq/ob/onchain/sentiment/cross/funding) создаются
> только если `build_unified_dataframe` отдал их source-колонки.

### Отбор признаков и HMM
- На **train-части** (до holdout) применяются фильтры из `hyperparams_tuner.py`: низкая дисперсия, высокая корреляция, нестабильность по времени — чтобы уменьшить шум и утечки.
- **HMM** (`hmm_regime.py`) обучается на доходностях/волатильности; признаки режима подмешиваются в пайплайн обучения и инференса (файлы `models/hmm_*`).

Итоговый набор колонок в `X` — это объединение **агрегатора + feature engineering + HMM**, минус отфильтрованные и служебные поля.

---

## Рабочий процесс (Pipeline)

Все команды выполняются из каталога **`crypto_project`**:

```bash
cd crypto_project
pip install -r requirements.txt
```

Ниже — **полная последовательность** с вариантами флагов. Порядок важен: сначала накопление данных, потом подготовка, gate перед перебором, обучение, валидация, live.

### Сводная таблица этапов

| Этап | Когда | Команды |
|------|-------|---------|
| **0** | Постоянно (фон) | коллекторы → БД |
| **1** | Перед обучением | `prepare_data` |
| **2** | По расписанию | `analyze_news_finbert`, `check_data_quality` |
| **3** | Перед перебором гиперов | `audit_feature_coverage` → `freeze_features` |
| **4** | Feature Freeze | `bulk_tune_all` (warmup / финал / shallow) |
| **5** | После тюнинга | `train_models` |
| **6** | После обучения | `backtest`, `walk_forward_backtest`, `verify_backtest_live_parity` |
| **7** | Боевой режим | `make_predictions`, `live_monitor` |
| **8** | Регулярно | `analyze_prediction_attempts`, `list_model_versions`, `show_retrain_history` |

> **Gate перед перебором:** `bulk_tune_all` сам прогоняет `audit_feature_coverage` и
> `assert_feature_freeze`. При CRITICAL или drift схемы фич Optuna **не стартует**.

---

### Этап 0 — Сбор данных (фон, постоянно)

Коллекторы пишут в PostgreSQL. На Windows обычно поднимаются через `_launcher.py`
(см. раздел «Автозапуск» ниже). Каждый коллектор — long-running процесс; остановка `Ctrl+C`.

#### Real-time (WebSocket / частый опрос)

| Команда | Назначение | Флаги |
|---------|------------|-------|
| `collect_liquidations` | Ликвидации Bybit → `LiquidationData` | `--pairs BTC/USDT,ETH/USDT` — ограничить пары (default: `CRYPTOPAIRS`); `--batch 50` — размер bulk-вставки |
| `collect_binance_liquidations` | Ликвидации Binance (cross-exchange) | `--pairs …`; `--all` — все символы Binance; `--batch 50` |
| `collect_orderbook` | Orderbook snapshot → `OrderbookData` | `--pairs …`; `--interval 60` — агрегация, сек |
| `collect_trades` | Raw trades (CVD, whale, VPIN) | `--pairs …`; `--signal-only` — только `SIGNAL_PAIRS` (меньше трафика) |
| `collect_extra_derivatives` | Taker ratio, liquidation levels | `--pairs …`; `--loop`; `--interval 15` — мин между итерациями; `--only taker\|liq_levels` |

#### Периодические (loop / one-shot)

| Команда | Назначение | Флаги |
|---------|------------|-------|
| `collect_funding_rates` | Funding rate Bybit | `--pairs …`; `--loop`; `--interval 30` — мин |
| `collect_cross_asset` | BTC dom, VIX, ETH/BTC, Fear&Greed | `--loop`; `--interval 30` — мин; `--backfill-only` — только догрузка истории |
| `collect_sentiment` | Fear&Greed, CoinGecko trending | `--loop`; `--interval 30` — мин; `--backfill-only` |
| `collect_news` | RSS/API заголовки → `NewsHeadline` | `--loop`; `--interval 15` — мин |
| `collect_onchain` | CoinMetrics, DeFiLlama, GitHub | `--loop`; `--fast 10` — мин (быстрый цикл); `--slow 60` — мин (медленный); `--only fast\|slow`; `--pairs …` |

#### Исторические (backfill, редко)

| Команда | Назначение | Флаги |
|---------|------------|-------|
| `collect_coingecko_history` | OHLCV CoinGecko | `--loop`; `--interval-hours 12`; `--backfill`; `--days 365`; `--no-backfill` |
| `collect_coinmetrics` | On-chain CoinMetrics | `--loop`; `--interval-hours 6`; `--backfill`; `--days 1095`; `--no-backfill` |
| `collect_defillama_history` | TVL / stables DeFiLlama | `--loop`; `--interval-hours 24`; `--backfill`; `--no-backfill` |
| `collect_github_activity` | GitHub commits | `--loop`; `--interval-hours 12` |
| `collect_cg_volume` | CoinGecko volume | `--loop`; `--interval-hours 6`; `--backfill`; `--days 90`; `--no-backfill` |
| `collect_google_trends` | Google Trends | `--loop`; `--interval-hours 6`; `--weekly`; `--keywords "bitcoin,crypto"` |
| `migrate_feargreed` | Миграция Fear&Greed в новую схему | `--dry-run`; `--force` |

**Типичный one-shot (разовый сбор):**
```bash
python manage.py collect_sentiment
python manage.py collect_cross_asset
python manage.py collect_news
python manage.py collect_onchain          # fast + slow один раз
python manage.py collect_funding_rates
```

**Типичный loop (как в `_launcher.py`):**
```bash
python manage.py collect_extra_derivatives --loop --interval 15
python manage.py collect_cross_asset --loop --interval 30
python manage.py collect_sentiment --loop --interval 30
python manage.py collect_news --loop --interval 15
python manage.py collect_onchain --loop --fast 10 --slow 60
python manage.py collect_funding_rates --loop --interval 30
```

---

### Этап 1 — Подготовка датасетов

Скачивает OHLCV, индикаторы, склеивает все источники из БД в CSV (`data_exports/`).

```bash
python manage.py prepare_data
```

Флагов нет. Запускать после накопления данных в БД и перед обучением / перебором.

---

### Этап 2 — Обогащение и контроль качества

#### FinBERT-сентимент (Фаза 3.3)

```bash
python manage.py analyze_news_finbert
python manage.py analyze_news_finbert --days 30
python manage.py analyze_news_finbert --days 7 --dry-run
```

| Флаг | Описание |
|------|----------|
| `--days N` | Только заголовки за последние N дней (default: все) |
| `--dry-run` | Посчитать, не писать в `SentimentData` |

#### Data Quality Audit (Фаза 1.0)

```bash
python manage.py check_data_quality
python manage.py check_data_quality --lookback 14 --symbols BTC/USDT,ETH/USDT
python manage.py check_data_quality --report
python manage.py check_data_quality --no-persist
```

| Флаг | Описание |
|------|----------|
| `--lookback N` | Окно проверки OHLCV, дней (default: 7) |
| `--symbols …` | Список пар (default: `CRYPTOPAIRS`) |
| `--report` | Сохранить отчёт в `logs/data_quality_report_latest.md` |
| `--no-persist` | Не писать `DataQualityEvent` в БД |
| `--no-report` | [deprecated, noop] |

---

### Этап 3 — Аудит фич и Feature Freeze (перед перебором)

#### Аудит покрытия фич (Фаза 3.5.1)

Проверяет, что все блоки фич (liq/ob/onchain/sentiment/cross/funding/MTF/fracdiff)
доходят до обучающей матрицы. Exit: **0** OK, **1** WARN, **2** CRITICAL.

```bash
python manage.py audit_feature_coverage
python manage.py audit_feature_coverage --json coverage.json
python manage.py audit_feature_coverage --strict
python manage.py audit_feature_coverage --rows 2880 --nan-threshold 0.25
```

| Флаг | Описание |
|------|----------|
| `--rows N` | Размер синтетического окна, часов (default: 2880 = 120 дней) |
| `--json PATH` | Сохранить машинный JSON-отчёт |
| `--nan-threshold F` | Порог доли NaN для WARN (default: 0.20) |
| `--strict` | Non-zero exit при CRITICAL (для CI) |

#### Feature Freeze (Фаза 3.6)

Фиксирует состав фич (snapshot + SHA256) для версии `FEATURE_FREEZE_VERSION`
(`ml_models/feature_freeze.py`).

```bash
python manage.py freeze_features
python manage.py freeze_features --check
python manage.py freeze_features --force
```

| Флаг | Описание |
|------|----------|
| *(без флагов)* | Создать snapshot, если его ещё нет |
| `--check` | Только проверить совпадение (не создавать) |
| `--force` | Пересоздать snapshot (после bump `FEATURE_FREEZE_VERSION`) |

---

### Этап 4 — Перебор гиперпараметров (Optuna, Фаза 3.6)

Trials копятся в `hyperparams/optuna_studies.db` — **не удалять вручную**.
Best params → `hyperparams/<currency>/<model>_<horizon>_best_params.json`.

```bash
# Посмотреть очередь без запуска:
python manage.py bulk_tune_all --dry-run

# Warm-up (~за месяц до freeze, 50 trials/study):
python manage.py bulk_tune_all --warmup

# Финальный перебор (100 trials/study, 5 фолдов):
python manage.py bulk_tune_all
python manage.py bulk_tune_all --pairs BTC/USDT,ETH/USDT,SOL/USDT
python manage.py bulk_tune_all --horizons 4h,24h,7d --models xgb,lgb,catboost

# Shallow retune при drift-alert (20 trials, 3 фолда):
python manage.py bulk_tune_all --pairs BTC/USDT --models xgb,lgb,catboost --shallow

# Посмотреть историю trials:
optuna-dashboard sqlite:///hyperparams/optuna_studies.db
```

| Флаг | Описание |
|------|----------|
| `--dry-run` | Показать очередь (pairs × horizons × models) и выйти |
| `--warmup` | 50 trials/study (накопить TPE-prior) |
| `--trials N` | Целевое число trials/study (default: 100; с `--warmup` → 50) |
| `--shallow` | 20 trials, 3 фолда (точечный retune) |
| `--pairs …` | Пары через запятую (default: `SIGNAL_PAIRS`) |
| `--horizons …` | Горизонты через запятую (default: `24h`) |
| `--models …` | Модели через запятую (default: `xgb,lgb,catboost`) |
| `--skip-audit` | Пропустить pre-gate (аудит + freeze) — **на свой риск** |

**Рекомендуемая последовательность перед первым запуском:**
```bash
python manage.py audit_feature_coverage --strict
python manage.py freeze_features
python manage.py bulk_tune_all --dry-run
python manage.py bulk_tune_all --warmup          # опционально, за месяц до freeze
python manage.py bulk_tune_all                   # финал на freeze
```

---

### Этап 5 — Обучение моделей

Обучает XGB/LGB/CatBoost + стекинг + HMM. Использует cached-гиперы из `hyperparams/`.
Пары берутся из `SIGNAL_PAIRS` (на dev: BTC/ETH/SOL).

```bash
python manage.py train_models
python manage.py train_models --force
python manage.py train_models --quality-lookback 14
```

| Флаг | Описание |
|------|----------|
| `--force` | Игнорировать data-quality gate (не рекомендуется) |
| `--quality-lookback N` | Окно data-quality gate, дней (default: 7) |

> Data-quality gate блокирует обучение при `quality_score < 0.90`. Сначала
> `check_data_quality`, потом train.

---

### Этап 6 — Валидация и бэктест

#### Классический бэктест

```bash
python manage.py backtest
python manage.py backtest BTC_USDT
python manage.py backtest --horizon 24h
python manage.py backtest --no-verbose
python manage.py backtest --portfolio-workers 4
```

| Аргумент / флаг | Описание |
|-----------------|----------|
| `[currency]` | Одна монета (напр. `BTC_USDT`). Без аргумента — портфельный бэктест |
| `--horizon` | Горизонт (default из конфига) |
| `--verbose` / `--no-verbose` | Подробный лог (verbose включён по умолчанию) |
| `--portfolio-workers N` | Потоки подготовки монет (0 = авто) |

#### Walk-forward backtest (purged, Фаза 1.2)

```bash
python manage.py walk_forward_backtest
python manage.py walk_forward_backtest --currency BTC_USDT --horizon 24h
python manage.py walk_forward_backtest --folds 5 --purge 36 --min-train 2000 --detailed
```

| Флаг | Описание |
|------|----------|
| `--currency` | Одна пара (default: все `SIGNAL_PAIRS`) |
| `--horizon` | Горизонт (default: `24h`) |
| `--folds N` | Число фолдов (default: 5) |
| `--purge N` | Purge-баров между train/test (default: 36) |
| `--min-train N` | Мин. train samples/fold (default: 2000) |
| `--detailed` | Подробные метрики по фолдам и классам |

#### Backtest = Live parity (Фаза 1.4)

```bash
python manage.py verify_backtest_live_parity --currency BTC/USDT
python manage.py verify_backtest_live_parity --all --strict
python manage.py verify_backtest_live_parity --all --dump-diff --prob-tol 1e-6
```

| Флаг | Описание |
|------|----------|
| `--currency` | Одна валюта |
| `--all` | Все `unified_data_*.csv` |
| `--horizon` | Горизонт (default: `24h`) |
| `--lookback N` | Lookback для bulk (default: 48) |
| `--window-bars N` | Баров в live-окне (default: 200) |
| `--prob-tol F` | Допуск по вероятностям (default: 1e-6) |
| `--strict` | Non-zero exit при расхождении |
| `--dump-diff` | Сохранить diff фич в `reports/parity_diff_*.csv` |

#### A/B bar sampling (Фаза 3.0, исследование)

```bash
python manage.py compare_bar_sampling --currency BTC/USDT
python manage.py compare_bar_sampling --folds 4 --branches time,time_fracdiff,dollar
python manage.py compare_bar_sampling --primary-metric f1_weighted --output-dir logs/ab_bar_sampling
```

| Флаг | Описание |
|------|----------|
| `--currency` | Пара (default: все `SIGNAL_PAIRS`) |
| `--horizon` | Горизонт (default: `24h`) |
| `--folds`, `--purge`, `--min-train` | Walk-forward параметры |
| `--branches …` | Ветки: `time`, `time_fracdiff`, `dollar` |
| `--output-dir` | Куда писать отчёт |
| `--primary-metric` | `f1_weighted`, `accuracy`, `sharpe_oos`, `information_coefficient` |

#### Импорт WF-отчётов

```bash
python manage.py import_wf_reports --dir models/wf_reports --dry-run
```

---

### Этап 7 — Предсказания и live-торговля

#### Разовые сигналы

```bash
python manage.py make_predictions
python manage.py make_predictions BTC_USDT
python manage.py make_predictions BTC_USDT --horizon 24h
python manage.py make_predictions --no-prepare
python manage.py make_predictions --dry-run
python manage.py make_predictions --test-only
python manage.py make_predictions --loop --interval 3600
```

| Аргумент / флаг | Описание |
|-----------------|----------|
| `[currency]` | Одна монета. Без аргумента — все из `CRYPTOPAIRS` |
| `--horizon` | Горизонт (поддерживается `24h`) |
| `--no-prepare` | Не вызывать `prepare_data` перед предсказанием |
| `--dry-run` | Показать сигналы, **не** выставлять ордера |
| `--test-only` | Только проверка подключений |
| `--loop` | Цикл (скользящий интервал) |
| `--interval N` | Сек между циклами без позиций (default: 3600; с позицией — 15 мин) |

#### Live monitor (автоторговля)

```bash
python manage.py live_monitor
python manage.py live_monitor --once
python manage.py live_monitor --interval 3600
python manage.py live_monitor --no-prepare
python manage.py live_monitor --auto-retrain --retrain-interval 24 --max-model-age 72
```

| Флаг | Описание |
|------|----------|
| `--once` | Один цикл и выход |
| `--interval N` | Сек между циклами без позиций (default: 3600) |
| `--no-prepare` | Не вызывать `prepare_data` каждый цикл |
| `--auto-retrain` | Фоновый auto-retrain моделей |
| `--retrain-interval N` | Интервал проверки retrain, часов (default: 24) |
| `--max-model-age N` | Force retrain если модель старше N часов (default: 72) |

> Live требует `SIGNAL_ENABLED_LIVE=True` в `.env`. Grid — `GRID_ENABLED_LIVE`.

#### Закрытие grid перед остановкой сервера

```bash
python manage.py close_grid
```

Без флагов: отменяет лимитки, продаёт инвентарь в USDT, шлёт сводку в Telegram.

---

### Этап 8 — Мониторинг и аналитика

#### Журнал попыток (prediction_attempts.csv)

```bash
python manage.py analyze_prediction_attempts
python manage.py analyze_prediction_attempts --daily
python manage.py analyze_prediction_attempts --days 30 --require-passed-filters
python manage.py analyze_prediction_attempts --csv-path predictions/prediction_attempts.csv

python manage.py rebuild_prediction_attempts --days 90
python manage.py rebuild_prediction_attempts --currencies BTC_USDT,ETH_USDT --include-weak
python manage.py rebuild_prediction_attempts --no-backup
```

**analyze_prediction_attempts:**

| Флаг | Описание |
|------|----------|
| `--csv-path` | Путь к CSV (default: `predictions/prediction_attempts.csv`) |
| `--days N` | Только последние N дней (0 = весь файл) |
| `--daily` | Краткий ежедневный отчёт (последние 3 дня) |
| `--require-passed-filters` | Только `passed_filters=1` |

**rebuild_prediction_attempts:**

| Флаг | Описание |
|------|----------|
| `--days N` | Глубина истории (default: 90) |
| `--csv-path` | Куда сохранить |
| `--currencies …` | Список монет (default: все) |
| `--no-backup` | Не делать backup старого CSV |
| `--include-weak` | Включать weak-сигналы |

#### Версии моделей и retrain-история

```bash
python manage.py list_model_versions
python manage.py list_model_versions --all --currency BTC/USDT --horizon 24h
python manage.py list_model_versions --history --limit 50

python manage.py show_retrain_history --summary
python manage.py show_retrain_history --currency BTC/USDT --days 30 --action retrain
```

**list_model_versions:** `--all`, `--status champion\|candidate\|…`, `--currency`, `--horizon`, `--model-type`, `--history`, `--limit N`

**show_retrain_history:** `--currency`, `--horizon`, `--action`, `--trigger`, `--days N`, `--limit N`, `--summary`

#### Parity-fix маркировка (legacy модели)

```bash
python manage.py mark_pre_parity_fix --all --dry-run
python manage.py mark_pre_parity_fix --cutoff 2026-04-01
python manage.py mark_pre_parity_fix --reset
```

| Флаг | Описание |
|------|----------|
| `--all` | Пометить все `ModelVersion` |
| `--cutoff DATE` | Пометить модели до даты |
| `--reset` | Вернуть статус `ok` |
| `--dry-run` | Без записи в БД |

---

### Служебные и аварийные команды

```bash
python manage.py delete_all_data          # полный сброс таблиц БД (осознанно!)
python manage.py close_grid               # закрыть grid перед выключением ПК
```

`delete_all_data` — без флагов, удаляет `IndicatorData`, `MarketData`, `CryptoPrediction`, `DerivativesData`, `LiquidationData`.

---

### Типичные сценарии (copy-paste)

**Первый запуск / dev-цикл (BTC, ETH, SOL):**
```bash
# 0. Коллекторы уже крутятся в фоне (_launcher.py)
python manage.py prepare_data
python manage.py analyze_news_finbert --days 30
python manage.py check_data_quality --report
python manage.py audit_feature_coverage --strict
python manage.py freeze_features
python manage.py bulk_tune_all --dry-run
python manage.py bulk_tune_all              # когда готов — сам запускаешь
python manage.py train_models
python manage.py backtest
python manage.py walk_forward_backtest --detailed
python manage.py verify_backtest_live_parity --all --strict
python manage.py make_predictions --dry-run
python manage.py live_monitor --once
```

**Ежедневный мониторинг:**
```bash
python manage.py analyze_prediction_attempts --daily
python manage.py check_data_quality
python manage.py list_model_versions
```

**Drift-alert → точечный retune:**
```bash
python manage.py bulk_tune_all --pairs BTC/USDT --models xgb,lgb,catboost --shallow
python manage.py train_models
```

**Расширение feature set (bump FEATURE_FREEZE_VERSION):**
```bash
# 1. Bump версии в ml_models/feature_freeze.py
python manage.py freeze_features --force
python manage.py audit_feature_coverage --strict
python manage.py bulk_tune_all               # новая Optuna-студия
python manage.py train_models
```

---

## Живая торговля — автозапуск и инфраструктура

Команды `live_monitor` и `make_predictions` описаны в **Этапе 7** выше. Здесь — только
инфраструктура автозапуска и поведение в бою.

**Поведение live_monitor:**
- Размер ордера: **доля от баланса** (`POSITION_SIZE_PCT`, default **8%**), не ниже `MIN_ORDER_USD`; плечо — `LEVERAGE_BY_STRENGTH`.
- Не больше **одной открытой позиции на монету** (сигнальная стратегия).
- SL/TP на бирже; адаптация по истории; trailing при достижении TP.
- **Деградация моделей** → пауза торговли; после обновления `models/` и перезапуска — возобновление.

**Условия бэктеста = live:** taker-комиссии, SL/TP по high/low, те же фильтры силы/ADX/режимов и `SIGNAL_PAIRS`.
**Удержание 24h:** `MAX_HOLDING_PERIODS` = **36** часовых свечей.

### Автозапуск и фоновые коллекторы в Windows (без `cmd`-окон)

Текущая схема запуска (как сделано сейчас):

1. Планировщик задач (`Task Scheduler`) на вход в систему запускает:
   - `wscript.exe "C:\Program Files\PyProjects\Crypto_Analysis\crypto_project\run_hidden.vbs"`
2. `run_hidden.vbs` запускает `run_predictions.bat` в скрытом режиме (`windowstyle = 0`).
3. `run_predictions.bat` стартует `pythonw.exe _launcher.py` (без консоли).
4. `_launcher.py` поднимает набор watchdog-процессов с `CREATE_NO_WINDOW` и `stdout/stderr -> DEVNULL`.
5. `_watchdog.py` циклически перезапускает `manage.py`-команды при падении (экспоненциальный backoff), логируя в `logs/*.watchdog.log`.

В итоге при запуске и работе нет видимых `cmd`/PowerShell окон.

#### Что именно запускается через `_launcher.py`

- `collect_liquidations`
- `collect_binance_liquidations`
- `collect_orderbook`
- `collect_trades`
- `collect_extra_derivatives --loop --interval 15`
- `collect_cross_asset --loop --interval 30`
- `collect_sentiment --loop --interval 30`
- `collect_news --loop --interval 15`
- `collect_onchain --loop --fast 10 --slow 60`
- `collect_funding_rates --loop --interval 30`
- `collect_google_trends --loop --interval-hours 6`
- `collect_cg_volume --loop --interval-hours 6`
- `collect_coinmetrics --loop --interval-hours 6`
- `collect_defillama_history --loop --interval-hours 24`
- `collect_github_activity --loop --interval-hours 12`
- `collect_coingecko_history --loop --interval-hours 12`
- `live_monitor`

#### Как настроить 1:1 на новой Windows-машине

Из `PowerShell` **от имени администратора**:

```powershell
cd "C:\Program Files\PyProjects\Crypto_Analysis\crypto_project"
.\setup_autostart.bat
```

Это создаёт задачу `CryptoAnalysis_Autostart` с триггером `On logon` и действием `wscript.exe ...\run_hidden.vbs`.

#### Чтобы ПК не уходил в сон

Текущая конфигурация: таймаут сна `AC=0` и `DC=0` (никогда).

Задать так же:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change standby-timeout-dc 0
```

Проверить:

```powershell
powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE
```

В выводе должны быть текущие значения `0x00000000` для сети и батареи.

#### Управление

- Остановить все фоновые процессы:
  - `stop_all.bat`
- Логи watchdog:
  - `crypto_project/logs/*.watchdog.log`

---
