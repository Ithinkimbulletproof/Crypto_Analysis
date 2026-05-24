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

После генерации: `inf`/`nan` чистятся, числовые колонки **ffill/bfill** (кроме `target` и служебных).

### Отбор признаков и HMM
- На **train-части** (до holdout) применяются фильтры из `hyperparams_tuner.py`: низкая дисперсия, высокая корреляция, нестабильность по времени — чтобы уменьшить шум и утечки.
- **HMM** (`hmm_regime.py`) обучается на доходностях/волатильности; признаки режима подмешиваются в пайплайн обучения и инференса (файлы `models/hmm_*`).

Итоговый набор колонок в `X` — это объединение **агрегатора + feature engineering + HMM**, минус отфильтрованные и служебные поля.

---

## Рабочий процесс (Pipeline)

Все примеры ниже — из каталога **`crypto_project`**:

```bash
cd crypto_project
pip install -r requirements.txt
```

### Шаг 1: Подготовка данных
Собирает данные, индикаторы, сохраняет датасеты в `data_exports/`.

```bash
python manage.py prepare_data
```

### Шаг 2: Обучение моделей
Обучает базовые модели, стекинг, сохраняет в `models/`.

```bash
python manage.py train_models
python manage.py train_models BTC_USDT
```

### Шаг 3: Бэктестирование
Симуляция с учётом настроек из `strategy_config` (горизонт 24h, фильтры по силе сигнала, список пар и т.д.).

```bash
python manage.py backtest
python manage.py backtest --verbose
```

**Условия бэктеста (выровнены с live):** taker-комиссии, SL/TP по high/low свечи, те же фильтры силы/ADX/режимов и выбор пар, что и в `live_monitor`.

**Удержание:** для горизонта `24h` максимум свечей задаётся в `MAX_HOLDING_PERIODS` (по умолчанию **36** часовых свечей для `24h`).

### Шаг 4: Сигналы (make_predictions)
Актуальные сигналы по последним данным. Поддерживаемый горизонт в команде — **`24h`** (другие значения `--horizon` отклоняются).

```bash
python manage.py make_predictions
python manage.py make_predictions BTC_USDT
python manage.py make_predictions BTC_USDT --horizon 24h
python manage.py make_predictions BTC_USDT --no-prepare
```

### Шаг 5: Анализ и пересборка журнала попыток
Файл `predictions/prediction_attempts.csv` накапливает попытки/валидацию; для отчётов и пересборки истории:

```bash
python manage.py analyze_prediction_attempts
python manage.py analyze_prediction_attempts --daily
python manage.py rebuild_prediction_attempts --days 90
```

### Отдельно: сбор ликвидаций Bybit (WebSocket)

```bash
python manage.py collect_liquidations
python manage.py collect_liquidations --pairs BTC/USDT,ETH/USDT --batch 50
```

Примечание:
- ликвидации **не подтягиваются исторически** через `prepare_data`;
- данные накапливаются в реальном времени в таблице `LiquidationData`;
- в текущем запуске по умолчанию используется batch flush по 50 записей + периодический flush.

---

## Живая торговля (Live Monitor)

```bash
python manage.py live_monitor
python manage.py live_monitor --interval 3600
python manage.py live_monitor --once
python manage.py live_monitor --no-prepare
```

**Поведение:**
- Размер ордера: **доля от доступного баланса** (`POSITION_SIZE_PCT` в `strategy_config`, по умолчанию **8%**), не ниже `MIN_ORDER_USD`; плечо по силе сигнала — `LEVERAGE_BY_STRENGTH`.
- Несколько позиций: **не больше одной открытой позиции на монету** в рамках сигнальной стратегии.
- SL/TP на бирже; адаптация уровней по истории; при достижении TP возможен **trailing** (см. `TRAILING_*` и `EXCHANGE_KEEP_TP_WITH_TRAILING` в `strategy_config`).
- **Деградация моделей** — пауза торговли и уведомления; после выкладки новых файлов в `models/` и перезапуска — возобновление.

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

### Закрытие grid перед остановкой сервера

```bash
python manage.py close_grid
```

Отменяет лимитные ордера грида, продаёт инвентарь в USDT, шлёт итог в Telegram.

### Переменные окружения (.env)

| Переменная | Описание |
|------------|----------|
| `BYBIT_API_KEY`, `BYBIT_API_SECRET` | API Bybit (mainnet / testnet — см. `BYBIT_TESTNET`). |
| `BYBIT_TESTNET` | `False` — основная сеть, `True` — тестовая. |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Параметры Telegram (в текущем коде уведомления принудительно отключены). |
| `SIGNAL_ENABLED_LIVE` | Включить сигнальную торговлю (futures по ML), по умолчанию выкл. |
| `GRID_ENABLED_LIVE` | Включить grid на споте, по умолчанию вкл. |
| `CRYPTOPAIRS` | Пары для данных и фоновых стратегий: `AAA/USDT,BBB/USDT,...`. |
| `SIGNAL_PAIRS` | Пары для сигнальной стратегии и бэктеста (формат как у `CRYPTOPAIRS`). |
| `MAX_SIDE_EXPOSURE_SHARE` | Ограничение экспозиции по стороне (опционально). |
| `EXCHANGE_KEEP_TP_WITH_TRAILING` | Поведение TP на бирже вместе с trailing (см. `strategy_config`). |
| `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT` | PostgreSQL. |
| `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS` | Django. |

### Деплой

В `deploy/`:
- `crypto-monitor.service` — `WorkingDirectory` и `ExecStart` указывают на `.../crypto_project` и `manage.py live_monitor`.
- `setup_server.sh`, `manage_server.sh` — установка и обслуживание.

---

## Служебные команды

```bash
python manage.py delete_all_data
```

Полный сброс сгенерированных данных и моделей (использовать осознанно).

---

## Торговая стратегия

### Логика сигналов

1. Базовые модели (XGBoost, LightGBM, CatBoost) → стекинг.
2. **Сила сигнала**: weak / strong / very_strong по числу согласных моделей.
3. Пороги для **24h** LONG/SHORT, уверенность и режим рынка задаются в **`strategy_config.py`** (в т.ч. `MIN_CONFIDENCE_*`, `REGIME_CONF_MULT`).

### Фильтры (ориентиры)

- ADX и ATR — как в коде бэктеста/live (`coin_filters`, `strategy_config`).
- Пороги вероятностей и преимущества — в логике предсказаний и конфиге.

### Адаптивные SL/TP

Множители ATR и клампы — `ADAPTIVE_*` в `strategy_config.py`; для live дополнительно `adaptive_sl_tp.py`.

| Сила | SL (мульт. ATR) | TP (мульт. ATR) |
|------|-----------------|-----------------|
| Слабый | 1.5 | 1.0 |
| Сильный | 2.5 | 1.5 |
| Очень сильный | 3.0 | 2.0 |

---

## Улучшения системы

### Производительность
- Предвычисление индикаторов, единая трансформация фич, оптимизация DataFrame.
- Ускоренная загрузка данных: Bybit-only crypto fetch, параллельная загрузка традиционных активов и деривативов.
- Оптимизация агрегации: векторный `merge_asof` деривативов и групповые расчёты корреляций/ratio без множественных merge по сериям.

### Качество предсказаний
- Адаптивный таргет, расширенный feature engineering, предобработка (IQR, Z-score и др.), взвешенный стекинг, калибровка вероятностей, отбор признаков.

---

## Советы по использованию

- **RAM**: при OOM уменьшайте параллелизм обучения.
- **Данные и модели**: новые источники — `preprocess/data_aggregator.py`; архитектура моделей — `ml_models/train_models.py`.
- **Live**: `live_monitor` + systemd из `deploy/`; ручная проверка — `make_predictions`. Нужны `BYBIT_*`, БД, при желании `TELEGRAM_*`.
- **Параметры стратегии**: править централизованно в `crypto_analysis/trading/strategy_config.py`, затем согласовать бэктест и live.
