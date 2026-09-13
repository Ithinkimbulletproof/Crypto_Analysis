# Тесты

Запуск: `pytest` из корня репозитория (конфигурация — в `pyproject.toml`).
Настройки Django для прогона — `crypto_project/settings_test.py`: он ЖЁСТКО
обнуляет ключи Bybit и Telegram и включает testnet, чтобы ни один тест не мог
уйти на боевой счёт. Это проверяется тестом
(`test_django_layer.py::TestTestSettingsIsolateExchange`) — предохранитель,
который обязан ломаться громко.

Сети и реальной БД в тестах нет: HTTP-слой, WebSocket-коллекторы и сессия
биржи подменяются заглушками, БД — SQLite in-memory через `@pytest.mark.django_db`.

## Как устроен набор

Общие фабрики синтетических данных — в `factories.py`
(`hourly_skeleton`, `close_frame`, `feature_frame`, `ohlcv_frame`). Новые тесты
берут кадры оттуда, а не копируют каркас: одинаковая фикстура в девяти файлах
была отдельной проблемой этого набора.

Разделение по смыслу, а не по истории разработки:

| Файл | Что покрывает |
|---|---|
| `test_signal_decision.py` | решающая логика инференса (`decide_signal`) |
| `test_backtest_live_parity.py` | главный инвариант: backtest == live |
| `test_barrier_sim.py` | барьерная симуляция — одна на разметку, гейт и A/B |
| `test_stacking_leakage.py` | три временных сплита и purge-зоны между ними |
| `test_feature_engineering_leakage.py` | значение бара не зависит от будущих баров |
| `test_bybit_executor.py` | арифметика ордеров и контракты исполнения |
| `test_management_commands.py` | помощники backtest / live_monitor / make_predictions |
| `test_fetching_infra.py` | общие слои коллекторов (WS, HTTP, БД, цикл) |
| `test_research_pipeline.py` | исследовательский пайплайн `research/scripts` |
| `test_django_layer.py` | лаунчер, watchdog, настройки, модели, админка |

Остальные файлы — по одному на feature-блок (`test_*_features.py`) и по одному
на торговый модуль.

## Модули «Phase 6», ещё не подключённые к live

Часть модулей `crypto_analysis/trading/` — это **готовый, но НЕ включённый в
торговый контур слой**: он написан заранее и ждёт перехода на paper-режим.
Продакшен их сегодня не импортирует, флаги в `strategy_config.py` стоят в OFF.

Это: `circuit_breaker`, `position_sizing`, `drawdown_control`, `execution_cost`,
`execution_tca`, `slippage_adapter`, `slippage_model`, `meta_labeler`,
`horizon_consensus`, `vpin`, `exit_policy`, `spoof_detector`, `tail_dependence`,
`hrp_allocation`, `intelligent_stops`, `chandelier_trailing`, `pump_dump_filter`,
`correlation_regime`, `funding_adjuster`, `funding_timer`.

Их тесты (`test_circuit_breaker.py`, `test_adaptive_kelly.py`,
`test_execution_cost_model.py` и соседние) — **контрактные**: они фиксируют
поведение чистых функций до того, как эти функции окажутся на денежном пути.
Считать их покрытием продакшена нельзя, и наоборот — покрытие горячего пути
живёт в файлах из таблицы выше.

## Правила для новых тестов

1. Тест обязан уметь падать. Если обе «ветки» сравнения — один и тот же
   вызов, это не тест, а декорация.
2. Границы и пороги — из продовых констант, а не переписанные числом в тесте:
   иначе тест зафиксирует свою копию, а не поведение системы.
3. Инвариант look-ahead проверяется одинаково везде: посчитать фичи на `df[:k]`,
   посчитать на полном `df`, сравнить строку `k-1`.
4. Случайность — только локальным `np.random.default_rng(seed)`. Глобальный
   `np.random` ломается при переупорядочивании и параллельном прогоне.
5. Сообщение ассерта объясняет, ЧТО сломалось и почему это важно, а не
   повторяет выражение.
