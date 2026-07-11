# План: Multi-day Trend-Following (пивот после no-edge сигнала и грида)

> Третья стратегия. Сигнал (направленный 24h/7d ML) и грид — обе доказательно **no-edge** после честных издержек (памяти `no-edge-mechanism-research-2026-07-10`, `g-clean-audit-2026-07-11`). Наш собственный ресёрч назвал **мульти-дневный long-only trend-following BTC/ETH + кросс-секционную ширину** сильнейшей НЕпроверенной after-cost базой. Этот план её проверяет — дёшево, честно, benchmark-relative, с kill-гейтом на каждой фазе.

---

## 📊 Прогресс (обновлено 11.07.2026 — T0-T2 СДЕЛАНЫ, память `trend-following-progress-2026-07-11`)
- **T0 ✅** — харнесс `manage.py trend_oos` (daily-ресемпл + честный position-бэктест look-ahead-safe + purged-WF + DSR/PBO), переиспользует `PurgedWalkForwardSplit`/`deflated_sharpe`/`compute_pbo`. Логика бэктеста пока ВНУТРИ команды; рефактор в модуль `trend_backtest.py` + тесты — отложен к T4. Дефолт `--pairs` = `settings.CRYPTOPAIRS` (реальные **15**, не 21 — 6 CSV на диске stale).
- **T1 ✅ PASS** — in-sample gross+net vs BH: тренд-правила бьют hold по Calmar на мажорах, net выживает (оборот низкий).
- **T2 ✅ PASS (ансамбль) / FAIL (adaptive)** — честный OOS на 15 парах:
  - **ADAPTIVE** (выбор лучшего lookback per-fold) — ОВЕРФИТ: PBO>0.5, бьёт BH лишь 2/15. **Урок: НЕ выбирать «магический» lookback.**
  - **ENSEMBLE** (среднее ВСЕХ 8 сигналов, без выбора ⇒ PBO-риска нет) — **бьёт BH по Sharpe 10/15** @20bps (9/15@40, 8/15@60 — cost-robust) И **снижает maxDD 15/15**.
- **Честная суть:** ансамбль = **crash-avoidance, НЕ альфа** (топ-победы там, где BH худший: AVAX/RUNE/INJ/DOT; проигрывает крепким BNB/XRP/LINK/DOGE/UNI). Sharpe скромные 0.1–0.75.
- **⚠️ Доминирующий риск: N≈1 медвежий цикл** — весь эдж = «ушёл в кэш, избежал −80…−98% в 2022». Отличить робастный эдж от везения на 6 годах статистически НЕЛЬЗЯ.
- **Форма — решено по данным: торгуем ENSEMBLE**, не adaptive-selection.
- **Рубеж: T3** (баскет) + sub-period стабильность + adversarial аудит харнесса.

---

## 🎯 Тезис (и чем он ОТЛИЧАЕТСЯ от мёртвого)
- Это **НЕ** ML-предсказание направления (закрыто 6 линз: ROC-AUC≈0.51 на 24h и 7d). Это **rule-based time-series momentum (TSMOM)**: едем на автокорреляции трендов, НЕ предсказываем следующий бар.
- **Почему может сработать там, где те провалились:** оборот НИЗКИЙ (мульти-дневное удержание → единицы сделок/год → издержки ~1-2%/год, а не 15 bps × тысячи сделок). Именно оборот убил сигнал (эдж < издержек) и грид (E≈0 − costs).
- **Крипта исторически трендова** (моментум-эффект документирован), но пост-2021 ослаб → проверять честно.

## ⚠️ Наследуемые ограничения (как в сигнале/гриде)
Только бесплатные источники; non-24/7 домашний ПК → look-ahead-safe; Bybit VIP0; funding farming запрещён навсегда; нет сервера до прибыльного live. Данные — `data_exports/unified_data_{cur}.csv` (часовые бары; ~54 870 ч ≈ 6.3 года ≈ ~2 285 дневных баров у полных пар).

## 🧱 ЖЁСТКИЕ РИСКИ (держать честным — прочитать до кода)
1. **Малая стат-мощность.** ~6 лет крипты = ~2-3 независимых мульти-дневных трендовых цикла. Медленные сигналы ⇒ ОЧЕНЬ мало независимых событий ⇒ высокий риск оверфита и широкие доверительные интервалы. DSR/PBO обязательны; даже «pass» будет с оговоркой. Возможен честный исход «inconclusive», а не «edge».
2. **Benchmark, а не абсолют.** Long-only трендфильтр ОБЯЗАН бить **buy-and-hold BTC** по риск-скорректированной метрике (Calmar/Sharpe), иначе бессмыслен — проще держать BTC. Реалистичная ценность = не выше CAGR, а вдвое меньше maxDD (обходим медвежьи просадки). Если не улучшает даже drawdown-adjusted — мёртв.
3. **Издержки — тот же убийца.** Всё net от 0.20% round-trip (спот VIP0). Gross-плюс при net-минусе — известная ловушка (как у сигнала). Оборот бюджетировать (< ~12 переключений/год ⇒ costs < ~2.4%/год).
4. **Селекционное смещение.** Перебор lookback'ов/правил ⇒ Deflated Sharpe по ЧИСЛУ проб, PBO по конфигам. Ровно здесь умер «скилл» сигнала.

## ✅ Рекомендуемые решения (по умолчанию; владелец может флипнуть)
- **D1. Инструмент: спот long-only** (позиция ∈ [0, cap]). В даунтренде = кэш (0 доходности), эдж = обход просадок. Причина: нет funding/ликвидаций, дешевле всего тестировать, матчит грид-решение D1. Long/short через фьючерсы (ловит и медвежьи тренды, но funding+liq) — ТОЛЬКО если long-only покажет эдж и владелец захочет расширить.
- **D2. Порядок: сначала per-asset TSMOM на BTC/ETH** (дёшево, decisive), потом кросс-секционный бас­кет по 15 парам (ширина — документированный усилитель). Не строить портфель, пока одиночка не показала хоть что-то. ✅ Одиночки прошли (T2) → идём в баскет (T3).
- **D3. Валидация переиспользует готовый harness** (walk_forward.PurgedWalkForwardSplit + deflated_sharpe), НЕ вшиваем в общий ML-перебор. Новый маленький position-бэктест (существующие симы заточены под entry+SL/TP, не под удержание позиции).
- **D4. Benchmark обязателен** во всех отчётах: buy-and-hold BTC и (для баскета) equal-weight-hold.

---

## Фазы (validation-first, kill-гейт на каждой)

### T0 — Данные + честный position-бэктест (фундамент) — ✅ СДЕЛАНО (в `manage.py trend_oos`)
- **T0.1** Util `daily_from_unified(cur)` — resample часовых `unified_data_{cur}.csv` → дневной OHLC, look-ahead-safe (бар t закрыт по данным t).
- **T0.2** Новый модуль `crypto_analysis/ml_models/trend_backtest.py` (~маленький, векторный): вход = дневные close + ряд позиции `pos∈[0,cap]` (из t-1 данных); выход = net-доходности `pos.shift(1)·ret − turnover·cost`, equity, CAGR/Sharpe/Sortino/maxDD/Calmar/turnover. Vol-target опционально. Дом-стиль: `ENABLE_*` не нужен (research-tool), но тесты look-ahead + cost-паритет ОБЯЗАТЕЛЬНЫ.
- **T0.3** Benchmark-функции: buy-and-hold метрики той же монеты/баскета.
- Kill-гейт: нет (фундамент). Готовность: тесты зелёные (sum-инвариант, look-ahead, cost монотонен).

### T1 — Signal zoo, in-sample санитар — ✅ PASS (тренд-эффект есть, net выживает)
- Правила на BTC/ETH daily: **TSMOM** `sign(ret_L)` L∈{20,40,60,90,120}д; **MA-crossover** close vs SMA/EMA(L); **Donchian** L-дневный канал. Long-only (pos∈{0,1}) и vol-target вариант.
- Отчёт **gross И net** (0.20%/switch) **vs buy-and-hold BTC** — CAGR/Sharpe/Calmar/maxDD/turnover.
- **KILL-ГЕЙТ:** если НИ ОДНО правило не бьёт buy-and-hold по Calmar даже gross → трендового эффекта нет, СТОП (как gross-sweep у сигнала).

### T2 — Честный OOS (purged WF + DSR/PBO) — ✅ ENSEMBLE PASS 10/15 / ADAPTIVE FAIL
- Для правил из T1: purged walk-forward (`PurgedWalkForwardSplit`), выбор lookback на IS-фолдах, оценка OOS. **Deflated Sharpe** по числу перебранных правил×lookback'ов. **PBO** по конфигам. Benchmark-relative OOS (excess-Sharpe и maxDD vs hold).
- **KILL-ГЕЙТ:** OOS net Sharpe ≤ buy-and-hold, ИЛИ DSR валит, ИЛИ PBO>0.5 → трендфоллоу тоже no-edge, СТОП. (Тот же гейт, что похоронил сигнал/грид — применяем без пощады.)

### T3 — Кросс-секционная ширина ⬅️ ТЕКУЩИЙ РУБЕЖ
- Ранжировать 15 пар по трейлинг-моментуму, long top-K equal/vol-weight, ребаланс еженедельно (низкий оборот). Ширина = документированный усилитель net-кейсов. Гипотеза: раз drawdown-reduction универсальна (15/15 в T2), баскет будет НАМНОГО глаже любой одиночки.
- Плюс: **sub-period стабильность** (бьёт ли BH и в 2023-24, или только в бире-2022? — проверка риска N≈1) + **adversarial аудит харнесса** (look-ahead/cost).
- Тот же честный OOS + издержки + DSR. Benchmark: equal-weight-hold баскет И BTC-hold. Аккуратно с выравниванием истории (у альтов короче).
- **KILL-ГЕЙТ:** баскет не бьёт hold-BTC/equal-weight после издержек OOS → СТОП.

### T4 — Робастность + продакшн (ТОЛЬКО если T2/T3 прошли)
- Портфель (vol-target, корреляц-риск) — **переиспользовать DEFERRED_CORE** `hrp_allocation`/`correlation_regime`/`drawdown_control`. Опц. регим-оверлей. Execution: maker на ребалансах (спот лимитки). Дом-стиль: модуль + `ENABLE_TREND_*` флаг + тесты (crypto-signal-house-style).

### T5 — Paper → live (только после доказанного эджа)
- Champion-challenger в paper (divergence-гейт), затем постепенный live. **Переиспользовать сохранённую в G-CLEAN инфру:** `bybit_executor`, `telegram_notifier`, `trade_journal`, `performance_monitor`, `regime_detector`, `strategy_config`.

---

## ♻️ Переиспользование (из G-CLEAN-карты, не строить заново)
- Валидация: `ml_models/walk_forward.PurgedWalkForwardSplit`, `ml_models/deflated_sharpe` (DSR/PSR/Sharpe).
- Портфель (T4): `trading/{hrp_allocation, correlation_regime, drawdown_control, tail_dependence}` (DEFERRED_CORE — ровно их будущий дом).
- Исполнение/observability (T5): `trading/{bybit_executor, telegram_notifier, trade_journal, performance_monitor, coin_filters, regime_detector, strategy_config}`.
- Данные: `data_exports/unified_data_{cur}.csv` (сырьё; ресемпл в daily в T0.1).

## ❌ НЕ делаем (зафиксировано)
| Пункт | Причина |
|---|---|
| Реанимация ML-предсказателя направления | Мёртв 6 линз (24h+7d, AUC≈0.51) |
| Short через funding-carry / funding farming | Запрещён навсегда (VIP0) |
| Плечо/маржа на старте | Long-only спот дешевле и безопаснее для теста тезиса |
| Строить T4/T5 до прохождения T2/T3 | Та же ошибка, что «пилить рычаги без эджа» |
| Оптимизировать много правил без DSR/PBO | Селекционное смещение = «скилл» сигнала |

## 🎯 Критерий успеха (что значит GO)
OOS **net** (после 0.20% RT) Sharpe **И** Calmar **выше buy-and-hold BTC**, при **DSR ≥ 0.9** над всеми пробами и **PBO < 0.5**, с оборотом в бюджете. Иначе — честный NO-GO (третья стратегия), и вывод: домашними-free-данными на этом таймфрейме after-cost эджа нет → пересмотр (или принять buy-and-hold/DCA как базовую линию).

## ▶️ Текущий рубеж — T3 (T0-T2 пройдены)
Кросс-секционный баскет из 15 (long top-K моментум, ребаланс еженедельно, ENSEMBLE-форма) vs equal-weight-hold и BTC-hold, честный OOS + издержки. Параллельно: sub-period стабильность + adversarial аудит `trend_oos`. **KILL-ГЕЙТ T3:** баскет не бьёт hold после издержек OOS → стоп. Только после T3 — T4 (продакшн через DEFERRED_CORE) → T5 (paper→live).
