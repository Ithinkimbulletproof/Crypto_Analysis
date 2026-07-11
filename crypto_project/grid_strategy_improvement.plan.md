# План улучшения грид-стратегии (рабочая версия)

> Дочерний план к сигнальному (`signal_strategy_gap_analysis_8e5665f2.plan.md`). Грид опирается на инфраструктуру сигналки, но это отдельная стратегия. Источник истины по зависимостям — verified dependency-map (6-агентный прогон 20.06.2026, цитаты file:line). Статус verified-фактов и синергии — в памяти `grid-strategy-improvement.md`.

---

## Фаза 0 — G-CLEAN (done, 2026-07-11)

Аудит переиспользования + чистка dead code перед пивотом сигналка→грид. Доказательная база — census 9 агентов по 71 модулю `trading/`+`ml_models/` (grep call-sites + git log) + ground-truth грид-пути (file:line, не по памяти). Агрессивность чистки: **вариант A (консервативный)** — удалено только provably-dead; directional-код ПАРКОВАН за явной границей (ниже), НЕ удалён.

### 🟢 Ground-truth грид-пути (verified 11.07, не по памяти)
- **Фаза G0 (G0.1–G0.5) УЖЕ РЕАЛИЗОВАНА и оттестирована** — этот план был stale. `GridParams` (инжект, `grid_trading.py:111`), `apply_fee_floor` G0.4 (`grid_trading.py:139`), return-series `GridBacktestResult.bar_returns` G0.2, `grid_tuner.tune_grid` G0.3 (Optuna+`PurgedWalkForwardSplit`+`deflated_sharpe`+**матричный PBO/CSCV** `compute_pbo`, `grid_tuner.py:70`), команда `manage.py tune_grid`, shadow OU/Hurst G0.5 (`grid_trading.py:163`). Тесты `test_grid_{params,shadow,backtest_returns,tuner}` зелёные. **Реальный рубеж — G1**, не G0.
- **HMM-гейт ЖИВ и ЖЁСТКИЙ**: нет артефакта `models/hmm_24h_{cur}.pkl` → `get_hmm_state`=-1 → грид полностью заблокирован (fail-safe, `grid_trading.py:246`). Артефакт пишет `train_models` (`train_all_models`→`save_hmm`).
- Грид читает СЫРОЙ `unified_data_{cur}.csv` (из `live_monitor`/`make_predictions`), `engineer_features` вне грид-пути — подтверждено. OU/Hurst в сыром CSV нет; `_compute_shadow_regime` пересчитывает сам.
- **funding грид НЕ трогает** (spot long-only). `GRID_BLOCK_STRONG_SIGNAL` дважды мёртв в live (дефолт False + `run_grid_cycle` не передаёт `ml_signal`).
- Расхождение с планом: G0.5 wired только `ou`+`complexity`, НЕ `range_vol` (тот идёт в G2.1).

### 🗑 Удалено (provably-dead, 0 боевых call-sites, доказано grep)
- `ml_models/{ensemble_metrics,dynamic_weights,regime_routing}.py` + `tests/test_ensemble_diversity.py` — Phase-3.4 ensemble-diversity блоки, никогда не врезаны (единственный потребитель — их тест).
- dead-импорты `SPOT_MAKER_FEE`/`SPOT_TAKER_FEE` в `grid_trading.py`.
- мёртвые функции: `hyperparams_tuner.optuna_xgb_tune` (+осиротевшие импорты `xgboost`/`train_test_split`/`mean_squared_error`); `tree_models.{train_base_models,predict_base_models,plot_feature_importance}` (+импорты `seaborn`/`matplotlib`/`xgboost`). Старый регрессионный `price_1h/24h`-путь.
- Валидация после каждого батча: `manage.py check` чист, full pytest **1120 зелёных**.

### ♻️ REUSE для грида (KEEP)
- **Грид-путь (прямой импорт):** `bybit_executor`, `strategy_utils` (BB/ATR), `strategy_config`, `hmm_regime`, `ou_features`, `complexity_features`, `walk_forward` (PurgedWF), `deflated_sharpe`, `grid_{trading,backtest,tuner}`.
- **Reusable для грида (пока только в FE, ждут проводки):** `range_vol_features`→G2.1, `deribit_options_features`/DVOL→G5.1, `ofi_features`→G5.2.
- **Живая рыночная/observability-инфра:** `regime_detector`, `trade_journal`, `performance_monitor`, `telegram_notifier`, `coin_filters`, `adversarial_validation`, `seed_stability`.
- **Общая ML-инфра (INFRA):** `feature_engineering`, `feature_registry`, `feature_freeze`, `fractional_diff`, `mtf_features`, `nonstationary_features`, `train_models`, `tree_models`, `hyperparams_tuner`, `alpha_decay_monitor`, `oof_returns`.
- ⚠️ **Осиротевшие, но грид-релевантные (Phase 1.5, 0 боевых врезок):** `slippage_model`, `slippage_adapter`, `execution_cost` — realistic slippage/P&L; `backtest.py` их не зовёт. Держим для грид-бэктеста; если врезки не будет — отдельно на удаление.

### ⏸️ DEFERRED_CORE — НЕ dead, будущая грид-работа (Фаза G4) → KEEP
`circuit_breaker`(+`_inputs`)→G4.2; `correlation_regime`→G4.3 BTC-хедж; `hrp_allocation`→G4.4; `drawdown_control`/`tail_dependence`→портфельный риск; `execution_tca`/`vpin`→execution/maker-taker; `spoof_detector`/`pump_dump_filter`→adversarial-гейт грида. Все за `ENABLE_*=False`, 0 боевых врезок.

### 🚧 DIRECTIONAL — ПАРКОВАНО за границей (НЕ для грида, НЕ удалять без отдельного решения владельца)
Направленный single-name ML закрыт (6 линз, память `no-edge-mechanism-research-2026-07-10`). Код инертен (`SIGNAL_ENABLED_LIVE=False`). Сохранён под опцию multi-day / cross-sectional trend-following редизайна (сильнейшая НЕпроверенная after-cost база; переиспользует harness + exit/sizing). В грид-работе НЕ трогать:
- **Живой directional-движок** (wired в `live_monitor`/`make_predictions` — общий хост с гридом, высокий blast-radius): `predictions`, `auto_retrain`, `signal_quality_gate`, `confidence_calibrator`, `adaptive_controller`, `adaptive_sl_tp`, `advanced_stacking`, `lstm_model`.
- **Автономные never-wired ядра (0 боевых call-sites):** `meta_labeler`, `chandelier_trailing`, `intelligent_stops`, `position_sizing`, `exit_policy`, `horizon_consensus`, `funding_adjuster`, `funding_timer`, `bar_sampling_ab`.
- **Directional FE-фичи (удаление трогает freeze):** `wavelet_features`, `signature_features`, `onchain_valuation_features`, `coinbase_premium_features`, `miner_features`, `perp_basis_features`.

### ▶️ Следующий рубеж — Фаза G1 (G0 done)
Валидировать выход `manage.py tune_grid` (DSR/PBO по OOS) → применить augment-гейт (`ENABLE_GRID_REGIME_GATE`) по подобранным порогам OU half-life/Hurst. Требует обученного HMM-артефакта (`manage.py train_models`).

---

## ⚠️ Наследуемые ограничения (как в сигнальном плане)
- Только бесплатные источники; non-24/7 домашний ПК (look-ahead-safe + chunk-aware фичи); Bybit **VIP 0** → funding farming запрещён навсегда; нет сервера до прибыльного live.
- Грид учится/бэктестится на истории; live включается только в paper-фазе (6.0). `GRID_ENABLED_LIVE` сейчас управляется env.
- **Дом-стиль:** новый код за `ENABLE_*`-флагом, registry+тесты для фич, методология верификации общая с сигналкой (`crypto-signal-house-style`).

## 🔗 Зависимости грида от моделей (verified)
| Зависимость | Грид зависит? | Что значит |
|---|---|---|
| Перебор гиперов (`bulk_tune_all`) | **Нет**, кроме ML kill-switch | Грид НЕ заблокирован июльским перебором |
| HMM-модель режима (`models/hmm_24h_{пара}.pkl`) | **Да** (вход требует `hmm_state==0`) | Отдельный лёгкий артефакт, обучается `train_models` (НЕ перебором). Нет файла → блок новых сеток (fail-safe) |
| Созревание live-данных (DVOL/OFI/cb-premium) | Только skew по микроструктуре | Тот же коридор 17.07–01.08 |

**Поправка (verified):** грид читает СЫРОЙ `unified_data_{cur}.csv` (без `engineer_features`) ⇒ OU/Hurst/range-vol колонок там НЕТ. Нужна проводка: звать `add_*_features` на df грида после read_csv (вне `engineer_features`, иначе бамп freeze). Функции детерминированы (numpy/pandas), backfillable.

**Freeze-safety:** freeze лочит множество колонок `engineer_features`. Грид-код в `trading/` производит order-state/PnL, не колонки ⇒ работа freeze-safe, пока новые грид-сигналы НЕ попадают в `engineer_features`.

---

## ✅ Решения владельца (21.06.2026)
- **D1. Инструмент: только спот, long-only.** Хедж НЕ на гриде. Защита от краха — портфельный BTC-хедж в risk-off (Фаза 4.4 сигналки), общий для сигналки+грида. Обоснование: сигналка уже несёт направленный риск; funding-хедж бессмыслен при VIP0 (платим без компенсации); грид ценен «без ликвидаций»; даунтренд гасим режим-гейтом, а не хеджем.
- **D2. Режим-гейт: shadow → augment.** Сначала считаем/логируем OU half-life + Hurst (поведение не меняем); харнесс по purged-WF + Deflated Sharpe выбирает baseline/augment/replace; дефолт = augment за флагом, пороги ПОДОБРАНЫ харнессом. Replace отклонён (Hurst на 128 барах шумный; ADX выкидывать вслепую нельзя).
- **D3. Тюнинг грида — ОТДЕЛЬНЫЙ model-independent Optuna-стади** (цель Calmar/Sharpe/maxDD), не вшивать в общий перебор.
- **D4. Порядок:** пишем план + параллельно безопасный model-independent код, НЕ мешая сигналке (только `trading/` + новый модуль харнесса; `engineer_features`/сигнальный пайплайн не трогаем).

---

## Фазы

### Фаза G0 — Фундамент / prep (model-independent) — ✅ РЕАЛИЗОВАНА (verified 11.07 в Фазе 0 G-CLEAN; тесты зелёные)
Ничего из этого не трогает сигналку, freeze и обученные модели. Всё G0.1–G0.5 в коде (`grid_trading.py`/`grid_backtest.py`/`grid_tuner.py` + `manage.py tune_grid`), кроме одной поправки: G0.5 shadow wired `ou`+`complexity`, но НЕ `range_vol` (перенесён в G2.1).
- **G0.1 Param-override.** `compute_grid_params` / `simulate_grid_on_history` принимают инжектируемый dict параметров (сейчас читают глобалы `grid_trading.py:50-82`). Ввести `GridParams` (dataclass/dict) — единая точка для тюнера. Дефолты = текущие константы (поведение не меняется).
- **G0.2 Return-series из сима.** `simulate_grid_on_history` отдаёт периодический ряд equity/доходностей (для Sharpe/DSR), а не только агрегатный PnL+трейды.
- **G0.3 Тюнинг-харнесс (новый модуль/команда).** Optuna над `GridParams`; фолды `PurgedWalkForwardSplit`; цель OOS Calmar/Sharpe; гейт Deflated Sharpe (`deflated_sharpe.py`); PBO/CSCV (`compute_cscv_probability` с custom `metric_fn`). ML-фильтр выключен (`signal_pairs=None`) — чистая независимость от моделей. Тесты на синтетике.
- **G0.4 Fee-floor guard.** Жёсткая проверка `step% ≥ round-trip-fee + buffer` (спот ≈0.20%); под-floor уровни не ставятся. Чистая логика, быстрый выигрыш.
- **G0.5 Проводка режим-фич + SHADOW.** Звать `add_ou_features`/`add_complexity_features`/`add_range_vol_features` на df грида после read_csv (вне `engineer_features`). Считать `ou_half_life`/`ou_is_mean_reverting`/`hurst_rs`/`hurst_regime`; ЛОГИРОВАТЬ, что решил бы augment-гейт; поведение НЕ менять. NB: окно Hurst=128 — нижняя граница надёжности (рассмотреть Anis-Lloyd / опираться на `hurst_regime`, а не сырое значение). Тесты look-ahead/chunk переиспользовать.

### Фаза G1 — Умный режим-гейт (augment) — после валидации G0.3 + обученного HMM ⬅️ текущий рубеж
- **G1.1** Augment `compute_grid_params`: OU half-life ∈ [подобранный коридор] + Hurst < [подобранный порог] как ДОП. условие, за `ENABLE_GRID_REGIME_GATE`. Пороги — из харнесса.
- **G1.2** A/B харнессом (baseline vs augment vs replace), DSR-гейт. ADX оставить/выкинуть по результату.

### Фаза G2 — Адаптивный шаг и сайзинг на лучшей воле
- **G2.1** Шаг сетки от range-vol (GK/RS) вместо сырого ATR: `clamp(vol%×k, fee_floor, max)` + update-threshold против дёрганья. `k` тюнится.
- **G2.2** Inventory-skew сайзинг (Hummingbot): двигать размеры buy/sell к целевому соотношению инвентаря → меньше мешков.
- **G2.3** Unstuck вместо жёсткого 24ч-дампа (passivbot, без мартингейла): мягкая расшивка, привязка к OU half-life/режиму, приоритет наименьшего entry-gap.

### Фаза G3 — ML kill-switch (ждёт обученного ансамбля, после июльского перебора)
- **G3.1** Завести в `run_grid_cycle` получение per-coin `signal/signal_strength` (`make_predictions`) и передачу в `compute_grid_params`; флип `GRID_BLOCK_STRONG_SIGNAL` за флагом; при сильном направленном сигнале — пауза/не открывать новые сетки. Сначала backtest-валидация, live — только в paper (6.0).

### Фаза G4 — Портфельный риск (вплетается в Фазу 4 сигналки)
- **G4.1** `wallet_exposure_limit` на монету + общий cap грида.
- **G4.2** Общий circuit-breaker (Фаза 4.1) закрывает ВСЕ гриды в коррелированном крахе.
- **G4.3** Портфельный **BTC-хедж в risk-off** (Фаза 4.4) — дом для «защиты от краха» из D1, общий для сигналки+грида.
- **G4.4** Распределение бюджета грида по парам через Kelly/vol-target/HRP (Фазы 4.3/4.4).

### Фаза G5 — Апгрейды на созревших данных (коридор 17.07–01.08+)
- **G5.1** DVOL/VRP-всплеск → пауза/расширение диапазона (BTC/ETH).
- **G5.2** OFI/walls-якоря уровней + skew; Coinbase-premium как directional bias.

### Фаза G6 — Мониторинг (переиспользует Фазу 3.7)
- Деградация edge грида: IC/PSI по режим-фичам, alpha-decay монитор.

---

## Методология верификации (как в сигналке)
ablation/A-B через харнесс → purged WF + CSCV/PBO + **Deflated Sharpe** → paper (6.0) champion-challenger (divergence <20%) → live постепенно с kill-switch. Каждая добавка за `ENABLE_*`-флагом; для фич — тесты no-op/schema/look-ahead/chunk.

## ❌ Отклонено (зафиксировано, не предлагать)
| Пункт | Причина |
|---|---|
| Мартингейл / ddown-удвоение (ядро passivbot) | Сносит депозит в трендах |
| Дельта-нейтраль через funding-хедж | Запрещённый carry при VIP0 |
| Per-grid перп-хедж | Дублирует риск сигналки; крах-защита → портфель (Фаза 4.4) |
| LSTM «предскажи все параметры грида» | Невалидированный концепт; путь = тюнинг+режим-фичи |
| Replace ADX на голый Hurst | Hurst на 128 барах шумный; решает харнесс |

## 🚀 Что можно начать НЕМЕДЛЕННО (не мешая сигналке)
Вся Фаза G0 (G0.1–G0.5): только `trading/` + новый модуль харнесса. Не трогает `engineer_features`, freeze, обученные модели, сигнальный пайплайн.
