---
name: Signal Strategy Gap Analysis
overview: "Компактная рабочая версия плана сигнальной стратегии (крипто ML, Python/Django, Windows). Полная исходная детализация всех фаз — в архиве signal_strategy_gap_analysis_8e5665f2.ARCHIVE-2026-06-17.full.md (не грузить без нужды). Фазы 0-6 в порядке реализации. [DEV MODE] CRYPTOPAIRS=15 (коллекторы копят по всем для готовой истории на prod; было 21, лишние убраны 06.07); SIGNAL_PAIRS=5 (BTC/ETH/BNB/SOL/XRP — обучение/live/перебор; расширено с 3 → 06.07.2026). Grid/Signal live выключены (GRID_ENABLED_LIVE=0, SIGNAL_ENABLED_LIVE=0) до paper trading (Фаза 6.0). Текущий рубеж: подготовка к Фазе 3.6 (Feature Freeze + bulk hyperparameter tune) — код готов, полный перебор ~17 июля 2026 (ждём созревания live-фич)."
todos:
  - id: extra-data-collection
    content: "Фаза 0: расширение коллекторов (raw trades/dollar bars, on-chain free-tier, funding-precise Bybit+Binance+OKX, orderbook L2, walls, sentiment, news, cross-asset, google-trends). ✅ DONE. H(borrow)/J(whale) → ❌ (02.07.2026: тонкий/шумный сигнал при 3 парах, см. «Неподходящие»)."
    status: completed
  - id: data-quality-pipeline
    content: "Фаза 1.0: Data Quality Pipeline (gap/outlier/timestamp/cross-exchange/wash-volume). ✅ DONE — DataQualityEvent + preprocess/data_quality.py + check_data_quality + gates; tests test_data_quality(30)."
    status: completed
  - id: django-models
    content: "Фаза 1.1: модели ModelVersion/WalkForwardResult/RetrainEvent (mig 0013) + commands (list_model_versions/show_retrain_history/import_wf_reports). ✅ DONE; tests test_model_registry(21)."
    status: completed
  - id: stacking-leakage
    content: "Фаза 1.2: nested temporal CV для stacking (3-level split purge+embargo). ✅ DONE — train_models + advanced_stacking + walk_forward; tests test_stacking_leakage(9)."
    status: completed
  - id: walk-forward
    content: "Фаза 1.3: Walk-Forward (PurgedWalkForwardSplit + CSCV + ValidationGate + auto-retrain/rollback). ✅ DONE; tests test_walk_forward_logic(23)."
    status: completed
  - id: backtest-live-parity
    content: "Фаза 1.4: backtest/live parity — engineer_features в precompute_signals_bulk + verify_backtest_live_parity. ✅ DONE; tests(10)."
    status: completed
  - id: realistic-slippage-model
    content: "Фаза 1.5: realistic slippage/execution cost (Talos) — slippage_model/execution_cost/slippage_adapter, флаги opt-in. ✅ DONE; tests test_execution_cost_model(49)."
    status: completed
  - id: feature-integration
    content: "Фаза 2.1: интеграция всех источников в unified_dataframe — dataset_stitching (chunk-aware) + data_aggregator_integration (7 pull-функций) + add_integrated_features. ✅ DONE; tests(56)."
    status: completed
  - id: onchain-features
    content: "Фаза 2.1e: on-chain фичи (netflow/MVRV/NUPL/addresses/stablecoin/accumulation) — create_onchain_features. ✅ DONE; tests(22)."
    status: completed
  - id: liquidation-features
    content: "Фаза 2.1a: liquidation фичи (cascade/squeeze/whale) — create_liquidation_features. ✅ DONE; tests(22)."
    status: completed
  - id: orderbook-features
    content: "Фаза 2.1b: orderbook microstructure (spread/imbalance/microprice/walls/pressure) — create_orderbook_features. ✅ DONE; tests(22)."
    status: completed
  - id: cross-asset-features
    content: "Фаза 2.1c: cross-asset (dominance/seasons/VIX/corr-breakaway/regime) — create_cross_asset_features. ✅ DONE; tests(26)."
    status: completed
  - id: sentiment-features
    content: "Фаза 2.1d: multi-source sentiment (per-source z/aggregate/news-volume/divergence/regime) — create_sentiment_features. ✅ DONE; tests(22)."
    status: completed
  - id: funding-strategy
    content: "Фаза 2.2: funding-as-signal + cost (НЕ farming). ✅ DONE — create_funding_features + funding_adjuster (VIP0 penalty_only, carry-boost за флагом); tests(64)."
    status: completed
  - id: funding-cycle-alignment
    content: "Фаза 2.3: funding avoidance-only + no-farming lockout — funding_timer. ✅ DONE; tests(40). Live-врезка в live_monitor → Фаза 6.0."
    status: completed
  - id: fractional-diff-bars
    content: "Фаза 3.0: fractional diff (fracdiff) + dollar/volume/CUSUM bars (alternative_bars A/B). ✅ DONE."
    status: completed
  - id: real-mtf
    content: "Фаза 3.1: real MTF (true 4h/1d OHLC via ccxt + consensus) — mtf_features. ✅ DONE."
    status: completed
  - id: multi-horizon
    content: "Фаза 3.2: multi-horizon 4h/24h/7d + cross-horizon consensus (horizon_consensus). ✅ DONE."
    status: completed
  - id: finbert-nlp
    content: "Фаза 3.3: FinBERT NLP per-asset sentiment (analyze_news_finbert). ✅ DONE."
    status: completed
  - id: ensemble-diversity
    content: "Фаза 3.4: ensemble diversity — LogReg + LSTM (BiLSTM+attention) + temperature calibration + HMM regime routing (regime_routing/hmm_regime/dynamic_weights). ✅ DONE."
    status: completed
  - id: meta-labeling
    content: "Фаза 3.5: meta-labeling (triple-barrier + secondary) — meta_labeler.py. ✅ DONE (модуль+тесты). NB: ещё НЕ интегрирован в train_all_models — врезка + тюн secondary → Фаза 6.0."
    status: completed
  - id: feature-coverage-audit
    content: "Фаза 3.5.1: feature coverage audit — feature_registry.py + audit_feature_coverage. ✅ DONE (на 17.06: 128 mandatory в 16 блоках)."
    status: completed
  - id: math-wavelet-features
    content: "Фаза 3.5.2: causal wavelet multi-resolution — wavelet_features.py (PyWavelets). ✅ DONE; tests(14)."
    status: completed
  - id: math-signature-features
    content: "Фаза 3.5.3: depth-2 path signatures (Lévy area) — signature_features.py (numpy). ✅ DONE; tests(14)."
    status: completed
  - id: math-ou-features
    content: "Фаза 3.5.4: Ornstein-Uhlenbeck mean-reversion/half-life — ou_features.py. ✅ DONE; tests(11)."
    status: completed
  - id: feature-freeze-and-tuning
    content: "Фаза 3.6: 🚪 FEATURE FREEZE + 🎯 single-pass bulk Optuna. КОД ГОТОВ (см. body «Активные фазы → 3.6»). Freeze=2026.06.17 (410 фич), pre-gates зелёные, bulk_tuner поддерживает xgb/lgb/catboost/logreg/lstm × горизонты. ЗАПУСК полного перебора ~17 июля (после ~30д накопления live-фич); warm-up можно сейчас."
    status: pending
  - id: shap-monitoring
    content: "Фаза 3.7: Alpha Decay & Drift — SHAP baseline + IC 30d + PSI(>0.2 warn/>0.4 alarm) + PELT change-point. ПОСЛЕ freeze (baseline с tuned-моделей). Сюда же D4a MDA/clustered importance."
    status: pending
  - id: anti-cascade
    content: "Фаза 4.1: multi-layer circuit breaker (6 layers: daily P&L / drawdown / consec-loss / vol-spike / cascade / API-health). + shutdown-hook для non-24/7 (см. body «Ограничения»)."
    status: pending
  - id: dynamic-trailing
    content: "Фаза 4.2: ATR Chandelier trailing + regime-adaptive lock + partial TP + per-asset calibration."
    status: pending
  - id: intelligent-stop-placement
    content: "Фаза 4.2b: intelligent stops — mental stops (бот закрывает сам), ±10% ATR jitter, logical placement (под structure), SL-avoidance на liq-кластерах."
    status: pending
  - id: kelly-sizing
    content: "Фаза 4.3: adaptive half-Kelly sizing + vol/conf/DD scaling + correlation adjustment. Сюда E1 vol-targeting (size ∝ 1/forecast-vol)."
    status: pending
  - id: portfolio-layer-hrp
    content: "Фаза 4.4: HRP allocation + dynamic correlation regime + BTC-hedge в risk-off + Clayton/Student-t COPULA tail-dependence. Сюда E2 CVaR/CDaR drawdown-control."
    status: pending
  - id: exit-policy-rl
    content: "Фаза 4.5: separate exit policy (PPO) поверх Chandelier safety-net — actions hold/tighten/partial/full close."
    status: pending
  - id: execution-layer
    content: "Фаза 5.1: execution — maker-taker (post-only), TWAP/VWAP slicing, post-trade TCA, VPIN. Сюда E4 markout/adverse-selection. ДО paper trading."
    status: pending
  - id: adversarial-detection
    content: "Фаза 5.2: adversarial detection — spoofing (walls<10с), pump-dump (vol spike>10x low-cap), Telegram kill-switch (/pause /close_all /resume). ДО paper trading."
    status: pending
  - id: paper-trading
    content: "Фаза 6.0: paper trading (Bybit Testnet 4-8 нед). divergence paper-vs-backtest >20% = не идём в live. Сюда: врезка meta-labeling + funding-avoidance в live_monitor; тюн Meta-secondary; оживить MULTI_HORIZON_ENABLED + consensus (backtest twin precompute_signals_bulk ОБЯЗАТЕЛЕН для паритета) — A/B vs single-24h champion (PF/Calmar/maxDD), 7d demote-to-bias если не проходит DSR/CSCV; per-horizon staleness budget для non-24/7."
    status: pending
  - id: model-ab-testing
    content: "Фаза 6.1: champion-challenger deployment — shadow mode + auto-promote/rollback + performance gate. Финальный gate перед live."
    status: pending
  - id: addendum-2026-06-16-research
    content: "[16.06.2026] Research-дополнение: добавлены фичи/источники Группы A/B/C (см. body «Дополнение 16.06»). A2 Binance L/S — отклонён (регион). Все новые фичи: look-ahead-safe + chunk-aware + ENABLE_-флаг + registry + тесты."
    status: completed
  - id: addendum-a-collectors
    content: "Группа A (live-only, не бэкфиллится): ✅ A1 OFI (ofi_features + OrderbookSnapshot best-size mig 0016, tests 9); ✅ A3 Coinbase premium (collector mig 0014, 18 пар, tests 10); ✅ A4 Deribit DVOL/skew/VRP (collector mig 0015, BTC/ETH, tests 20). Коллекторы в _launcher.py, копят с 17.06."
    status: completed
  - id: addendum-b-features
    content: "Группа B (фичи из готовых данных): ✅ B1 range-vol GK/RS/Parkinson (range_vol_features, tests 8); ✅ B2 perp-basis/funding-dispersion (perp_basis_features + get_funding_precise_df, tests 10); ✅ B3 SSR/NVT (onchain_valuation_features, tests 8); ✅ B4 Hurst/Higuchi/perm-entropy (complexity_features, tests 9)."
    status: completed
  - id: addendum-c-miner
    content: "Группа C: ✅ C1 miner/Hash-Ribbons (miner collector mig 0017 + miner_features, mempool.space, бэкфилл 3г, tests 8). C2 DVOL — в A4."
    status: completed
  - id: addendum-d-methodology
    content: "Группа D (методология): ✅ D2 Deflated Sharpe (deflated_sharpe.py, tests 12) — врезка в ValidationGate + grid_tuner + OOF-ретрейн СДЕЛАНА (04.07.2026). PENDING: D1 AFML uniqueness-weights (желательно до bulk-tune), D3 conformal (за флагом), D4a MDA importance (→3.7). ОТКЛОНЕНЫ: CPCV, quantile-голова, trend-scan (низкий ROI)."
    status: pending
  - id: addendum-e-risk-exec
    content: "Группа E (риск/исполнение, фазы 4-6): E1 vol-targeting sizing (→4.3), E2 CVaR/CDaR (→4.4), E4 markout/adverse-selection (→5.1). E3 Almgren-Chriss — отклонён (малый размер VIP0)."
    status: pending
  - id: addendum-2026-06-17-bulktune-readiness
    content: "[17.06.2026] Подготовка к 3.6 + scope (Вариант А). См. body «Дополнение 17.06». Исправлены 3 блокера перебора (param_grids KeyError; устаревший кэш → дефолт=полный перебор, --force-retune deprecated; merge_asof sort в build_unified_dataframe) + DVOL backfill 3г. Scope: добавлены Optuna LogReg (tests 4) + LSTM (tests 5); meta-secondary → 6.0. CSV пересозданы (308 кол.), pytest 807."
    status: pending
isProject: false
---

# Сигнальная стратегия — компактный план (рабочая версия)

> **Полная исходная детализация всех фаз (как реализовано, источники, длинные обоснования) — в архиве `signal_strategy_gap_analysis_8e5665f2.ARCHIVE-2026-06-17.full.md`.** Здесь — суть без дублирования: операционные ограничения, статус (в `todos` выше), детали ПРЕДСТОЯЩИХ фаз, отклонённое, готовность к 3.6, ключевые принципы.

---

## ⚠️ Операционные ограничения (читать ПЕРВЫМ)

### 🖥️ Окружение: НЕ 24/7 (домашний ПК, не сервер)
ПК работает ~9:00 → 22:00–23:00 local, иногда выключается днём. **Хостинга нет и не будет, пока система не приносит деньги** — переезд на сервер только ПОСЛЕ paper trading (6.0) и положительного live.

Учтено: дыры штатны — `DataQualityValidator` ловит stale/gaps; «сшивание» датасета (chunk_id, forward-fill макро/sentiment, reset rolling-окон на gap); `live_monitor` не выдаёт сигнал при данных > `MAX_DATA_STALE_MINUTES` (30 мин). Backfill-able источники (CoinGecko/DefiLlama/FarSide/funding history/DVOL/miner) догоняются разово.

**НЕ закрыто — добавить в Фазы 4/6 ДО live:**
1. Открытая позиция при выключении ПК: SL/TP стоят на бирже (ок), но trailing-SL/opposite-close/circuit-breaker не сработают. → shutdown-hook (зафиксировать trail как hard-SL), «cutoff time» (не открывать позиции позже N часов до выключения), восстановление trailing-state из `TradeRecord` при старте. (Фаза 4.1/4.2)
2. Funding avoidance при выключенном ПК: если ПК выкл — сделок нет, платить не с чего. Принято как есть.
3. Paper trading при non-24/7: 4-8 нед календарных = ~60% часов мониторинга. Если за окно качество не деградирует — ок.

### 🚫 Чего НЕ предлагать (зафиксировано навсегда на этой фазе)
- AWS/VPS/Hetzner/«подними на сервере» — не сейчас (только после прибыльного live).
- «Включи ПК 24/7» — нет.
- Платные источники (Glassnode/Coinglass/CryptoQuant/Kaiko/Nansen Pro) — **только free-tier**.
- Funding farming / carry trade — **запрещён навсегда** при Bybit VIP 0 (round-trip ~0.075%). Возврат только при VIP 3+ / native maker rebate.
- Transfer Entropy cross-asset — отклонён (слабый сигнал после FDR, редундантно).

### 🛠 Windows venv: «x2 python-процессов» — норма
`.venv\Scripts\python.exe` — тонкий stub-launcher, форкает реальный интерпретатор → каждый коллектор виден в 2 физ. процессах (+ watchdog/manage.py). Считать коллекторы по `manage.py (collect_*|live_monitor)` в CommandLine (ожидается ~17 уникальных). Реальный дубль-алёрт — только если одно имя команды ≥2 в Task Scheduler.

### Hardware
RTX 5060 Ti 16GB (LSTM/FinBERT, лимит ~50% VRAM) · i5-14600KF 14 ядер (trees n_jobs=8) · 32GB RAM. Walk-Forward ~30-60 мин; live inference CPU 2-5%.

### Dev-окружение
venv: `C:\Program Files\PyProjects\Crypto_Analysis\.venv` (РОДИТЕЛЬСКАЯ папка). Тесты: `"<.venv>/Scripts/python.exe" -m pytest`. `pytest.ini` → settings_test. Команды запускать ИЗ корня `crypto_project`.

### 📌 При старте новой сессии
1. Прочитать этот блок ограничений + `todos` (статус фаз).
2. Текущий рубеж — Фаза 3.6 (см. ниже); полный перебор ~17 июля.
3. НЕ предлагать решений из «🚫 Чего НЕ предлагать».
4. Не пугаться x2 python-процессов.
5. Полная история фаз — в архиве (грузить только если нужна деталь реализации).

---

## 🎯 Активные / предстоящие фазы (детали — только для НЕ сделанного)

### Фаза 3.6 — Feature Freeze + Single-Pass Bulk Optuna  ⬅️ ТЕКУЩИЙ РУБЕЖ
**Идея:** до 3.6 фичи/модели добавляются с default params; затем ОДИН большой Optuna-прогон на финальном feature set; дальше авто-ретрейны = refit с cached params (`force_retune=False`).

**Состояние (17.06.2026) — КОД ГОТОВ:**
- GATE1 `audit_feature_coverage --strict` = OK (128 mandatory в 16 блоках).
- GATE2 Feature Freeze = **2026.06.17**, snapshot `hyperparams/features_snapshot_2026.06.17.json` (410 фич). Оба gate enforced в `bulk_tune_all` (abort при провале).
- `bulk_tune_all` поддерживает `--pairs/--models/--horizons/--trials/--warmup/--shallow/--use-cache`; база без флагов = полный перебор (кэш игнорируется), `--force-retune` — Deprecated (= дефолту); Optuna SQLite-storage (резюм после выключения ПК); UTF-8.
- Модели в Optuna: **xgb, lgb, catboost, logreg, lstm** (logreg+lstm добавлены 17.06). Meta-secondary → 6.0 (ещё не в train_all_models). Stacking-meta авто-выбирается в advanced_stacking.
- Scope dev: 5 моделей × 3 горизонта × 5 пар (SIGNAL_PAIRS BTC/ETH/BNB/SOL/XRP, расширено с 3 → 06.07.2026) = **75 studies**.

**КОГДА запускать полный перебор:** **~17 июля** (≈30д после старта live-коллекторов 17.06; минимум 14д ~1 июля, идеал 45д ~1 авг). Причина: ~20 новых live-only колонок (cb_premium/skew/OI/ofi_best/mempool) ещё пустые → сейчас инертный шум; их z-score/streak осмысленны после заполнения окон (≥7д). Warm-up можно гонять уже сейчас.

**Команды (из корня `crypto_project`):**
```
# Разово перед длинным прогоном: остановить лаунчер → переименовать logs/crypto_analysis.log (лочится) → запустить лаунчер.
# ПРОГРЕВ (валидация пайплайна, сейчас):
manage.py bulk_tune_all --warmup                  # база = полный перебор (кэш игнорируется)
# ПОЛНЫЙ перебор (~17 июля):
manage.py prepare_data                            # пересоздать CSV из живой БД (как management-команду, НЕ stdin!)
manage.py audit_feature_coverage --strict         # GATE1 → OK
manage.py bulk_tune_all --models xgb,lgb,catboost,logreg,lstm --horizons 4h,24h,7d
# РЕЗЮМ после выключения ПК: та же команда из той же папки (Optuna докрутит остаток). НЕ бампать FEATURE_FREEZE_VERSION посреди перебора.
```

### Фаза 3.7 — Alpha Decay & Drift (ПОСЛЕ freeze)
SHAP baseline (с финальных tuned-моделей) + IC 30d + PSI (>0.2 warn / >0.4 alarm) per feature + PELT change-point на IC. SHAP = structural drift, IC = performance drift. **+ D4a:** MDA / clustered feature importance под purged CV (для верификации вклада новых фич, не коллинеарности). Модуль `ml_models/alpha_decay_monitor.py`.
- **[3.7 прогресс — 06.07.2026, параллельно ре-тюну]**
  - ✅ **compute-слой** `ml_models/alpha_decay_monitor.py` (IC / PSI / PELT / MDA + `shap_drift` + `AlphaDecayMonitor`/`ShapDriftDetector`), пороги из плана, прошёл adversarial-ревью.
  - ✅ **`DriftEvent`** (models.py + миграция **0019** применена) + **команда `check_alpha_decay`** (PSI из `unified_data_*.csv` + IC из `prediction_attempts.csv` + PELT change-points → отчёт / `--persist`).
  - ✅ Тесты: `test_alpha_decay_monitor`(28) + `test_check_alpha_decay`(5). `ruptures` в requirements.
  - ⏳ **НЕ СДЕЛАНО / чего ждём:**
    - **SHAP/MDA baseline** (`compute_shap_report`, `shap` ленивый + поставить пакет) — ждёт финальные tuned `.pkl` (train_models ПОСЛЕ ре-тюна).
    - **Осмысленный IC** — ждёт наполнения `predictions/prediction_attempts.csv` (сейчас файла нет → команда IC skip'ает); генерится live/paper или `rebuild_prediction_attempts`.
    - **PSI по live-only фичам** — ждёт созревания: фичи с 17.06 (<30д) дают спурьёзно высокий PSI (absent→present); mature/backfilled фичи считаются уже сейчас корректно. Реальный baseline — train-окно post-tune.
    - **Врезка в live_monitor** (drift-check ~6ч, Telegram-alert, halt при IC<stop 48ч, PELT→early-retrain) — Фаза 6.0 (нужен чемпион + live-история).
    - **MDA: кластерная (D4a) + врезка** — плейн per-feature `permutation_importance_mda` готова; НЕ сделаны (a) **clustered feature importance** (кластеризация коллинеарных фич + перестановка кластерами — ради чего D4a «вклад, не коллинеарность»; плейн-MDA страдает substitution-эффектом), (b) врезка в `check_alpha_decay` (полезнее с финальной моделью + purged-splits из walk_forward).
    - **PSI training-baseline snapshot** — команда аппроксимирует baseline time-window split'ом по `unified_data`; строгий PSI-vs-training-population требует СНИМКА распределения обучающих фич (снять при тренировке, в паре со SHAP-baseline, post-tune).
  - См. memory `phase-3.7-alpha-decay-progress`.
- **[Дедуп raw+scaled — ✅ ИСПРАВЛЕН 06.07.2026, ДО перебора]** Владелец остановил идущий фулл-перебор и попросил починить перед чистым ре-тюном. Интент = **raw-only** (logreg/lstm скейлят вход сами — Pipeline+StandardScaler / `_lstm_fold_loss`; деревья масштаб-инвариантны → scaled-дубли не нужны никому). Сделано: `data_aggregator.py` `df_train_std = df_train` (убран concat); удалён мёртвый `_1`-компенсатор в `DataTransformer.transform`; `FEATURE_FREEZE_VERSION` 2026.06.17→2026.07.06 (freeze-хэш ТОТ ЖЕ — схема engineer_features не менялась, bump только ради сегрегации Optuna-студий). Регресс-тест `test_preprocessing_dedup.py`, полный pytest 917, GATE1/GATE2 зелёные. **Операционно у владельца перед ре-тюном:** `prepare_data` (CSV 492→~250, dup уйдёт) → `bulk_tune_all` (новые v2026.07.06 студии). Из 3.7 задача снята.

### Фаза 4 — Trading logic (независимо от ML)
- **4.1 Circuit breaker** — 6 layers (daily P&L / drawdown / consec-loss / vol-spike / cascade / API-health) + **shutdown-hook для non-24/7** (см. Ограничения п.1).
  - **[4.1-core ✅ 06.07.2026]** `trading/circuit_breaker.py` — чистый 6-слойный evaluator (`CircuitBreaker.evaluate(CircuitBreakerInputs)→CircuitBreakerVerdict`), градуированные действия ALLOW<REDUCE_SIZE<BLOCK_NEW<CLOSE_ALL (итог = max по слоям; CLOSE_ALL только drawdown-hard/cascade-critical). Флаг `ENABLE_CIRCUIT_BREAKER` (strategy_config, OFF). Тесты `test_circuit_breaker`(13). Переиспользует данные: `trade_journal.get_rolling/period_stats` (P&L/DD/consec), `regime_detector._volatility_shift_test` (vol_ratio), `liq_cascade_risk_score` (cascade), `_is_data_fresh_enough` (data_health).
  - **[адаптер входов ✅ 06.07.2026]** `trading/circuit_breaker_inputs.py` — `gather_inputs(currency, cascade_risk=None)→CircuitBreakerInputs`: daily_pnl (сумма pnl_percent за UTC-день), drawdown+streak (`get_rolling_stats`), vol_ratio (ATR24h/72h из MarketData), data_stale (last MarketData). cascade_risk — **passthrough** (liq_cascade_risk_score считается inline в engineer_features, standalone не достаётся → передаёт live-путь). Единицы daily/DD — СТРАТЕГИЙНЫЙ pnl_percent, не account-equity (для equity нужен баланс биржи — live). Тесты `test_circuit_breaker_inputs`(9). Пороги приняты владельцем 06.07.
  - ⏳ **НЕ СДЕЛАНО / чего ждём:** (a) **врезка в live_monitor** (гейт перед открытием + force-close по CLOSE_ALL) + `CircuitBreakerEvent`-персист + **cooldown/recovery**; (b) **shutdown-hook non-24/7** (trailing→hard-SL, cutoff-time, восстановление trailing-state при старте); (c) account-equity вместо strategy-pnl (баланс биржи, live); (d) cascade — прокинуть liq_cascade_risk_score из live-фич; (e) **API-health слой = только data-staleness** (свежесть баров); богатый API-health (error-rate/latency биржи, 429/503/timeout из `bybit_executor`) НЕ реализован. Пороги/маппинг ПРИНЯТЫ владельцем 06.07 (валидировать на paper). Врезка — за `ENABLE_CIRCUIT_BREAKER`, до paper (6.0). NB: грид держит `grid_positions.json` — CLOSE_ALL не должен осиротить грид-ордера.
- **4.2 Dynamic trailing** — ATR Chandelier + regime-adaptive lock + partial TP + per-asset calibration.
  - **[4.2-core ✅ 06.07.2026]** `trading/chandelier_trailing.py` — чистый evaluator: `chandelier_stop` (extreme−k·ATR), `regime_adjusted_k` (тренд 3.0 / боковик 2.0 / vol 2.5 — «lock-ratio по режиму»), `ChandelierState` + look-ahead-safe `update_trailing` (ратчет только в плюс; stop_hit по ТЕКУЩЕМУ стопу ДО ратчета), `partial_tp_fraction` (ATR-уровни: +1.5→25%, +3.0→+25%). Флаг `ENABLE_CHANDELIER_TRAILING` (OFF). Тесты `test_chandelier_trailing`(16). Отдельно от существующего profit-lock `strategy_utils.trailing_sl` (не тронут).
  - ⏳ **НЕ СДЕЛАНО:** сбор входов (ATR/режим/extreme позиции → update_trailing); врезка в live_monitor+бэктест с ПАРИТЕТОМ (+ выбор режима Chandelier vs profit-lock); **per-asset калибровка k**; caller партиалов должен вычитать уже закрытую долю. За флагом, до paper (6.0).
- **4.2b Intelligent stops** — mental stops (бот закрывает сам, SL не на бирже), ±10% ATR jitter, logical placement (под structure, не round numbers), avoidance на liq-кластерах.
  - **[4.2b-core ✅ 06.07.2026]** `trading/intelligent_stops.py` — чистый evaluator: `apply_jitter` (±0.10·ATR, **детерминирован по seed через hashlib** → backtest=live паритет), `avoid_round_number` (сдвиг за круглый уровень), `avoid_liquidation_clusters` (увод за liq-кластер), `place_below_structure` (за уровень S/R), `place_intelligent_stop` (композиция). Флаг `ENABLE_MENTAL_STOPS` (OFF; mental = режим исполнения, не расчёт). Тесты `test_intelligent_stops`(16).
  - ⏳ **НЕ СДЕЛАНО:** сбор входов (S/R-детектор → structure_levels; `EstimatedLiquidationLevel` → liq_clusters; ATR); врезка в live_monitor (mental-stop мониторинг+самозакрытие вместо биржевого SL) + бэктест-паритет. За флагом, до paper (6.0).
- **4.3 Kelly sizing** — half-Kelly + vol/conf/DD scaling + correlation adj. **+ E1 vol-targeting** (size ∝ 1/forecast-vol; прогноз vol из HAR-RV/GARCH — он же фича). Проверка: A/B realized-vol→target, Sharpe/Calmar↑, maxDD↓.
  - **[4.3-core ✅ 06.07.2026]** расширен `trading/position_sizing.py` (поверх базового Kelly): `vol_target_scale` (E1, target/forecast clip [0.5,2.0]), `confidence_scale`, `drawdown_throttle` (1.0 до 5% → floor 0.3 к 15%), `correlation_adjustment` (crypto-long один кластер: corr>0.7 → до −50%), композит `adaptive_position_size_pct` (half-Kelly × 4 множителя, зажат). Флаг `ENABLE_ADAPTIVE_KELLY` (OFF). Пороги — константы `_env_float` (ENV-override). Тесты `test_adaptive_kelly`(20); существующий `position_size_pct`/meta-labeling не тронуты.
  - ⏳ **НЕ СДЕЛАНО:** сбор входов (forecast_vol из HAR-RV/GARCH — он же фича; DD из trade_journal; корреляции открытых позиций); p_win из откалиброванного meta-labeler P(take) (врезка мета — 6.0); врезка в live sizing + A/B (realized-vol→target, Sharpe/Calmar↑, maxDD↓). За флагом, до paper (6.0).
- **4.4 Portfolio HRP** — HRP allocation + dynamic correlation regime + BTC-hedge в risk-off + **Clayton/Student-t COPULA tail-dependence** (lower-tail > upper-tail у BTC/ETH). **+ E2 CVaR/CDaR** drawdown-control sizing (ref oronimbus/drawdown-control).
  - **[4.4 HRP-core ✅ 06.07.2026]** `trading/hrp_allocation.py` — канонический HRP (corr→distance √((1−corr)/2)→кластеризация scipy→leaves-list quasi-diag→recursive bisection inverse-variance), `hrp_weights(returns)→{актив:вес}` (≥0, сумма 1). Флаг `ENABLE_HRP_ALLOCATION` (OFF). Тесты `test_hrp_allocation`(8: inverse-var, кластеры, сумма, distance).
  - **[copula tail-dependence ✅ 06.07.2026]** `trading/tail_dependence.py` — λ_L (lower-tail): `empirical_lower_tail_dependence` (model-free, доля совместных пробоев q-квантиля/q), `clayton_lambda_l` (Kendall-τ→θ→2^(−1/θ)), `student_t_lambda` (ρ,ν), `tail_aware_adjustment` (sizing-множитель по макс. λ_L, дополняет Pearson correlation_adjustment из 4.3). Флаг `ENABLE_TAIL_AWARE_SIZING` (OFF). Тесты `test_tail_dependence`(14).
  - **[E2 CVaR/CDaR ✅ 06.07.2026]** `trading/drawdown_control.py` — `conditional_var` (CVaR/expected shortfall), `conditional_drawdown` (CDaR = средняя худших α% просадок), `drawdown_series`, `risk_scale`, `drawdown_control_scale` (множитель ≤1 = min по таргетам CVaR/CDaR). Флаг `ENABLE_DRAWDOWN_CONTROL` (OFF). Тесты `test_drawdown_control`(13).
  - **[correlation-regime + BTC-hedge ✅ 06.07.2026]** `trading/correlation_regime.py` — `average_pairwise_correlation`, `correlation_regime` (decorrelated<0.5 / accum / rally / crash≥0.85), `is_risk_off` (crash-corr + neg momentum), `btc_hedge_fraction` (crash→max / rally→½ при падении, иначе 0). Флаг `ENABLE_CORR_REGIME_HEDGE` (OFF). Тесты `test_correlation_regime`(15).
  - ⏳ **ОСТАЛЬНОЕ 4.4 (integration-heavy, до 6.0):** (d) сбор returns портфеля + врезка HRP/tail-aware/CVaR-CDaR/hedge поверх Kelly (4.3) в live sizing; (e) **portfolio_budget** (сплит сигналка↔грид — 5 слоёв: split / режим-owned пары / per-pair cap / portfolio heat ≤5-6% Elder / общий DD-throttle+хедж; нужны обе стратегии live + координация с 4.1 CB).
  - **Единый бюджет капитала сигналка↔грид — слой `portfolio_budget` поверх обоих sizing'ов (зафиксировать до live; ресёрч индустрии 02.07.2026):**
    1. **Сплит депозита (fixed-fractional бакеты):** Signal S% / Grid G% / Reserve R%. Грид-капитал ЗАЛОЧЕН (opportunity cost — не участвует в трендовых движениях); retail-норма грида 10-20%. Старт-гипотеза (обсудить): Signal ~50-60% / Grid ~20-30% / Reserve ~15-20% (буфер + BTC-хедж). Ребаланс периодически / по дрейфу.
    2. **Режим-owned пары (уже полу-встроено — главный механизм анти-конфликта):** пара принадлежит ОДНОЙ стратегии по режиму: боковик (`hmm_state==0`) → грид; тренд / сигнал-fire → сигналка. Индустрия: grid для range, directional для trend, РАЗНЫЕ пары/режимы. Формализовать: сигналка открыла позицию в паре → грид на ней пауза новых сеток (или cap); вернулся боковик → грид возобновляет.
    3. **Cap суммарной экспозиции на пару (на перекрытии режимов, edge-case):** `signal_notional + grid_notional ≤ per_pair_cap`; конфликт → приоритет сигналке (направленный риск реальнее), грид сворачивается к cap. Учесть техконфликт hedge-mode (contradictory orders на одной паре).
    4. **Portfolio heat (ГЛАВНЫЙ общий лимит — его и не хватало):** суммарный открытый риск (SL-риск сигналки + inventory-риск грида + хедж) как % equity ≤ 5-6% (Elder 6% rule; консерв. 3%); per-trade ≤1-2%; новый вход, пробивающий heat → блок. BTC/ETH/BNB/SOL/XRP сильно скоррелированы → считать crypto-long ОДНИМ risk-кластером (поверх HRP/copula 4.4, чтобы «всё падает вместе» не обошло лимит).
    5. **Общий DD-throttle + BTC-хедж risk-off (уже решён):** просадка ОБЩЕГО equity → обе стратегии режут sizing (не каждая сама по себе); portfolio-level stop.
- **4.5 Exit policy (RL/PPO)** — поверх Chandelier safety-net; actions hold/tighten/partial/full close.
  - **[4.5-core scaffold ✅ 06.07.2026]** `trading/exit_policy.py` — `ExitAction`/`ExitState` (интерфейс политики), `simulate_exit_policy` (ДЕТЕРМИНИРОВАННАЯ среда: Chandelier safety-net на EXIT_SAFETY_K·ATR + TIGHTEN_TRAIL до EXIT_TIGHT_K·ATR + partial/full close; подключается ЛЮБАЯ policy — эвристика сейчас / PPO позже), `heuristic_exit_policy` (rule-based baseline: partial на ATR-уровнях + trail от +1 ATR; работает сразу + бенчмарк для RL). Флаг `ENABLE_RL_EXIT` (OFF). Тесты `test_exit_policy`(10). Chandelier (4.2) = safety-net под RL.
  - ⏳ **НЕ СДЕЛАНО:** обучение PPO (стек RL/stable-baselines3 + сотни сделок/режим + reward-shaping) → 6.0+ (после накопления сделок); врезка в live/бэктест-паритет.

### Фаза 5 — Execution / защита (ДО paper trading)
- **5.1 Execution layer** — maker-taker (post-only limit, ~60% экономии комиссий), TWAP/VWAP slicing, post-trade TCA, VPIN toxicity. **+ E4 markout/adverse-selection** кривая для maker-vs-taker решения (важно на VIP0). VPIN: режим-зависимая фича (на BTC полезна при высокой vol, ~1-2 раза/мес — без завышенных ожиданий).
- **5.2 Adversarial detection** — spoofing (walls появились-отменились <10с), pump-dump avoidance (vol spike >10x low-cap), Telegram kill-switch (/pause, /close_all, /resume).

### Фаза 6 — Deployment
- **6.0 Paper trading** — Bybit Testnet 4-8 нед; divergence paper-vs-backtest >20% = не идём в live. **Здесь врезаются:** meta-labeling в train_all_models + тюн Meta-secondary; funding-avoidance в live_monitor; conformal (D3) в sizing после валидации.
  - **Component Roll-out Protocol + BlockDropout (из архива 6.0 F; сильно для non-24/7 — коллекторы падают штатно):** каждый новый блок фич/модель/фильтр проходит shadow (2 нед, только логируется, gate ΔSharpe≥0) → combination-shadow (2 нед, влияет на сигнал, sizing×50%, gate ΔSharpe≥+0.05 vs активный стек; при Δ<0 — SHAP-interaction, убрать дублирующий признак, не оба) → full. `BlockDropoutTransformer` (p_drop=0.15 на блок при ретрейне) → модель устойчива к отсутствию любого блока (упавший коллектор). Red-flag авто-алерт+откат: Sharpe14d<0 при >0 до; WR↓>15% к 30д; SHAP нового блока стабильно bottom-20% 4 нед; DD>15%/7д.
  - **Multi-horizon / cross-horizon consensus (за `MULTI_HORIZON_ENABLED`, default 0):** оживить мёртвый флаг — заменить хардкод `["24h"]` на `strategy_config.HORIZONS` в `predictions.py:23`, `live_monitor.py:816/1567`; собрать dict horizon→`HorizonSignal` из `make_predictions(horizons_to_predict=...)` и звать `horizon_consensus.HorizonConsensus().evaluate()`. Требуется tuned 4h/24h/7d из июльского `bulk_tune_all --horizons 4h,24h,7d` (без него — defaults).
  - **ПАРИТЕТ (блокер):** consensus обязан стоять СИММЕТРИЧНО в backtest — построить multi-horizon twin `precompute_signals_bulk` (сейчас single-24h, predictions.py:566); без twin live-путь не имеет бэктест-двойника → нарушение «Backtest = Live или ничего». Прогнать `verify_backtest_live_parity`.
  - **A/B-ГЕЙТ (обязателен ДО live):** single-24h champion vs consensus на одинаковых purged-WF OOS — consensus проходит только если ↑PF И ↑Calmar И ↓maxDD (edge-per-trade, не просто меньше сделок); CSCV/PBO не выше baseline; Deflated-Sharpe ПО ГОРИЗОНТАМ.
  - **7d demote-on-fail:** применить D1 uniqueness-weights ДО доверия 7d; если 7d не проходит DSR/CSCV независимо (ожидаемо: ~320 неперекрытых событий/пара) — понизить 7d до bias-фичи (mtf_1d), а не торгуемого стека; «never-against-7d» смягчить до size-haircut в trending-режимах (HMM-стратификация).
  - **NON-24/7:** per-horizon staleness budget (единый 20-мин гейт убивает 4h/7d после ночного 11ч окна); проверить chunk-aware барьеры 4h/7d; тест поведения при отсутствующем/stale горизонте. Регрессия: с `MULTI_HORIZON_ENABLED=0` путь byte-identical (test_multi_horizon зелёный).
- **6.1 Champion-Challenger** — shadow mode + auto-promote/rollback + performance gate. Финальный gate перед live.

### Группа D — методология (статус)
- ✅ **D2 Deflated Sharpe** (`deflated_sharpe.py` + tests 12) — врезка в ValidationGate + grid_tuner (bulk-tune) + OOF-ретрейн СДЕЛАНА (04.07.2026; OOS returns подаются из walk_forward/oof_returns).
- **D1 AFML uniqueness/concurrency weights** (+ опц. sequential bootstrap) — желательно ДО bulk-tune: текущие sample_weights (class×time×regime×trend) не учитывают перекрытие меток (горизонт 24 бара). Модуль `sample_uniqueness.py` → домножить в train_models + meta_labeler, флаг `ENABLE_UNIQUENESS_WEIGHTS`. Проверка: WF A/B (Brier/calibration, CSCV, DSR).
- **D3 conformal prediction** — за флагом, сначала log-only; в sizing после paper-валидации.
- ❌ Отклонены: CPCV (purged-WF+CSCV+DSR хватает), quantile/distributional голова (conformal+vol-targeting дешевле), trend-scanning labels (низкий ROI).

---

## ❌ Неподходящие / отклонённые (НЕ предлагать; возврат только при смене условий)

| Пункт | Причина | Условие пересмотра |
| ----- | ------- | ------------------ |
| A2 Binance top-trader L/S | Регион-блок Binance data API | смена региона |
| Deribit OI/max-pain отдельным коллектором | Пересекается со skew (A4) | — |
| Yang-Zhang vol | Нет overnight gap в 24/7 крипте; GK/RS лучше | — |
| CPCV | purged-WF + CSCV/PBO + DSR уже закрывают; тяжелее | кратный рост данных |
| Quantile/distributional голова | conformal+vol-targeting дают неопределённость дешевле | — |
| E3 Almgren-Chriss | Малый размер VIP0 → market impact мал | рост размера ордеров |
| Transfer Entropy cross-asset | Слабый после FDR (~6.8% окон), редундантно | — |
| J Whale wallet log (Blockchair) — Фаза 0 отложенный | Whale-alert сигналы шумные (публичные адреса ≠ намерение), ROI сомнителен при 3 парах; on-chain уже покрыт netflow/MVRV/NUPL/exchange-flows | кратный рост пар/капитала |
| H Borrow/lending rates коллектор — Фаза 0 отложенный | Интересная часть (мульти-венью crowding-дивергенция) закрыта: Binance регион-блок, Bybit auth+IP-проблема; публично только OKX одновенью = тонкий сигнал; crowding уже частично покрыт funding+on-chain; коллектор недёшев (модель+миграция+launcher), ROI сомнителен на 3 парах | разблок региона (мульти-венью) / рост числа пар/капитала |
| N-HiTS / N-BEATS (seq-форкастер) | Только forecasting-метрики, after-cost эджа в крипте нет (Puoti 2024 ≈ прогноз шума); регрессор vs triple-barrier; дублирует BiLSTM, не ест 400 фич | — |
| PatchTST | Строгий WF-бенч (arXiv 2603.01820): gross Sharpe 0.86 < LSTM 1.32 ≈ AR(1), net не считали, turnover 623 → минус после комиссий; дублирует BiLSTM+attn | — |
| iTransformer | Тот же бенч: последнее место из 16 (gross Sharpe 0.35 < AR(1)), авторы «не рекомендуют»; дублирует BiLSTM+attn | — |
| Mamba / S4 (SSM) | CryptoMamba ≈ buy-and-hold в бычку без hold-бейзлайна; бенч Mamba 0.64/0.78 gross (слабейшие); CUDA-ядра ломаются на Windows/Blackwell sm_120; дублирует BiLSTM | — |
| Foundation-TS (Kronos/Chronos-2/Moirai-2/TimesFM-2.5/TimeGPT) | Нет after-cost крипто-эджа: Kronos на 5-мин BTC = броуновское движение OOS, TimesFM 1.68 gross(акции)/0.26(крипта)<AR(1); TimesFM уже отвергнут на наших данных | выкинем BiLSTM → только feature-gen за purged-OOF+DSR гейтом |
| TabPFN v2/2.5 | Трейдинг-бэктеста нет нигде (только credit/fraud AUC); декорреляция от деревьев реальна, но слот занят BiLSTM; ломается на concept-shift, потолок ~10k строк, iid vs purged-WF | выкинем BiLSTM (первым на пересмотр) |
| Платные источники / funding farming / 24-7 сервер | См. «Чего НЕ предлагать» | прибыльный live / VIP 3+ |

> **[04.07.2026] Альт-модели (6 семейств выше) — все отклонены (KILL).** Основание: lean web-ресёрч (6 агентов, adversarial gross-vs-net + leakage-проверка). Ни у одной нет задокументированного **after-cost** трейдинг-эджа в крипте — все «вины» это forecasting-метрики (MAE/RMSE/RankIC) или **gross** Sharpe без комиссий. #1–#5 — тот же seq/attention-класс, что действующий BiLSTM (конкурируют, не декоррелируют); TabPFN декоррелирует от деревьев, но слот занят BiLSTM и он ломается на нестационарности. Реальный ROI — в добивке построенного (мета-лейблинг в 6.0, D1 uniqueness-weights, июльский bulk-tune), не в новой модели. Ключевые источники: arXiv 2603.01820 (walk-forward risk-adj бенч), 2511.18578 (TSFM < CatBoost/LGB), 2508.02739 (Kronos), 2606.27100.

---

## [Дополнение 16.06.2026] Research-проход — Группы A/B/C/D/E (что и зачем)

Web-research 2024-2026 + adversarial-сверка с кодом перед freeze: закрыть бесплатные ортогональные пробелы. Одобрено владельцем: A/B/C целиком (кроме A2), D/E выборочно. **Инвариант для всех новых фич:** look-ahead-safe (trailing) + chunk-aware (reset на chunk_id) + `ENABLE_*`-флаг + registry + тесты (no-op/schema/look-ahead/chunk). Реализованы (см. todos `addendum-a/b/c`):

- **A1 OFI (Cont-Kukanov)** — поток книги (Δ между снимками), ортогонально статичному ob_pressure. Depth-OFI из готового total-depth; best-level из новых `best_*_size`. `ofi_features.py`.
- **A3 Coinbase Premium** — (Coinbase USD − offshore USDT)/offshore, прокси спроса институционалов США. `coinbase_premium_features.py`, 18 пар.
- **A4/C2 Deribit options** — DVOL (бэкфилл 3г) + 25d-skew + put/call OI; **VRP = DVOL − realized vol** (forward-looking, ортогонально ATR/wavelet). `deribit_options_features.py`, BTC/ETH.
- **B1 range-vol** GK/RS/Parkinson (в 5-7× эффективнее close-to-close std). **B2 perp-basis** + cross-venue funding dispersion. **B3 SSR + NVT** (из CoinGecko/DefiLlama/CoinMetrics). **B4 Hurst/Higuchi FD/permutation entropy** (долгая память, ортогонально OU).
- **C1 miner/Hash-Ribbons** — mempool.space (hashrate/difficulty/mempool/fees), BTC-макро.

**Общая методология верификации (для ЛЮБЫХ новых фич/инструментов, не только этих):** (1) PRE-FREEZE: ablation через ENABLE_-флаг, IC к forward-returns, MDA/clustered importance, PSI-стабильность, коллинеарность. (2) BACKTEST/WF: A/B с/без — OOS F1/Sharpe/PF/maxDD, CSCV PBO, Deflated Sharpe. (3) PAPER (6.0): champion-challenger shadow, divergence<20%. (4) LIVE: постепенно, мониторинг IC-decay/PSI/PELT (3.7), kill-switch. Для риск/исполнения — realized slippage/markout, Sharpe/Calmar, maxDD/CDaR, fee-ratio, всегда A/B vs baseline. **Ни одна добавка не идёт в live без уровней 1-3.**

---

## [Дополнение 17.06.2026] Подготовка к 3.6 — фиксы + scope (Вариант А)

Коллекторы A/B/C запущены и копят (проверено live). Adversarial-аудит bulk-tune пути выявил и исправил блокеры, без которых перебор был бы фикцией:

1. **`param_grids[model_type]` KeyError** в `get_best_params.objective` — bulk_tune_all передавал грид одной модели → нормализация `grid_for_model` (поддержка обоих форматов). Без фикса перебор падал бы на 1-м trial.
2. **Устаревший апрельский кэш best_params** → `get_best_params` возвращал его ДО Optuna (no-op за секунды). Фикс: полный перебор теперь ДЕФОЛТ (`force_retune = not use_cache`, кэш игнорируется); `--force-retune` оставлен Deprecated (= дефолту), `--use-cache` возвращает старое кэш-поведение; SQLite-студия всё равно резюмируется (load_if_exists).
3. **`build_unified_dataframe` падал** (`merge_asof: left keys must be sorted`) — wash-volume merge сортировал по `[series,date]` вместо `date`; всплыло когда наполнилась CoinGeckoAdjustedVolume. Фикс: сортировка по `date` (mergesort). CSV пересозданы → **308 колонок** (все новые фичи доходят до тюнера).
4. **DVOL backfill 42д→3г** (daily + continuation pagination, self-healing на старте коллектора).

**Scope (Вариант А):** добавлены Optuna-гриды **LogReg** (tree_models.train_model_on_fold + objective routing; tests test_logreg_tuning 4) и **LSTM** (sequence-track `_lstm_fold_loss`: scale→make_sequences→fit; tests test_lstm_tuning 5). **Meta-secondary** обоснованно отложен в 6.0 (MetaLabeler ещё не в train_all_models — тюнить нечего). Полный pytest **807 зелёный**.

NB по `prepare_data`: запускать как management-команду; через stdin-heredoc падает на Windows multiprocessing spawn (`<stdin>`).

---

## Ключевые принципы

- **Data Quality First** — 50-80% крипто-volume фейк; без Фазы 1.0 всё работает на мусоре.
- **Backtest = Live или ничего** — Фаза 1.4 parity первой; иначе ложные метрики.
- **Validation > Model** — purged walk-forward + auto-rollback важнее любой модели.
- **One Tuning Run, Many Retrains** — все feature-добавления с cached params; ОДИН bulk-tune после финализации; дальше refit. Точечный shallow retune (20 trials) только при drift.
- **Unique Data = Unique Edge** — orderbook/liquidation/cross-asset/on-chain/options — не копируется, в отличие от OHLCV+индикаторов.
- **Two Decisions, Not One** — meta-labeling: «куда идти» и «стоит ли» — разные модели.
- **Execution = 70-80% alpha у institutional** — maker-taker/TWAP/TCA (Фаза 5.1).
- **Size the Bet, Not the Signal** — Kelly + DD throttle определяет 70-80% long-term returns.
- **Portfolio > Position** — в crash корреляция → 1.0; HRP + BTC-hedge обязательны при 5+ парах.
- **Enter Less, Win More** — MTF confluence + orderbook + meta-labeling → меньше сделок, выше conviction.
- **Exits = 60-150% unrealized profit** — separate exit policy часто важнее улучшения entry.
- **Defense = 80% alpha** — circuit breakers; один каскад уничтожает месяцы прибыли.
- **Paper Before Real** — 4-8 нед paper (6.0), divergence <20% → only then live.
- **Pros Don't Use Hard Stops** — mental stops + jitter + invalidation-based exits (4.2b).
