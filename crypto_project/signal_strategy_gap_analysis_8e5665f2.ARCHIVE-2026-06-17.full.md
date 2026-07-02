---
name: Signal Strategy Gap Analysis
overview: "Максимально детальный разбор сигнальной стратегии: полный аудит каждого компонента vs лучшие мировые практики 2026 (AFML López de Prado, Talos execution, Glassnode on-chain, Jane Street/Jump risk, FreqAI retraining). Пункты расположены В ПОРЯДКЕ РЕАЛИЗАЦИИ (фазы 0-6). Фаза 0 — расширение data collection на текущем окне накопления (до 7 июля 2026), остальные фазы — внедрение после сбора. [DEV MODE 18.04.2026] Разделение collect vs train: (1) CRYPTOPAIRS в .env остаётся полным (21 пара) — коллекторы (orderbook/liquidations/trades/funding/onchain/derivatives_extra/market_data) продолжают копить историю по всем парам, чтобы при rollout на prod сразу была готовая история. (2) SIGNAL_PAIRS сужены до 3 (BTC/ETH/SOL) — эталонная тройка (максимальная ликвидность, полное покрытие on-chain/ETF/funding, разная природа движения: store-of-value / smart-contracts / high-beta alt). SIGNAL_PAIRS читают train_models / auto_retrain / walk_forward_backtest / live_monitor — обучение и сигнальный live идут ТОЛЬКО по этим 3 парам. (3) hyperparams_tuner.load_and_preprocess_data_by_currency изменена с union(CRYPTOPAIRS|SIGNAL_PAIRS) на приоритет SIGNAL_PAIRS с fallback на CRYPTOPAIRS — это гарантирует, что train_models на dev не случайно захватит все 21. (4) Grid/Signal live отключены явно (.env::GRID_ENABLED_LIVE=0, SIGNAL_ENABLED_LIVE=0) на время разработки. Расширение SIGNAL_PAIRS обратно до 21 — после Фазы 6.0 paper trading; bulk-tune Фазы 3.6 запустится с полным scope 21×7×3=441 studies."
todos:
  - id: extra-data-collection
    content: "Фаза 0: Расширение коллекторов — raw trades WS stream, on-chain (Glassnode+Santiment free), BTC ETF flow, stablecoin supply, funding на точных 8h cutoffs + predicted funding, orderbook L2 incremental updates, wall/spoofing events log, cross-exchange funding, borrow rates. КРИТИЧНО: нельзя бэкфиллить — только live-накопление. Старт немедленно, чтобы успеть собрать ≥ 60 дней. СТАТУС (17.04.2026): A+B+C+D+E+F+G+I = ✅ сделано и копится (TradeAggregate/DollarBar, OnchainData с FarSide/CoinGecko/Glassnode proxy, FundingRatePrecise с Bybit+Binance+OKX, OrderbookSnapshot+WallEvent, GoogleTrendsData). H (borrow rates) + J (whale wallet) — nice-to-have, отложены на июнь-июль."
    status: completed
  - id: data-quality-pipeline
    content: "Фаза 1.0: Data Quality Pipeline — gap detection (>1.5x tolerance), IQR/Z-score outlier filter, timestamp sanity (monotonic/no-dup/UTC), cross-exchange price validation, wash volume filter через CoinGecko adjusted. Новая модель DataQualityEvent. БЛОКЕР для Фаз 2-3. СТАТУС (17.04.2026): ✅ done — модель DataQualityEvent (migration 0011), preprocess/data_quality.py (DataQualityValidator + compute_quality_score + is_retrain_allowed), management command check_data_quality + markdown-report в logs/, integration gates в train_models (--force override) и live_monitor (_is_data_fresh_enough → MAX_DATA_STALE_MINUTES). Cross-exchange drift проверяется через FundingRatePrecise (Bybit vs Binance). ✅ Wash-volume filter через CoinGecko adjusted_volume (D): модель CoinGeckoAdjustedVolume (migration 0012), коллектор fetching/coingecko_volume_collector.py + management command collect_cg_volume (backfill 90д free-tier + live loop каждые 6ч, aggregated adjusted через /coins/{id}/tickers с фильтром is_anomaly/is_stale), добавлен в _launcher.py. Валидатор validate_wash_volume (warn ≥2.0, critical ≥5.0) интегрирован в check_data_quality [4/4]. data_aggregator добавляет wash_ratio + volume_adjusted_usd + volume_wash_penalty как фичи (merge_asof по series+date c tolerance=3d). Покрытие на старте: 21/21 пар × 90 дней backfill = 1890 строк (raw_volume); adjusted/wash_ratio начнут копиться с live-cycle. ✅ TESTS (18.04.2026): tests/test_data_quality.py — 30 кейсов (ValidationResult.quality_score math, validate_ohlcv gap/duplicate/outlier detection, cross_exchange_check drift, check_stale fresh/warning/critical, compute_quality_score + is_retrain_allowed через Django-БД SQLite in-memory)."
    status: completed
  - id: django-models
    content: "Фаза 1.1: Django-модели WalkForwardResult + ModelVersion + RetrainEvent — фундамент для версионирования и отчётов. СТАТУС (17.04.2026): ✅ done — migration 0013 (ModelVersion/WalkForwardResult/RetrainEvent с индексами + uniq constraint по version_hash), save_wf_report() пишет дубль в WalkForwardResult (JSON остаётся fallback), AutoRetrainer создаёт candidate ModelVersion → promote/archive/rejected + пишет RetrainEvent на каждый цикл (triggers: age/scheduled/drift/degradation/manual/feature_freeze_bump; actions: promoted/rejected/rolled_back/failed/blocked) с привязкой previous_version/new_version/wf_result и data_quality_score от Фазы 1.0. Management commands: list_model_versions (--all/--status/--history), show_retrain_history (--summary/--days/--action), import_wf_reports (бэкфилл из models/wf_reports/*.json — идемпотентен). Smoke-test прошёл (create→query→cleanup). Готов собирать метрики при первом auto-retrain цикле. ✅ TESTS (18.04.2026): tests/test_model_registry.py — 21 кейс (unique constraint matrix, state machine candidate→champion→archived, _promote atomicity, _mark_rejected notes, _get_current_champion filtering, _persist_retrain_event promoted/rejected/failed, save_wf_report → WalkForwardResult, полный retrain_currency через AutoRetrainer с замоканными train+WF: gate_passed→deployed, gate_failed→rejected+rollback, train_exception→failed, lock skip)."
    status: completed
  - id: stacking-leakage
    content: "Фаза 1.2: Nested temporal CV для stacking — 3-level split с purge + embargo, исправление data leakage. СТАТУС (18.04.2026): ✅ done — в train_models.py реализован 3-level temporal split [TRAIN 70%] [PURGE=MAX_HOLDING_PERIODS[horizon]=36] [STACKING 15%] [PURGE 36] [VALIDATION 15%] с fallback на legacy 85/15 при недостатке данных (WARNING + помеченные inflated metrics). В advanced_stacking.py: собственный purged_time_series_split (покрытый unit-тестом), select_best_meta_model теперь делает purged temporal CV (убран sklearn TimeSeriesSplit без purge), inline-калибровка вынесена в отдельный метод calibrate() на temporal hold-out (isotonic, prefit), MultiLevelStacking получил temporal-изоляцию между Level-1 и Level-2 через purged inner split. В walk_forward.py удалён per-fold stacking (обучался на in-sample train_preds base-моделей — leak) и заменён на глобальный stacking поверх OOF base preds с purged inner split (stack_fit → PURGE → stack_eval). ✅ TESTS (18.04.2026): tests/test_stacking_leakage.py — 9 кейсов (purged_time_series_split gap + 3-level boundaries + WF inner split + parametrized fallback). Файлы: crypto_project/crypto_analysis/ml_models/{advanced_stacking.py, train_models.py, walk_forward.py} + crypto_project/tests/test_stacking_leakage.py."
    status: completed
  - id: walk-forward
    content: "Фаза 1.3: Walk-Forward validation pipeline — purged CV + embargo + auto-retrain + rollback + CSCV. ✅ TESTS (18.04.2026): tests/test_walk_forward_logic.py — 23 кейса pure-logic (PurgedWalkForwardSplit: n_folds/purge gap/anchored expanding/no-overlap/last fold to end/малая выборка raises; compute_cscv_probability: perfect→low, random→0.5, deteriorating→high, too few per block raises; ValidationGate.evaluate: passed / F1-reject / WR-reject / class-collapse / CSCV-only → review / multi-fail → reject; compute_model_version: 12-hex, пустой MD5 при отсутствии файлов, mtime sensitivity, стабильность). E2E WalkForwardTrainer.run() намеренно не покрыт — требует реальные XGB/LGB/CatBoost."
    status: completed
  - id: backtest-live-parity
    content: "Фаза 1.4: Fix backtest/live feature mismatch — precompute_signals_bulk сейчас вызывает только transformer_tree.transform без FeatureEngineer.engineer_features(), из-за чего сотни колонок добиваются нулями в tree_models.py. Бэктест не соответствует live-инференсу. БЛОКЕР достоверности всей pipeline. СТАТУС (18.04.2026): ✅ done — в crypto_project/crypto_analysis/ml_models/predictions.py::precompute_signals_bulk добавлен единый vectorized вызов FeatureEngineer().engineer_features(history.copy()) ПЕРЕД transformer_tree.transform(). FE использует только shift/rolling/ewm, поэтому vectorized-проход по всей истории эквивалентен независимому engineer_features(history[:i+1]) на каждом баре i (no look-ahead для rolling/shift). Создана management/commands/verify_backtest_live_parity.py (CI-чек: сравнивает signal_live vs signal_backtest и |prob_live - prob_backtest| < 1e-6 на последнем баре, с --dump-diff для feature-level регрессии и --strict для exit 1 при расхождении). Создана management/commands/mark_pre_parity_fix.py (массовая пометка старых ModelVersion как backtest_validity='pre_parity_fix' по --cutoff ISO-8601 / --all / --reset / --dry-run). ✅ TESTS (18.04.2026): tests/test_backtest_live_parity.py — 10 кейсов: (1) smoke — precompute_signals_bulk обязан вызывать FeatureEngineer.engineer_features ровно один раз; (2) feature-matrix parity — последний бар X совпадает между live/backtest путями побитово; (3) regression-guard на ≥30 ненулевых фичей (раньше все было нулями); (4) end-to-end parity — signal и probabilities совпадают до 1e-8 на синтетической OHLCV + LogReg base/stacking; (5) parity на 3 разных seed-ах; (6-9) mark_pre_parity_fix — cutoff/all/dry-run/reset; (10) verify_backtest_live_parity smoke без моделей на диске. Все 10/10 зелёные, 93/93 общих pytest-тестов проходят."
    status: completed
  - id: realistic-slippage-model
    content: "Фаза 1.5: Realistic Slippage Model — Talos decomposition (spread_cost + physical_impact + time_risk), зависящий от order_size / ATR / orderbook_depth / session. Заменить фиксированный DEFAULT_SLIPPAGE = 0.0002. Плюс partial-fills модель и funding/borrow cost в backtest P&L. СТАТУС (18.04.2026): ✅ done — создан trading/slippage_model.py с RealisticSlippageModel (Talos TMI: half-spread + sqrt-impact × ATR + time_risk × √T, session multiplier US_OPEN=0.80 < EU=1.00 < ASIAN=1.10 < WEEKEND=1.30 < DEADZONE_02-04_UTC=1.80, per-pair IMPACT_COEF, SlippageEstimate с expected_bps + p90_bps + confidence + per-component breakdown, clamp [0.25 bps, 200 bps], calibration JSON loading для Фазы 5.1 TCA-loop). Создан trading/execution_cost.py: compute_funding_cost (интегрирование 8h-выплат в окне позиции, LONG платит при +rate / SHORT получает; tz-naive inputs трактуются как UTC), synthesize_funding_events (генерация из rate_series), simulate_partial_fills (square-root book walk с геометрически убывающей глубиной или explicit levels, VWAP + slippage_bps_extra + fully_filled), compute_realistic_pnl (единый источник истины: gross − fee − slippage − funding − borrow, LONG/SHORT симметрично, zero-guard). Создан trading/slippage_adapter.py: thin wrapper c ленивым синглтоном, функции get_slippage_fraction / apply_entry_slippage / apply_exit_slippage — при REALISTIC_SLIPPAGE_ENABLED=False возвращают ровно DEFAULT_SLIPPAGE (полный backward-compat), при True идут в модель. В strategy_config добавлены флаги REALISTIC_SLIPPAGE_ENABLED, SLIPPAGE_CALIBRATION_PATH, BACKTEST_FUNDING_COST_ENABLED (env-driven). Backtest.py не тронут — интеграция через adapter происходит через opt-in флаг, что не ломает существующие backtest-метрики. ✅ TESTS (18.04.2026): tests/test_execution_cost_model.py — 49 кейсов: (а) classify_session для 11 weekday-часов + weekend override + naive-tz; (б) компоненты модели — half-spread / sqrt-impact-law с фактором 4×→2× / per-pair k / √T time risk / session ordering / fallback при отсутствии входов / clamp MIN/MAX; (в) calibration JSON: override defaults + missing path no-op + malformed no-op; (г) funding cost: LONG/SHORT symmetry, out-of-window, tz-naive, empty, invalid side → ValueError; (д) synthesize_funding_events: count+spacing + zero interval raises; (е) partial fills: small fits at top / large walks / SHORT walks down / explicit levels / insufficient depth / zero-order guard; (ж) compute_realistic_pnl: LONG/SHORT winning, slippage_bps deducted, funding+borrow, zero-size, invalid side raises; (з) adapter backward-compat: OFF→DEFAULT_SLIPPAGE, ON→разная математика, apply_entry/exit двигают LONG/SHORT в нужную сторону, reset_cached_model работает. 49/49 зелёных, 142/142 общих pytest-тестов проходят. Интеграция в backtest.py (замена 15+ мест DEFAULT_SLIPPAGE на apply_entry/exit_slippage) — отдельный mechanical sweep, идёт после проверки флагом на одной валюте."
    status: completed
  - id: feature-integration
    content: "Фаза 2.1: Интеграция ВСЕХ собираемых данных в unified_dataframe — orderbook / liquidations (Bybit+Binance) / taker buy-sell / sentiment (lunarcrush+news+reddit) / news_count / cross-asset (btc_dominance, VIX, DXY, S&P500, 10Y) / onchain (global + per-symbol metrics). СТАТУС (18.04.2026): ✅ done. Создан preprocess/dataset_stitching.py: detect_time_gaps(>90m threshold) + assign_chunk_ids(>4h threshold) + annotate_time_structure (per-series chunk_id / has_gap / time_since_last_bar_minutes) + rolling_by_chunk (groupby [series, chunk_id].rolling — НЕ пересекает границы отключений ПК) + forward_fill_with_max_gap (ffill для sentiment/macro НО с реальным time-based лимитом, а не кол-вом строк). Создан preprocess/data_aggregator_integration.py: 7 pull-функций (get_orderbook_df / get_liquidations_df агрегирует 2 биржи × Long(Sell) vs Short(Buy) в 1h buckets / get_taker_buy_sell_df / get_sentiment_df (wide pivot по source, исключая fear_greed который уже отдельно) / get_news_count_df (explode symbols_mentioned → count per hour per base) / get_cross_asset_df / get_onchain_df (long→wide с split global vs per-symbol)) + нормализация symbol BTCUSDT→BTC/USDT / BTC→BTC/USDT / GLOBAL без by — всё merge_asof backward с tolerance (OB/liq/taker/news=2h, sentiment/cross=1d, onchain=7d). Функция add_integrated_features(df_merged) — идемпотентный safe-merge всех 7 источников + annotate_time_structure в конце. Встроена в build_unified_dataframe под feature flag ENABLE_INTEGRATED_FEATURES=1 (default), можно отключить =0 для воспроизведения pre-2.1 поведения. Защита: при падении любого источника — tight-except с логом, не ломает основной pipeline. ✅ TESTS (18.04.2026): tests/test_dataset_stitching.py (23 кейса: detect_time_gaps threshold-edge / empty / naive tz; assign_chunk_ids monotonic + per-series independent; annotate_time_structure missing col raises / per-series chunk isolation / time-since-minutes exact; rolling_by_chunk — КРИТИЧНЫЙ leakage test: после gap окно стартует заново, не тянет старые values; forward_fill_with_max_gap: ffill within lim / cut after lim / per-group / empty) + tests/test_data_aggregator_integration.py (33 кейса: symbol normalisation BTCUSDT/ETHUSDC/non-USDT → None + series_to_base; все 7 pull-функций на пустой DB возвращают empty DF без падения; orderbook pulls per-symbol с floor-to-hour (last-of-hour при 3 snapshots); liquidations: Bybit Sell=long_liq + Binance BUY=short_liq, imbalance_1h = (long-short)/total, aggregates правильно; taker rename; sentiment pivot: fear_greed excluded, lunarcrush+news как отдельные колонки; news_count: explode mentions + filter by symbols arg; cross-asset global (no series); onchain split global vs per-symbol; add_integrated_features: empty DB→shape не меняется + аннотация всегда добавляется / missing date-or-series raises / все флаги OFF → только chunk-аннотация; end-to-end: OB присоединяется только к BTC а не к ETH, cross-asset ко всем, liquidations merge_asof backward с tolerance=2h (bar+3h видит / bar+5h NaN), news_count_1h fillna=0; build_unified_dataframe flag ON/OFF реально меняет выдачу). 56 новых тестов, 198/198 общий pytest."
    status: completed
  - id: onchain-features
    content: "Фаза 2.1e: On-chain features — derivatives поверх raw onchain_* колонок из Фазы 2.1. СТАТУС (18.04.2026): ✅ done. Data collection: ✅ было done 17.04.2026 (4 free-tier коллектора CoinMetrics / DefiLlama / GitHub / CoinGecko). Feature engineering (Block B): ✅ done в crypto_project/crypto_analysis/ml_models/feature_engineering.py → FeatureEngineer.create_onchain_features + helper FeatureEngineer._rolling_onchain (chunk-aware rolling с уважением chunk_id + series, min_periods динамический: sum=1 / mean=max(1, w//3) / std=max(20, w//3)). Состав фич (ранжировано по предиктивности Glassnode Week 12/2026): (1) onchain_exchange_netflow_1d = FlowInExNtv − FlowOutExNtv, (2) onchain_exchange_netflow_7d rolling sum (не пересекает границы chunk), (3) onchain_mvrv_z_score (90d rolling z на CapMVRVCur), (4) onchain_nupl_capitulation (<0) + onchain_nupl_euphoria (>0.75), (5) onchain_active_addresses_zscore (30d rolling z на AdrActCnt), (6) стейблы (total / USDT / USDC) × {supply_change_7d, supply_change_30d} + onchain_stablecoin_supply_acceleration = 7d − 30d×(7/30) (положительное = ускорение supply), (7) onchain_dev_commits_change_4w pct_change(4w) на dev_commits_weekly, (8) composite onchain_accumulation_score ∈ [-1,+1] weighted tanh: netflow 0.35 / mvrv 0.30 / stable 0.25 / dev 0.10 + onchain_regime_bullish (>0.30) / onchain_regime_bearish (<-0.30). Если колонки onchain_* отсутствуют (ENABLE_INTEGRATED_FEATURES=0) — no-op, backward-compat. ✅ TESTS (18.04.2026): tests/test_onchain_features.py — 22 кейса (noop/empty/unrelated col, exchange netflow difference + 7d sum + negative accumulation + NaN→0, MVRV flat=NaN z + spike positive, NUPL capitulation/euphoria flags, active addresses z-spike, stablecoin 7d/30d separate USDT/USDC columns + acceleration correct sign для non-linear growth, dev commits pct_change(4w) удвоение → 1.0, composite: all-bullish → bullish+risk_on, all-bearish → bearish, clamp [-1,+1] даже на абсурдных входах, partial components still produce score, chunk-aware rolling не тащит значения из прошлого chunk после gap отключения ПК, pipeline integration + regression guard без onchain_*). 22/22 green, 220/220 overall."
    status: completed
  - id: liquidation-features
    content: "Фаза 2.1a: Liquidation features — derivatives поверх liq_* колонок (liq_volume_usd_1h / liq_count_1h / liq_long_volume_usd_1h / liq_short_volume_usd_1h / liq_imbalance_1h / liq_max_single_usd_1h, кросс-биржевой агрегат Bybit+Binance). СТАТУС (18.04.2026): ✅ done. FeatureEngineer.create_liquidation_features в ml_models/feature_engineering.py: (1) Volume: 24h rolling sum, 7d MA, z_score_7d, spike flag (>3× MA, skip на warm-up пока MA=NaN, чтобы не ложно зажигать на первой неделе); (2) Imbalance: liq_imbalance_24h из long/short 24h sums (устойчиво к редким часам с 0 ликвидаций), liq_imbalance_ma_6h, long/short_dominance (>+0.50/<-0.50); (3) Velocity = count.diff(1) и Acceleration = velocity.diff(1); (4) Whale markers: liq_avg_size_usd_1h, liq_whale_share_1h = max_single/vol (доля одной сделки), liq_whale_event_1h флаг (>$1M single); (5) liq_to_market_volume_ratio = liq_volume / (close × volume) — relative significance; (6) composite liq_cascade_risk_score ∈ [0,1] weighted tanh: z>0 (0.35) + velocity/std (0.25) + abs(imbalance_1h) (0.25) + whale_event (0.15), clamp + warning (>0.50) / critical (>0.75) флаги; (7) directional squeeze: liq_long_squeeze_active = (imb>0.50 & vel>0), liq_short_squeeze_active аналогично. NaN бары (merge_asof без ликвидаций в этот час) трактуются как 0 в арифметике через локальный fillna, raw-колонки не мутируются. Helper FeatureEngineer._rolling_onchain_raw для rolling на промежуточных Series (fillna(0) для long/short sums 24h). Если liq_* отсутствуют — no-op, backward-compat. ✅ TESTS (18.04.2026): tests/test_liquidation_features.py — 22 кейса (noop + temp columns не утекают, 24h sum, NaN-safe ariphmetic, spike flag suppressed во время warm-up + fires on 100× spike, z-score>5 on outlier; imbalance_24h=(long-short)/total корректен, dominance flags, MA_6h; velocity/acceleration на 5-бар примере; whale avg_size 0/0→0, whale_share + event_1h на threshold $1M; liq_to_market_volume_ratio; cascade: critical при spike+directional+whale / score<0.30 при calm / clamp [0,1] при абсурде; squeeze: long_squeeze нужны оба flag+vel>0 симметрично; pipeline integration 19 колонок + regression guard). 22/22 green, 312/312 overall."
    status: completed
  - id: orderbook-features
    content: "Фаза 2.1b: Order Book microstructure features — derivatives поверх ob_* колонок (ob_spread_bps, ob_imbalance_top1/5/10, ob_microprice_bias, ob_total_bid_depth, ob_total_ask_depth, ob_depth_gradient, ob_max_single_bid/ask). СТАТУС (18.04.2026): ✅ done. FeatureEngineer.create_orderbook_features в ml_models/feature_engineering.py: (1) Spread dynamics: MA 24h, z-score 24h, high-spread flag (>5 bps = liquidity crisis proxy); (2) Imbalance derivatives для каждого из top1/5/10 в цикле: MA 6h, velocity (1h diff), extreme_bid (>+0.30) / extreme_ask (<-0.30), sign_flip detector (смена знака = microstructure event); (3) Microprice bias: MA 6h, z-score 24h; (4) Depth: ob_total_depth = bid+ask, change_1h/24h pct, ob_depth_draining flag (>20% падение за 6h → liquidity drain alert); (5) Depth imbalance total = (bid-ask)/(bid+ask) с safe-деление на 0; (6) Wall detection: ob_wall_bid/ask = max_single > 5× avg level (depth=50 уровней), безопасно при нулевом depth; (7) composite ob_pressure_score ∈ [-1,+1] с весами из Delphi Alpha IC Jan 2026: imbalance_top1 0.30 (IC 0.065), microprice 0.28 (IC 0.061), imbalance_top5 0.22 (IC 0.058), imbalance_top10 0.12 (IC 0.052), depth_imbalance 0.08, + ob_bullish_pressure (>+0.30) / ob_bearish_pressure (<-0.30). clip(-1,1) на каждом компоненте защищает от аномалий. Все rolling через _rolling_onchain (chunk-aware). Если ob_* отсутствуют — no-op. Refs: Delphi Alpha Jan 2026 IC table + Nova Quant Lab + arxiv 2506.05764 (Better Inputs > Deep Learning on raw LOB). ✅ TESTS (18.04.2026): tests/test_orderbook_features.py — 22 кейса (noop/empty; spread MA+z-score spike>2 + high flag list; imbalance multi-level derivatives + extreme_bid list + sign_flip sequence detector + multi-level top1/5/10 все присутствуют; microprice z-score spike; depth sum + change_1h % + draining flag + imbalance_total [0.5/-0.5/0] + NaN при total=0; walls: bid detected на 10× avg / ask не сработал при < threshold / walls safe при depth=0; pressure: strong bid→bullish / strong ask→bearish / clamp / partial только microprice; pipeline integration 10+ колонок + regression guard). 22/22 green, 290/290 overall."
    status: completed
  - id: cross-asset-features
    content: "Фаза 2.1c: Cross-Asset / Intermarket features — derivatives поверх cross_* колонок (cross_btc_dominance / cross_total_crypto_mcap / cross_eth_btc_ratio / cross_spx_price / cross_dxy_price / cross_vix_price / cross_gold_price / cross_us10y_yield) + глобального fear_greed_index. СТАТУС (18.04.2026): ✅ done. FeatureEngineer.create_cross_asset_features в ml_models/feature_engineering.py: (1) BTC dominance: pct_change_24h/7d + cross_btc_season flag (>58%, ZenAlgo 2025-2026) + cross_alt_season flag (<45%); (2) ETH/BTC ratio pct_change_24h/7d; (3) Traditional returns: SPX/DXY/Gold × {24h, 7d}; (4) VIX signals: level, change_24h, high_fear (>25), extreme_fear (>30), z_score_30d (chunk-aware); (5) US10Y: diff_24h/7d в процентных пунктах через .diff() (не pct_change — доходности плохо ведут себя в pct-пространстве); (6) Rolling корреляции pair↔SPX (20d + 60d) + cross_corr_breakaway_spx = |20d − 60d| (regime shift detector) + pair↔DXY (20d); (7) Fear & Greed: z_score_30d, change_3d, extreme_fear (<25), extreme_greed (>75); (8) composite cross_regime_score ∈ [-1,+1] weighted tanh: SPX ret 0.30, −DXY ret 0.25 (инверсия), −VIX level-20/10 0.30, −Gold ret 0.15, + cross_regime_risk_on (>+0.30) / cross_regime_risk_off (<-0.30). Все rolling через _rolling_onchain. Если cross_* и fear_greed_index отсутствуют — no-op. Refs: Ainvest Research 2026 cross-asset correlations + SmartMoney API regime logic + ZenAlgo Dominator. ✅ TESTS (18.04.2026): tests/test_cross_asset_features.py — 26 кейсов (noop/empty; BTC dominance change + seasons; ETH/BTC change; SPX up / DXY down / Gold tracked; VIX flags list [>25, >30] + z-spike + level exposed; US10Y diff ≈ 0.25 pp; parallel correlation ≈ +1 / inverse correlation < -0.95 на симметричных возвратах / breakaway >= 0; F&G flags list + change_3d > 0 + F&G-only mode работает; composite: all-bullish > 0.30 + risk_on / all-bearish < -0.30 + risk_off / clamp / partial only VIX; chunk-aware VIX z-score reset — NaN на первом баре chunk=1; pipeline integration + regression guard). 26/26 green, 246/246 overall."
    status: completed
  - id: sentiment-features
    content: "Фаза 2.1d: Multi-Source Sentiment features — derivatives поверх sentiment_<src>_{score,volume} колонок (динамически для news / lunarcrush / reddit / twitter / любых новых источников) + news_count_1h. Fear & Greed уже обработан в 2.1c. СТАТУС (18.04.2026): ✅ done. FeatureEngineer.create_sentiment_features в ml_models/feature_engineering.py: (1) Per-source динамический цикл по всем sentiment_<src>_score: z_score_24h (chunk-aware), velocity_6h = diff(6), extreme_pos (>0.60) / extreme_neg (<-0.60); (2) Aggregate: weighted mean с правильным nan-skipping (вес НЕ-NaN источника не попадает в знаменатель), веса DEFAULT_WEIGHTS news 0.35 / lunarcrush 0.25 / reddit 0.20 / twitter 0.20 / unknown 0.15 (renormalise per-row по доступным); + sentiment_sources_count как quality proxy + sentiment_aggregate_z_score; (3) News volume: news_count_24h (rolling sum 24h), news_count_24h_ma_7d (7d MA), news_velocity_6h = diff(6), news_volume_spike flag (news_24h > 2× 7d_MA); (4) sentiment_price_divergence_24h binary — (price_chg_24h > 0 & sent_chg_24h < 0) OR наоборот, warning перед разворотом; (5) composite regime: sentiment_regime_bullish = (aggregate > 0.30) AND (no divergence), bearish аналогично — divergence блокирует regime-флаг, защита от crowded positioning. News-only mode (без sentiment_* колонок) тоже работает и генерирует news_count_*/velocity/spike. Refs: Smart Money API 5-layer voting + STRIBOG HMM/NLP + Twitter Alpha Tracker v2 hybrid scoring. ✅ TESTS (18.04.2026): tests/test_sentiment_features.py — 22 кейса (noop + unrelated volume-only col + empty; per-source: z/velocity/extreme_pos_neg list + multiple sources all derived; aggregate: weighted mean math (news 0.35 vs reddit 0.20 → 0.273 точно) + skip NaN sources per row + unknown source default weight + all-NaN → aggregate NaN + sources_count=0 + z-score spike; news: 24h sum=24 точно / velocity jump 0→10 / spike flag fires 10× baseline AND не фолсит при baseline; divergence: up-down=1 / up-up=0; composite regime: strong+no-div → bullish / strong neg+no-div → bearish / divergence блокирует bullish даже при aggregate>0.30; news-only mode генерирует news_count_24h БЕЗ aggregate_score; pipeline integration 8 колонок + regression guard). 22/22 green, 268/268 overall."
    status: completed
  - id: funding-strategy
    content: "Фаза 2.2: Funding rate как ML-feature + cost adjustment (НЕ farming). СТАТУС (10.05.2026 + VIP-0-safe fix): ✅ done. ⚠️ ФИКС VIP 0 (10.05.2026, в день внедрения): пересмотр funding_confidence_modifier — раньше при SHORT+positive funding выдавал boost 1.10 («carry edge + squeeze fuel»), что при Bybit VIP 0 (round-trip 0.075% vs typical funding 0.01-0.03%) фактически толкал бота в скрытый минусовой carry-trade. Сейчас по умолчанию режим **penalty_only**: только penalty crowded-стороне (LONG+positive=0.85, SHORT+negative=0.85), противоположная сторона = NEUTRAL=1.0 (никакого boost). Boost противоположной стороны включается ТОЛЬКО через FUNDING_CARRY_BOOST_ENABLED=True (или явный аргумент carry_boost_enabled=True) — разблокировать только при VIP 3+ / native maker rebate (round-trip < 0.06%). Флаг добавлен в strategy_config.py с явной документацией. Тесты test_funding_adjuster.py разделены на TestFundingConfidenceModifierVip0Default (penalty_only) + TestFundingConfidenceModifierVip3Plus (symmetric с carry_boost_enabled=True) + TestVip0LockoutFlagDefault (регресс-тест что глобальный флаг по умолчанию False). Проверка флага также в test_no_funding_farming.py::TestFundingFarmingConfigFlags.test_carry_boost_disabled. adjust_tp_for_funding не трогали — это математически корректная коррекция P&L, magnitude ≤ 0.045% на 36h, не стимулирует farming. (A) FeatureEngineer.create_funding_features в ml_models/feature_engineering.py — Phase 2.2-specific layer поверх базовых funding_rate_abs/_ma8/_zscore8h/_extreme_pos_neg/_oi_interaction/_crowd_signal (которые остаются из create_derivatives_features). Состав: (1) funding_rate_direction = sign(fr) ∈ {-1,0,+1}; (2) funding_rate_z_score_7d = chunk-aware 168h rolling z-score через _rolling_onchain (правильная extreme-detection vs 8h zscore из базы — на постоянном funding std=0 → NaN, на spike → z>5); (3) funding_rate_streak — signed consecutive same-sign run, сбрасывается на sign-flip И на chunk_id boundary (не тащим streak через PC-отключения) И на series boundary (мульти-парный DF); (4) funding_expected_cost_24h = fr × 3.0 (3 платежа) + funding_expected_cost_36h = fr × 4.5 (4.5 платежа); (5) funding_crowding_long flag (>+0.0001 = +0.01%) + funding_crowding_short flag (<-0.0001) — refined contrarian; (6) funding_payment_imminent flag = hour ∈ {0,8,16} UTC (Bybit cutoffs, для Phase 2.3 avoidance + публикация как feature); (7) funding_signal_score ∈ [-1,+1] = -tanh(fr × 200) — composite contrarian (positive funding → score<0 = longs crowded, magnitude растёт с extremity). ❌ funding_carry_edge ЯВНО НЕ создаём (VIP 0 → carry минус). Wire после create_derivatives_features в engineer_features pipeline. (B+C) trading/funding_adjuster.py: adjust_tp_for_funding(tp_pct, funding_rate, holding_bars, signal_direction) — LONG positive=платим=tp шире / LONG negative=получаем=tp уже / SHORT симметрично; expected_funding_cost helper с validation; funding_confidence_modifier(fr, dir, threshold=0.0001) → 0.85 для crowded same-side / 1.10 для contrarian / 1.0 при moderate; CROWDED_PENALTY и COUNTER_TREND_BOOST как именованные константы; aliases buy/sell/1/-1/bull/bear; NaN funding → 1.0; threshold≤0 → ValueError; ValueError на неизвестном direction. ✅ TESTS (10.05.2026): tests/test_funding_features.py — 21 кейс (noop+empty+carry_edge_absent; direction signs [1,-1,0,1]; z-score: const→NaN, 50× spike→z>5, chunk-aware warm-up NaN; streak: [+1,+2,+3,-1,-2,+1] с zero break, chunk reset, series reset; cost factors 3.0/4.5; crowding flags strict > threshold; payment_imminent UTC hours {0,8,16}; signal_score contrarian sign + magnitude order + clamp; pipeline integration 9 колонок без regression при отсутствии funding_rate). tests/test_funding_adjuster.py — 43 кейса (_normalize_direction 13 алиасов + 5 invalid; expected_funding_cost factor 3.0/4.5 + zero hold + negative fr + invalid bars + zero interval; adjust_tp 4 направления×знака funding + zero hold + zero fr + aliases + invalid + returns float; modifier 4 extreme×direction + at-threshold (strict >/<) + below-threshold matrix 5 значений + NaN/None → 1.0 + custom threshold + invalid threshold + invalid direction). 64/64 green, 376/376 overall."
    status: completed
  - id: funding-cycle-alignment
    content: "Фаза 2.3: Funding Cycle Alignment — AVOIDANCE ONLY. СТАТУС (10.05.2026): ✅ done (runtime + lockout). Live integration в live_monitor отложена до Фазы 6.0 paper trading — без активной сигналки её делать бессмысленно. (A) trading/funding_timer.py: FundingCycleManager(avoid_window_min=15, resume_delay_min=1, cutoffs_utc=(00:00, 08:00, 16:00 UTC)) — переопределяемые. Методы next_cutoff(now_utc) (строго в будущем; ровно ON cutoff → возвращает следующий, чтобы не блокировать вход на самом моменте); should_delay_entry(now_utc, predicted_funding, side) → (bool, datetime|None) — delay только если ОБА: до cutoff ≤ avoid_window_min И funding на нашей стороне невыгодный (LONG+fr>0 или SHORT+fr<0); в окне с favorable funding — НЕ delay (это бы превратило avoidance в farming, запрещено); evaluate(...) → FundingDelayDecision dataclass с reason для логов. NaN/None/невалидный funding → graceful no-delay. naive datetime трактуется как UTC, tz-aware конвертируется. side aliases (long/buy/1/+1/bull, short/sell/-1/bear). (B) strategy_config.py: FUNDING_AVOIDANCE_WINDOW_MIN=15, FUNDING_AVOIDANCE_RESUME_DELAY_MIN=1, FUNDING_FARMING_ENABLED=False (НАВСЕГДА на VIP 0, разблокировать только вручную при VIP 3+ или native maker rebate), FUNDING_FARMING_MIN_VIP_TIER=3 (явный bar для разблокировки в git blame). ✅ TESTS (10.05.2026): tests/test_funding_timer.py — 31 кейс (construction defaults+custom+sorted cutoffs+validation; next_cutoff: morning/midday/after-16/exactly-on-cutoff/naive→UTC/tz-aware-convert/custom; should_delay_entry: out-of-window/in-window×{LONG,SHORT}×{favorable,unfavorable,zero,NaN,None,garbage}/window-boundary-inclusive 15min/just-outside 16min/aliases LONG-and-SHORT/invalid side; evaluate reason содержит 'out of avoid window'/'favorable'/'defer entry'; end-to-end walk минут вокруг cutoff: -30→OK, -15→defer, -5→defer, =cutoff→next=16:00 OK, +1→OK; SHORT-симметрия). tests/test_no_funding_farming.py — 9 кейсов (BANNED_PATTERNS regex не найдены в trading/+live_monitor+make_predictions+ml_models, scan находит >5 файлов, FUNDING_FARMING_ENABLED is False, FUNDING_FARMING_MIN_VIP_TIER>=3, FUNDING_AVOIDANCE_WINDOW_MIN/RESUME sane bounds, self-check на def/assignment паттернах + комментарий-документация не флагается). 40/40 green, 416/416 overall."
    status: completed
  - id: fractional-diff-bars
    content: "Фаза 3.0: Fractional Differentiation + Dollar/Volume Bars — fracdiff(d=0.35) для memory+stationarity на price/volume/funding/OI features. A/B с dollar/volume/CUSUM bars vs time bars через walk-forward. AFML главы 2 и 5, фундаментальный пропуск в текущей архитектуре."
    status: completed
  - id: real-mtf
    content: "Фаза 3.1: Real Multi-Timeframe (бывшая 5.1) — 4h/1d OHLCV через CCXT + MTF trend consensus filter + MTF features. Перенесена ДО Feature Freeze, потому что добавляет фичи и должна попасть в один bulk-tune."
    status: completed
  - id: multi-horizon
    content: "Фаза 3.2: Multi-horizon (бывшая 5.2) — 4h + 24h + 7d модели + cross-horizon consensus. Перенесена ДО Feature Freeze: multi-horizon расширяет набор моделей/горизонтов → попадает в единый bulk-tune."
    status: completed
  - id: finbert-nlp
    content: "Фаза 3.3: FinBERT NLP (бывшая 6.2) — анализ накопленных заголовков из NewsHeadline, per-asset sentiment. Перенесена ДО Feature Freeze, потому что NLP-фичи добавляются в feature set и должны тюниться в одном bulk-run (к моменту 3.3 накопится ≥ 60-90 дней headlines)."
    status: completed
  - id: ensemble-diversity
    content: "Фаза 3.4: Ensemble Diversity + Regime Routing (бывшая 3.2) — LogReg + LSTM (BiLSTM+Attention) + temperature calibration + dynamic weighting по recent performance. Плюс отдельные pipelines для trending/ranging/volatile режимов с HMM-router (не gate, а маршрутизатор). Ensemble-HMM voting Sharpe 1.68 vs 1.12. LSTM и LogReg — новые модели → ИХ ТЮНИМ В ЕДИНОМ BULK-RUN (Фаза 3.6), не после."
    status: completed
  - id: meta-labeling
    content: "Фаза 3.5: Meta-Labeling (López de Prado, бывшая 3.3) — primary model решает LONG/SHORT (существующий stacking), secondary model (на triple-barrier labels) решает take/skip + bet size. −30-50% false positives, калиброванные probabilities для Kelly. Самый большой одиночный gap. Secondary — отдельная модель (LightGBM/RF) → ТЮНИТСЯ В ЕДИНОМ BULK-RUN (Фаза 3.6)."
    status: completed
  - id: feature-coverage-audit
    content: "Фаза 3.5.1: Feature Coverage Audit — ПОСЛЕДНИЙ чекпоинт ПЕРЕД Feature Freeze. Программно сверить, что ВСЕ признаки, созданные FeatureEngineer (Фазы 2.1a–e, 2.2, 2.3, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5), реально доходят до train_models.fit (X_train.columns) и до live predictions.make_predictions. Проверяет: (1) FeatureEngineer.engineer_features выдаёт ожидаемый набор колонок по каждому блоку (liq_*/ob_*/sent_*/cross_*/onchain_*/mtf_*/horizon_*/finbert_*/fracdiff_*/meta_*); (2) DataTransformer.transform не роняет/не зануляет их; (3) X_train на реальных данных содержит все ожидаемые фичи (без silent-drop из-за тренировочного фильтра на NaN); (4) SHAP baseline покрывает весь feature set (не только легаси); (5) backtest/live parity: precompute_signals_bulk видит те же колонки, что make_predictions (логическое продолжение Фазы 1.4). Новый management command `manage.py audit_feature_coverage` + тест `tests/test_feature_coverage.py`. Единый источник истины — реестр ожидаемых фич `ml_models/feature_registry.py` с метаданными (блок, фаза, обязательность). БЛОКЕР Фазы 3.6: bulk-tune на неполном feature set = выбросить время на ветер. РЕАЛЬНЫЙ АУДИТ: статического TREE/LSTM_FEATURES_TEMPLATE в коде НЕТ — DataTransformer.fit берёт все числовые колонки динамически, поэтому риск 'забыли в шаблон' отсутствует. Реальный риск — внешний блок не сработал, т.к. build_unified_dataframe не отдал source-колонки. Аудит ЗЕЛЁНЫЙ: 75 mandatory-фич в 9 блоках, все доходят до X_train + переживают трансформер + стабильная схема (live-парити)."
    status: completed
  - id: math-wavelet-features
    content: "Фаза 3.5.2: Causal Wavelet Multi-Resolution features — последний слой фич ПЕРЕД Feature Freeze. СТАТУС (30.05.2026): ✅ done + tests. Мотивация: цена = тренд(low-freq)+mid-scale vol+HF-шум; fracdiff(3.0) делает ряд стационарным но НЕ разделяет масштабы. Источники: Wavelet-enhanced multimodel framework (ScienceDirect 2025, −20-40% ошибки на RF/SVR/LSTM/GRU), DecoKAN (arxiv 2512.20028 дек.2025, DWT+KAN на BTC/ETH превзошёл baseline). ⚠️ LOOK-AHEAD: классический DWT/MODWT-MRA на всём ряде НЕ causal (симметричный/периодический padding затягивает будущее в правый край — Percival&Walden 2000, 0zean/MODWT-MARS); реализация считает edge-разложение по trailing-окну [i-W+1..i] с mode='zero' (правый край=нули). ml_models/wavelet_features.py (add_wavelet_features, db4 level3 окно64, per-bar по (series,chunk_id)): фичи wav_lf_ratio/wav_hf_ratio/wav_energy_d2_ratio/wav_energy_d3_ratio/wav_entropy(0..1)/wav_trend_dev/wav_trend_regime/wav_noise_regime. Dep PyWavelets 1.9.0 (чистое колесо, в requirements); при отсутствии — no-op+warning. Флаг ENABLE_WAVELET_FEATURES (default True). FeatureEngineer.create_wavelet_features после create_fracdiff_features. ✅ tests/test_wavelet_features.py — 14 кейсов (no-op/empty/missing/too-short; energy-ratios sum→1 при level3; entropy∈[0,1]; warm-up NaN; гладкий тренд→высокий lf vs шум→выше hf; LOOK-AHEAD: значение бара i стабильно при добавлении будущих баров; chunk-boundary resets window)."
    status: completed
  - id: math-signature-features
    content: "Фаза 3.5.3: Depth-2 Path Signatures (Lévy area) — ПЕРЕД Feature Freeze. СТАТУС (30.05.2026): ✅ done + tests. Теория грубых путей (Terry Lyons 1998): площадь Леви A_XY=½∮(X dY−Y dX) кодирует форму/кривизну траектории (ускорение тренда, lead-lag цена↔объём, ложные пробои) — ортогонально значениям индикаторов в точке. Источники: Benth/Harang/Straum 2026 (полиномы от сигнатуры универсально аппроксимируют функционалы путей Ито), arxiv 2505.05332 (segmented signatures улучшают Sharpe в pair-trading), CFA Institute 2025 (сигнатурные фичи дают более ранние сигналы на FX). ml_models/signature_features.py (add_signature_features окно24): depth-2 руками на NUMPY (без iisignature/signatory — НЕ тянем C++ компиляцию на Windows), каналы нормируются внутри окна. Фичи: sig_total_return(level-1)/sig_levy_price_time(выпуклость)/sig_levy_price_volume(lead-lag vol↔price)/sig_path_length/sig_curvature_sign. Lévy area translation-invariant (отсчёт от старта пути → прямая=0, петля=охваченная площадь). Флаг ENABLE_SIGNATURE_FEATURES (default True). ✅ tests/test_signature_features.py — 14 кейсов (_levy_area прямая→0/петля≠0/1-точка NaN; no-op; total_return=Σlogret; постоянный дрейф→curvature≈0; path_length≥0; curvature_sign=sign(levy); LOOK-AHEAD стабильность; chunk reset)."
    status: completed
  - id: math-ou-features
    content: "Фаза 3.5.4: Ornstein-Uhlenbeck Mean-Reversion / Half-Life — ПЕРЕД Feature Freeze. СТАТУС (30.05.2026): ✅ done + tests. Дискретный OU=AR(1): φ=e^(−θΔt), θ=−ln φ, half_life=ln(2)/θ, μ_eq=a/(1−φ). Даёт то, чего НЕТ у RSI/BB — скорость возврата к среднему + теоретический MR z-score. half_life фильтрует (2–48h торгуемо, >168h ждать бессмысленно), φ→1 = трендовый/импульсный режим. Источники: QuestDB/Tradewink 2025 (half-life=ln2/θ стандарт pairs-trading). ml_models/ou_features.py (add_ou_features окно72): rolling AR(1) через rolling-суммы (closed-form OLS, без statsmodels на каждом баре — векторно), chunk-aware. Фичи: ou_phi/ou_theta/ou_half_life(капнут 1000)/ou_zscore/ou_equilibrium_dev/ou_is_mean_reverting/ou_is_trending(φ≥0.98). Флаг ENABLE_OU_FEATURES (default True). ✅ tests/test_ou_features.py — 11 кейсов (no-op; AR(1)-recovery ou_phi≈заданный φ; MR-флаг+half_life для φ=0.5; random walk vs MR распределение φ/half_life; zscore-знак=знак dev; look-ahead стабильность; chunk reset). NB: жёсткий unit-root флаг ненадёжен в конечной выборке (проблема ADF) — ценность во φ/half_life. ИТОГ 3.5.2-3.5.4: 20 новых фич в registry (wavelet8/signature5/ou7), audit_feature_coverage ЗЕЛЁНЫЙ (95 mandatory в 12 блоках, 338 колонок), pytest 714 (+33)."
    status: completed
  - id: feature-freeze-and-tuning
    content: "Фаза 3.6: 🚪 FEATURE FREEZE GATE + 🎯 SINGLE-PASS BULK HYPERPARAMETER TUNING (бывшая 3.0.5, расширенная) — ПЕРЕЛОМНАЯ ТОЧКА. До этого момента (Фазы 0 → 3.5) добавляем/удаляем features и новые модели (LSTM / LogReg / Meta-secondary) СКОЛЬКО УГОДНО с default/cached hyperparams (force_retune=False). После Фаз 0→3.5 (весь feature set + все модели финализированы) замораживаем список признаков и запускаем ОДИН большой Optuna run. [DEV MODE 18.04.2026] Scope dev: 3 пары (BTC/ETH/SOL) × 7 моделей × 3 горизонта = 63 studies, wall-time ~12-18h. Scope prod (после Фазы 6.0): 21 × 7 × 3 = до ~441 studies, wall-time 5-7 суток. ВАЖНО: из 7 моделей полноценный Optuna нужен ТОЛЬКО 5 — XGB / LightGBM / CatBoost / LSTM / Meta-secondary (у них 6-10 значимых hyperparams). LogReg и Stacking meta имеют всего 1-2 параметра (C + penalty), для них достаточно shallow grid-scan 5-10 значений C × {l1,l2} = ≤ 20 trials, полный Optuna — overkill. Это сокращает wall-time на 25-30%. Новый модуль ml_models/bulk_tuner.py + manage.py bulk_tune_all с (a) Optuna RDB-storage (SQLite) для устойчивости и параллелизма, (b) resume-from-checkpoint если процесс упал, (c) warm-start сестринскими парами (BTC best_params → enqueue_trial для ETH/SOL/…) и horizon-sharing (24h → warm-start 7d), (d) early-stopping per-study (прогресс флет 30 trials из 100 → закрыть), (e) wall-time cap 2h/study, (f) pre-gate audit_feature_coverage --strict из Фазы 3.5.1 (без полного feature registry coverage bulk-tune НЕ стартует). Итог: ОДИН проход на все данные, затем все последующие авто-ретрейны используют force_retune=False (cached params) до следующей значимой Feature Freeze. Точечный shallow retune (20 trials) только при drift alert для конкретной (currency, horizon, model). СТАТУС (30.05.2026): ✅ КОД ГОТОВ К ЗАПУСКУ (перебор запускает пользователь ~7 июня). После добавления math-блоков 3.5.2-3.5.4 (feature set финализирован): (1) FEATURE_FREEZE_VERSION bump'нут 2026.04.17 → 2026.05.30 (студий/снапшота раньше не было, zero-risk); (2) snapshot создан hyperparams/features_snapshot_2026.05.30.json (334 feature-колонки, hash a055c01f); (3) ОБА pre-gate проверены зелёными: GATE1 audit_feature_coverage OK (95 mandatory), GATE2 feature_freeze ok (334 feat); (4) bulk_tune_all --dry-run корректен (3×3×3=27 studies dev-scope); (5) фикс: bulk_tune_all переводит stdout/stderr в UTF-8, чтобы Windows-консоль (cp1251) не падала на emoji в INFO-логах FeatureEngineer и не спамила stacktrace на каждую строку. Полный pytest 714 зелёный. КОМАНДА ЗАПУСКА (7 июня): python manage.py bulk_tune_all (--warmup для пробного 50-trial прогона). Если до запуска состав фич изменится → freeze_features --force (пересоздать snapshot) ИЛИ bump версии."
    status: pending
  - id: shap-monitoring
    content: "Фаза 3.7: Alpha Decay & Drift Pipeline (бывшая 3.1) — SHAP baseline + drift detection + IC (Information Coefficient) 30d + PSI per feature (>0.2 warn, >0.4 alarm) + PELT change-point detection на IC. SHAP = structural drift, IC = performance drift — разные диагностики. Идёт ПОСЛЕ Feature Freeze, чтобы SHAP baseline снимался с финальных tuned моделей."
    status: pending
  - id: anti-cascade
    content: "Фаза 4.1: Multi-layer circuit breaker — 6 layers: daily P&L, drawdown, consecutive loss, vol spike, cascade, API health"
    status: pending
  - id: dynamic-trailing
    content: "Фаза 4.2: ATR-based Chandelier trailing + regime-adaptive lock ratios + partial profit-taking + per-asset calibration"
    status: pending
  - id: intelligent-stop-placement
    content: "Фаза 4.2b: Intelligent Stop Placement — mental stops (бот закрывает сам, SL не на бирже), randomized ±10% ATR jitter, logical placement (под structure, not round numbers), SL-avoidance зоны на liq clusters. Jane Street/Jump pros hard stops не используют."
    status: pending
  - id: kelly-sizing
    content: "Фаза 4.3: Adaptive Kelly Position Sizer — half-Kelly + vol/conf/DD scaling + correlation adjustment"
    status: pending
  - id: portfolio-layer-hrp
    content: "Фаза 4.4: Portfolio Optimization Layer — Hierarchical Risk Parity (HRP) allocation across pairs + dynamic correlation regime (accumulation 0.5-0.7 / rally 0.7-0.85 / crash 0.85+) + BTC-hedge layer автоматический в risk-off. В crash correlation уходит в 1.0, диверсификация не работает без hedge. + COPULA TAIL-DEPENDENCE (матанализ, добавлено 30.05.2026): Pearson-корреляция симметрична и не различает совместный рост vs совместное падение; у BTC/ETH lower-tail dependence (совместные краши) сильнее upper-tail (Annals of Applied Stats 2022; Bayesian mixture copula 2025). Применять при НЕСКОЛЬКИХ открытых позициях: если пара в lower-tail зоне → нельзя открывать обе на полный Kelly (зависимость делает их не-независимыми). Это продолжение Kelly из 3.5 на многопозиционный случай — инструмент SIZING/RISK, НЕ фича (поэтому здесь, а не в feature set). Реализация: Clayton/Student-t copula tail-dependence λ_L через scipy/statsmodels или copulas lib; correlation-adjustment в Kelly заменить/дополнить на tail-aware."
    status: pending
  - id: exit-policy-rl
    content: "Фаза 4.5: Separate Exit Policy (RL-based) — PPO policy π(a|s_t) per bar после входа, actions={hold, tighten_trail, partial_close_25/50%, full_close}. Chandelier = safety net, RL = active profit-taking. Research Tr8dr: 81% entry accuracy но 60-150% mean profit upside теряется из-за heuristic exits."
    status: pending
  - id: execution-layer
    content: "Фаза 5.1: Execution Layer (бывшая 6.4) — Maker-Taker optimization (post-only limit entries, 60% экономии на комиссиях), TWAP/VWAP slicing для крупных ордеров, Post-trade TCA на Bybit execution API, VPIN toxicity detection. 'Execution innovation cycle' = скрытый основной источник alpha у institutional. Перенесена ДО Paper Trading: paper-раунд должен тестить финальный execution stack, иначе потребуется второй круг paper после перехода с taker-only на maker-post-only."
    status: pending
  - id: adversarial-detection
    content: "Фаза 5.2: Adversarial Detection (бывшая 6.5, без wash volume filter — он уже в 1.0) — spoofing detector (walls появились-отменились < 10 сек), pump-and-dump avoidance (volume spike > 10x baseline на low-cap), Telegram kill switch commands (/pause, /close_all, /resume). Перенесена ДО Paper Trading — защитные механизмы должны быть в paper-раунде."
    status: pending
  - id: paper-trading
    content: "Фаза 6.0: Paper Trading Infrastructure — Bybit Testnet 4-8 недель ПЕРЕД live. Compare paper vs backtest (divergence > 20% = не запускать live). Industry standard phase, пропуск которой типичная ошибка retail-ботов. К моменту 6.0 все features + все модели + execution layer + adversarial защита уже реализованы и зафиксированы."
    status: pending
  - id: model-ab-testing
    content: "Фаза 6.1: Champion-Challenger deployment — shadow mode + auto-promote/rollback + performance gate. Финальный gate перед live деплоем."
    status: pending
  - id: addendum-2026-06-16-overview
    content: "[ДОПОЛНЕНИЕ 16.06.2026] Research-проход (web 2024-2026 + adversarial-сверка с кодом) перед Feature Freeze. Владелец одобрил Группы A/B/C целиком, КРОМЕ A2 Binance top-trader L/S (регион-блок Binance data API → скип, невелика потеря); D/E — выборочно по ROI. Полная спецификация — в body-секции «[Дополнение 16.06.2026] Новые источники, фичи и инструменты (Группы A/B/C/D/E)». Все новые фичи строятся как блоки 3.5.2-3.5.4: look-ahead-safe (только trailing-окно) + chunk-aware (reset на границах chunk_id, non-24/7) + ENABLE_-флаг (default зависит от группы) + registry + тесты (no-op/schema/look-ahead/chunk). Перед bulk-tune (3.6): новые блоки → feature_registry.py, audit_feature_coverage --strict ДОЛЖЕН остаться зелёным, FEATURE_FREEZE_VERSION bump + freeze_features --force. NB: 7 июля — мягкий дедлайн (владелец и так не успевает), но коллекторы Группы A стартуем оперативно, т.к. их данные НЕ бэкфиллятся."
    status: pending
  - id: addendum-a1-orderbook-ofi
    content: "Группа A1 — Order Flow Imbalance (Cont-Kukanov). ВРЕМЯ КРИТИЧНО: L2-дельты не бэкфиллятся. Сейчас OrderbookSnapshot пишет только агрегаты (imbalance/depth/microprice) раз в ~60с → честный многоуровневый OFI не восстановить. Сделать: добавить в orderbook_collector сохранение per-level массивов bid/ask (price+size, top-N=10) ЛИБО как минимум best-level (best_bid/ask px+sz) для best-level OFI + ΔTotalBidDepth/ΔTotalAskDepth для depth-OFI. Фичи (Фаза 2.1b): ofi_best, ofi_topN, ofi_zscore (trailing chunk-reset), ofi_ma_6h, ofi_sign_persistence. Ортогонально статичному ob_pressure_score (ПОТОК vs УРОВЕНЬ). Куда: коллектор=Фаза 0 (срочно), фичи=Фаза 2.1b."
    status: pending
  - id: addendum-a3-coinbase-premium
    content: "Группа A3 — Coinbase Premium Index (self-computed via ccxt). Новый коллектор: добавить exchange coinbase в ccxt, public fetch_ticker BTC/ETH/SOL-USD каждый тик, premium_bps = (cb_usd - offshore_usdt)/offshore_usdt*1e4 (offshore = Bybit/Binance цена, уже тянется). Хранить новую модель CoinbasePremium(symbol, ts, cb_price, offshore_price, premium_bps) ИЛИ в существующую cross-asset таблицу. Ряд НЕ бэкфиллится (point-in-time) → стартовать сейчас; цены sub-second, любая частота ок. Фичи (Фаза 2.1c): premium_bps, premium_ma_4h/24h, premium_zscore (chunk-reset), premium_streak, premium_sign_flip. Ортогонально funding/ETF-flows(T+1)/cross-asset. Прокси спроса институционалов США. Коллектор=Фаза 0, фичи=Фаза 2.1c."
    status: pending
  - id: addendum-a4-deribit-options
    content: "Группа A4+C2 — Deribit options-implied (BTC/ETH только, SOL опционов нет). Новый коллектор deribit_options_collector (ccxt/публичный REST, без ключа). (A4, live-only, копить сейчас): 25-delta risk-reversal (Call IV - Put IV) + put/call OI из public/get_book_summary_by_currency, сгруппировать по ближней экспирации. (C2, бэкфиллится до 2021): DVOL через public/get_volatility_index_data (resolution 1D/3600). Модель OptionsImplied(symbol, ts, dvol, skew_25d, pc_oi_ratio, ...). Фичи (новый блок «options-implied», Фаза 2.1f): dvol_level, dvol_zscore, dvol_change, vrp = dvol - realized_vol (variance risk premium — ключевая), skew_25d, skew_zscore, pc_oi_ratio. Ортогонально: implied=forward-looking (ATR/wavelet=backward); skew=хвостовой риск (vs линейное перп-позиционирование). Коллектор=Фаза 0 (skew срочно, DVOL бэкфилл), фичи=Фаза 2.1f."
    status: pending
  - id: addendum-b1-range-vol
    content: "Группа B1 — range-based оценки волатильности (Garman-Klass / Rogers-Satchell / Parkinson). Из готового 1h OHLC, low-cost, бэкфиллится. У create_volatility_features сейчас только close-to-close std + ATR (ATR=уровень true range, НЕ оценка дисперсии; range-оценки в 5-7x эффективнее). Для 24/7 крипты нет overnight gap → GK/RS лучше, Yang-Zhang почти не добавляет (open-jump член), но добавить как опцию. Новый модуль ml_models/range_vol_features.py (add_range_vol_features) + create_range_vol_features wrapper + ENABLE_RANGE_VOL_FEATURES. Фичи: rv_parkinson, rv_garman_klass, rv_rogers_satchell, их ratio к close-to-close std (vol-of-vol proxy). Куда: новый под-блок волатильности перед freeze (Фаза 3.5.5)."
    status: pending
  - id: addendum-b2-perp-basis
    content: "Группа B2 — perp-spot basis + cross-venue funding term structure. Почти всё из готового: mark_price_at_funding (FundingRatePrecise, Bybit/Binance/OKX) + spot OHLCV. Фичи (расширение Фазы 2.2 funding): perp_basis = (mark-spot)/spot, basis_annualized = funding*periods/yr, funding_dispersion (std по 3 биржам), basis_zscore (chunk-reset), basis_momentum, contango/backwardation regime flag. Бэкфиллится из хранимой истории. Ортогонально самому funding (basis=уровень премии, не ставка). «Один из чистейших индикаторов настроений фьючерсного рынка». Куда: Фаза 2.2."
    status: pending
  - id: addendum-b3-ssr-nvt
    content: "Группа B3 — SSR (Stablecoin Supply Ratio) + NVT/NVT-Signal. Ноль новых коллекторов, всё из готового. SSR = BTC mcap (CoinGecko) / total stablecoin supply (DefiLlama). NVT = mcap / on-chain transfer volume; NVT-signal = mcap / 90d-MA transfer value (CapMrktCurUSD + TxCnt/transfer value из CoinMetrics community). Фичи (расширение Фазы 2.1e on-chain): ssr, ssr_zscore, ssr_oscillator (отклонение от 200d тренда), nvt, nvt_signal, nvt_zscore. Полностью бэкфиллятся + look-ahead-safe + chunk-aware. Самая дешёвая добавка. Куда: Фаза 2.1e."
    status: pending
  - id: addendum-b4-hurst-entropy
    content: "Группа B4+B5 — Hurst exponent / fractal dimension + энтропия доходностей (permutation/sample). Из OHLC, мат-блок как 3.5.2-3.5.4. Hurst НЕ дубль OU: OU=скорость возврата (theta/half_life/phi=AR1), Hurst=долгая память/персистентность через self-similarity scaling (другой матобъект; для BTC H~0.32 антиперсистентность, дрейф к 0.5 = эффективность). Permutation/sample entropy = предсказуемость ряда доходностей (НЕ дубль wavelet-энтропии = энтропия энергии по полосам — но проверить коллинеарность). Новый модуль ml_models/complexity_features.py + ENABLE_COMPLEXITY_FEATURES. Фичи: hurst_rs, fractal_dim, perm_entropy, sample_entropy. Куда: мат-блок (Фаза 3.5.6). Приоритет умеренный."
    status: pending
  - id: addendum-c1-miner-onchain
    content: "Группа C1 — Bitcoin miner economics (mempool.space + blockchain.info, free, без ключа, история на годы → бэкфиллится). Новый коллектор miner_collector: hashrate, difficulty, mempool fees/size. Фичи (расширение 2.1e, BTC-макро, раздаётся на ETH/SOL как фон): hash_ribbon (30d vs 60d MA hashrate → miner_capitulation флаг), difficulty_change, mempool_congestion (median fee zscore + mempool vbytes zscore), fee_to_reward (стресс майнеров → риск форс-продаж). Look-ahead-safe MA + chunk-reset; медленная daily-метрика → PC-off gaps легко добиваются бэкфиллом. Коллектор=Фаза 0 (можно не срочно — бэкфилл), фичи=Фаза 2.1e. Приоритет умеренный."
    status: pending
  - id: addendum-d1-uniqueness-weights
    content: "Группа D1 (МЕТОДОЛОГИЯ, включаем, ЖЕЛАТЕЛЬНО ДО bulk-tune) — AFML веса уникальности/конкуррентности меток + (опц.) sequential bootstrap. Primary-метки fixed-horizon shift(-24), горизонт 24 бара → сильно перекрываются (нарушение IID). Сейчас sample_weights = class-balance*time-decay*regime*trend, БЕЗ avgUniqueness (López de Prado Ch.4). Интеграция: новый ml_models/sample_uniqueness.py (compute label spans [t0,t1] из горизонта; concurrency count по барам; avgUniqueness per label; вес = avgUniqueness, домножается на существующий sample_weights_final в train_models.py ~826 + meta_labeler.fit). ENABLE_UNIQUENESS_WEIGHTS флаг для A/B. Профит: меньше переобучения на дублирующейся информации, честнее важность фич и КАЛИБРОВКА вероятностей (кормит Kelly). Проверка: WF A/B (флаг on/off) на BTC/ETH/SOL — сравнить OOS F1/precision, Brier/calibration error, CSCV PBO, Deflated Sharpe; затем paper champion-challenger. Куда: Фаза 3.5 + train pipeline."
    status: pending
  - id: addendum-d2-deflated-sharpe
    content: "Группа D2 (МЕТОДОЛОГИЯ, включаем, дёшево) — Deflated Sharpe Ratio (DSR). Есть CSCV/PBO, но DSR нет. DSR корректирует Sharpe на число испытаний + skew/kurtosis — критично т.к. bulk-tune = сотни Optuna trials (selection bias). Интеграция: функция в walk_forward / ValidationGate (число trials = N из Optuna study; вход — OOS returns фолдов). Добавить как поле в WalkForwardResult + строку в gate (DSR>0 при заданной N как мягкий критерий). Профит: защита от «лучший trial = удача». Проверка: применять к bulk-tune результатам — studies с высоким PBO/низким DSR не промоутить. Куда: Фаза 1.3/3.6 (gate) + 3.7."
    status: pending
  - id: addendum-d3-conformal
    content: "Группа D3 (МЕТОДОЛОГИЯ, включаем за флагом, приоритет умеренный) — conformal prediction для калиброванной неопределённости. Сейчас точечная калибровка (temperature/isotonic). Conformal (split/Mondrian) даёт множества/интервалы с гарантией покрытия → честная неопределённость в Kelly (шире интервал = меньше ставка). Интеграция: тонкий слой поверх калиброванных proba (nonconformity на purged calibration hold-out, как уже выделен в 3-level split), ENABLE_CONFORMAL флаг; на старте только логировать ширину/покрытие, в sizing включать после paper-валидации. Профит: Kelly с учётом неопределённости, не только точечной p. Проверка: coverage на OOS = заявленному (напр. 90%); paper A/B sizing с/без. Куда: Фаза 3.4 (калибровка) → 4.3 (sizing)."
    status: pending
  - id: addendum-d4-extra-methodology
    content: "Группа D4 (МЕТОДОЛОГИЯ, ВКЛЮЧАЕМ): (a) MDA / clustered feature importance под purged CV — сейчас только corr/variance/collinearity фильтры; MDA нужен для верификации НОВЫХ фич (доказать вклад, а не коллинеарность) → встроить в Фазу 3.7 + 3.5.1; (b) trend-scanning labels (AFML) — флаг-эксперимент ENABLE_TREND_SCAN_LABELS, альтернативный генератор primary-меток, A/B vs fixed-horizon на BTC/ETH/SOL, в live только если OOS строго лучше (Фаза 3.5). ОТКЛОНЕНЫ (см. раздел «Неподходящие»): CPCV (purged-WF+CSCV+DSR уже закрывают, тяжелее); quantile/distributional голова (conformal+vol-targeting дешевле, ROI ниже). Куда: Фаза 3.5.1/3.7/3.5."
    status: pending
  - id: addendum-e1-vol-targeting
    content: "Группа E1 (РИСК, включаем) — volatility-targeting sizing (размер ~ 1/прогноз-vol). Сейчас фикс POSITION_SIZE_PCT=0.08 + Kelly по p + leverage-by-strength; НЕТ масштабирования по прогнозной волатильности. Нужен прогноз vol (HAR-RV из B1/realized компонент или лёгкий GARCH) — он же полезен как фича. Интеграция: target_vol константа; size_mult = clip(target_vol / forecast_vol, lo, hi); умножается на Kelly-fraction в position_sizing.py. Профит: стабилизирует риск на сделку, улучшает risk-adjusted (Sharpe/Calmar) — сильная доказательная база. Проверка: backtest/paper A/B vs baseline — realized vol позиций ближе к target, Sharpe/Calmar выше, maxDD ниже. Куда: Фаза 4.3."
    status: pending
  - id: addendum-e2-cvar-cdar
    content: "Группа E2 (РИСК, включаем, умеренный) — CVaR/CDaR drawdown-control sizing (open-source ref: oronimbus/drawdown-control). Portfolio-tail ограничение на размер, отличается от линейного DD-throttle (уже в плане Kelly) и от HRP. Интеграция: поверх HRP+copula (Фаза 4.4) — ограничение суммарного риска по CVaR/CDaR таргету при нескольких позициях. Профит: контроль хвоста просадки на portfolio-уровне. Проверка: paper/backtest — фактический maxDD/CDaR не превышает таргет, Calmar выше baseline. Куда: Фаза 4.4 (+ 4.1)."
    status: pending
  - id: addendum-e4-markout
    content: "Группа E4 (ИСПОЛНЕНИЕ, включаем — ВАЖНО на VIP 0) — markout / adverse-selection кривая для решения maker-vs-taker. Markout = (mid через t сек после fill - fill price) со знаком стороны; отрицательный markout = adverse selection (нас выбирают информированные). Прямо влияет на fee-экономику (round-trip 0.075% taker vs maker rebate). Интеграция: в TCA-аналайзер (Фаза 5.1) считать markout по горизонтам 5s/30s/60s из execution-данных; правило maker-first если ожидаемый markout-cost < экономии на комиссии, иначе taker. Профит: меньше скрытых потерь на исполнении (institutional 'execution = 70-80% alpha'). Проверка: paper — сравнить realized cost (slippage+fee+markout) maker-first vs taker-only; A/B. Куда: Фаза 5.1 (TCA). NB: E3 Almgren-Chriss — ОТКЛОНЁН (см. раздел «Неподходящие»: при малом размере VIP0 market impact мал, ROI низкий)."
    status: pending
  - id: addendum-verification-framework
    content: "[ДОПОЛНЕНИЕ 16.06.2026] Общая методология верификации «инструмент даёт профит, а не тянет вниз» (для ВСЕХ новых фич/инструментов, не только этих). 4 уровня: (1) PRE-FREEZE feature-level: ablation через ENABLE_-флаг (WF с/без блока на BTC/ETH/SOL), IC фичи к forward-returns, MDA/clustered importance под purged CV (D4a), PSI-стабильность, коллинеарность к существующим. (2) BACKTEST/WF: A/B с/без — OOS F1/precision/Sharpe/PF/maxDD, CSCV PBO, Deflated Sharpe (D2). (3) PAPER (Фаза 6.0): champion-challenger shadow A/B, divergence<20%, ablation в paper. (4) LIVE: champion-challenger постепенно, мониторинг IC-decay/PSI/PELT (Фаза 3.7), kill-switch при деградации. Для риск/исполнения (D1/E1/E2/E4): метрики realized slippage/markout, Sharpe/Calmar, maxDD/CDaR, fee-ratio — всегда A/B vs baseline. Принцип: ни одна добавка не идёт в live без прохождения уровней 1-3. Куда: сквозная (3.5.1/3.7/6.0/6.1)."
    status: pending
  - id: addendum-2026-06-17-bulktune-readiness
    content: "[ДОПОЛНЕНИЕ 17.06.2026] Подготовка к Фазе 3.6 + scope (Вариант А). Полная спецификация — в body-секции «[Дополнение 17.06.2026] Подготовка к Фазе 3.6». СДЕЛАНО: исправлены 3 блокера перебора (param_grids KeyError в objective; устаревший кэш best_params → флаг bulk_tune_all --force-retune; merge_asof 'left keys must be sorted' в build_unified_dataframe → сортировка по date) + DVOL backfill 42д→3г (daily+continuation) + Deflated Sharpe D2 (deflated_sharpe.py). Scope: добавлены Optuna-гриды LogReg (tree_models train_model_on_fold + objective routing) и LSTM (sequence-track _lstm_fold_loss); meta-secondary ОТЛОЖЕН до 6.0 (MetaLabeler ещё не в train_all_models); stacking-meta авто-выбирается advanced_stacking. CSV пересозданы (308 кол.), freeze 2026.06.17 (410 фич), audit OK 128, pytest 807. ЗАПУСК: warm-up `bulk_tune_all --warmup --force-retune` сейчас; ПОЛНЫЙ перебор ~17 июля (после ~30д накопления live-фич) `bulk_tune_all --force-retune --models xgb,lgb,catboost,logreg,lstm --horizons 4h,24h,7d` (45 studies) — сначала освежить prepare_data + audit. Резюм после выключения ПК = та же команда из корня crypto_project."
    status: pending
isProject: false
---

# Максимальный анализ пробелов сигнальной стратегии

## ⚠️ ВНИМАТЕЛЬНО К ПРОЧТЕНИЮ ПЕРЕД РАБОТОЙ С ПЛАНОМ

> Этот блок фиксирует операционные ограничения проекта, чтобы любой новый диалог (Cursor, subagent) сразу понимал контекст и не предлагал того, что противоречит договорённостям с владельцем.

### 🖥️ Окружение: НЕ 24/7 (ПК, не сервер)

**Это домашний ПК пользователя, работает примерно 9:00 → 22:00–23:00 local (с перерывами, иногда выключается днём).** Хостинга сейчас нет и не планируется, пока система не начнёт приносить деньги. Переезд на сервер — **после** paper trading (Фаза 6.0) и положительного live-результата, не раньше.

### ✅ Что в плане уже учитывает non-24/7 режим


| Этап                                   | Учёт non-24/7                                                                                                                                                                                                                                                               | Где                                  |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| Сбор данных (сейчас)                   | Дыры штатны. `DataQualityValidator` детектит `stale_data` + gap события и пишет в `DataQualityEvent`. Первый прогон `check_data_quality` (17.04.2026) корректно поймал 2 critical события stale после ночного простоя.                                                      | Фаза 1.0 — ✅ DONE                    |
| Обучение моделей                       | «Сшивание» датасета: forward-fill для макро/sentiment (SPX/DXY/VIX/Fear&Greed), reset rolling-окон при gap > 5 мин, chunking для LSTM по границам отключений. Walk-Forward покрывает дырявые данные. `is_retrain_allowed` блокирует ретрейн если quality_score ниже порога. | Фаза 2.1 (reshape) + Фаза 1.0 (gate) |
| Live сигналы                           | `live_monitor._is_data_fresh_enough` → если данные `> MAX_DATA_STALE_MINUTES` (30 мин) сигнал не выдаётся, событие `stale_data` пишется в `DataQualityEvent`.                                                                                                               | Фаза 1.0 — ✅ DONE                    |
| CrossAssetData (yfinance: SPX/DXY/VIX) | Weekends закрыты — делается forward-fill на момент **insert**, не на feature engineering, чтобы не было NaN в Purged CV.                                                                                                                                                    | Фаза 2.1                             |
| Backfill-able данные                   | Всё, что можно подгрузить исторически (CoinGecko `/market_chart`, DefiLlama `/stablecoincharts/all`, FarSide ETF таблица, FundingRate history за месяцы, DerivativesData с 2020 и т.д.) — догоняется разово, дыры от non-24/7 не проблема.                                  | Фазы 0, 2.1e (план)                  |


### ⚠️ Что НЕ закрыто в текущем плане — надо добавить к Фазам 4 / 6 ДО запуска live

Эти нюансы проявятся только в **live-торговле**. На этапе сбора данных и обучения они не мешают. Фиксирую здесь, чтобы не потерять:

1. **Открытая позиция при выключении ПК.** SL/TP на Bybit стоят как conditional orders — это ок (биржа их исполнит). НО:
  - trailing-SL обновляется только когда `live_monitor` запущен — если уехал/выключил, trailing не сдвинется
  - закрытие по opposite signal не сработает
  - circuit breaker (Фаза 4.1) не сработает
  - **Правила, которые надо добавить в Фазу 4.1/4.2:**
    - shutdown-hook: перед выключением ПК все активные trailing-позиции автоматически фиксируют текущий trail как hard-SL на бирже
    - «cutoff time» — не открывать новые позиции позже, чем за N часов до обычного выключения (по дефолту 21:00 local)
    - при старте `live_monitor` — проверка открытых позиций на бирже и восстановление trailing-state из БД (`TradeRecord`)
2. **Funding avoidance (Фаза 2.3) при выключенном ПК.** Если ПК выключен на cutoff (00:00 / 08:00 / 16:00 UTC = 03:00 / 11:00 / 19:00 МСК) — avoidance-логика не работает. Это **не минус, это просто недореализованный edge**: если ПК выкл, то и новых сделок нет, funding платить не с чего. Экономия 2–5%/год реализуется только на части cutoffs, которые выпадают в рабочее время ПК. Принято как есть.
3. **Paper trading (Фаза 6.0) при non-24/7.** 4–8 недель по плану — это календарное время. По факту часов мониторинга будет ~60% (13/24 × 5/7). Если за это календарное окно live-качество не деградирует — ок, выходим в live. Если деградирует только в часы, когда ПК выключен (нет stat evidence) — принимаем это спокойно, потому что те же часы в live с этим аккаунтом тоже не торгуются.

### 🚫 Чего НЕ предлагать в диалогах

- «Подними на AWS/VPS/Hetzner, иначе бот не будет работать» — **не сейчас**. Переезд только после подтверждённой прибыльности live.
- «Включи ПК на 24/7, чтобы не было gap'ов» — электричество/железо/шум, не вариант до прибыльности.
- «Купи Coinglass/Glassnode/CryptoQuant Pro, чтобы закрыть on-chain» — **платные источники исключены из плана навсегда на этой фазе** (см. Фазу 2.1e, раздел «free-only»).
- «Включи funding farming / carry trade» — **запрещено навсегда** при Bybit VIP 0 (см. Фазу 2.3, блок «🚫 Decision: collect/farming-режим УДАЛЁН»). Возврат к вопросу только при VIP 3+ или смене биржи с native maker-rebate.

### 🛠 Процессная специфика Windows venv — «x2 процессов» это норма

**Симптом:** после запуска `_launcher.py` (17 коллекторов + `live_monitor`) `Get-Process python` показывает не 17–18, а **34+ процессов**. Каждый логический коллектор видится в ДВУХ физических python.exe с одинаковой `StartTime`.

**Причина:** `.venv\Scripts\python.exe` на Windows — это **тонкий stub-launcher** от pip/venv, который:

1. Стартует сам (первый python.exe)
2. Читает `pyvenv.cfg` и форкает настоящий системный `C:\Users\…\Python312\python.exe` с правильными `sys.path` (второй python.exe)
3. Первый процесс остаётся живым как родитель — убить его = убить настоящего интерпретатора

**Это не баг, не дубликат запуска, не утечка.** Каждый коллектор всё равно один.

Плюс у каждого watchdog'а есть дочка `manage.py` — итого на один логический коллектор можно увидеть 3–4 строки в `Get-Process python`: `_watchdog.py` (stub + real) + `manage.py ...` (stub + real). Это тоже норма.

**Как корректно считать коллекторы (а не процессы):**

```powershell
# Уникальные коллекторы по имени команды, без stub-дублей:
Get-CimInstance Win32_Process -Filter "Name='python.exe'" `
  | Where-Object { $_.CommandLine -match 'manage\.py\s+(collect_\w+|live_monitor)' } `
  | ForEach-Object { ($_.CommandLine -replace '.*manage\.py\s+([^\s"]+).*', '$1') } `
  | Sort-Object -Unique
```

Ожидаемый результат — **17 строк** (16 коллекторов + `live_monitor`, см. `_launcher.py`). Если видишь 17 — всё ок, х2 физических процессов на каждый — норма.

**Единственный реальный дубликат-алёрт:** если по одному имени команды их видно ≥ 2 в `Get-ScheduledTask` или в `Win32_StartupCommand`. Тогда реально `_launcher.py` стартует несколько раз. Проверено 17.04.2026 — чисто (только `setup_autostart.bat` зарегистрирует `CryptoAnalysis_Autostart` в Task Scheduler, больше ничего).

### 📌 Что делать при старте нового диалога

1. Прочитать этот блок целиком.
2. Прочитать overview + `todos` в YAML-шапке — текущий статус фаз.
3. Если не уверен, собирается ли какая-то метрика — выполнить `python manage.py check_data_quality` и проверить `DataQualityEvent` + посчитать записи в `OnchainData` / `FundingRatePrecise` / `SentimentData`.
4. **Не предлагать решений, требующих 24/7 uptime**, если пользователь явно не скажет «я перехожу на сервер».
5. **Не пугаться x2 python-процессов** — см. блок «🛠 Процессная специфика Windows venv» выше.
6. Прочитать секцию **«[Дополнение 16.06.2026] Новые источники, фичи и инструменты (Группы A/B/C/D/E)»** в конце документа — одобренные владельцем добавления перед Feature Freeze (Группы A/B/C целиком кроме A2 Binance L/S, D/E выборочно). Это активный backlog, ещё не реализован.

---

## Hardware Constraints (RTX 5060 Ti / i5-14600KF / 32 GB RAM)

```
GPU:  RTX 5060 Ti, 16 GB VRAM  → LSTM/TabNet/FinBERT, лимит 50% VRAM (8 GB)
CPU:  i5-14600KF, 6P+8E=14 ядер → tree models n_jobs=8, DataLoader workers=8
RAM:  32 GB                     → datasets + models ~10-12 GB при обучении
Режим: обычная рабочая нагрузка, НЕ 100% — всё в фоне, ПК доступен для работы
Walk-Forward (10 folds): ~30-60 мин CPU 70-80%, GPU 30-40% (только LSTM folds)
Live inference: CPU 2-5%, GPU <1%, RAM 2-3 GB
```

## Аудит кода — 4 критических находки

Глубокий обход `crypto_project/` выявил расхождения между «задекларировано» и «реально работает»:

1. **Backtest рассинхронизирован с live.** `precompute_signals_bulk` в [crypto_project/crypto_analysis/ml_models/predictions.py](crypto_project/crypto_analysis/ml_models/predictions.py) вызывает только `transformer_tree.transform(history.copy())` **без** `FeatureEngineer.engineer_features()`. Сотни колонок, на которых обучены модели, добиваются нулями логикой в `tree_models.py` (стр. 46-70). Live делает полный FE, бэктест — нет. **Все бэктест-метрики до исправления Фазы 1.4 ≈ ложь.** `walk_forward_backtest.py` этим НЕ страдает — там FE вызывается.
2. **5 из 8 коллекторов работают вхолостую для ML.** [preprocess/data_aggregator.py](crypto_project/crypto_analysis/preprocess/data_aggregator.py) не обращается к моделям `OrderbookSnapshot`, `LiquidationData`, `SentimentData`, `NewsHeadline`, `CrossAssetData`, `DerivativesExtra`. Только `MarketData + IndicatorData + DerivativesData + Fear&Greed + EXTERNAL_ASSETS` попадают в unified CSV. Фаза 2.1 должна начинаться с РЕФАКТОРИНГА агрегатора, не с feature engineering.
3. **Мёртвый код в инференсе.** `multi_stacking_`* и `transformer_seq_*` артефакты сохраняются при обучении ([train_models.py](crypto_project/crypto_analysis/ml_models/train_models.py) стр. 754-819), но `predictions.load_model_and_transformer` их **не загружает**. Либо вернуть в pipeline, либо удалить — сейчас просто тратят место и время обучения.
4. `**SIGNAL_ENABLED_LIVE = False` по умолчанию.** В [strategy_config.py](crypto_project/crypto_analysis/trading/strategy_config.py) стр. 44-45 сигнальная live-торговля выключена, `GRID_ENABLED_LIVE = True`. Оправданная параноя, но при рассмотрении плана помни: запуск live = отдельный осознанный флаг + проверка всех gate-условий (Фаза 6.0 paper trading должна пройти успешно).

---

## [Фаза 0] Расширение Data Collection на окне накопления (ДО 7 июля 2026) — ✅ CORE DONE

Статус окна: **собираем с 7 апреля по 7 июля, сейчас 17 апреля — ~80 дней осталось**. Некоторые данные нельзя бэкфиллить (raw trades, incremental orderbook, spoofing events) — их нужно начать собирать сейчас, иначе потом не восстановишь.

### 📊 Статус реализации (обновлено 17.04.2026)


| #     | Пункт                                                            | Что реализовано                                                                                                                                                                                                              | Статус |
| ----- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| **A** | Raw Trades WS stream + Dollar bars + TradeAggregate              | `fetching/trades_collector.py` + модели `TradeAggregate`, `DollarBar`; 21 пара по `CRYPTOPAIRS` (не только `SIGNAL_PAIRS`); per-coin `DOLLAR_BAR_THRESHOLDS`                                                                 | ✅      |
| **B** | On-chain collector (Glassnode / Santiment / CoinGecko / FarSide) | `fetching/onchain_collector.py` + модель `OnchainData`; CoinGecko-proxy + FarSide BTC ETF flows через `cloudscraper` (Cloudflare bypass, новый regex-парсер 2025+)                                                           | ✅      |
| **C** | Funding Rate на точных 8h cutoffs + predicted                    | `fetching/funding_rate_collector.py` + модель `FundingRatePrecise`; собирает с **Bybit + Binance + OKX**, `predicted_rate` + `next_funding_time` + `mark_price_at_funding`                                                   | ✅      |
| **D** | BTC ETF Flows + Stablecoin Supply                                | Интегрировано в `onchain_collector.py` (FarSide + CoinGecko stablecoins)                                                                                                                                                     | ✅      |
| **E** | Orderbook L2 incremental (snapshot + delta)                      | `fetching/orderbook_collector.py`: подписка `orderbook.50.{symbol}`, применение `snapshot`/`delta`, агрегация в features (`imbalance_top1/5/10`, `microprice_bias`, `depth_gradient`)                                        | ✅      |
| **F** | Wall / Spoofing Events Log                                       | `orderbook_collector.py` + модель `WallEvent`; снижены пороги `WALL_MIN_USD_DEFAULT = 75k` с per-coin override для BTC/ETH/SOL/BNB/XRP/DOGE/ADA; `WALL_MIN_LIFETIME_SEC=2.0`                                                 | ✅      |
| **G** | Cross-Exchange Funding (Binance / OKX / Deribit)                 | Покрыто пунктом **C**: одна таблица `FundingRatePrecise` с полем `exchange` для Bybit+Binance+OKX (по 21 символу). Deribit — опционы-специализация, не критично. Данные: Bybit 4221 / Binance 4221 / OKX 2020 строк на 17.04 | ✅      |
| **H** | Borrow / Lending Rates                                           | Nice-to-have, отложен на июнь-июль                                                                                                                                                                                           | ⏸️     |
| **I** | Google Trends via pytrends                                       | `fetching/google_trends_collector.py` + модель `GoogleTrendsData`; исправлена `urllib3 method_whitelist` совместимость, `timeframe` маппинг к поддерживаемым форматам Google                                                 | ✅      |
| **J** | Whale Wallet Transaction Log (Blockchair)                        | Nice-to-have, отложен на июнь-июль                                                                                                                                                                                           | ⏸️     |


**Launcher**: `_launcher.py` запускает 12 коллекторов + `live_monitor`:
`collect_liquidations`, `collect_binance_liquidations`, `collect_orderbook`, `collect_trades`, `collect_extra_derivatives`, `collect_cross_asset`, `collect_sentiment`, `collect_news`, `collect_onchain`, `collect_funding_rates`, `collect_google_trends`.

**Аудит** (из Фазы 0):

- `NewsHeadline.summary` присутствует → FinBERT совместим (Фаза 3.3) ✅
- `OrderbookSnapshot` через `orderbook.50.`* → depth 50 уровней ✅
- `CrossAssetData` — weekends yfinance возвращает NaN; forward-fill будет выполнен в Фазе 2.1 при `build_unified_dataframe` (план уже описывает это).

**Миграция FEAR_GREED** (17.04.2026): выполнена — данные `MarketData.FEAR_GREED` (2993 записи) перенесены в `SentimentData(source='fear_greed', symbol='GLOBAL')`. `data_aggregator` читает `raw_value` из `SentimentData`, `fear_greed_index` сохранён как feature. Полная обратная совместимость с ранее обученными моделями. Management command `migrate_feargreed` идемпотентный.

### 🔴 MUST-HAVE — стартовать в течение недели

**A. Raw Trades WebSocket Stream (`publicTrade.{symbol}`)**

Сейчас есть OHLCV (минутные бары) и orderbook snapshots. Raw trade feed — **третий независимый поток**, без которого невозможны 3 крупных компонента Фаз 3 и 6:

- Dollar bars / volume bars / CUSUM bars (Фаза 3.0)
- VPIN (Volume-Synchronized Probability of Informed Trading) — Фаза 5.1
- Real-time OFI (Order Flow Imbalance) вычисленный из taker flow
- Whale-vs-retail volume distribution (`% volume > $100K` vs `% volume < $1K` per час)

```python
# crypto_project/crypto_analysis/fetching/trades_collector.py (новый)
class TradesCollector:
    """
    Bybit V5 WS publicTrade.{symbol} stream.
    НЕ хранит raw ticks (50-200 GB за 80 дней) — сразу агрегирует в features.

    Dual aggregation:
    1. Dollar-bar accumulator: когда накопилось $X traded → зафиксировать OHLCV-bar + volume distribution
    2. Per-minute aggregate: whale_volume_pct, retail_volume_pct, taker_buy_ratio
    """
    DOLLAR_BAR_THRESHOLD_USD = 100_000  # $100K per dollar-bar для alts, $1M для BTC
    WHALE_THRESHOLD_USD = 100_000
    RETAIL_THRESHOLD_USD = 1_000
```

Django-модели: `DollarBar(symbol, bar_id, open/high/low/close, volume_usd, trade_count, whale_pct, retail_pct, started_at, ended_at)`, `TradeAggregate(symbol, minute_bucket, volume_usd, taker_buy_pct, whale_vol_pct, vpin_bucket_buy, vpin_bucket_sell)`.

**Storage ≈ 2-5 GB за 80 дней** (aggregated only), приемлемо.

**B. On-chain Collector (новый `fetching/onchain_collector.py`)**

Полностью отсутствует в текущей системе. Даёт 24-48h lead перед price action. Все три источника — free tier без кредитки:


| Источник                            | Метрики                                                                                                | Частота                    |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------- |
| Glassnode Free                      | BTC/ETH exchange balance, MVRV Z-Score, NUPL, SOPR, realized cap, active addresses (10 shared metrics) | Daily                      |
| Santiment Free (Sanbase)            | social volume, dev activity, token age consumed, network growth                                        | Daily, limit ~10 calls/day |
| CoinGecko `/global` + `/coins/{id}` | BTC dominance, total mcap, stablecoin market cap, per-coin dev score, circulating supply               | 5 min rate limit           |
| FarSide Investors (public CSV)      | BTC spot ETF net flow per ticker (IBIT/FBTC/GBTC/etc)                                                  | Daily                      |


```python
# Django model
class OnchainData(models.Model):
    symbol = models.CharField(max_length=20)  # 'BTC', 'ETH', 'GLOBAL'
    metric_name = models.CharField(max_length=50)  # 'exchange_balance_btc', 'mvrv_z_score', ...
    timestamp = models.DateTimeField()
    value = models.FloatField()
    source = models.CharField(max_length=20)  # 'glassnode', 'santiment', 'coingecko', 'farside'
    class Meta:
        unique_together = ('symbol', 'metric_name', 'timestamp', 'source')
```

**C. Funding Rate на ТОЧНЫХ cutoffs + Predicted Funding**

Текущий `derivatives_extra_collector.py` ловит funding когда запускается — не точный момент cutoff. Нужно:

- **Cron-задача в 00:00, 08:00, 16:00 UTC** минута-в-минуту → запись `is_cutoff_snapshot=True` в `DerivativesData`
- **Каждые 15 мин**: Bybit `/v5/market/tickers` возвращает `fundingRate` (текущий) + `predictedFundingRate` + `nextFundingTime` → записывать все три поля
- Без точной привязки к cutoffs Фаза 2.3 (Funding Cycle Alignment) не сможет быть реализована — модель не будет знать истинный момент начисления

**D. BTC ETF Flows + Stablecoin Supply**

Можно включить в `onchain_collector`. Daily:

- FarSide Investors CSV (public): `farside.co.uk/bitcoin-etf-flows/` → per-fund net flow
- CoinGecko для USDT/USDC/DAI supply history через `/coins/{id}/market_chart`

Сигнальность: stablecoin supply растёт + exchange inflow падает = накопление liquidity → bullish bias. BTC ETF outflow > $500M/day = institutional capitulation.

### 🟡 SHOULD-HAVE — в течение мая

**E. Orderbook L2 Incremental Updates (vs full Snapshots)**

Проверить текущий `orderbook_collector.py`: подписан на `orderbook.50.{symbol}` — это snapshot с полным refresh. Для правильного **OFI (Order Flow Imbalance)** нужны incremental updates (добавление/изменение/удаление per price level). Bybit V5 поддерживает incremental через тот же канал с protocol snapshot+delta.

Агрегировать каждые 5-10 сек → писать computed features (OFI bucket, microprice drift, queue replenishment rate) в `OrderbookFeatureSnapshot`. Raw updates ephemeral (не хранить).

**F. Wall / Spoofing Events Log**

Детектор в orderbook collector: ордер > 5× avg size уровня → создаёт `WallEvent(symbol, price, size, side, appeared_at)`. При исчезновении: update `disappeared_at`, `was_filled` (bool — удалился сам или сработал).

- Wall → filled = реальная стена покупателя/продавца (magnet для цены)
- Wall → cancelled < 10 сек = **spoofing** (manipulation signal)

Без исторической базы этих событий spoofing-детектор в Фазе 5.2 собрать не удастся.

**G. Cross-Exchange Funding Rates**

Добавить параллельные коллекторы для **Binance Futures** + **OKX** + **Deribit** (все free API). Divergence funding = arb signal + crowding indicator per exchange:

- BTC Bybit +0.01% vs Binance +0.03% = лонги толпятся на Binance → риск long squeeze там сначала
- Расширить `DerivativesData` полем `exchange` или новая таблица `CrossExchangeFunding`

### 🟢 NICE-TO-HAVE — при наличии времени в июне

**H. Borrow/Lending Rates** (Bybit margin + Binance loans, free API)

- Spike в borrow rate = шорты дорожают → закрываются → squeeze imminent

**I. Google Trends via pytrends**

- Weekly search volume для "bitcoin", "ethereum", "altseason"
- Peaks correlate с retail FOMO (contrarian indicator на локальных топах)

**J. Whale Wallet Transaction Log** (Blockchair free API, 1000 calls/day)

- BTC only (blockchain-нативное отслеживание кошельков)
- $1M+ transactions с известных адресов (ETF custodians, биржевые wallets, early BTC millionaires)

### ⚠️ Аудит существующих коллекторов (проверить СЕЙЧАС)

- **NewsHeadline**: сохраняется ли полный текст / summary или только title? Для FinBERT минимум title + lead нужны. Если сейчас только title — добавить поле `body` / `summary` сейчас, иначе потом невосстановимо.
- **SentimentData**: с какой частотой пишется? Если < 4 раза/час — sentiment velocity потом не посчитать. Если источники агрегированы в один score без per-source breakdown — divergence между источниками (LunarCrush vs FNG) не вытащишь.
- **CrossAssetData**: как обрабатываются weekends (SPX/DXY/VIX через yfinance)? Если оставляются дыры — при Purged CV возникнут NaN. Нужен forward-fill на момент insert, не на момент feature engineering.
- **OrderbookSnapshot**: какая глубина уровней хранится? Top-5 или top-50? Для `depth_imbalance_top_10` / `depth_gradient` нужно минимум 10, лучше 50.

### Приоритет реализации Фазы 0

```
Неделя 1 (17-24 апреля):
  A. Raw Trades WS stream         ── БЛОКЕР для 3 crucial features Фаз 3.0, 6.4
  B. On-chain collector (daily)   ── 10 мин работы, 70+ дней накопится до 7 июля
  Audit текущих коллекторов       ── выявить что теряется уже сейчас

Неделя 2 (24 апреля - 1 мая):
  C. Funding cutoff cron
  D. BTC ETF flow + Stablecoin supply (daily)

Неделя 3-4 (май):
  E. Orderbook L2 incremental (если сейчас snapshot-only)
  F. Wall / spoofing events log
  G. Cross-exchange funding

Июнь (при наличии времени):
  H. Borrow rates
  I. Google Trends
  J. Whale wallet log
```

---

## Общая оценка

Система содержит серьёзную архитектуру: 3 gradient-boosting модели + stacking + HMM + regime detector + адаптивные SL/TP + degradation monitoring + per-coin фильтры + grid trading. Это сильнее 90%+ open-source ботов. Но ниже — **26 направлений** (15 изначальных + 11 добавленных после research), по каждому из которых показано как делают лучшие в мире и что конкретно нужно реализовать **на максимум**.

---

## [Фаза 1.0] Data Quality Pipeline — фундамент под всё — ✅ DONE

### 📊 Статус реализации (17.04.2026)


| Требование плана                                                                | Файл / сущность                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Статус |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| Модель `DataQualityEvent`                                                       | `crypto_analysis/models.py` + migration `0011_data_quality_event`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | ✅      |
| `DataQualityValidator` (gaps, IQR+Z outliers, tz/monotonic/dup, cross-exchange) | `preprocess/data_quality.py`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | ✅      |
| `compute_quality_score()` + `is_retrain_allowed()` API                          | `preprocess/data_quality.py`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | ✅      |
| Management command `check_data_quality`                                         | `management/commands/check_data_quality.py`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | ✅      |
| Markdown weekly report                                                          | `logs/data_quality_report_YYYYMMDD_HHMM.md` (генерируется по вызову команды; можно навесить Task Scheduler)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | ✅      |
| Gate в `train_models` (порог 0.90, флаг `--force`)                              | `management/commands/train_models.py`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | ✅      |
| Gate в `live_monitor._evaluate_signal` (stale > `MAX_DATA_STALE_MINUTES`)       | `management/commands/live_monitor.py::_is_data_fresh_enough`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | ✅      |
| Cross-exchange drift через `FundingRatePrecise` (Bybit vs Binance, порог 5 bps) | `check_data_quality._validate_cross_exchange_funding`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | ✅      |
| Wash-volume filter (CoinGecko `adjusted_volume`)                                | Модель `CoinGeckoAdjustedVolume` + migration `0012`. Коллектор `fetching/coingecko_volume_collector.py` + command `collect_cg_volume` (backfill 90d `/market_chart` + live loop 6h через `/tickers`, aggregated adjusted = sum where `is_anomaly=False && is_stale=False`). Добавлен в `_launcher.py`. Валидатор `validate_wash_volume` в `check_data_quality [4/4]` (warn ≥ 2.0, critical ≥ 5.0). Фичи `wash_ratio`, `volume_adjusted_usd`, `volume_wash_penalty` добавлены в `build_unified_dataframe` (merge_asof). Покрытие на старте: 21/21 пар × 90д = 1890 строк raw; adjusted/wash_ratio копятся с 17.04.2026. | ✅      |


**Первый прогон (17.04.2026)** выявил реальные события:

- 2 **critical**: `MarketData` stale 564 мин, `DerivativesData` stale 594 мин (последствия выключенного ПК — именно тот кейс, для которого и строился валидатор) → retrain gate корректно **BLOCKED**.
- 7 **warnings**: gaps по 7 альтам (TON, AVAX, TIA, DOT, INJ, RUNE, UNI) — ожидаемо для периода ночного off-time.
- 2 **warnings**: funding rate drift Bybit vs Binance > 5 bps (не баг, а сигнал crowded positioning — потенциальная feature).

Global quality score `0.9984` — то есть, доля «плохих» записей микроскопическая, но gate всё равно блокирует ретрейн из-за 2 critical (stale) событий. Это желаемое поведение.

**Использование**:

```
python manage.py check_data_quality                  # полный аудит + markdown
python manage.py check_data_quality --lookback 30    # 30-дневное окно
python manage.py check_data_quality --no-persist     # dry-run
python manage.py train_models                        # автоматически проверит gate
python manage.py train_models --force                # обойти gate (warning в лог)
```

---

### Что у вас

Нет систематических проверок целостности данных. `prepare_data` → `data_fetcher` → `preprocess` → `data_aggregator` → CSV без валидации на каждом шаге. Пропуски баров от выключения ПК «сшиваются» в Фазе 2.1, но это только часть проблемы.

### Как делают лучшие

**Принцип "garbage in, garbage out"** ([CoinAPI blog](https://www.coinapi.io/blog/stop-losing-hours-how-dirty-market-data-breaks-quant-trading-and-how-crypto-api-can-fix-it), [dev.to paarthurnax_3f967358857ce](https://dev.to/paarthurnax_3f967358857ce/why-your-crypto-bot-keeps-failing-the-data-quality-problem-and-how-to-fix-it-1f22)) — самая разрушительная ошибка retail-ботов. Production pipelines проверяют:

- **Gap detection**: timestamp_delta > 1.5× expected_interval = missing bar → forward-fill если gap ≤ 30 мин, flag если больше
- **Price outliers**: single-bar extremes от fat-finger / flash crash → IQR rule (value за пределами Q1-3×IQR / Q3+3×IQR) или Z-score > 6 на 30d window → заменить на interpolation или выкинуть
- **Timestamp sanity**: monotonic? no duplicates? всё в UTC с tz-aware?
- **Volume contamination**: 50-80% крипто-volume — wash trade. Для альтов без institutional volume (особенно на маленьких биржах) использовать `adjusted_volume` от CoinGecko (их алгоритм отфильтровывает подозрительный)
- **Cross-exchange cross-validation**: Binance BTC_USDT vs Bybit BTC_USDT close на минутной границе, расхождение > 0.1% = alert (одна из бирж лагает / имеет бага в канале)
- **Automated quality reports** ([Medium dspetukhov](https://medium.com/@dspetukhov/automated-quality-evaluation-of-temporal-data-75f2a6f89627)): per-collector daily markdown report с аномалиями

Готовая библиотека `[gapless-crypto-data` v5.0.0](https://pypi.org/project/gapless-crypto-data/) (production/stable) — gap detection + filling + microstructure enrichment для Binance. Стоит посмотреть как референс.

### Что нужно реализовать

**A. Модуль `preprocess/data_quality.py`:**

```python
class DataQualityValidator:
    """
    Runs at every stage: after fetch, before aggregate, before training, before inference.
    Writes DataQualityEvent records. Blocks downstream if critical.
    """

    GAP_TOLERANCE_MULTIPLIER = 1.5      # timestamp_delta > 1.5x expected = gap
    OUTLIER_IQR_MULTIPLIER = 3.0
    OUTLIER_ZSCORE_THRESHOLD = 6.0
    CROSS_EXCHANGE_TOLERANCE_PCT = 0.001  # 0.1%
    MIN_DATA_QUALITY_SCORE_FOR_RETRAIN = 0.90

    def validate_ohlcv(self, df, symbol, interval) -> ValidationResult: ...
    def validate_derivatives(self, df) -> ValidationResult: ...
    def validate_onchain(self, df) -> ValidationResult: ...
    def cross_exchange_check(self, bybit_df, binance_df) -> list[Event]: ...
    def compute_quality_score(self, symbol, lookback_days=7) -> float: ...
```

**B. Django модель `DataQualityEvent`:**

```python
class DataQualityEvent(models.Model):
    event_type = models.CharField(choices=[
        ('gap', 'gap'), ('outlier', 'outlier'), ('timestamp_anomaly', 'ta'),
        ('cross_exchange_drift', 'ced'), ('stale_data', 'stale'),
        ('wash_volume_suspected', 'wash'),
    ])
    severity = models.CharField(choices=[('info', 'info'), ('warning', 'warning'), ('critical', 'critical')])
    symbol = models.CharField(max_length=20)
    source_table = models.CharField(max_length=50)
    timestamp = models.DateTimeField()
    details_json = models.JSONField()
    auto_fixed = models.BooleanField(default=False)
    blocks_training = models.BooleanField(default=False)
```

**C. Integration gates:**

- `prepare_data` запускает validator после fetch → до preprocessing
- `train_models.py` проверяет `DataQualityValidator.compute_quality_score() >= 0.90` — иначе abort training с Telegram alert
- `live_monitor._evaluate_signal` проверяет `data_staleness < MAX_DATA_STALE_MINUTES` (используется в Circuit Breaker Фаза 4.1)
- Weekly automated report → Telegram: counts per event_type, per symbol, trend

**D. Wash Volume Filter:**

Для альтов и экзотических пар: в `IndicatorData` добавить `volume_adjusted` = CoinGecko adjusted volume. Feature engineering использует `volume_adjusted` вместо raw. Ratio `volume_raw / volume_adjusted` сам становится feature (> 2.0 = много wash → penalize confidence).

---

## [Фаза 1.3] Walk-Forward Validation и Auto-Retrain Pipeline — DONE

### Что у вас

`TimeSeriesSplit(n_splits=3)` в stacking + единственный holdout 15% в [train_models.py](crypto_project/crypto_analysis/ml_models/train_models.py). Base модели обучаются на **всех данных до holdout**. При бэктесте `precompute_signals_bulk` генерит сигналы на **всей истории** моделями, обученными **один раз**. Это look-ahead bias — модель видела паттерны будущего при генерации сигналов прошлого.

### Как делают лучшие

**Marcos Lopez de Prado (AFML, Guggenheim Partners):**

- **Purged K-Fold CV**: удаление из train set всех наблюдений, чьи метки перекрываются по времени с test set. Ваши метки (path-aware PnL simulation с `MAX_HOLDING_PERIODS=36`) означают, что каждый бар "заглядывает" на 36 баров вперёд. Значит purge zone = 36 баров.
- **Embargo**: после каждого test fold добавляется buffer (обычно 5% от fold size), исключающий данные сразу после test window, защищая от lag-эффектов и autocorrelation.
- **Combinatorially Symmetric Cross-Validation (CSCV)**: вычисляет вероятность overfitting бэктеста. Если P(overfit) > 50% — стратегия не пригодна для live.

**FreqAI (39.9k stars, production-proven):**

- Retrain на отдельном thread/GPU в фоне, пока текущая модель продолжает торговать
- `live_retrain_hours`: скользящее окно, ретрейн каждые N часов
- `expiration_hours`: если модель старше порога — прекращает торговлю до получения новой
- Newest модель и данные всегда в RAM

**PPO TradingAgent (research, 22.5% return, Sharpe 2.3):**

- Fine-tune каждые 2 часа
- Automated validation gate: 52% updates accepted, 48% rolled back
- Rollback если новая модель деградирует на validation window

### Что нужно реализовать

**A. Purged Walk-Forward Training Pipeline (новый модуль `walk_forward_trainer.py`):**

```
┌─────────────────────────────────────────────────────────────────┐
│  Fold 1: Train [0..T1] ──purge 36 bars── Test [T1+36..T2]     │
│  Fold 2: Train [0..T2] ──purge 36 bars── Test [T2+36..T3]     │
│  Fold 3: Train [0..T3] ──purge 36 bars── Test [T3+36..T4]     │
│  ...                                                            │
│  Fold N: Train [0..Tn] ──purge 36 bars── Test [Tn+36..now]    │
└─────────────────────────────────────────────────────────────────┘
```

- **Anchored expanding window**: start фиксирован, end растёт с каждым fold (захватывает всё больше истории, как рекомендует AFML для non-stationary рынков)
- **Purge zone**: `MAX_HOLDING_PERIODS[horizon]` = 36 баров между последним train баром и первым test баром
- **Embargo zone**: дополнительные 5% от fold size после каждого test fold
- Каждый fold: train base models → generate holdout predictions → train stacking → evaluate на test
- **Out-of-fold predictions**: для бэктеста — каждый бар получает предсказание ТОЛЬКО от модели, которая НЕ видела этот бар (и purge zone вокруг)
- Библиотека `wfvkit` (pip) предоставляет `walk_forward_splits()`, `purge_overlap()`, `embargo_after()` — готовые утилиты

**B. CSCV Overfitting Probability:**

- После walk-forward бэктеста: CSCV метрика показывает P(backtest overfit)
- Если P > 50% — стратегия не должна идти в live
- Реализация: `combinatorial_purged_cv()` из AFML или кастомная

**C. Auto-Retrain в `live_monitor.py`:**

- Background thread для ретрейна (как FreqAI): каждые 24-72 часа (настраиваемо)
- Validation gate перед переключением:
  - Sharpe ratio на последних 7 дней OOF predictions >= порога (например, >= 0.5)
  - Win rate >= минимум (например, >= 45%)
  - Profit factor >= 1.0
  - Feature importance stability (top-10 features не должны полностью смениться — подробнее в п.10)
- **Если gate не пройден — rollback**: оставить текущую модель, залогировать, alert в Telegram
- **Model expiration**: если модель старше `MAX_MODEL_AGE_HOURS` (например, 168h = 7 дней) — перестать открывать новые позиции, только управлять открытыми
- **Atomic switch**: новые модели сохраняются с версионным суффиксом, production symlink переключается атомарно

**D. Walk-Forward Backtest:**

- Новая команда `management/commands/walk_forward_backtest.py`
- Вместо `precompute_signals_bulk` на всей истории: итеративно train → predict → advance
- Реалистичнее: показывает ту же деградацию, что будет в live

---

## [Фаза 1.2] Stacking Data Leakage: Nested Temporal CV

### Что у вас

Base модели обучаются на train split. Holdout (15%, min 200 rows) выделяется из конца. Base модели делают `predict_proba` на holdout → stacking обучается на этих вероятностях. Но train и holdout — соседние бары одного временного ряда с autocorrelation. Base модели "почти видели" holdout patterns.

### Как делают лучшие

**AFML Nested CV:**

- Inner loop: purged K-fold CV для base models
- Outer loop: purged K-fold CV для stacking meta-learner
- Каждый уровень имеет свой purge + embargo

**Альтернатива — 3-split temporal:**

```
[========TRAIN (base)========][===PURGE===][===HOLDOUT (stacking)===][===PURGE===][===TEST===]
     70% data                   36 bars        15% data                36 bars      15% data
```

### Что нужно реализовать

**A. 3-Level Temporal Split в `train_models.py`:**

1. **Train zone** (70%): base models fit здесь
2. **Purge zone** (36 bars): gap
3. **Stacking zone** (15%): base models predict_proba → stacking fit
4. **Purge zone** (36 bars): gap
5. **Validation zone** (15%): stacking evaluate → метрики для auto-retrain gate

**B. Walk-Forward Stacking:**

- При walk-forward: stacking zone каждого fold = test zone предыдущего fold
- Base модели никогда не видят stacking zone (purge гарантирует)
- Stacking meta-learner обучается на Out-Of-Fold predictions всех base models

**C. Isotonic Calibration с отдельным split:**

- Текущий `CalibratedClassifierCV` в `advanced_stacking.py` использует `TimeSeriesSplit(n_splits=3)` — этого мало
- Нужно: calibration на отдельном temporal hold-out ПОСЛЕ stacking training
- Или: Platt scaling (sigmoid) на validation zone

### Статус реализации (18.04.2026) — ✅ done

**Что сделано:**

1. **3-Level Temporal Split** в [crypto_project/crypto_analysis/ml_models/train_models.py](crypto_project/crypto_analysis/ml_models/train_models.py) (строки 605-686):
  - Зоны: `TRAIN [0..train_end]` → `PURGE` → `STACKING [stack_start..stack_end]` → `PURGE` → `VALIDATION [val_start..n]`.
  - `purge_bars = MAX_HOLDING_PERIODS.get(horizon, 36)` — ровно столько шагов в будущее смотрит path-aware target (SL/TP/trailing-simulation в `generate_unified_target`).
  - Доли по умолчанию: `VALIDATION_FRACTION=0.15`, `STACKING_FRACTION=0.15`, остальное — train (~70% при purge=36).
  - Guard `use_3level_split`: требует `train_end >= 500` и строгого упорядочения границ; при недостатке данных — fallback на legacy 85/15 с WARNING «stacking in-sample, metrics inflated».
  - `train_slice_end = train_end if use_3level_split else (n_total - holdout_size)` подставляется в `train_regime`/`train_trend_strength`/`df_enhanced_train`, чтобы sample-weights и transformer_tree не видели stacking/validation.
2. **Stacking fit только на STACKING zone** (там же, новый блок подготовки ~860-940):
  - `base_preds_stack = [xgb/lgb/cat.predict_proba(X_stacking_features)]` → `X_stacking_fit`.
  - `base_preds_holdout = [... predict_proba(X_holdout)]` → `X_stacking_eval` (только для финальной оценки, stacking их никогда не видит при fit).
  - `AdvancedStacking.fit(X_stacking_fit[:fit_end], y[:fit_end])` на первых 80% stacking zone, `.calibrate(X_stacking_fit[fit_end:], y[fit_end:], method='isotonic')` на последних 20% (inner hold-out для калибровки).
  - `MultiLevelStacking(purge_bars=36)` также обучается на stacking zone; eval `multi_level_stacking.predict(base_preds_holdout_aligned)` использует VALIDATION zone preds.
3. **Refactor [crypto_project/crypto_analysis/ml_models/advanced_stacking.py](crypto_project/crypto_analysis/ml_models/advanced_stacking.py)**:
  - Добавлена функция `purged_time_series_split(n_samples, n_splits, purge, min_fold_size)` — temporal CV с реальным gap между train и test (покрыта unit-тестом).
  - `AdvancedStacking.__init__(purge_bars=36)` — конструктор принимает purge.
  - `select_best_meta_model`: перекроен с `sklearn.TimeSeriesSplit(3)` → `purged_time_series_split(purge=self.purge_bars)`, fit/score делаются вручную через `clone(model)`. Fallback на `'average'` при nol'-score.
  - `fit()` больше не делает inline-калибровку (старая схема `CalibratedClassifierCV(cv=TimeSeriesSplit(3))` сохраняла leak). Теперь fit просто обучает выбранный meta-model на полном `X_stacking`, а калибровка — отдельный метод:
  - `calibrate(X_calib, y_calib, method='isotonic')`: принимает prefit-модель → `CalibratedClassifierCV(cv='prefit')` → fit на непересекающемся с train-зоной hold-out'е. `AverageMetaModel` пропускается (уже оперирует вероятностями). Слишком мало данных/классов → WARNING + `return self`.
  - `MultiLevelStacking.fit`: Level-1 обучается на первой части stacking zone, его OOS-predictions на второй части (после PURGE) становятся фичами Level-2 — раньше Level-2 учился на in-sample predictions Level-1. Fallback при малых n: единый `AdvancedStacking` без Level-2.
4. **Walk-Forward OOF stacking** в [crypto_project/crypto_analysis/ml_models/walk_forward.py](crypto_project/crypto_analysis/ml_models/walk_forward.py) (run-метод):
  - Удалён блок per-fold `fold_stacking.fit(X_stack_train=xgb.predict_proba(X_train))` — это был прямой leak: stacking учился на переобученных in-sample train_preds base-моделей.
  - Удалён `oof_stacking_preds`-массив. Вместо него после всех folds строится **global stacking** поверх `self.oof_predictions` (OOF base preds всех folds в хронологическом порядке):
    - Inner purged split: `stack_fit [0..stack_fit_end]` → `PURGE=self.splitter.purge_bars` → `stack_eval [stack_eval_start..]`.
    - `stack_eval_size = max(int(n_valid * 0.20), 100)`, gate `stack_fit_end >= 200`.
    - `AdvancedStacking(purge_bars=purge_bars).fit(oof_preds_clean[:stack_fit_end], oof_labels[:stack_fit_end])`, затем `f1_weighted` на eval-части → `metrics["stacking_f1"]` (теперь действительно out-of-sample).
    - Все пути покрыты `metrics["stacking_f1"] = None` при недостатке данных.
5. **Smoke-test [crypto_project/crypto_analysis/ml_models/tests/test_stacking_leakage.py](crypto_project/crypto_analysis/ml_models/tests/test_stacking_leakage.py)** (7 кейсов, все проходят):
  - `PurgedSplitIsolationTests::test_gap_between_train_and_test_is_at_least_purge` — каждый fold реально даёт `first_test - last_train - 1 >= purge`.
  - `PurgedSplitIsolationTests::test_returns_empty_when_not_enough_data` — при `n <= purge + 2*min_fold_size` split пуст.
  - `ThreeLevelSplitIsolationTests::{test_boundaries_respect_purge, test_stacking_fit_never_sees_validation, test_train_never_sees_stacking_or_validation, test_fallback_when_data_too_small}` — проверяет 3-level split при n=5000 (используется) и n=800 (fallback).
  - `WalkForwardInnerSplitTests::test_inner_split_has_purge_gap` — stacking OOF split имеет реальный purge между fit и eval.
  - Запуск: `python crypto_project/crypto_analysis/ml_models/tests/test_stacking_leakage.py` → `Ran 7 tests ... OK`.

**Что НЕ сделано (вынесено за скоп Phase 1.2):**

- Чисто AFML «nested CV» (inner purged K-fold для base + outer для stacking внутри одного прохода train_all_models) — на наших ~2 годах данных 21 пары это удлинит обучение в ~n_inner_folds раз без ощутимого выигрыша; 3-level split даёт ту же защиту от leak по минимальной цене. Полноценный nested CV реализован через `walk_forward.py` (Phase 1.3) — он и так outer purged loop, global stacking на OOF это inner.
- CSCV-метрика для stacking (сейчас CSCV считается только для base OOF) — доделаем, когда наберётся достаточно OOF stacking-предсказаний (>= 1000 bars valid).
- Platt scaling как второй путь калибровки (оставлен только isotonic) — добавим, если на prod-данных isotonic даст нестабильные вероятности при малых stacking zones.

**Acceptance criteria (все выполнены):**

- В train_models stacking обучается на STACKING zone, метрики считаются на отдельной VALIDATION zone.
- Между зонами выдержан `purge = MAX_HOLDING_PERIODS[horizon]`.
- Калибровка вынесена из fit() в отдельный метод на hold-out'е.
- walk_forward не использует in-sample train_preds для stacking.
- Все ранее использовавшиеся `TimeSeriesSplit(n_splits=3)` без purge заменены на `purged_time_series_split`.
- Smoke-test изолированно валидирует границы зон.
- Fallback при малых данных логирует WARNING и помечает метрики как legacy (inflated).

---

## Test Harness для Фазы 1 (1.0 + 1.1 + 1.2 + 1.3) — DONE 18.04.2026

### Что добавили

В проекте раньше не было pytest-инфраструктуры. Теперь есть:

- `crypto_project/pytest.ini` — корневой конфиг pytest.
- `crypto_project/crypto_project/settings_test.py` — изолированные test-settings:
SQLite `:memory:` вместо PostgreSQL + stub env-переменные (чтобы `settings.py`
не падал в CI / на чистой машине без `.env`).
- `pytest==9.0.3` + `pytest-django==4.12.0` добавлены в `requirements.txt`.
- `crypto_project/tests/` — единая корневая папка для всех тестов.

### Содержимое `crypto_project/tests/`


| Файл                         | Фаза | Кейсов | Технология                                                                                          |
| ---------------------------- | ---- | ------ | --------------------------------------------------------------------------------------------------- |
| `test_data_quality.py`       | 1.0  | 30     | unittest + `@pytest.mark.django_db` для compute_quality_score / is_retrain_allowed / persist_events |
| `test_model_registry.py`     | 1.1  | 21     | `@pytest.mark.django_db` (Django ORM, unique constraint, state machine, AutoRetrainer с моками)     |
| `test_stacking_leakage.py`   | 1.2  | 9      | pure-unittest (pathless pytest collection)                                                          |
| `test_walk_forward_logic.py` | 1.3  | 23     | pure-unittest (PurgedWalkForwardSplit / CSCV / ValidationGate / compute_model_version)              |


**Итого 83 теста, прогон ~2.4 сек.**

### Как запускать

```bash
cd crypto_project
pytest                          # все тесты
pytest tests/test_data_quality.py -v
pytest -k "cscv or purge" -v    # по ключевому слову
```

### Что намеренно НЕ покрыто

- `WalkForwardTrainer.run()` — дёргает реальные XGBoost/LGBM/CatBoost на настоящих
данных. Это не unit-, а интеграционный smoke-test (его стоит отдельно прогонять
раз в релиз).
- `AutoRetrainer._background_loop` / Telegram notifications — threading + IO.
- Wash-volume фильтр через `CoinGeckoAdjustedVolume` (требует реальную таблицу
с данными коллектора — проверяется runtime'ом `check_data_quality`).
- Management-commands stdout (`list_model_versions`, `show_retrain_history`,
`check_data_quality`) — косметика, хрупко и низкоценно.

Критерий приёмки: `pytest` зелёный, покрывает gap-detection / outlier /
state-machine модели / splitter / CSCV / ValidationGate — то есть все
нетривиальные чистые функции Фазы 1. Регрессии в этих местах (а они — блокер
для денег в лайве) будут пойманы в CI до мержа.

---

## [Фаза 1.4] Backtest/Live Feature Parity Fix ✅ DONE + ✅ TESTS (18.04.2026)

### Статус

**✅ DONE (18.04.2026)** — три артефакта:

1. **Fix** в [crypto_project/crypto_analysis/ml_models/predictions.py](crypto_project/crypto_analysis/ml_models/predictions.py)::`precompute_signals_bulk`: единый vectorized вызов `FeatureEngineer().engineer_features(history.copy())` **ДО** `transformer_tree.transform`. Vectorized-проход по всей истории эквивалентен независимому `engineer_features(history[:i+1])` на каждом баре — FE использует только `shift/rolling/ewm` (никакого look-ahead для rolling/shift).
2. **CI-чек** — [crypto_project/crypto_analysis/management/commands/verify_backtest_live_parity.py](crypto_project/crypto_analysis/management/commands/verify_backtest_live_parity.py). Для каждой пары из `data_exports/unified_data_*.csv`:
  - запускает `make_predictions(window=history.tail(N))` и `precompute_signals_bulk(history.tail(N))`
  - сверяет `signal_live == signal_backtest` И `max(|prob_live - prob_backtest|) ≤ tol`
  - `--dump-diff` сохраняет per-column diff в `reports/parity_diff_<cur>_<horizon>.csv`
  - `--strict` → exit 1 при расхождении (для pre-release gate)
3. **Миграция бэктест-метрик** — [crypto_project/crypto_analysis/management/commands/mark_pre_parity_fix.py](crypto_project/crypto_analysis/management/commands/mark_pre_parity_fix.py). Помечает старые `ModelVersion.backtest_validity='pre_parity_fix'` (поддерживает `--cutoff ISO-8601 / --all / --reset / --dry-run`). После пересчёта walk-forward валидации валидность можно возвращать в `ok`.

### ✅ TESTS (18.04.2026) — [crypto_project/tests/test_backtest_live_parity.py](crypto_project/tests/test_backtest_live_parity.py) — 10 тестов:


| #   | Тест                                                                   | Что ловит                                                                                                                                                    |
| --- | ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | `test_engineer_features_called_before_transform`                       | Smoke: `precompute_signals_bulk` должен вызывать `FeatureEngineer.engineer_features` ровно один раз с полной историей — регрессия парити будет сломана сразу |
| 2   | `test_last_row_feature_matrix_matches`                                 | Последний бар feature matrix совпадает между live и backtest путями побитово (`atol=1e-12`)                                                                  |
| 3   | `test_feature_count_nonzero`                                           | После FE у последнего бара должно быть ≥ 30 ненулевых фичей — защита от регрессии "все колонки стали нулями"                                                 |
| 4   | `test_signal_and_probabilities_match_last_bar`                         | End-to-end: на синтетике 300 баров с `LogisticRegression` base/stacking — `signal_live == signal_bt` и `atol=1e-8` по probabilities                          |
| 5   | `test_parity_holds_for_different_seeds`                                | Parity держится на 3 независимых realizations (seed=1/2/3)                                                                                                   |
| 6-9 | `TestMarkPreParityFixCommand::test_{cutoff, dry_run, all_flag, reset}` | Логика пометки старых ModelVersion: cutoff выбирает только старые, dry-run ничего не меняет, `--all` трогает только `ok`, `--reset` возвращает в `ok`        |
| 10  | `TestVerifyParityCommandSmoke::test_runs_without_models`               | `verify_backtest_live_parity --all` в окружении без моделей на диске не падает, а выдаёт Parity report с SKIP/ERROR                                          |


**Результат**: 10/10 зелёные. Общий pytest-прогон: 93/93 ✅.

**Действия после парити-фикса**:

1. Прогнать `python manage.py mark_pre_parity_fix --cutoff 2026-04-18T00:00:00Z` один раз — пометить все training-reports и backtest-метрики, сделанные до фикса, как `pre_parity_fix` (они могут значительно отличаться от реального live-инференса).
2. После первого прохода bulk-tune и WF-валидации новый цикл пометит записи как `ok`.
3. `verify_backtest_live_parity --all --strict` добавить в pre-release гейт (блокирует релиз при расхождении).

### Проблема (зафиксирована для истории)

В [crypto_project/crypto_analysis/ml_models/predictions.py](crypto_project/crypto_analysis/ml_models/predictions.py):

- `**make_predictions`** (live path): вызывает `FeatureEngineer().engineer_features(df, currency)` **ПЕРЕД** `DataTransformer.transform()` (стр. 90-93). Работает правильно.
- `**precompute_signals_bulk`** (backtest path): вызывает **ТОЛЬКО** `transformer_tree.transform(history.copy())` без FE. Это прямой баг.

В результате для `unified_data_{currency}.csv`, где есть только базовый набор колонок, сотни feature-колонок из тренировки **отсутствуют**. `DataTransformer.transform` в [tree_models.py](crypto_project/crypto_analysis/ml_models/tree_models.py) стр. 46-70 **добивает их нулями** через logic недостающих колонок. Модель делает прогнозы на почти нулевом feature vector vs то, что было на тренировке.

`walk_forward_backtest.py` этим **НЕ страдает** — там `_prepare_data` явно импортирует `FeatureEngineer` и применяет его (стр. 168). Значит walk-forward metrics относительно достоверны, а обычные backtest-метрики — нет.

### Что нужно реализовать

**A. Fix в `precompute_signals_bulk`:**

```python
# Добавить перед transformer_tree.transform:
from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
fe = FeatureEngineer()
history_with_fe = fe.engineer_features(history.copy(), currency=symbol)
features = transformer_tree.transform(history_with_fe)
```

Но вызывать FE на ВСЁМ history каждый бар = O(N²). Решение: вычислить features ОДИН раз для всего history vectorized, потом итерировать бар-за-баром.

```python
# Правильный паттерн:
def precompute_signals_bulk(currency, history, models, transformers):
    # 1. Compute features on full history ONCE (vectorized)
    fe = FeatureEngineer()
    full_features_df = fe.engineer_features(history.copy(), currency=currency)

    # 2. Iterate bar-by-bar, use rolling window of features
    for i in range(LOOKBACK, len(full_features_df)):
        window = full_features_df.iloc[:i+1]  # data up to bar i (no look-ahead)
        features_at_i = transformer_tree.transform(window).iloc[[-1]]
        signal = generate_signal(features_at_i, models)
        signals.append(signal)
    return signals
```

**B. Verification harness:**

```python
# management/commands/verify_backtest_live_parity.py
# Для последнего закрытого бара history:
#   1. Вычислить signal через make_predictions (live path)
#   2. Вычислить signal через precompute_signals_bulk на той же истории (backtest path)
#   3. Assert: signal_live == signal_backtest AND |prob_live - prob_backtest| < 1e-6
#   4. Если не совпадает → вывести diff feature vectors bar-by-bar
```

Запускать в CI после каждого релиза. Без этого верить бэктесту нельзя.

**C. Invalidate all prior backtest results:**

Все `models/wf_reports/` и backtest-отчёты сделанные до fix — **потенциально недостоверны**. Пометить в `ModelVersion` (из Фазы 1.1) флагом `backtest_validity = 'pre_parity_fix'` и пересчитать.

---

## [Фаза 1.5] Realistic Slippage & Execution Cost Model ✅ DONE + ✅ TESTS (18.04.2026)

### Статус

**✅ DONE (18.04.2026)** — четыре артефакта:

1. `**trading/slippage_model.py`** — `RealisticSlippageModel` (Talos TMI decomposition):
  - `spread_cost = 0.5 × spread_bps`
  - `physical_impact = k_pair × √(order_usd / top5_depth_usd) × atr_pct × 10_000` (sqrt-law, Barra/Almgren)
  - `time_risk = atr_pct × √(execution_time_s / 86_400) × 10_000`
  - session multiplier: `US_OPEN=0.80 < EU_OPEN=1.00 < ASIAN=1.10 < WEEKEND=1.30 < DEADZONE(02-04 UTC)=1.80`
  - per-pair `IMPACT_COEF`: BTC=0.30, ETH=0.40, SOL=0.80, `DEFAULT=1.20`
  - `SlippageEstimate(expected_bps, p90_bps ≈ expected × 2.5, confidence, per-component breakdown)`
  - clamp `[0.25 bps, 200 bps]`, fallback ≈ `DEFAULT_SLIPPAGE = 2 bps` при отсутствии `spread/depth/atr`
  - **calibration JSON** (`impact_coef_by_pair`, `session_mult`, `spread_coef`) — подключается через `SLIPPAGE_CALIBRATION_PATH` env, перекалибруется еженедельно Фазой 5.1 (TCA)
2. `**trading/execution_cost.py`** — три pure-функции:
  - `compute_funding_cost(side, size_usd, open_time, close_time, funding_events)` — интегрируем 8h-выплаты в окне позиции. LONG платит при `+rate`, SHORT получает. tz-naive → UTC. Возвращает `FundingCostResult(total_usd, total_rate, events_applied, side, size_usd)`.
  - `synthesize_funding_events(start, end, rate_series, interval_hours=8)` — строит `FundingEvent`s из исторических rate-series для бэктеста.
  - `simulate_partial_fills(order_usd, ref_price, top_level_depth_usd, levels_depth_usd?, level_spacing_bps=1.0, side)` — square-root walk по orderbook (explicit levels или геометрически убывающая глубина `0.7^i`). Возвращает `PartialFillResult(avg_fill_price, slippage_bps_extra, fully_filled, levels_consumed)`.
  - `compute_realistic_pnl(side, size_usd, entry_price, exit_price, entry_fee_rate, exit_fee_rate, entry_slippage_bps, exit_slippage_bps, funding_cost_usd=0, borrow_cost_usd=0)` — единая формула: `net = gross − fees − slippage − funding − borrow`. LONG/SHORT симметрично, zero-size guard.
3. `**trading/slippage_adapter.py**` — thin wrapper для backtest/live:
  - ленивый синглтон `get_realistic_model()` с кэшем калибровки
  - `get_slippage_fraction(symbol, side, order_usd, atr_pct, ob_depth_top5_usd, spread_bps, timestamp) → float` — **при `REALISTIC_SLIPPAGE_ENABLED=False` возвращает ровно `DEFAULT_SLIPPAGE`** (полный backward-compat; бэктест **не ломается**)
  - `apply_entry_slippage(price, side, ...) → (entry_after, slippage_bps)` — LONG покупает дороже, SHORT продаёт дешевле
  - `apply_exit_slippage(price, side, ...) → (exit_after, slippage_bps)` — LONG продаёт дешевле, SHORT откупает дороже
  - `reset_cached_model()` — для тестов и hot-reload калибровки
4. `**trading/strategy_config.py`** — три новых env-флага:
  - `REALISTIC_SLIPPAGE_ENABLED=0/1` — включает модель
  - `SLIPPAGE_CALIBRATION_PATH=/path/to/calib.json` — опциональная калибровка
  - `BACKTEST_FUNDING_COST_ENABLED=0/1` — включает вычитание funding в backtest P&L

### ✅ TESTS (18.04.2026) — [crypto_project/tests/test_execution_cost_model.py](crypto_project/tests/test_execution_cost_model.py) — 49 тестов:


| Группа                              | Кейсы                                               | Что ловит                                                                                                                                                               |
| ----------------------------------- | --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `classify_session`                  | 13 (11 weekday-часов + weekend override + naive-tz) | Правильная классификация UTC → session                                                                                                                                  |
| `RealisticSlippageModel` components | 8                                                   | half-spread, sqrt-impact (4× order → 2× impact), per-pair coef, √T time risk, session ordering US < EU < Asian < Weekend < Deadzone, fallback, clamp, expected_fraction |
| `SlippageCalibration`               | 3                                                   | JSON overrides defaults, missing path — noop, malformed — noop                                                                                                          |
| `FundingCost`                       | 6                                                   | LONG платит при +rate / SHORT получает, out-of-window ignored, tz-naive → UTC, empty → 0, invalid side → ValueError                                                     |
| `SynthesizeFundingEvents`           | 2                                                   | count+spacing, zero interval → raises                                                                                                                                   |
| `PartialFills`                      | 6                                                   | small fits at top / large walks / SHORT walks down / explicit levels / insufficient depth / zero-order guard                                                            |
| `RealisticPnL`                      | 6                                                   | LONG/SHORT winning, slippage deducted, funding+borrow, zero-size, invalid side                                                                                          |
| `SlippageAdapterBackwardCompat`     | 5                                                   | **OFF → ровно DEFAULT_SLIPPAGE**, ON → разная математика, apply_entry/exit двигают цену в правильную сторону, reset_cached_model                                        |


**Результат**: 49/49 зелёные. Общий pytest-прогон: **142/142 ✅**.

### Что осталось (mechanical sweep — отдельный commit)

В [crypto_project/crypto_analysis/management/commands/backtest.py](crypto_project/crypto_analysis/management/commands/backtest.py) фиксированный `DEFAULT_SLIPPAGE` используется в ~15 местах (entry, SL hit, TP hit, timeout close, max_holding close, grid close). Интеграцию делаем **отдельным PR**:

1. Заменить каждое `DEFAULT_SLIPPAGE` на `apply_entry_slippage` / `apply_exit_slippage` из `slippage_adapter` (передавая `atr_pct`, `timestamp`, `order_usd`, `spread_bps?`, `depth?`).
2. После закрытия позиции — если `BACKTEST_FUNDING_COST_ENABLED=1`, дёрнуть `compute_funding_cost(side, size_usd, open_time, close_time, events_from_unified_data)` и прибавить к `pnl_usd`.
3. Прогнать `verify_backtest_live_parity --all` (Фаза 1.4) — убедиться что при `REALISTIC_SLIPPAGE_ENABLED=0` выдача бэктеста не изменилась.
4. С включённым флагом сравнить метрики `avg_pnl_per_trade_bps` до/после на одной валюте — записать в `reports/slippage_ab.md`.

Adapter построен так, чтобы **включение флага не ломало** бэктест даже без передачи ATR/depth/spread: модель сама упадёт в fallback = `DEFAULT_SLIPPAGE`. Это делает integration sweep безопасным.

### Что у вас (историческая фиксация проблемы)

`DEFAULT_SLIPPAGE = 0.0002` (фиксированно 2 bps) применяется к входу/выходу в [backtest.py](crypto_project/crypto_analysis/management/commands/backtest.py). Live ордера = `orderType: Market` без модели impact.

### Проблема

Реальный slippage зависит от:

- **Order size**: $500 BTC в US open = 0.5 bps; $5000 SOL в 3 утра = 15-30 bps
- **Volatility**: high ATR → wider spreads → бόльший slippage
- **Orderbook depth**: thin book → linear impact от размера
- **Session**: EU 2am = thin liquidity, US open = лучшее исполнение
- **Order type**: market = taker fee + spread cost; post-only limit = maker rebate но partial fills risk

Fixed 2 bps — и слишком оптимистично для alts в off-hours, и слишком пессимистично для BTC в peak. [Kalena blog](https://blog.kalena.ai/blog/algorithmic-crypto-trading-software-the-practitioner-s-field-guide-to-execution-architecture-performance-benchmarks-and-the-order-flow-layer-most-systems-ignore): retail backtests показывают 3%/мес, реальность -1%/мес именно из-за этой недооценки.

### Как делают лучшие

**Talos Market Impact (TMI) Model** ([talos.com](https://www.talos.com/insights/understanding-market-impact-in-crypto-trading-the-talos-model-for-estimating-execution-costs)) — первая empirically calibrated модель для крипты. Decomposes cost в 3 компонента:

```
execution_cost = spread_cost + physical_impact + time_risk

spread_cost    = 0.5 * (ask - bid) / mid * order_fraction_of_top
physical_impact ≈ k * (order_size / ADV) ^ 0.5 * volatility
time_risk      = volatility * sqrt(execution_time_seconds / 86400)
```

**Quant execution innovation cycle** ([talos execution alphas](http://www.talos.com/insights/execution-alphas-in-crypto-markets-predicting-volume-volatility-and-spreads-to-reduce-slippage)): предсказание microstructure → execution algo → post-trade TCA → обратная связь в модели. Retail ботов этого цикла нет вообще.

### Что нужно реализовать

**A. `trading/slippage_model.py`:**

```python
class RealisticSlippageModel:
    """
    Empirical slippage model calibrated on Bybit TCA data.
    Initial coefficients from research; recalibrated weekly from live TCA.
    """

    SPREAD_COEF = 0.5               # half-spread cost
    IMPACT_COEF_BY_PAIR = {         # k-coefficient per pair (calibrated)
        'BTC_USDT': 0.3,            # deep liquidity
        'ETH_USDT': 0.4,
        'SOL_USDT': 0.8,
        'DEFAULT': 1.2,
    }
    SESSION_MULT = {
        'us_open': 0.8,             # best execution
        'eu_open': 1.0,
        'asian': 1.1,
        'weekend': 1.3,
        'deadzone_3am_utc': 1.8,    # worst
    }

    def estimate(self, symbol, side, order_usd, atr_pct, ob_depth_top5_usd,
                 spread_bps, timestamp) -> SlippageEstimate:
        """Returns expected slippage + p90 slippage + confidence interval."""
```

**B. Partial Fills Model (backtest only):**

- Если `order_usd > top_level_liquidity`: первая часть исполняется по top price, остаток "продавливает" книгу на несколько уровней
- В backtest simulate через обращение к исторической orderbook depth (если есть) или estimate через log-normal depth distribution

**C. Borrow/Funding Cost в P&L:**

```python
def compute_realistic_pnl(trade, funding_history):
    gross_pnl = (exit_price - entry_price) / entry_price * size_usd
    # Funding cost: integrate over 8h windows that trade was open
    funding_cost = sum(funding_rate * size_usd for each 8h window)
    slippage_cost = entry_slippage + exit_slippage
    fee_cost = (entry_fee + exit_fee)  # taker vs maker
    borrow_cost = 0  # for USDT perps = 0, для inverse — ненулевой
    return gross_pnl - funding_cost - slippage_cost - fee_cost - borrow_cost
```

**D. Calibration loop** (после Фазы 5.1 TCA):

Каждую неделю: для каждого trade взять predicted_slippage vs actual_slippage из TCA → fit new coefficients → обновить `IMPACT_COEF_BY_PAIR`. Closed-loop learning.

---

## [Фаза 2.1] Feature Integration Layer (unified_dataframe + dataset stitching)

**✅ DONE + ✅ TESTS (18.04.2026)**

Это **базовый слой** для подфаз 2.1a-e: пока unified_dataframe не подтягивает raw-данные из всех 8 коллекторов — feature engineering на ликвидациях / orderbook / sentiment / on-chain невозможен. 5 из 8 коллекторов (orderbook, liquidations, sentiment non-FG, news, cross-asset, on-chain, taker buy/sell) работали вхолостую, их записи копились в БД, но в `preprocessing_data(df)` не попадали вообще. Здесь мы закрываем этот gap одним safe-merge-слоем, плюс вводим унифицированную политику "сшивания" датасета при отключениях ПК.

### Что сделано

**A. `preprocess/dataset_stitching.py` — чистые утилиты (без Django/DB):**

1. `detect_time_gaps(ts, threshold=90m)` — булева Series, True = перед этим баром была дыра.
2. `assign_chunk_ids(ts, gap_threshold=4h)` — монотонно возрастающий int, ID непрерывного куска истории. При отключении ПК > 4h → новый chunk.
3. `annotate_time_structure(df, time_col='date', group_col='series')` — добавляет к DF три колонки:
  - `chunk_id` (per-series)
  - `has_gap` (bool, флаг "бар после дыры")
  - `time_since_last_bar_minutes` (float, для fallback-guard в live)
4. `rolling_by_chunk(df, col, window, agg)` — rolling-агрегация, которая **НЕ пересекает границы chunk_id**. Критически важно для liquidation velocity / OB imbalance / trade flow фич — после 24h off-line rolling окно стартует заново, не тянет "вчерашние" значения.
5. `forward_fill_with_max_gap(df, cols, max_gap, group_col)` — ffill для медленно обновляющихся источников (sentiment, macro, on-chain), **но с реальным time-based лимитом**: если последнее известное значение старше `max_gap` — в текущем баре остаётся NaN. Защита от "sentiment collector молчал неделю, а мы всё ещё используем старое значение".

**B. `preprocess/data_aggregator_integration.py` — 7 pull-функций и safe-merge layer:**

Symbol normalisation:

- `_perp_to_series`: `BTCUSDT` → `BTC/USDT` (обрабатывает USDT/USDC/USD suffix).
- `_base_to_series`: `BTC` → `BTC/USDT` (для SentimentData / OnchainData, где хранится base).
- `_series_to_base`: `BTC/USDT` → `BTC` (для фильтра news_mentions).

Pull-функции (все возвращают пустой DF при пустой БД — safe, никогда не падают):


| Функция                 | Источник                                     | Выход                                                                                                                                                                                  | Tolerance        |
| ----------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| `get_orderbook_df`      | `OrderbookSnapshot`                          | ob_spread_bps / ob_imbalance_top{1,5,10} / ob_microprice_bias / ob_total_bid_depth / ob_total_ask_depth / ob_depth_gradient / ob_max_single_bid/ask (last-of-hour per symbol)          | 2h               |
| `get_liquidations_df`   | `LiquidationData` + `BinanceLiquidationData` | 1h buckets per symbol: liq_volume_usd_1h / liq_count_1h / liq_long_volume_usd_1h (Sell side) / liq_short_volume_usd_1h (Buy side) / liq_imbalance_1h ∈ [−1,+1] / liq_max_single_usd_1h | 2h               |
| `get_taker_buy_sell_df` | `TakerBuySellData` (Binance 1h)              | taker_buy_sell_ratio / taker_buy_volume / taker_sell_volume per symbol                                                                                                                 | 2h               |
| `get_sentiment_df`      | `SentimentData` БЕЗ fear_greed               | wide pivot по `source`: `sentiment_<source>_score` + `sentiment_<source>_volume` per symbol (fear_greed остаётся в существующем пути build_unified_dataframe)                          | 1d               |
| `get_news_count_df`     | `NewsHeadline`                               | `news_count_1h` per base symbol (explode `symbols_mentioned` CSV → count per hour)                                                                                                     | 2h + `fillna(0)` |
| `get_cross_asset_df`    | `CrossAssetData`                             | global (no `series`): cross_btc_dominance / cross_total_crypto_mcap / cross_eth_btc_ratio / cross_spx_price / cross_dxy_price / cross_vix_price / cross_gold_price / cross_us10y_yield | 1d               |
| `get_onchain_df`        | `OnchainData` (long format)                  | long→wide pivot; split global (symbol=GLOBAL) vs per-symbol: `onchain_<metric_name>`                                                                                                   | 7d               |


Ядро — `add_integrated_features(df_merged, *, include_orderbook=True, include_liquidations=True, ...)`:

- Принимает уже построенный df_merged из `build_unified_dataframe` (после существующих merge: market + indicators + fear_greed + derivatives + wash-volume + BTC-leader + ETF + aggregates).
- По очереди выполняет `merge_asof(direction='backward', by='series')` для per-series источников и `merge_asof(direction='backward')` без `by` для global (cross-asset, global onchain).
- Каждый флажок `include_`* позволяет точечно отключать источник (для A/B-тестов и unit-тестов).
- В конце вызывает `annotate_time_structure` → добавляет `chunk_id` / `has_gap` / `time_since_last_bar_minutes`.
- Идемпотентна: повторный вызов на том же DF → тот же результат.
- Safe: при конфликте колонок правая сторона переименовывается с суффиксом label, никаких тихих перезаписей.

**C. Интеграция в `build_unified_dataframe`:**

В конец функции добавлен вызов под feature flag:

```python
if os.getenv("ENABLE_INTEGRATED_FEATURES", "1") not in ("0", "false", "False"):
    try:
        from crypto_analysis.preprocess.data_aggregator_integration import add_integrated_features
        df_merged = add_integrated_features(df_merged, as_of_date=as_of_date)
    except Exception as exc:
        logging.exception(f"add_integrated_features упал, продолжаем без него: {exc}")
```

- По умолчанию `1` (integration active).
- `ENABLE_INTEGRATED_FEATURES=0` — полное воспроизведение pre-2.1 поведения (нужно для сравнения моделей до/после).
- Tight-except: если какой-то коллектор подсунет мусорную запись и merge упадёт — мы логируем stacktrace и продолжаем без новых фич, а не ломаем ежедневный training pipeline.

### Тесты

`tests/test_dataset_stitching.py` (23 кейса):

- `TestDetectTimeGaps`: empty / continuous hourly / single gap / first-bar-never-gap / threshold-exact-exclusive / naive-tz accepted.
- `TestAssignChunkIds`: empty / continuous → all zeros / increments on > threshold / monotonic.
- `TestAnnotateTimeStructure`: empty DF → empty cols / missing time_col raises / per-series independent chunk_ids / has_gap per-series / time_since_last_bar_minutes exact values.
- `TestRollingByChunk`: **критичный leakage-test** — окно после gap не содержит значений из предыдущего chunk; missing chunk_col raises; unknown agg raises.
- `TestForwardFillWithMaxGap`: basic ffill within limit / stops after limit / group_col isolates series / empty DF.
- `test_default_thresholds_are_sensible`: gap_threshold < chunk_threshold.

`tests/test_data_aggregator_integration.py` (33 кейса):

- `TestSymbolNormalisation`: BTCUSDT/ETHUSDC/BTCXYZ-None/non-string-None + series_to_base.
- `TestPullFunctionsEmpty`: **все 7 pull-функций** на пустой DB возвращают empty DF, не падают.
- `TestOrderbookPull`: per-symbol normalisation + last-of-hour при 3 snapshots в одном часе.
- `TestLiquidationsPull`: Bybit Sell + Binance BUY смешиваются, long_liq = Sell, short_liq = Buy, imbalance = (L−S)/total = +0.2 при конкретной раскладке.
- `TestTakerBuySellPull`: pull + rename в taker_*.
- `TestSentimentPull`: fear_greed ИСКЛЮЧЁН (проверено assert на отсутствие `fear_greed` в колонках), lunarcrush+news → отдельные wide-колонки.
- `TestNewsCountPull`: explode mentions CSV → count per (symbol, hour); фильтр по `symbols` arg.
- `TestCrossAssetPull`: global without `series`.
- `TestOnchainPull`: split global vs per-symbol в одном DF.
- `TestAddIntegratedFeaturesSafety`: empty DB → shape не меняется, только аннотация добавляется / empty input → empty / missing date-or-series → KeyError / все флаги OFF → только `chunk_id+has_gap+time_since`.
- `TestAddIntegratedFeaturesEndToEnd`:
  - orderbook присоединяется **только** к BTC/USDT, ETH/USDT остаётся NaN.
  - cross-asset применяется ко всем сериям (global merge без `by`).
  - liquidations: merge_asof backward с tolerance=2h → bar+3h всё ещё видит ликвидацию (граница), bar+5h → NaN (stale).
  - news_count_1h при пустом NewsHeadline = 0.0 (fillna), а не NaN.
- `TestBuildUnifiedIntegrationFlag`:
  - `ENABLE_INTEGRATED_FEATURES=1` → `ob_spread_bps` и `chunk_id` появляются.
  - `ENABLE_INTEGRATED_FEATURES=0` → их НЕТ (pre-2.1 baseline воспроизводится).

**Итог тестов:** 23 + 33 = 56 новых pytest-кейсов. 198/198 общий pytest проходит без регрессий.

### Что даёт этот слой для подфаз 2.1a-e

1. **Фаза 2.1a (liquidations, 15+ фич):** все liquidation_* фичи теперь могут строиться в `feature_engineering.py` поверх колонок `liq_volume_usd_1h`/`liq_long_volume_usd_1h`/`liq_short_volume_usd_1h`/`liq_imbalance_1h`, уже присутствующих в unified. Rolling velocity / z-score — через `rolling_by_chunk` (не пересекают off-line границы).
2. **Фаза 2.1b (orderbook):** колонки `ob_`* уже в unified; осталось добавить derivatives (imbalance slope, microprice delta, depth ratios) через `rolling_by_chunk`.
3. **Фаза 2.1c (cross-asset):** колонки `cross_`* теперь в каждой строке unified, готовы к корреляционным/дивергентным фичам.
4. **Фаза 2.1d (sentiment):** `sentiment_<source>_`* колонки + `news_count_1h` — вход для FinBERT/aggregated sentiment фич.
5. **Фаза 2.1e (on-chain):** `onchain_`* колонки (global + per-symbol) — ровно то, что ожидается для MVRV/NUPL/flows деривативных фич.

Все последующие feature-engineering фазы (2.1a-e, 2.2, 2.3) опираются именно на этот слой.

---

## [Фаза 2.1a] Полная интеграция ликвидаций

### ✅ UPDATE 18.04.2026: Feature engineering Block A — DONE + TESTS

`FeatureEngineer.create_liquidation_features` в `ml_models/feature_engineering.py`. Derived фичи поверх `liq_*` колонок, которые приносит `data_aggregator_integration` из `LiquidationData` (Bybit) + `BinanceLiquidationData` (Binance) в 1h buckets: `liq_volume_usd_1h` / `liq_count_1h` / `liq_long_volume_usd_1h` / `liq_short_volume_usd_1h` / `liq_imbalance_1h` / `liq_max_single_usd_1h`.

**Адаптация под 1h granularity unified (а не 5m из оригинального плана):** часовые окна вместо 5-минутных, но принцип тот же — z-score на 24h/7d baseline, velocity через diff(1h), spike > 3× 7d baseline.

Состав:

1. **Volume dynamics:** `liq_volume_usd_24h` (rolling sum), `liq_volume_usd_ma_7d`, `liq_volume_z_score_7d`, `liq_volume_spike` (>3× MA, **suppressed во время warm-up** пока MA=NaN — защита от ложных срабатываний на первой неделе истории)
2. **Imbalance:** `liq_imbalance_24h` из long/short 24h sums (устойчиво к часам с 0 ликвидаций), `liq_imbalance_ma_6h`, `liq_long_dominance` (>+0.50) / `liq_short_dominance` (<-0.50)
3. **Velocity & Acceleration:** `liq_velocity_1h` = `count.diff(1)`, `liq_acceleration_1h` = `velocity.diff(1)`
4. **Whale markers:** `liq_avg_size_usd_1h`, `liq_whale_share_1h` = `max_single/vol` (доля одной сделки в общем объёме), `liq_whale_event_1h` флаг (single > $1M)
5. **Relative significance:** `liq_to_market_volume_ratio` = `liq_volume / (close × volume)` (liq vs рыночный объём)
6. **Composite cascade risk score** ∈ [0, 1] weighted tanh: `z_score>0` (0.35) + `velocity/std` (0.25) + `abs(imbalance_1h)` (0.25) + `whale_event` (0.15), + `liq_cascade_warning` (>0.50) / `liq_cascade_critical` (>0.75)
7. **Directional squeeze:** `liq_long_squeeze_active` = `(imbalance > +0.50) & (velocity > 0)`, `liq_short_squeeze_active` аналогично

NaN-бары после merge_asof (нет ликвидаций в этот час) трактуются как 0 в арифметике через локальный `fillna`, raw-колонки не мутируются. Все rolling — через `_rolling_onchain` (chunk-aware). Если `liq_`* отсутствуют — no-op, backward-compat.

Helper `_rolling_onchain_raw(series, df, window, agg)` — rolling на промежуточных Series (нужен для rolling на `fillna(0)` long/short 24h sums без мутации исходных колонок).

**Тесты:** `tests/test_liquidation_features.py` — 22 кейса (noop + temp columns не утекают, 24h sum = 24_000 точно, NaN-safe arithmetic, spike suppressed на warm-up + fires на 100×, z-score > 5 на outlier; imbalance_24h = (long-short)/total корректен, dominance flags, MA_6h; velocity + acceleration на 5-bar примере; whale avg_size 0/0 → 0, whale_share + event_1h threshold $1M; liq_to_market_volume_ratio; cascade: critical при spike+directional+whale / score<0.30 при calm / clamp [0,1] при абсурдных входах; squeeze симметричный long/short; pipeline integration 19 колонок + regression guard). 22/22 green, 312/312 overall.

**Что у вас (исходная картина):**

`LiquidationData` модель: `symbol, timestamp, side, size, price`. WebSocket collector работает, данные в базе. Но **ноль использования** в feature engineering, predictions, или signal logic.

### Как делают лучшие

**HyperWire (ML liquidation prediction, production):**

- 200+ features включая: leverage distribution по ценовым уровням, position P&L distance to liquidation, velocity of liquidation events, concentration density
- Confidence-scored risk assessment по временным окнам (1h, 4h, 24h)
- Предсказывает каскады **до того** как они начнутся

**Blackperp (9 liquidation signals):**

- Cascade risk estimation
- Liquidation heatmaps
- Magnet gravity (цена притягивается к кластерам ликвидаций)
- Real-time liquidation flow tracking
- Liquidation velocity metrics

**Smart Money API (68% WR on HIGH confidence):**

- `liquidation_velocity > 50 per 5 min` = cascade building
- Directional concentration: однонаправленные ликвидации опаснее mixed
- Cluster severity: $500M leverage within 0.2% price = extreme

**8 признаков скорого каскада (decentralised.news research):**

1. Крупный кластер ликвидаций в 1-3% от текущей цены
2. Растущий OI при боковом движении ("пружина")
3. Односторонний funding rate (crowded positioning)
4. Spot volume не подтверждает perpetual движение
5. Истончение ликвидности (особенно off-hours)
6. Кластеры совпадают на нескольких биржах
7. Sweep local highs/lows с мгновенным разворотом
8. Приближение окна волатильности (macro events, unlocks)

### Что нужно реализовать

**A. Liquidation Feature Engineering (новый блок в `feature_engineering.py`):**

Агрегировать `LiquidationData` из DB в rolling features по каждому символу.
**КРИТИЧНО (Сшивание датасета):** При расчете rolling-окон (например, `liq_volume_1h`) необходимо учитывать разрывы во времени (когда ПК был выключен). Если между текущим баром и предыдущим прошло больше 5 минут, rolling-окно должно сбрасываться (reset), чтобы не смешивать вчерашние ликвидации с сегодняшними. Для LSTM-моделей датасет должен разбиваться на непрерывные "чанки" (chunks), где границами служат отключения ПК. Макро-данные (S&P500, VIX) и Sentiment, которые не обновляются ночью/в выходные, заполняются методом `forward-fill`.

```python
# 15+ liquidation features:
liq_volume_1h          # суммарный USD volume ликвидаций за час
liq_volume_5m          # за 5 мин (spike detector)
liq_count_5m           # количество ликвидаций за 5 мин
liq_long_volume_1h     # volume LONG ликвидаций
liq_short_volume_1h    # volume SHORT ликвидаций
liq_imbalance_1h       # (long_vol - short_vol) / total_vol [-1..+1]
liq_imbalance_5m       # то же за 5 мин
liq_velocity           # скорость нарастания (derivative liq_count_5m)
liq_acceleration       # ускорение (2nd derivative)
liq_avg_size           # средний размер ликвидации (whale vs retail)
liq_max_size_1h        # максимальная single ликвидация (whale marker)
liq_near_price_pct     # % ликвидаций в пределах 1% от текущей цены
liq_distance_weighted  # сумма size/distance_from_price (gravity metric)
liq_ratio_to_volume    # liq_volume / market_volume (relative significance)
liq_z_score            # z-score liq_volume vs 24h rolling mean/std
```

**B. Self-computed Liquidation Heatmap (новый модуль `preprocess/liq_heatmap_builder.py`, только бесплатные данные):**

Используем **уже собираемые** `LiquidationData` (Bybit WS) + `BinanceLiquidationData` (Binance WS) + `EstimatedLiquidationLevel` (расчётные кластеры) + raw trades (Фаза 0) и строим собственный heatmap без платных API. Это полный функциональный эквивалент платного Coinglass при достаточном горизонте сбора.

- Сетка цен: bins шириной 0.1% от mid_price в диапазоне ±10%.
- Суммирование: для каждого bin = Σ size_usd всех ликвидаций за rolling window (1h / 4h / 24h).
- Добавляем `EstimatedLiquidationLevel` с весами по типичным leverage distribution (таким же, как у Coinglass):
  - weight_5x = 0.05, weight_10x = 0.15, weight_25x = 0.35, weight_50x = 0.30, weight_100x = 0.15
- Нормализация: для каждого bin = $USD × leverage_weight.
- Кросс-биржевая агрегация: Bybit liq + Binance liq (уже собираем) → единый heatmap.

Features (считаются on-the-fly в feature_engineering):

- `heatmap_cluster_distance_long`: расстояние до ближайшего крупного long-cluster (%)
- `heatmap_cluster_distance_short`: расстояние до ближайшего крупного short-cluster (%)
- `heatmap_cluster_size_long_usd`, `heatmap_cluster_size_short_usd`
- `heatmap_cluster_asymmetry`: (long_cluster_size - short_cluster_size) / total — какая сторона перегружена
- `heatmap_cascade_risk`: сумма clusters в 1.5×ATR от цены (imminent cascade fuel)
- `oi_change_1h`, `oi_change_4h`: momentum OI (уже собирается в `DerivativesData`)
- `taker_buy_sell_ratio`: directional pressure (уже в `TakerBuySellData`)

**Нет API-ключей, нет платы, только DB-aggregation** — плата не нужна после 2–3 недель накопления `LiquidationData` на обеих биржах.

**C. Cascade Detector (новый модуль `trading/cascade_detector.py`):**

```python
class CascadeDetector:
    VELOCITY_WARNING = 30      # liquidations per 5 min
    VELOCITY_CRITICAL = 50     # cascade building
    VELOCITY_EXTREME = 100     # cascade in progress
    ACCELERATION_THRESHOLD = 2.0  # velocity doubling
    CLUSTER_PROXIMITY_PCT = 0.03  # 3% от цены
    
    def assess_cascade_risk(self, symbol) -> CascadeRisk:
        """
        Returns: CascadeRisk(
            level: 'safe' | 'warning' | 'critical' | 'extreme',
            direction: 'long_squeeze' | 'short_squeeze' | 'mixed',
            velocity: float,
            nearest_cluster_distance_pct: float,
            recommended_action: 'proceed' | 'reduce_size' | 'skip_entry' | 'emergency_exit'
        )
        """
```

- `safe`: velocity < 30, no nearby clusters → trade normally
- `warning`: 30-50 velocity OR cluster within 3% → reduce position size 50%
- `critical`: velocity > 50 OR acceleration > 2x → skip new entries
- `extreme`: velocity > 100 AND acceleration > 2x → emergency tighten trailing OR close positions against cascade direction

**D. Integration Points:**

- `live_monitor._evaluate_signal()`: cascade risk check перед открытием
- `live_monitor._check_open_positions()`: cascade risk check для trailing adjustment
- `predictions.make_predictions()`: liquidation features в ML input
- `backtest.py`: simulate cascade events using historical `LiquidationData`

---

## [Фаза 2.1b] Order Flow / Order Book Intelligence

### ✅ UPDATE 18.04.2026: Feature engineering Block B — DONE + TESTS

`FeatureEngineer.create_orderbook_features` в `ml_models/feature_engineering.py`. Derivatives поверх `ob_*` колонок, которые кладёт `data_aggregator_integration` из `OrderbookSnapshot` (Bybit V5 WS, depth=50, агрегировано в 1h buckets — last snapshot of hour): `ob_spread_bps` / `ob_imbalance_top1,5,10` / `ob_microprice_bias` / `ob_total_bid_depth` / `ob_total_ask_depth` / `ob_depth_gradient` / `ob_max_single_bid,ask`.

Состав (Delphi Alpha Jan 2026 + Nova Quant Lab + arxiv 2506.05764 "Better Inputs > Stacking Another Layer"):

1. **Spread dynamics:** `ob_spread_bps_ma_24h`, `ob_spread_bps_z_score_24h` (chunk-aware), `ob_spread_bps_high` (>5 bps = liquidity crisis proxy)
2. **Imbalance derivatives** для каждого из top1/5/10 в цикле: `_ma_6h`, `_velocity` = `diff(1)`, `_extreme_bid` (>+0.30) / `_extreme_ask` (<-0.30), `_sign_flip` (смена знака = microstructure event flag)
3. **Microprice bias:** `_ma_6h`, `_z_score_24h`
4. **Depth:** `ob_total_depth` = `bid + ask`, `_change_1h` / `_change_24h`, `ob_depth_draining` flag (>20% падение за 6h → liquidity drain alert)
5. **Depth imbalance total:** `(bid - ask) / (bid + ask)` с safe-делением на 0
6. **Wall detection:** `ob_wall_bid` / `ob_wall_ask` = `max_single > 5× avg level` (depth=50 уровней), безопасно при нулевом depth
7. **Composite `ob_pressure_score`** ∈ [-1, +1] с весами из Delphi Alpha IC Jan 2026: `imbalance_top1` 0.30 (IC 0.065), `microprice` 0.28 (IC 0.061), `imbalance_top5` 0.22 (IC 0.058), `imbalance_top10` 0.12 (IC 0.052), `depth_imbalance` 0.08 + `ob_bullish_pressure` (>+0.30) / `ob_bearish_pressure` (<-0.30). `clip(-1, 1)` на каждом компоненте защищает от аномалий в raw данных.

Все rolling — через `_rolling_onchain` (chunk-aware). Если `ob_*` отсутствуют — no-op.

**Тесты:** `tests/test_orderbook_features.py` — 22 кейса (noop/empty; spread MA + z-spike>2 + high flag list [0,0,1,1,0,1]; imbalance multi-level derivatives + `extreme_bid` list + `sign_flip` sequence [0,0,1,0,1,1] + multi-level top1/5/10; microprice z-spike>2; depth sum + change_1h % + draining flag + imbalance_total [+0.5, -0.5, 0] + NaN при total=0; walls: bid detected на 10× avg / ask не сработал ниже threshold / walls safe при depth=0; pressure: strong bid → bullish / strong ask → bearish / clamp / partial только microprice; pipeline integration 10+ колонок + regression guard). 22/22 green, 290/290 overall.

**Что у вас (исходная картина):**

Только OHLCV + funding rate + OI + long/short ratio. Нет orderbook depth, нет microstructure signals.

### Как делают лучшие

**Research (arxiv 2506.05764, "Better Inputs > Stacking Another Layer"):**

- Proper feature engineering + Kalman/Savitzky-Golay filtering на orderbook data **превосходит** deep learning (DeepLOB) на raw data
- Простые interpretable модели с правильными features > сложные модели с сырыми данными

**Delphi Alpha Report (Jan 2026, quantitative research):**


| Signal                | IC    | t-stat | Description                        |
| --------------------- | ----- | ------ | ---------------------------------- |
| Queue Imbalance Top1  | 0.065 | 10.24  | (bid-ask)/(bid+ask) at best level  |
| Microprice Bias       | 0.061 | 12.17  | Size-weighted fair value deviation |
| Queue Imbalance Top5  | 0.058 | 9.87   | Same across top 5 levels           |
| Depth Imbalance Top10 | 0.052 | 8.43   | Same across top 10 levels          |
| Order Flow Imbalance  | 0.049 | 7.91   | Normalized directional pressure    |
| Queue Momentum        | 0.037 | 6.54   | 5s change in queue imbalance       |
| Depth Gradient        | 0.034 | 5.82   | Top5 vs Top10 imbalance diff       |


IC 0.065 = статистически значимый предиктор. Для контекста: top quantitative strategies often work with IC 0.02-0.05.

**Bybit V5 WebSocket orderbook (production-ready):**

- Linear contracts: 1/50/200/1000 levels
- Push frequency: 10ms (Level 1) to 200ms (Level 1000)
- Snapshot + delta protocol
- Topic: `orderbook.{depth}.{symbol}`
- pybit: `ws.orderbook_stream(symbol, depth, callback)`

**Nova Quant Lab (feature engineering framework):**

- Spread dynamics: bid-ask spread, spread volatility
- Depth analysis: weighted depth, depth imbalance across levels
- VWAP metrics: orderbook VWAP vs market price deviation
- Rolling return features across price levels

### Что нужно реализовать

**A. Orderbook WebSocket Collector (новый модуль `fetching/orderbook_collector.py`):**

```python
class OrderbookCollector:
    """
    Bybit V5 WS orderbook collector.
    Подписывается на orderbook.50.{symbol} для SIGNAL_PAIRS.
    Хранит in-memory rolling buffer (last 60 snapshots = 1 hour at 1/min).
    Периодически (каждые 60 sec) агрегирует features → DB или in-memory cache.
    """
    def __init__(self, symbols, depth=50, aggregate_interval_sec=60):
        ...
    
    def _process_snapshot(self, symbol, bids, asks):
        """Compute real-time microstructure features from orderbook."""
        ...
    
    def get_features(self, symbol) -> dict:
        """Return latest aggregated features for ML consumption."""
        ...
```

- **Depth 50** (20ms push) — оптимальный баланс между information и bandwidth
- In-memory ring buffer (не в DB — слишком много данных)
- Агрегация каждые 60 секунд → 12 features per symbol

**B. 12 Microstructure Features:**

```python
# Level 1 signals (most predictive)
ob_imbalance_top1      # (best_bid_size - best_ask_size) / (best_bid_size + best_ask_size)
ob_microprice_bias     # size_weighted_midprice - midprice (fair value deviation)
ob_spread_bps          # (best_ask - best_bid) / midprice * 10000 (basis points)

# Multi-level signals
ob_imbalance_top5      # same imbalance across top 5 levels
ob_imbalance_top10     # across top 10
ob_depth_gradient      # top5_imbalance - top10_imbalance (book shape)
ob_total_bid_depth     # total USD on bid side (top 50)
ob_total_ask_depth     # total USD on ask side (top 50)

# Dynamic signals
ob_ofi                 # Order Flow Imbalance (normalized)
ob_queue_momentum      # 60s rolling change in imbalance
ob_spread_volatility   # std of spread over rolling window
ob_depth_change_rate   # rate of change of total depth (liquidity draining = danger)
```

**C. Absorption & Wall Detection:**

```python
class AbsorptionDetector:
    """
    Detects large passive orders absorbing aggressive flow.
    Absorption at bid = bullish (whale buying); at ask = bearish (whale selling).
    
    Wall detection: single level with > 5x average level size.
    """
    WALL_MULTIPLIER = 5.0
    ABSORPTION_THRESHOLD = 0.7  # 70% of aggressive volume absorbed at one level
```

**D. Integration:**

- Features → `FeatureEngineer.engineer_features()` как отдельный блок `_add_orderbook_features()`
- Live monitor: orderbook collector запускается вместе с liquidation collector
- Signal filter: если `ob_imbalance_top5 < -0.3` (heavy ask side) — penalize LONG confidence; если > 0.3 — penalize SHORT
- Backtest: невозможно бэктестить orderbook (нет исторических данных) — использовать только для live filtering

---

## [Фаза 2.1c] Cross-Asset & Intermarket Intelligence

### ✅ UPDATE 18.04.2026: Feature engineering Block C — DONE + TESTS

`FeatureEngineer.create_cross_asset_features` в `ml_models/feature_engineering.py`. Derivatives поверх `cross_*` колонок (`cross_btc_dominance` / `cross_total_crypto_mcap` / `cross_eth_btc_ratio` / `cross_spx_price` / `cross_dxy_price` / `cross_vix_price` / `cross_gold_price` / `cross_us10y_yield`) + `fear_greed_index`.

Состав (Ainvest Research 2026 + SmartMoney API regime logic + ZenAlgo Dominator):

1. **BTC dominance:** `cross_btc_dominance_change_24h` / `_7d` (pct_change), `cross_btc_season` (>58%), `cross_alt_season` (<45%)
2. **ETH/BTC ratio:** `_change_24h` / `_7d`
3. **Traditional returns:** SPX / DXY / Gold × {24h, 7d} pct_change
4. **VIX signals:** `cross_vix_level`, `cross_vix_change_24h`, `cross_vix_high_fear` (>25), `cross_vix_extreme_fear` (>30), `cross_vix_z_score_30d` (chunk-aware)
5. **US10Y:** `_diff_24h` / `_diff_7d` в процентных пунктах через `.diff()` (НЕ `pct_change` — yield rates плохо ведут себя в pct-пространстве около нуля)
6. **Rolling correlations:** `corr_pair_spx_20d` / `_60d` + `cross_corr_breakaway_spx` = `|20d − 60d|` (regime shift detector) + `corr_pair_dxy_20d`
7. **Fear & Greed:** `fear_greed_z_score_30d`, `fear_greed_change_3d`, `fear_greed_extreme_fear` (<25), `fear_greed_extreme_greed` (>75)
8. **Composite `cross_regime_score`** ∈ [-1, +1] weighted tanh: SPX ret 0.30, −DXY ret 0.25 (инверсия: сильный доллар = risk-off), −(VIX level−20)/10 0.30, −Gold ret 0.15 + `cross_regime_risk_on` (>+0.30) / `cross_regime_risk_off` (<-0.30)

Все rolling — через `_rolling_onchain`. Если `cross_*` и `fear_greed_index` отсутствуют — no-op.

**Тесты:** `tests/test_cross_asset_features.py` — 26 кейсов (noop/empty; BTC dominance change + season flags; ETH/BTC change; SPX up / DXY down / Gold tracked; VIX flags list [>25, >30] + z-spike + level exposed; US10Y diff ≈ 0.25 pp; parallel correlation ≈ +1, inverse correlation < -0.95 на симметричных returns (1+r / 1-r), breakaway >= 0; F&G flags list + change_3d > 0 + F&G-only mode работает без других cross_* колонок; composite: all-bullish > 0.30 + risk_on / all-bearish < -0.30 + risk_off / clamp / partial only VIX; chunk-aware VIX z-score reset — NaN на первом баре chunk=1; pipeline integration + regression guard). 26/26 green, 246/246 overall.

**Что у вас (исходная картина):**

Каждая монета анализируется изолированно. Fear&Greed index в `MarketData` (cryptocurrency="FEAR_GREED"). Traditional assets загружаются через yfinance. Но **ничего из этого** не попадает в ML features для торговых решений.

### Как делают лучшие

**Ainvest Research (2026, cross-asset correlations):**

- BTC-SPX correlation: 0.5-0.88 (с 2023, peak 0.88 в Jan 2025)
- BTC-DXY inverse correlation: -0.72
- Эти корреляции ломаются при regime change → signal

**Smart Money API (intermarket analysis):**

- Risk-On regime: BTC + SPX rising, Gold weak, DXY weak, VIX low → buy crypto aggressively
- Risk-Off regime: BTC + SPX falling, Gold rising, DXY strong → reduce/hedge crypto
- Correlation Breakdown: VIX spike > 25.68% → temporary decoupling, increased uncertainty → reduce size

**ZenAlgo Dominator (BTC dominance):**

- BTC dominance rising → "BTC Season" → only trade BTC, avoid altcoins
- BTC dominance falling + ETH outperforming → "Altseason" → trade altcoins aggressively
- BTC.D peaked 59.7% Dec 2025, currently declining → potential altseason 2026

**Academic research (LSTM on cross-asset, post-ETF structural changes):**

- Post Jan 2024 Bitcoin ETF: structural decoupling between BTC and altcoins
- Institutional capital flows preferentially into BTC → BTC and alts decouple
- Rolling correlation windows (20/60/120 days) track this dynamically

### Что нужно реализовать

**A. Cross-Asset Data Fetcher (расширение `data_fetcher.py`):**

Уже есть `fetch_traditional_assets()` через yfinance. Нужно расширить:

```python
CROSS_ASSET_TICKERS = {
    'SPX': '^GSPC',          # S&P 500
    'DXY': 'DX-Y.NYB',      # Dollar index
    'VIX': '^VIX',           # Volatility index
    'GOLD': 'GC=F',          # Gold futures
    'US10Y': '^TNX',         # 10Y Treasury yield
    'BTC_DOMINANCE': None,   # via CoinGecko API or manual calc
}
```

BTC dominance: `BTC market cap / total crypto market cap` — доступно через CoinGecko API бесплатно (`/api/v3/global`).

**B. 20+ Cross-Asset Features (новый блок в `FeatureEngineer`):**

```python
# BTC-specific signals (для альткоинов)
btc_return_1h, btc_return_4h, btc_return_24h    # BTC momentum
btc_dominance                                      # текущая доминация
btc_dominance_change_7d                            # направление доминации
eth_btc_ratio                                      # ETH/BTC relative strength
eth_btc_ratio_change_7d                            # alt-season proxy

# Macro regime signals
spx_return_24h                                     # equity risk appetite
dxy_return_24h                                     # dollar strength (inverse to crypto)
vix_level                                          # fear level (>25 = caution)
vix_change_1d                                      # VIX spike detection
gold_return_24h                                    # safe haven flow
us10y_level                                        # yield (high = tight money = bad for risk)

# Correlation dynamics
corr_btc_spx_20d                                   # rolling 20d correlation BTC-SPX
corr_pair_btc_20d                                  # rolling correlation this pair vs BTC
corr_pair_btc_60d                                  # 60-day version
corr_breakaway                                     # |corr_20d - corr_60d| > threshold = regime shift

# Fear & Greed (уже в DB!)
fear_greed_value                                   # 0-100 scale
fear_greed_z_score                                 # vs 30-day mean/std
fear_greed_change_3d                               # momentum

# Composite regime
cross_asset_regime                                 # risk_on / risk_off / transition (computed)
```

**C. Cross-Asset Regime Classifier:**

```python
class CrossAssetRegime:
    """
    risk_on:   SPX up + DXY down + VIX < 20 + BTC up + Gold flat
    risk_off:  SPX down + DXY up + VIX > 25 + Gold up
    btc_season: BTC.D rising + BTC outperforming alts
    alt_season: BTC.D falling + ETH/BTC rising
    transition: mixed signals
    """
    def classify(self, features) -> str: ...
    
    def get_confidence_multiplier(self, signal_direction, regime) -> float:
        """
        risk_on + LONG → 0.90 (easier entry)
        risk_off + LONG → 1.15 (harder entry)
        risk_off + SHORT → 0.90 (easier entry)
        btc_season + LONG on altcoin → 1.20 (harder)
        alt_season + LONG on altcoin → 0.85 (easier)
        """
```

**D. Correlation Breakaway Signal:**

- If `corr_pair_btc_20d` drops below 0.50 (normal 0.75-0.90):
  - Mean reversion strategy: pair is likely to revert to correlation → bullish if BTC up
  - Research shows 73% success rate on correlation mean-reversion

---

## [Фаза 2.1e] On-chain Data Integration — самый крупный недостающий источник edge

### Что у вас

**Ноль on-chain данных.** Sentiment есть (Fear&Greed, LunarCrush через `sentiment_collector`), news есть (RSS через `news_collector`), cross-asset есть (SPX/DXY/VIX/BTC.D). Но все on-chain-метрики (exchange flows, whale activity, network health, stablecoin supply) полностью отсутствуют в data ingestion.

### Как делают лучшие

**Glassnode Week 12/2026** ([insights.glassnode.com](https://insights.glassnode.com/the-week-onchain-week-12-2026/)): **24-48 часов лёгкого лага между on-chain signal и price reaction**. Киты переводят монеты на биржу, **потом** продают. Exchange inflow spike = leading indicator продажи.

**[Spoted Crypto](https://www.spotedcrypto.com/bitcoin-liquidity-whale-accumulation-institutional-flows/)** — реальный кейс: 6 февраля 2026 whale wallets (1K-100K BTC) перевели 66,940 BTC ($4.6B) в accumulation positions — **largest 24h whale inflow since 2022 bottom**. Это произошло за 11 дней до начала локального rally.

**Smart Money API** (68% WR на HIGH confidence): связка on-chain + funding + derivatives даёт 61% accuracy vs sentiment only 48%.

**Ключевые signals (ranked by lag precedence):**

- Exchange **outflows** > 18K BTC/week = smart money accumulation
- **MVRV Z-Score** < -0.5 = global bottom regime
- **Stablecoin supply change** > +1%/week = "сухой порох" → bullish mid-term bias
- **BTC ETF net flow**: > $500M/day sustained = institutional participation; < -$500M/day sustained = capitulation
- **Funding vs Spot divergence**: perp trading > spot + positive funding = crowded longs = squeeze setup
- **NUPL** > 0.75 = euphoria zone (historical tops), < 0 = capitulation (historical bottoms)

### Что нужно реализовать

**A. Collector — реализован в Фазе 0.B (см. раздел "Расширение Data Collection")**

---

### ✅ UPDATE 17.04.2026: Data collection для Фазы 2.1e — DONE

Сверх того, что уже крутилось (`onchain_collector.py` — CoinGecko snapshot / FarSide / mempool / Blockchair / defillama snapshot), добавлены и запущены 4 новых free-tier коллектора с историческим backfill. Всё пишется в `OnchainData(symbol, timestamp, source, metric_name, value)` — миграции не нужны.


| Источник                         | Файлы                                                                                          | Мониторится                                                                                                                                                                      | Состояние 17.04                                                                       |
| -------------------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| **CoinMetrics Community**        | `fetching/coinmetrics_community_collector.py` + `management/commands/collect_coinmetrics.py`   | BTC+ETH × [`CapMVRVCur`, `CapMrktCurUSD`, `AdrActCnt`, `TxCnt`, `FlowInExNtv`, `FlowOutExNtv`, `PriceUSD`, derived `NUPL`] × 1d                                                  | **17 520 rows, 2023-04-18 → 2026-04-16 (3 года)**                                     |
| **DefiLlama historical stables** | `fetching/defillama_history_collector.py` + `management/commands/collect_defillama_history.py` | GLOBAL × [`stablecoin_mcap_total_usd` + `stable_{USDT,USDC,DAI,FDUSD,USDE,PYUSD,TUSD,USDD,FRAX}_supply_usd`] × 1d                                                                | **19 674 rows, USDT с 2017-11-29, USDC с 2018-09, полная история**                    |
| **GitHub dev activity**          | `fetching/github_activity_collector.py` + `management/commands/collect_github_activity.py`     | 21 монета × [`dev_commits_weekly` (52w history), `dev_commits_{1w,4w,12w,52w_total}`, `dev_contributors_active_4w`, `dev_stars`, `dev_forks`, `dev_open_issues`, `dev_watchers`] | **~1000 rows/цикл, бежит в фоне; с `GITHUB_TOKEN` лимит 5000 req/h**                  |
| **CoinGecko per-coin history**   | `fetching/coingecko_history_collector.py` + `management/commands/collect_coingecko_history.py` | 21 монета × [`price_usd`, `market_cap_usd`, `total_volume_usd`] × 1d                                                                                                             | **14 235 rows (13/21 собрано), 2025-04-18 → 2026-04-17, остальные монеты догоняются** |


Все 4 добавлены в `_launcher.py` как watchdogs:

```python
["collect_coinmetrics", "--loop", "--interval-hours", "6"],
["collect_defillama_history", "--loop", "--interval-hours", "24"],
["collect_github_activity", "--loop", "--interval-hours", "12"],
["collect_coingecko_history", "--loop", "--interval-hours", "12"],
```

**Ограничения CoinMetrics Community (проверено 17.04):** доступны только 7 метрик выше. `CapRealUSD`, `AdrBalUSD10MCnt` (whale addresses count), `TxTfrValAdjUSD` — требуют Pro и **в план не берутся** (см. блок "Чего НЕ предлагать в диалогах"). NUPL считается derived: `NUPL = 1 - 1/MVRV` (математическое тождество).

### ✅ UPDATE 18.04.2026: Feature engineering Block B — DONE + TESTS

`FeatureEngineer.create_onchain_features` + helper `_rolling_onchain` (chunk-aware, `min_periods` динамический: `sum`=1 / `mean`=max(1, w//3) / `std`=max(20, w//3)). Все rolling не пересекают границы `chunk_id` (не смешивают значения до/после отключения ПК).

Состав (ранжировано по предиктивности Glassnode Week 12/2026):

1. `onchain_exchange_netflow_1d` = `FlowInExNtv − FlowOutExNtv` (positive = sell pressure)
2. `onchain_exchange_netflow_7d` — 7d rolling sum (chunk-aware)
3. `onchain_mvrv_z_score` — 90d rolling z на `CapMVRVCur` (bottom/top regime detector)
4. `onchain_nupl_capitulation` (<0), `onchain_nupl_euphoria` (>0.75)
5. `onchain_active_addresses_zscore` — 30d rolling z на `AdrActCnt`
6. Стейблы (total / USDT / USDC) × {supply_change_7d, supply_change_30d} + `onchain_stablecoin_supply_acceleration = 7d − 30d × (7/30)` (положительное = ускорение supply = "сухой порох")
7. `onchain_dev_commits_change_4w` — pct_change(4w) на `dev_commits_weekly`
8. Composite `onchain_accumulation_score` ∈ [-1, +1] weighted tanh: netflow 0.35 / mvrv 0.30 / stable 0.25 / dev 0.10 + `onchain_regime_bullish` (>0.30) / `onchain_regime_bearish` (<-0.30)

Если колонки `onchain_`* отсутствуют (`ENABLE_INTEGRATED_FEATURES=0`) — метод no-op, backward-compat сохраняется.

**Тесты:** `tests/test_onchain_features.py` — 22 кейса (noop/empty/unrelated col, netflow difference + 7d sum + NaN→0 + negative accumulation, MVRV flat=NaN z + spike positive, NUPL zones list, active addresses z-spike, stablecoin 7d/30d + acceleration > 0 для ускоряющегося роста, dev commits удвоение → pct_change=1.0, composite: all-bullish/all-bearish/clamp/partial, chunk-aware rolling не тащит значения из прошлого chunk, pipeline integration + regression guard без onchain_*). 22/22 green, 220/220 overall в тот день.

**Что НЕ закрывается этими 4 коллекторами и НЕ планируется к закрытию на free tier:**

- Whale wallet netflow (например, 1K-100K BTC wallets — Glassnode $40/mo). Proxy: `FlowIn/OutExNtv` + большие rolling spikes.
- SOPR (Spent Output Profit Ratio) — требует UTXO-анализа, Glassnode Pro only. Proxy: comb Transfers Adjusted (`TxTfrValAdjUSD` тоже Pro), пропускаем.
- Per-exchange netflow (какой именно exchange Binance/Coinbase/OKX) — CryptoQuant $50/mo. Сводный `FlowInExNtv` у CoinMetrics этого не даёт.

Эти метрики остаются в списке "что делает premium-stack Glassnode/CryptoQuant" и **не должны предлагаться как кандидаты на докупку** до перехода в live-прибыльность.

---

**B. 15+ On-chain Features в `FeatureEngineer`:**

```python
# Новый блок _add_onchain_features(df, currency)

# BTC-specific (для всех пар — global liquidity backdrop)
onchain_btc_exchange_balance           # общий BTC на биржах (падение = accumulation)
onchain_btc_exchange_netflow_24h       # inflow - outflow (positive = sell pressure)
onchain_btc_exchange_netflow_7d        # тренд
onchain_btc_whale_netflow_24h          # только wallets > 1000 BTC
onchain_btc_mvrv_z_score               # under/overvalued vs market realized price
onchain_btc_nupl                       # net unrealized P&L (euphoria/fear)
onchain_btc_sopr                       # spent output profit ratio (>1 = profit taking)
onchain_btc_active_addresses_24h       # network activity proxy

# ETH-specific (для ETH и альтов)
onchain_eth_exchange_balance
onchain_eth_gas_price_percentile       # дешёвый gas = затишье, дорогой = congestion

# Global
onchain_stablecoin_supply_usdt_change_7d    # USDT supply change
onchain_stablecoin_supply_usdc_change_7d
onchain_stablecoin_exch_balance_pct         # % stablecoins on exchanges (dry powder on exchanges)
onchain_btc_etf_flow_1d                     # net flow
onchain_btc_etf_flow_7d_sum
onchain_btc_etf_flow_streak                 # consecutive inflow/outflow days

# Per-asset (если доступно)
onchain_dev_activity_30d                    # Santiment github commits
onchain_social_volume_z_score               # Santiment social

# Derived
onchain_funding_spot_divergence             # perp price - spot price / spot (sign = crowding side)
onchain_accumulation_score                  # composite: low exchange balance + high whale inflow
```

**C. On-chain Regime Features (interaction):**

```python
# Bullish on-chain regime: exchange outflows + stablecoin supply rising + MVRV Z < 0.5
onchain_regime_bullish = (
    (onchain_btc_exchange_netflow_7d < 0) &
    (onchain_stablecoin_supply_usdt_change_7d > 0) &
    (onchain_btc_mvrv_z_score < 0.5)
)
# Bearish: exchange inflows + stablecoin supply falling + NUPL > 0.6
onchain_regime_bearish = ...
```

**D. Integration:**

- `FeatureEngineer._add_onchain_features()` — merge_asof по timestamp, forward-fill for weekends (on-chain data обычно пишется daily, weekends могут отсутствовать)
- Confidence modifier в `live_monitor`: `onchain_regime_bullish AND signal == LONG` → `confidence *= 1.10`; противоположное → `*= 0.85`
- Specifically для BTC: `onchain_btc_etf_flow_streak > 3 outflow days` → block new BTC LONGs

---

## [Фаза 2.3] Funding Cycle Alignment — AVOIDANCE-режим only

### ✅ UPDATE 10.05.2026: Phase 2.3 — DONE + TESTS (live integration отложена до Фазы 6.0)

**A. Runtime mechanism.** `crypto_analysis/trading/funding_timer.py::FundingCycleManager`:

```python
mgr = FundingCycleManager()  # defaults: 15 min window, +1 min resume
delay, resume_at = mgr.should_delay_entry(
    now_utc, predicted_funding, side,
)
```


| Логика                                              | Поведение                                      |
| --------------------------------------------------- | ---------------------------------------------- |
| `now` снаружи окна `avoid_window_min`               | (False, None) — заходим сразу                  |
| `now` в окне + funding favorable                    | (False, None) — заходим сразу (НЕ farming)     |
| `now` в окне + funding unfavorable LONG (`fr > 0`)  | (True, cutoff + 1 min)                         |
| `now` в окне + funding unfavorable SHORT (`fr < 0`) | (True, cutoff + 1 min)                         |
| `funding == 0`, `NaN`, `None`, мусор                | (False, None) — graceful no-delay              |
| `now == cutoff` точно                               | возвращает следующий cutoff (00:00→08:00, etc) |
| naive `now`                                         | трактуется как UTC; tz-aware конвертируется    |


`evaluate()` возвращает `FundingDelayDecision` dataclass с полями `should_delay`, `resume_at`, `next_cutoff`, `minutes_to_cutoff`, `unfavorable`, `reason` (содержательный текст для логов: `"out of avoid window"` / `"favorable"` / `"defer entry: 5.0 min to cutoff, funding 0.000300 unfavorable for LONG"`).

Side aliases: `long/buy/1/+1/bull` и `short/sell/-1/bear` (case-insensitive). Невалидный side → `ValueError`.

**B. Lockout flags в `strategy_config.py`:**

```python
FUNDING_AVOIDANCE_WINDOW_MIN = 15
FUNDING_AVOIDANCE_RESUME_DELAY_MIN = 1
FUNDING_FARMING_ENABLED = False        # НАВСЕГДА при VIP 0
FUNDING_FARMING_MIN_VIP_TIER = 3       # явный bar для разблокировки
FUNDING_CARRY_BOOST_ENABLED = False    # дефолт penalty-only в funding_confidence_modifier
                                       # включить вместе с VIP 3+ / native rebate
```

**C. Live integration отложена до Фазы 6.0.**
Hooking `FundingCycleManager.should_delay_entry()` в `live_monitor._evaluate_signal()` сейчас бессмысленен: сигналка отключена (`SIGNAL_ENABLED_LIVE=0`) на время разработки. Заведём integration в момент включения paper trading — переработка одного места, защищённая тестами.

**D. Backtest симуляция funding cost** уже частично решена в Фазе 1.5 (`compute_funding_cost` + `BACKTEST_FUNDING_COST_ENABLED`). A/B avoidance vs baseline в backtest добавим вместе с live integration (Phase 6.0), чтобы проверять обе ветки на одном датасете.

**Тесты:**

- `tests/test_funding_timer.py` — 31 кейс (construction + validation, `next_cutoff` 7 сценариев, `should_delay_entry` 14 комбинаций включая boundary 15/16 min + aliases + invalid + NaN/None/string, `evaluate` reason 3 кейса, end-to-end walk минут вокруг cutoff)
- `tests/test_no_funding_farming.py` — 9 кейсов (regex-grep `def/class/=` patterns против `capture_funding|farm_funding|collect_funding` в `trading/`, `live_monitor.py`, `make_predictions.py`, `ml_models/`; allow-context для документации запрета; проверка флагов `FUNDING_FARMING_ENABLED is False`, `MIN_VIP_TIER >= 3`, sane bounds avoidance window/resume)

40/40 green, **416/416 overall**.

> ### 🚫 Decision: collect/farming-режим УДАЛЁН навсегда (Bybit VIP 0)
>
> Ранняя версия плана предполагала активное «сбор» funding payment (enter 5 min перед cutoff на выгодной стороне). Это **не работает при VIP 0 Bybit** и к этому **не возвращаемся** до тех пор, пока не будет VIP 3+ (≥$10M/30d volume).
>
> **Расчёт (Bybit VIP 0 perp USDT, 2026):**
>
> - Maker 0.0200% / Taker 0.0550%
> - Round-trip (realistic): maker+taker = 0.075%, taker+taker = 0.11%
> - Средний funding captured (typical): 0.01–0.03%
> - Baseline P/L: `+0.03% funding − 0.075% fees = −0.045%` за сделку
> - Даже при crowded funding 0.05%: `+0.05% − 0.075% = −0.025%`
> - +ve edge только при extreme funding > 0.10% (<10% времени), и нужно ещё правильно этот момент поймать по predicted rate
>
> Пользователь эмпирически подтвердил отрицательный P/L при попытке farm'ить. Правило фиксируется: **любые попытки "collect funding" на этом аккаунте — запрещены**.
>
> Возвращаемся к вопросу ТОЛЬКО при одном из условий
>
> 1. 30d volume ≥ $10M → Bybit VIP 3 (maker 0.015% / taker 0.045%, round-trip ~0.06%)
> 2. Маркетинг-акция/rebate program, дающая fee < 0.02% round-trip
> 3. Перенос на биржу с native rebate для makers (например, OKX/Binance с другими условиями VIP)
>
> До выполнения этих условий секция ниже описывает ТОЛЬКО avoidance-режим, которому комиссии не мешают.

### Что у вас

Entry происходит по сигналу в любой момент часового бара без учёта funding timestamp. Funding начисляется на Bybit каждые 8 часов (00:00, 08:00, 16:00 UTC) — и если мы открываем позицию за 1–2 минуты до cutoff на **невыгодной** стороне funding, мы моментально платим funding payment поверх обычной торговой комиссии. Это чистая утечка P&L без какого-либо edge.

### Avoidance-режим: что именно делаем

Правило одно и простое: **если ML-сигнал пришёл в окне −15 мин до cutoff И funding на нашей стороне невыгодный → откладываем вход до +1 мин после cutoff**. Это не генерирует edge, это просто перестаёт сливать P&L на ровном месте.

Типичная экономия: при ~100 сделках/месяц и ~8% из них попадающих в окно перед cutoff → 8 сделок × 0.02–0.05% funding avoided = **0.16–0.40% в месяц, или 2–5% годовых**. Без какого-либо риска и без зависимости от предиктивного качества.

### Что нужно реализовать

**A. `trading/funding_timer.py` — AVOIDANCE ONLY:**

```python
from datetime import datetime, time, timedelta, timezone

class FundingCycleManager:
    """
    AVOIDANCE-only: сдвигает вход после ближайшего 8h cutoff,
    если наша сторона заплатила бы funding.

    ЗАПРЕЩЕНО:
      - открывать позицию "в окно -5 мин до cutoff" с целью поймать funding payment.
      - задерживать закрытие позиции с целью поймать funding ("hold through cutoff").
      - любая логика, помеченная "collect"/"farm"/"capture funding".
    Причина: Bybit VIP 0, round-trip 0.075%+ делает это минусом. См. блок в начале [Фазы 2.3].
    """
    CUTOFFS_UTC = [time(0, 0), time(8, 0), time(16, 0)]
    AVOID_WINDOW_MIN = 15      # окно перед cutoff, в котором проверяем funding sign
    RESUME_DELAY_MIN = 1       # через сколько минут после cutoff можно входить

    def _next_cutoff(self, now_utc: datetime) -> datetime:
        today = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        for cut in self.CUTOFFS_UTC:
            candidate = today.replace(hour=cut.hour, minute=cut.minute)
            if candidate > now_utc:
                return candidate
        return today.replace(hour=0, minute=0) + timedelta(days=1)

    def should_delay_entry(
        self, now_utc: datetime, predicted_funding: float, side: str
    ) -> tuple[bool, datetime | None]:
        """
        Returns (should_delay, resume_at).

        Delay только если:
          - до cutoff осталось < AVOID_WINDOW_MIN, И
          - funding нам невыгоден:
              LONG  и predicted_funding > 0 (лонги платят)
              SHORT и predicted_funding < 0 (шорты платят)
        Во всех остальных случаях — открывать сразу, никаких "поймать payment".
        """
        next_cut = self._next_cutoff(now_utc)
        time_to_cut_sec = (next_cut - now_utc).total_seconds()
        if time_to_cut_sec > self.AVOID_WINDOW_MIN * 60:
            return False, None

        unfavorable = (
            (side == "LONG"  and predicted_funding > 0) or
            (side == "SHORT" and predicted_funding < 0)
        )
        if not unfavorable:
            return False, None

        resume_at = next_cut + timedelta(minutes=self.RESUME_DELAY_MIN)
        return True, resume_at

    # Убрано намеренно:
    #   def should_capture_funding_before_close(...)
    # В любом режиме рынка, выход держим по ML/risk-логике, а не ради funding payment.
```

**B. Integration в `live_monitor`:**

```python
# В handler нового сигнала:
delay, resume_at = funding_timer.should_delay_entry(now_utc, predicted_funding, signal_side)
if delay:
    self.logger.info(
        "Entry %s %s deferred until %s (avoid unfavorable funding %.4f%%)",
        symbol, signal_side, resume_at, predicted_funding * 100,
    )
    self._deferred_signals[symbol] = (signal, resume_at)
    continue

# ВАЖНО: при закрытии позиций НИ ОДНОЙ строчки про funding.
# Закрытие происходит по SL/TP/trailing/opposite-signal, но не "подождём funding".
```

**C. Prerequisites:**

Фаза 0.C (Funding Rate collector с predicted rate) должна быть реализована — без predicted rate нельзя определить знак будущего платежа. Коллектор уже написан (`fetching/funding_rate_collector.py`, модель `FundingRatePrecise`).

**D. Backtest:**

В walk-forward симулировать funding charges на точных 8h cutoffs. Сравнить:

- baseline (без funding_timer)
- avoidance-only (текущая реализация)

Ожидаемая картина: avoidance-only выигрывает у baseline на 2–5%/год, collect-режим не тестируется — он заведомо минусовый при текущем VIP-статусе.

### Правила, фиксируемые навсегда в кодовой базе

В `strategy_config.py` добавить явный флаг:

```python
# === Funding Farming Lockout ===
# Держателем VIP 0 (или любого tier, где round-trip fee > 0.05%) запрещён
# активный farming funding payment. Любая функция с префиксом
# 'capture_funding', 'farm_funding', 'collect_funding' НЕ должна быть
# вызвана в production. Проверяется unit-тестом в tests/test_no_funding_farming.py.
FUNDING_FARMING_ENABLED = False
FUNDING_FARMING_MIN_VIP_TIER = 3   # разблокировать только при ручной смене + bump в git blame
```

Unit-test, который упадёт если кто-то попытается вернуть farming:

```python
# tests/test_no_funding_farming.py
def test_no_funding_farming_in_code():
    """Grep-тест: убеждаемся, что collect/farm-логики нет в trading/*.py."""
    banned = ["capture_funding", "farm_funding", "collect_funding"]
    ...
```

---

## [Фаза 3.0] Fractional Differentiation + Alternative Bar Sampling

### ✅ UPDATE 29.05.2026: DONE + TESTS (реализовано ранее, верифицировано)

Все компоненты на месте и зелёные:

- `ml_models/fractional_diff.py` — FFD: `ffd_weights`, `ffd_transform_array`, `find_optimal_d` (ADF binary-search), класс `FractionalDifferentiator`, `apply_fracdiff_to_df` (chunk-aware, сохраняет оптимальные d-порядки).
- `preprocess/alternative_bars.py` — `DollarBarBuilder` / `VolumeBarBuilder` / `CUSUMBarBuilder` (+ читалки из БД).
- `ml_models/bar_sampling_ab.py` — walk-forward A/B (`time` / `time_fracdiff` / `dollar`), `run_ab_comparison`, report-формирователи.
- `management/commands/compare_bar_sampling.py` — запуск A/B как management-команды.
- Интеграция: `FeatureEngineer.create_fracdiff_features` (управляется `ENABLE_FRACTIONAL_DIFF` / `FRACDIFF_ORDERS_PATH`).
- Зависимости `statsmodels`, `tsfracdiff` запинены в `requirements.txt`.
- **Тесты:** `tests/test_fractional_diff.py` + `tests/test_compare_bar_sampling.py` — 64 кейса, зелёные.

Part D (выбор bar-типа в финальном ансамбле) корректно отложен на Фазу 3.4/3.6 (по результату A/B).

### Что у вас

**Time bars** (1h, 4h, 1d) — единственный метод sampling. Все price features вычисляются из `log_return` или raw `close_price` напрямую.

### Проблема (AFML Ch. 2 и 5)

**A. Time bars проблемы:**

- Не IID (independently identically distributed): weekend dead zone → minute bars почти статичны; US open → огромные movements. Распределение returns меняется в зависимости от session.
- ML-модели (особенно tree-based) лучше работают на samples, close к IID.
- [Research arxiv 2506.05764](https://arxiv.org/html/2506.05764v2) подтверждает: правильная выборка + filtering > deep learning на raw time bars.

**B. Log returns убивают memory:**

- `log(p_t / p_{t-1})` удаляет всю long-term autocorrelation → модель не видит multi-hour тренды
- Raw price non-stationary → ADF test fails → регрессии unreliable
- **Fractional differentiation** (d = 0.35-0.5): оставляет memory + делает stationary. AFML Ch. 5 формулирует как single-best-practice.

### Как делают лучшие

**Dollar bars / Volume bars / CUSUM bars** ([darkbot.io research](https://darkbot.io/en/blog/optimize-automated-crypto-trading-152percent-returns-safely)):

- **Dollar bar** = новый bar когда $X traded (игнорирует время). BTC: $10M/bar для 1h equivalent. SOL: $500K/bar.
- **Volume bar** = новый bar когда N coins traded.
- **CUSUM bar** = новый bar когда cumulative return > threshold (information-driven).

Результат: consistently better signal quality для BTC/ETH trading vs time bars. У LightGBM / XGBoost predictive power повышается без изменения архитектуры модели.

**Fractional Differentiation libraries:**

- `[fracdiff](https://github.com/fracdiff/fracdiff)` — 334⭐, sklearn-compatible, PyTorch support
- `[tsfracdiff](https://github.com/adamvvu/tsfracdiff)` — automatic optimal d search via ADF test

### Что нужно реализовать

**A. Fractional Differentiation (приоритет — immediate):**

```python
# crypto_project/crypto_analysis/ml_models/fractional_diff.py
from fracdiff.sklearn import Fracdiff

class FractionalDifferentiator:
    """
    Apply fracdiff to non-stationary features while preserving memory.
    d is auto-tuned per feature to smallest value that passes ADF test at 5% level.
    """
    MIN_D = 0.1
    MAX_D = 0.9
    ADF_PVALUE_THRESHOLD = 0.05
    WINDOW_TOLERANCE = 1e-5  # for FFD (Fixed-Width Window)

    def fit_optimal_d(self, series) -> float:
        """Binary search d in [MIN_D, MAX_D] для minimum d that passes ADF test."""

    def transform(self, series, d=None) -> pd.Series:
        """Returns fracdiff-transformed series (stationary + memory preserved)."""
```

Apply к: `close_price`, `high`, `low`, `volume`, `funding_rate`, `open_interest`, `vix_level`, `stablecoin_supply` — всё non-stationary price-like.

**B. Dollar Bars (Foundation — требует raw trades из Фазы 0.A):**

```python
# crypto_project/crypto_analysis/preprocess/dollar_bars.py
class DollarBarBuilder:
    """
    Builds dollar bars from raw trade ticks.
    Bar завершается когда cumulative traded USD >= THRESHOLD.
    """
    THRESHOLDS_USD = {
        'BTC_USDT': 10_000_000,    # $10M per bar (~1 bar/hour typical)
        'ETH_USDT': 5_000_000,
        'SOL_USDT': 500_000,
        'DEFAULT': 200_000,
    }
```

**C. A/B Test через walk-forward:**

Параллельно обучить модели на:

- `time_bars_1h` (baseline, уже есть)
- `dollar_bars_equivalent_threshold` (same ML arch, different sampling)
- `time_bars_1h_with_fracdiff` (same sampling, stationary features)

Walk-forward metrics compare: Sharpe, IC, OOS accuracy. Pick winner, либо ensemble обоих.

**D. Integration в Фазе 3.4 (Ensemble):**

Если dollar bars выигрывают для BTC, но не для alts (low-volume → redkie bars) — использовать гибрид: `BTC/ETH/SOL → dollar bars`, `rest → time bars`.

---

## [Фаза 3.5] Meta-Labeling (López de Prado) — второй самый большой gap (бывшая 3.3 — secondary модель тюнится в bulk 3.6)

### Что у вас

Один монолитный classifier решает `argmax([P_SHORT, P_HOLD, P_LONG])`. Модель вынуждена предсказывать на каждом баре даже в шуме → over-trading в choppy markets → false positives жрут WR.

### Как делают лучшие

**Meta-Labeling** ([xglamdring.com](https://xglamdring.com/solving-model-over-trading-with-meta-labeling-and-the-triple-barrier-method/), [BLACKARBS LLC](https://www.blackarbs.com/blog/labeling-and-meta-labeling-returns-for-ml-prediction)) — главный AFML insight для position sizing. Разделение на **ДВА независимых решения**:

1. **Primary model (side)**: LONG или SHORT? Работает на все бары (как сейчас).
2. **Meta model (take or skip + bet size)**: обучается только на барах где primary-модель выдала signal. Target: "если бы primary открыл здесь позицию, она бы hit TP раньше SL?" (binary). Probability выдаёт → (a) skip threshold, (b) bet sizing.

**Triple-Barrier Method** ([quantreo](https://www.newsletter.quantreo.com/p/the-triple-barrier-labeling-of-marco)):

- Upper barrier (TP): label = +1 если достигнут первым
- Lower barrier (SL): label = -1 если первым
- Vertical barrier (max hold): label = 0 если ни один не достигнут

Ваш path-aware PnL simulation в `train_models.py` **почти** это — но labels идут в ОДИН монолит. AFML требует separate secondary model.

**Результат** ([xglamdring.com, Research]): WR растёт 52% → 58-62% при том же entry logic, но 30-50% меньше сделок (фильтруются low-conviction) + калиброванные probabilities для Kelly sizing.

### Что нужно реализовать

**A. Разделение существующей pipeline:**

```
Сейчас:
  data → FE → Tree Ensemble (3 класса) → argmax → signal
                   │
                   ▼
                 stacking_24h
                 выдаёт 3-class probs

Новая архитектура:
  data → FE → Primary Model → side ∈ {LONG, SHORT, HOLD}
                                    │
                                    ├─ HOLD: stop here, no trade
                                    │
                                    └─ LONG/SHORT → Meta Model
                                                      │
                                                      ▼
                                                 P(take) + skip_if < 0.55
                                                 bet_size = P(take) * kelly_fraction
```

**B. `ml_models/meta_labeler.py`:**

```python
class MetaLabeler:
    """
    Triple-barrier + meta-labeling pipeline (López de Prado).

    Training:
    1. Run primary model on training data → collect every LONG/SHORT signal
    2. For each primary signal, apply triple-barrier labeling:
       - TP hit first → label 1 (would have been profitable)
       - SL hit first → label 0
       - Time expired neutral → label 0 (не стоило входить)
    3. Train secondary XGBoost classifier on (primary_signal, features) → P(profitable)
    """

    MIN_PRIMARY_SAMPLES_FOR_META = 200    # minimum primary signals to train meta
    META_TAKE_THRESHOLD = 0.55            # below this → skip signal

    def build_meta_targets(self, primary_signals, prices, atr, tp_atr_mult, sl_atr_mult, max_hold):
        """Apply triple-barrier to each primary signal → binary labels."""

    def fit(self, X_meta, y_meta):
        """XGBoost on features + primary output → P(take)."""

    def predict_proba_take(self, primary_signal, features) -> float:
        """Returns P(this signal is profitable) ∈ [0, 1]."""
```

**C. Meta features:**

Secondary model должен видеть **другие** features чем primary, чтобы не учить то же самое. Хорошие meta-features:

- Output primary model (raw probs)
- Regime features (HMM state, trend strength) — когда primary хорошо работает / плохо
- Orderbook imbalance, cascade risk (Фаза 2.1a/b) — execution-level signals
- MTF consensus (Фаза 3.1) — confirmation
- Sentiment velocity, funding z-score — market state
- Historical hit-rate последних N primary signals на этой паре (feedback loop)

**D. Integration:**

```python
# live_monitor._evaluate_signal modification:
primary_signal, primary_conf = stacking_predict(features)
if primary_signal in ('LONG', 'SHORT'):
    meta_prob = meta_labeler.predict_proba_take(primary_signal, meta_features)
    if meta_prob < META_TAKE_THRESHOLD:
        return None  # skip
    effective_confidence = meta_prob  # используется для Kelly
    bet_size_pct = kelly_sizer.compute_size(
        confidence=meta_prob,  # калиброванный, в отличие от stacking prob
        ...
    )
```

**E. Walk-forward validation:**

Primary model обучается на fold train set, meta model — на **OOF предсказаниях** primary (чтобы meta не учился на данных, которые primary видел). Это делает pipeline consistent с Фазой 1.2 (nested temporal CV).

**F. Ожидаемый результат:**

- −30-50% total trades
- +6-10% WR
- Калиброванные probabilities: `P(take)=0.7` реально означает 70% исторической точности (в отличие от stacking probs, которые часто over-confident)
- Kelly sizing становится осмысленным (до этого confidence не калиброван → Kelly ввёл bias)

### ✅ СДЕЛАНО (ядро, тестируемое)

- `**ml_models/meta_labeler.py`**:
  - `triple_barrier_labels(...)` — чистая функция: для каждого primary-сигнала
  TP/SL барьеры из ATR×mult (с clamp), вертикальный барьер `max_hold`. SL
  проверяется раньше TP в пределах бара (консервативно, как в бэктесте);
  TP первым → `1`, SL первым или timeout → `0`. Поддержка LONG/SHORT,
  fee-aware (TP меньше round-trip комиссии → не считается profitable).
  - `MetaLabeler` — secondary-модель (LightGBM по умолчанию, `class_weight=balanced`),
  `build_meta_targets` (делегирует triple-barrier), `fit` с опциональной
  калибровкой (`CalibratedClassifierCV(cv="prefit")`, sigmoid/Platt),
  `predict_proba_take` → калиброванная P(take), `should_take` (порог 0.55).
  **Graceful fallback**: при `< MIN_PRIMARY_SAMPLES_FOR_META` (200) или одном
  классе модель не обучается и `predict_proba_take` возвращает `fallback_prob=1.0`
  (pass-through, без фильтрации) — не ломает primary.
- `**trading/position_sizing.py`** — `kelly_fraction(p_win, rr)` (полный Kelly
`f*=(p·rr-(1-p))/rr`) и `position_size_pct(...)` (фракционный quarter-Kelly с
клампом `[min_pct, max_pct]`; отрицательный edge → 0). Калиброванный `P(take)`
из MetaLabeler можно скармливать как `p_win`.
- **Тесты**: `tests/test_meta_labeling.py` — 22 теста (triple-barrier: TP/SL/timeout/
SHORT/SL-приоритет/невалидный ATR/длины/мульти-сигнал; MetaLabeler: fallback,
fit→predict, threshold; Kelly: формула, отрицательный edge, fractional, clamp).
Полный прогон зелёный (661 passed).

### ⏳ Отложено (зависит от других фаз)

- **E. Walk-forward (primary OOF → meta)** и обучение secondary на реальных
данных — делается в едином bulk-tune (Фаза 3.6); ядро готово к подключению.
- **D. Врезка в live** (`live_monitor._evaluate_signal`: skip при `P(take)<thr`,
Kelly bet size) — Фаза 6.0 (paper trading), за флагом.

---

## [Фаза 4.2b] Intelligent Stop Placement — Anti-Stop-Hunting

### Что у вас

`compute_adaptive_sl_tp` → hard SL на бирже через `set_trading_stop`. Видно в orderbook (если trader использует stop-market conditional) или в execution logs. Round-number levels. ATR multiples — predictable.

### Проблема

[Medium systematiccrypto](https://medium.com/@vince_71816/retail-trading-mistakes-that-pros-exploit-and-how-algorithmic-systems-avoid-them-2bce5957bdad): "Jane Street, Jump Capital avoid hard stops entirely, viewing them as 1980s-90s tech. Retail's predictable stops get hunted by sophisticated systems doing stop-hunting ликвидациями."

Типичный сценарий:

- Retail ставит SL на round number (`$65,000.00`) или exact ATR multiple
- Market maker видит кластер stops
- Намеренное движение через кластер → triggers SL → momentary liquidity spike → reversal
- Retail закрывается по worst price, цена разворачивается вверх

### Как делают лучшие

1. **Mental stops**: SL not submitted to exchange. Bot монитроит цену, закрывает market order когда level reached. Stop invisible in orderbook → не target для stop-hunt.
2. **Randomized jitter**: base_SL ± uniform(-10% ATR, +10% ATR). Каждый трейд уникальный → нет кластеризации.
3. **Logical placement**: under nearest swing low (LONG) / above swing high (SHORT), not round numbers or exact ATR multiples.
4. **Invalidation-based exit**: выход не по цене, а по условию "setup invalid" (HMM regime flipped, MTF trend reversal, orderbook imbalance flipped) → exit market при условии, не при цене.
5. **Liquidation cluster avoidance**: из heatmap (Фаза 2.1a) — **не ставить** SL в зоне 0.5% до известного liq cluster, иначе cascade тебя достанет first.

### Что нужно реализовать

**A. `trading/stop_placement.py`:**

```python
class IntelligentStopPlacer:
    """
    Computes actual SL level используя:
    - Base SL (ATR-based, existing logic)
    - Logical structure (swing high/low within lookback)
    - Liq cluster avoidance (from Фаза 2.1a heatmap)
    - Randomized jitter

    Returns SL_level that's harder to target.
    """
    JITTER_ATR_FRACTION = 0.10
    SWING_LOOKBACK_BARS = 20
    LIQ_CLUSTER_AVOIDANCE_PCT = 0.005  # 0.5%

    def compute_sl(self, entry_price, side, base_atr_sl, swing_data, liq_clusters):
        base = entry_price - base_atr_sl if side == 'LONG' else entry_price + base_atr_sl
        jitter = np.random.uniform(-0.10, 0.10) * current_atr
        logical = self._find_logical_swing(swing_data, side, entry_price)
        sl = self._adjust_for_liq_clusters(base + jitter, logical, liq_clusters, side)
        return sl
```

**B. Mental Stops Mode:**

```python
class MentalStopManager:
    """
    Monitors price and closes position when mental SL breached.
    SL NOT submitted to exchange.

    Safety net: still submit a "disaster stop" 2-3x wider than mental SL,
    in case of bot disconnect / crash.
    """
    DISASTER_STOP_MULT = 2.5  # exchange stop at 2.5x ATR vs mental at 1.0x

    def check_mental_stop_triggered(self, position, current_price) -> bool: ...
    def submit_disaster_stop(self, position, exchange): ...  # wider fallback
```

**C. Invalidation-based Exit:**

```python
class InvalidationMonitor:
    """
    Exits position when entry setup becomes invalid — price-independent.
    Examples:
    - Position = LONG, entered при HMM state=trending_up. Если HMM flips to trending_down → exit.
    - LONG entered при MTF 4h trend UP. Если MTF 4h flips → exit.
    - LONG entered при cascade_risk=safe. Если cascade_risk → critical → exit.
    """
    def check_invalidation(self, position, current_features) -> tuple[bool, str]: ...
```

**D. SL Jittering (minimum viable):**

Быстрый win: просто добавить `SL = base_SL + uniform(-0.05, 0.05) * ATR` при создании trade. 10 строк кода, снимает кластеризацию.

---

## [Фаза 4.4] Portfolio Optimization Layer — HRP + Crash Correlation + Hedging

### Что у вас

Per-position Kelly (Фаза 4.3) с correlation adjustment (reduce size если corr > 0.7). `MAX_SIDE_EXPOSURE_SHARE` лимит на directional exposure. Это **per-position** logic, не **portfolio-level**.

### Проблема

[Smart Money API Correlation Risk](https://smartmoneyapi.com/resources/risk-management/correlation-risk.html): корреляция альткоинов к BTC **динамическая** и **режим-зависимая**:


| Regime       | Correlation   |
| ------------ | ------------- |
| Accumulation | 0.50-0.70     |
| Rally        | 0.70-0.85     |
| **Crash**    | **0.85-0.98** |


В crash диверсификация фактически **НЕ работает** — всё падает одновременно. Kelly per-position с corr adjustment не спасает, потому что он не знает о портфельном эффекте.

### Как делают лучшие

**Hierarchical Risk Parity (HRP)** ([alexeygolev.blog](https://alexeygolev.blog/hierarchical-risk-parity-hrp-for-crypto-portfolio-optimisation/)):

- Clustering asset'ов по rolling correlation (dendrogram)
- Recursive bisection для allocate risk across кластеров
- **Robust к estimation errors** (не требует predict expected returns) → особенно важно для крипты, где non-normal distributions
- Outperforms Mean-Variance в out-of-sample crypto tests

**Volatility Targeting** ([pyquantlab ATR Risk Parity](https://pyquantlab.medium.com/holy-trinity-crypto-portfolio-a-multi-asset-breakout-strategy-with-atr-based-risk-parity-in-471c9cf4a33c)):

- Each position sized so contributes equal dollar risk (ATR-based)
- Portfolio-level vol target (например, 20% annualized) → масштабирует все positions proportionally

**Crash Correlation Detection**:

- Rolling 7d correlation среди открытых позиций → spike от 0.6 до 0.9+ → crash setup
- Alert trigger: reduce aggregate exposure 50% OR активировать hedge

**BTC Hedge Layer** (pros use это для long-biased crypto books):

- Когда portfolio 100% LONG altcoins + risk-off features trigger → автоматически открыть BTC SHORT на 30-50% equity
- Beta-neutral: hedge_size = sum(position_size × beta_to_btc)
- В crash альты падают -15%, BTC -8%, hedge дает +8% от его allocation

### Что нужно реализовать

> **МАТАНАЛИЗ — Copula tail-dependence (добавлено 30.05.2026).** Pearson-корреляция в
> `CrashCorrelationDetector` симметрична: не различает совместный рост и совместное
> падение. У BTC/ETH **lower-tail dependence** (совместные краши) исторически сильнее
> upper-tail (Annals of Applied Stats 2022; Bayesian mixture copula, Computational
> Economics 2025). Поэтому в `CrashCorrelationDetector` / Kelly-sizing (Фаза 4.3)
> добавить **tail-dependence коэффициент λ_L** (Clayton / Student-t copula через
> `scipy`/`statsmodels` или `copulas` lib) и считать его, а не только линейную corr:
> если две открытые позиции в зоне высокого λ_L → запрет на полный Kelly по обеим
> (они не независимы именно в крахе, когда это критично). Это продолжение Kelly из
> Фазы 3.5 на многопозиционный случай — инструмент SIZING/RISK, не feature.

**A. `trading/portfolio_optimizer.py`:**

```python
class HRPAllocator:
    """
    Hierarchical Risk Parity для multi-pair allocation.
    Executed еженедельно (rebalance cadence) или при значимом regime shift.
    """
    def compute_weights(self, returns_matrix_lookback_days=30) -> dict[str, float]:
        """Returns target allocation weights per symbol."""
        # 1. Compute correlation matrix
        # 2. Hierarchical clustering (complete linkage)
        # 3. Recursive bisection for risk allocation
        # 4. Normalize weights

class CrashCorrelationDetector:
    """
    Monitors rolling 7d correlation среди открытых позиций.
    Alert if spike > threshold.
    """
    CORRELATION_SPIKE_THRESHOLD = 0.85
    ROLLING_WINDOW_DAYS = 7

    def check(self, open_positions, recent_returns) -> CorrelationState:
        """Returns 'normal' | 'elevated' | 'crash_setup' + avg corr + max corr"""

class PortfolioHedgeManager:
    """
    Автоматический BTC-hedge при концентрации риска.
    """
    HEDGE_TRIGGER_CONCENTRATION = 0.70  # если > 70% equity в одну сторону
    HEDGE_TRIGGER_CORRELATION = 0.85
    HEDGE_SIZE_RATIO = 0.30             # 30% of portfolio equity в hedge

    def should_hedge(self, portfolio_state) -> tuple[bool, str, float]:
        """Returns (should_open_hedge, side, size_usd)."""

    def manage_existing_hedge(self, hedge_position, portfolio_state):
        """Close hedge when risk condition resolves."""
```

**B. Integration в `live_monitor`:**

- Каждый цикл: `CrashCorrelationDetector.check()` → если `crash_setup` → circuit breaker trigger (Фаза 4.1) or force `PortfolioHedgeManager.should_hedge()`
- Weekly rebalance: `HRPAllocator.compute_weights()` → adjust `POSITION_SIZE_PCT_PER_SYMBOL` dynamically вместо fixed `POSITION_SIZE_PCT = 0.08`
- Hedge positions tracked отдельно в `TradeRecord` with `is_hedge=True` для attribution

**C. Backtest integration:**

- Walk-forward с HRP-weights: compare vs equal-weight (текущий) → ожидается улучшение Sharpe 0.2-0.4
- Включить hedge simulation: track `pnl_with_hedge` vs `pnl_without_hedge` per period

---

## [Фаза 4.5] Separate Exit Policy (RL-based) — восстановление 60-150% profit upside

### Что у вас

Exit logic:

- Hard SL (ATR-based, adjusted by Фаза 4.2b)
- Hard TP (ATR-based)
- Chandelier trailing stop (Фаза 4.2, highest_high - k×ATR)
- Partial TP tiers (30% at TP, 30% at 1.5×TP, 20% at 2×TP, 20% runner)
- Max holding period (36 bars)
- Регime-based trailing adjustments

Это **heuristic rule set**, не decision model. Reacts на price, не **антиципирует** development.

### Проблема

[Tr8dr Learning the Exit](https://tr8dr.github.io/RLp2/): real case study. Entry model достигла **81% accuracy** для mean-reversion signals (за 25% профита минимум). **Но mean available profit = 150%**, actual captured ≈ 25%. **6x недобор** из-за эвристических exits (слишком ранняя фиксация или слишком позднее реагирование).

Regression models для predict exit price a-priori: r² ≈ 0.2 — не работает. **Решение** (AFML и modern quant practice): bar-by-bar **sequential decision model** — для каждого бара после входа policy решает action.

### Как делают лучшие

**Reinforcement Learning Policy** ([Neural Arb](https://www.neuralarb.com/2025/11/20/reinforcement-learning-in-dynamic-crypto-markets/), [Tr8dr Part 2](https://tr8dr.github.io/RLp2/)):

```
π_θ(a | s_t) where:
  s_t = [profit_pct, bars_since_entry, ATR_regime, ob_imbalance,
         cascade_risk, funding_cost_accumulated, MTF_trend_shift,
         sentiment_shift, regime_state, distance_to_support, ...]
  a ∈ {hold, tighten_trail_to_85pct, partial_close_25%, partial_close_50%, full_close}
```

**Reward function** (critical design):

- +reward за каждый profitable bar (continuous, не deferred)
- −penalty × 2.0 за drawdown от peak (discourage riding losses)
- −penalty за sideways bars (funding + opportunity cost)
- −penalty за transaction costs при partial closes (заставляет модель оптимизировать trade-off)
- +small bonus за raising equity curve smoothly (Sharpe-like reward)

**Algorithm**: PPO (Proximal Policy Optimization) — stable, handles continuous state space. Training on historical `TradeRecord` data + augmentation через walk-forward resimulation.

### Что нужно реализовать

**A. `ml_models/exit_policy.py`:**

```python
class ExitPolicyRL:
    """
    PPO-based exit policy. Works ON TOP of existing Chandelier + SL/TP.
    Chandelier = safety net always active.
    RL = active profit-taking layer (може решить закрыть раньше Chandelier trail).

    Training:
    - Environment: trade simulator на historical TradeRecord + OHLCV
    - Reward: per-bar profit - drawdown_penalty - sideways_penalty - tx_cost
    - Policy network: 2-layer MLP (64, 32) — достаточно для exit decisions
    - Training: ~200K trades sampled (augment via random start times)
    """

    ACTIONS = ['hold', 'tighten_trail_85', 'partial_close_25', 'partial_close_50', 'full_close']

    def predict_action(self, position_state, market_features) -> str: ...
    def train(self, historical_trades, augmentations_per_trade=10): ...
```

**B. Integration в `live_monitor._check_open_positions`:**

```python
# Для каждой open position:
chandelier_sl = chandelier_trailing.compute_sl(position)  # safety net
rl_action = exit_policy.predict_action(position_state, market_features)

if rl_action == 'full_close':
    close_position(position, reason='rl_exit')
elif rl_action.startswith('partial_close'):
    pct = 0.25 if '25' in rl_action else 0.50
    close_partial(position, pct, reason='rl_partial')
elif rl_action == 'tighten_trail_85':
    position.custom_sl = max(position.custom_sl, position.peak_price * 0.85)
# else 'hold' → ничего не делаем, Chandelier + TP работают

# Chandelier SL всегда активен отдельно (не замена, а fallback):
if current_price < chandelier_sl:
    close_position(position, reason='chandelier_safety')
```

**C. Training Prerequisites:**

- Минимум 500+ исторических closed trades в `TradeRecord` → при 3-5 сделок/день = 3-4 месяца накопления live или используем walk-forward backtest resimulation
- Фаза 1.4 (backtest parity fix) должна быть сделана, иначе training данные от backtest не соответствуют реальности

**D. Shadow Mode:**

Первые 4 недели после deploy: RL работает в **shadow mode** (Фаза 6.0/6.1): predicts action, но не исполняет. Логируется "что было бы если бы". Если shadow P&L systematically лучше actual → promote to production.

---

## [Фаза 6.0] Paper Trading Infrastructure — обязательный этап перед live

### Что у вас

План прыгает из backtest в live (через SIGNAL_ENABLED_LIVE flag в `strategy_config.py`). Промежуточной стадии paper trading (demo) нет.

### Проблема

[Kalena blog](https://blog.kalena.ai/crypto-algo-trading-reddit-the-order-flow-audit-stress-testing-the-7-most-upvoted-algorithmic-strategies-against-real-market-microstructure): **самая частая причина провала retail botов** — переход от backtest к live без paper phase. Backtest не моделирует: real latency, partial fills, API errors, exchange lag, actual slippage, adverse selection. Бот, показывающий 3%/мес в backtest, в paper trading делает -1%/мес — и это **должно быть видно до вложения реальных денег**.

### Как делают лучшие

**Industrial standard 3 этапа:**

1. Backtest (walk-forward) → pass все gates
2. **Paper trading 4-8 недель на testnet** (not скипать!)
3. Live с **minimal size** $100-500 → 4-8 недель → scale up постепенно

**Критерий перехода 2 → 3**: paper metrics не должны отличаться от backtest более чем на 20%. Если divergence > 20% (например, backtest Sharpe 1.5, paper Sharpe 0.8) — **что-то в backtest неправильно**, нужно фиксить до live.

### Что нужно реализовать

**A. Paper Mode в `live_monitor`:**

```python
# strategy_config.py
SIGNAL_MODE = os.getenv('SIGNAL_MODE', 'paper')  # 'paper' | 'live' | 'observe'

# live_monitor.py
if settings.SIGNAL_MODE == 'paper':
    bybit_client = BybitTestnetClient(...)  # testnet API
    trade_record_mode = 'paper'
elif settings.SIGNAL_MODE == 'live':
    bybit_client = BybitMainnetClient(...)
    trade_record_mode = 'live'

# TradeRecord model получает поле mode:
class TradeRecord(models.Model):
    mode = models.CharField(choices=[('backtest', 'backtest'), ('paper', 'paper'), ('live', 'live')])
```

**B. Bybit Testnet Integration:**

- Bybit Testnet: `https://api-testnet.bybit.com` (идентичный API к mainnet)
- Регистрация free, получение test USDT через faucet
- Всё: place_order, set_trading_stop, cancel_order, get_positions работает идентично
- WebSocket testnet endpoints: `wss://stream-testnet.bybit.com`

**C. Comparison Framework:**

```python
# management/commands/compare_paper_vs_backtest.py
# Еженедельно:
# 1. Берём paper trades последней недели
# 2. Параллельно строим backtest на том же периоде
# 3. Сравниваем: WR, PF, Sharpe, avg_slippage, avg_holding_time, trades_per_day
# 4. Report diff per metric. Divergence > 20% → Telegram alert + block live switch.
```

**D. Gate перед переходом к live:**

```python
class LiveDeploymentGate:
    """
    Все условия должны быть выполнены для включения SIGNAL_MODE='live'.
    """
    MIN_PAPER_DAYS = 28               # минимум 4 недели paper
    MIN_PAPER_TRADES = 100            # минимум 100 сделок для статистики
    MAX_BACKTEST_PAPER_DIVERGENCE = 0.20   # 20%

    def can_go_live(self) -> tuple[bool, list[str]]:
        """Returns (allowed, list_of_failed_conditions)."""
```

**E. Scaling plan post-gate:**

После gate passed:

- Week 1-4 live: `POSITION_SIZE_PCT = 0.01` (1%, quarter-Kelly equivalent)
- Week 5-8: `0.02` if performance matches paper
- Week 9+: full `0.08` if still matches
- В любой момент divergence > 30% → откат к paper

**F. Component Roll-out Protocol (защита от отрицательных взаимодействий в production):**

Каждый новый компонент (блок фич, новая модель, новый сигнальный фильтр) проходит три фазы перед полным включением. Ключевое правило: тестировать не только "работает ли компонент сам по себе", но и "работает ли он в комбинации с уже активными":

```
Phase A — Shadow (2 недели):
  Компонент вычисляется, логируется, НЕ влияет на сделки.
  Метрика: Sharpe_shadow vs Sharpe_baseline на том же периоде.
  Gate: delta >= 0 (хотя бы не хуже в изоляции).

Phase B — Combination Shadow (2 недели):
  Компонент влияет на сигналы, но sizing урезан до 50%.
  Метрика: Sharpe(active_stack + new) vs Sharpe(active_stack).
  Gate: delta >= +0.05 Sharpe на OOF 14 дней.
  ⚠️ Если delta < 0: НЕ удаляем оба — запускаем SHAP interaction,
     находим конкретную конфликтующую пару фич и убираем только дублирующий признак.

Phase C — Full sizing (ongoing):
  Мониторинг: новый блок входит в топ-10 SHAP у прибыльных сделок?
  Если нет через 4 недели — компонент тихо не используется моделью, можно отключить.
```

**Алгоритм разрешения конфликта A alone=+ и A+B=-:**

```
1. SHAP Interaction Values (shapiq) → найти пару (f_A, f_B) с наибольшей redundancy
2. Проверить корреляцию f_A vs f_B: > 0.85? → убрать слабее по individual importance
3. Если Regime Router активен → проверить, не попали ли A и B в один режим
   (onchain + MTF в trending_up = конфликт временных горизонтов)
   Решение: перенести onchain только в ranging/low_vol модель
4. Block Dropout при следующем retrain → модель перестаёт зависеть от конкретной пары
5. VIF pruning → только если система реально деградирует несколько ретрейнов подряд
```

**Red flags для автоматического alert + предложения отката:**

- Sharpe за 14 дней < 0 при Sharpe > 0 до добавления компонента
- Win rate упал > 15% относительно 30-дневной скользящей
- SHAP importance нового блока стабильно в bottom-20% (модель его игнорирует)
- Drawdown > 15% за 7 дней (hardware kill-switch независимо от причины)

**Block Dropout при ретрейне (делает модель устойчивой к отсутствию любого компонента):**

```python
# BlockDropoutTransformer применяется в train pipeline (training=True)
# p_drop=0.15 → каждый блок с 15% вероятностью зануляется на каждый batch
# Эффект: модель не "зависает" на взаимодействии двух конкретных блоков
# и работает стабильно, если коллектор упал или компонент временно отключен
```

Реализация `BlockDropoutTransformer` — часть Фазы 6.0 при подготовке live pipeline.

---

## [Фаза 5.1] Execution Layer — Maker-Taker, TWAP/VWAP, TCA, VPIN (бывшая 6.4 — перенесена ДО Paper Trading)

### Что у вас

`bybit_executor.place_market_order` → fixed `orderType: Market`. Все входы taker fees (0.055%). Fixed slippage constant в backtest. Нет post-trade analysis.

### Как делают лучшие

**[Kalena Order Flow Edge](https://blog.kalena.ai/algo-crypto-the-decision-layer-most-automated-systems-skip-and-why-order-flow-traders-have-the-structural-advantage)**: execution layer = **где все retail algorithms проигрывают**. Institutional edge в квантах часто 70-80% из execution, не из signal.

**Fee arithmetic** ([bf-binance.com](https://www.bf-binance.com/en/learn/binance-maker-vs-taker.html)): Binance Futures VIP 0 maker 0.02%, taker 0.05% (60% savings). Bybit: maker 0.0200%, taker 0.0550% (64% savings). При 5 сделках/день: **~30-50 USDT экономии на каждые 100K оборота за год**.

**Talos Execution Alpha** ([talos.com](http://www.talos.com/insights/execution-alphas-in-crypto-markets-predicting-volume-volatility-and-spreads-to-reduce-slippage)):

> predict microstructure → execution algos → post-trade TCA → feed back to models

**TWAP/VWAP** ([protraderdashboard](https://protraderdashboard.com/blog/execution-algorithms/)): разбиение order на slices, исполнение proportional to historical volume patterns → минимизирует market impact. Iceberg orders прячут total size.

**VPIN toxicity** ([electronictradinghub.com](https://electronictradinghub.com/vpin-and-real-time-order-toxicity-what-your-execution-stack-cannot-see-before-the-fill/)): когда VPIN > 85th percentile — market makers видят informed flow → расширяют spreads → ухудшение исполнения для всех. Real-time VPIN > threshold = **отложить entry на 5-10 мин**.

### Что нужно реализовать

**A. Maker-Taker Optimization (immediate ROI):**

```python
# trading/smart_executor.py
class SmartExecutor:
    """
    Решает MARKET vs POST-ONLY LIMIT для каждого entry.
    """
    POST_ONLY_OFFSET_PCT = 0.001       # 0.1% внутрь bid-ask
    POST_ONLY_MAX_WAIT_SEC = 300       # 5 мин max waiting, иначе market fallback

    def execute_entry(self, symbol, side, size_usd, urgency):
        """
        urgency = 'low' (weak signal) | 'medium' (strong) | 'high' (very_strong / cascade)

        - low/medium: post-only limit at mid - 0.1% (для LONG) → ждём fill до 5 мин
        - high: market order (скорость важнее)
        """
        if urgency in ('low', 'medium'):
            limit_price = self._compute_limit_price(symbol, side)
            order_id = self.place_post_only_limit(symbol, side, size_usd, limit_price)
            filled = self.wait_for_fill(order_id, timeout=300)
            if not filled:
                self.cancel_order(order_id)
                self.place_market_order(symbol, side, size_usd)  # fallback
                return 'taker_fallback'
            return 'maker'
        else:
            self.place_market_order(symbol, side, size_usd)
            return 'taker_urgent'
```

Expected: ~70% сделок исполнены как maker → **economia 0.035% per trade** = effective +edge equal to targeted TP на ATR×1.5 на многих альтах.

**B. TWAP/VWAP Slicing (для крупных positions):**

```python
class TWAPExecutor:
    """
    Для positions > 5% of 5-min average volume: разбить на slices.
    """
    SLICE_INTERVAL_SEC = 30        # slice каждые 30 сек
    MIN_SLICES = 3
    MAX_SLICES = 10

    def execute(self, symbol, side, total_size_usd, duration_min=5):
        slice_size = total_size_usd / num_slices
        for i in range(num_slices):
            self.smart_executor.execute_entry(symbol, side, slice_size, 'low')
            time.sleep(SLICE_INTERVAL_SEC)
```

**C. Post-Trade TCA (новый модуль):**

```python
# trading/tca_analyzer.py
class PostTradeTCA:
    """
    Для каждого закрытого trade:
    - expected_entry_price (mid at signal time)
    - actual_entry_price (from Bybit execution API)
    - slippage_entry_bps
    - maker_taker_flag
    - fees_paid
    - fill_time_ms
    - VPIN at execution time

    Benchmark metrics:
    - vs Arrival Price
    - vs TWAP_over_execution_window
    - vs VWAP_over_execution_window
    """

    def record_execution(self, trade_id, exec_data): ...
    def weekly_report(self) -> dict: ...
    def calibrate_slippage_model(self): ...  # feeds back to Phase 1.5
```

Bybit API endpoints (уже публичные, free):

- `GET /v5/order/history` — order metadata
- `GET /v5/execution/list` — actual fills с fees и maker/taker flag

**D. VPIN Real-Time Monitoring:**

```python
class VPINMonitor:
    """
    Volume-Synchronized Probability of Informed Trading.
    Computed on raw trades stream (prerequisite: Фаза 0.A).
    """
    BUCKET_SIZE_USD = {
        'BTC_USDT': 10_000_000,  # $10M per bucket
        'ETH_USDT': 5_000_000,
        'DEFAULT': 500_000,
    }
    LOOKBACK_BUCKETS = 50
    WARNING_PERCENTILE = 85       # > 85th percentile → elevated
    CRITICAL_PERCENTILE = 95      # > 95th percentile → halt entries

    def compute_vpin(self, trades_in_bucket):
        buy_vol = sum(t.size_usd for t in trades if t.is_buyer_maker is False)
        sell_vol = sum(t.size_usd for t in trades if t.is_buyer_maker is True)
        return abs(buy_vol - sell_vol) / (buy_vol + sell_vol)

    def current_level(self, symbol) -> str:
        # 'normal' | 'elevated' | 'toxic'
```

Integration в `live_monitor`: если `VPINMonitor.current_level(symbol) == 'toxic'` → отложить entry на 5-10 мин (informed flow активен → retail execution ухудшается).

**E. Weekly Calibration Loop:**

TCA reports → recalibrate `RealisticSlippageModel` coefficients → retrain entry timing → лучше backtest realism → более точные predictions по P&L → self-improving system.

---

## [Фаза 5.2] Adversarial Detection — защита от manipulation (бывшая 6.5, без wash-filter — он в 1.0; перенесена ДО Paper Trading)

### Что у вас

Нет систем detection: spoofing, wash trades, pump-and-dump паттерны. Нет kill switch command interface.

### Как делают лучшие

**Spoofing detection** (prerequisite: orderbook incremental updates из Фазы 0.E):

- Large order (> 5× avg level size) появляется
- Если cancelled < 10 секунд без частичного fill → spoof event
- Spoof направление = opposite интента (bid-side spoof = seller imitating demand before dump)

**Wash trade filter** — ✅ УЖЕ РЕАЛИЗОВАН в Фазе 1.0 через `CoinGeckoAdjustedVolume` + `wash_ratio`/`volume_wash_penalty` features (см. секцию [Фаза 1.0]). В этой фазе не дублируем.

**Pump-and-dump avoidance** (low-cap alts):

- Volume spike > 10× baseline за 5 минут на pair с < $50M market cap → typically P&D → **avoid**
- Funding spike > 3× normal одновременно = crowded position → squeeze imminent

### Что нужно реализовать

**A. `trading/spoof_detector.py`:**

```python
class SpoofDetector:
    WALL_MULTIPLIER = 5.0
    SPOOF_TTL_SEC = 10
    SPOOF_NO_FILL_THRESHOLD = 0.9  # < 10% filled before cancel

    def process_wall_event(self, wall_event) -> SpoofResult:
        if wall_event.disappeared_at and not wall_event.was_filled:
            elapsed = wall_event.disappeared_at - wall_event.appeared_at
            if elapsed < timedelta(seconds=SPOOF_TTL_SEC):
                return SpoofResult(is_spoof=True, side=wall_event.side, price=wall_event.price)
        return SpoofResult(is_spoof=False)

    def get_recent_spoofs(self, symbol, minutes=15) -> list:
        """Returns active spoof events in window."""
```

**B. Pump-and-Dump Pattern Filter:**

```python
class PumpDumpFilter:
    VOLUME_SPIKE_MULTIPLIER = 10.0
    VOLUME_BASELINE_HOURS = 6
    MARKET_CAP_THRESHOLD_USD = 50_000_000
    FUNDING_SPIKE_MULTIPLIER = 3.0

    def is_pump_dump_setup(self, symbol, current_features, market_cap) -> bool:
        if market_cap > MARKET_CAP_THRESHOLD_USD:
            return False  # не работает для крупных
        vol_ratio = current_features['volume_5m'] / current_features['volume_baseline']
        funding_ratio = current_features['funding_current'] / current_features['funding_30d_mean']
        return vol_ratio > VOLUME_SPIKE_MULTIPLIER and funding_ratio > FUNDING_SPIKE_MULTIPLIER
```

Integration в `live_monitor._evaluate_signal`: если `is_pump_dump_setup` → skip signal.

**C. Telegram Kill Switch:**

Extension существующего `_watchdog.py` до command handler:

```python
class TelegramCommandHandler:
    """
    Бот-команды от владельца в Telegram:
    /pause           — приостановить новые entries, keep managing open
    /resume          — unpause
    /close_all       — закрыть все open positions market
    /close <symbol>  — закрыть одну пару
    /status          — текущие open positions + P&L
    /mode <live|paper|observe>
    /size <pct>      — temporary override POSITION_SIZE_PCT
    """
```

Авторизация: whitelist user_id(s) в settings.

---

## [Фаза 3.1] Real Multi-Timeframe с настоящими свечами (бывшая 5.1 — перенесена ДО Feature Freeze)

### ✅ UPDATE 29.05.2026: DONE + TESTS

Реализовано через корректный OHLC-ресемпл существующего непрерывного 1h-потока, а НЕ через отдельный CCXT-fetch/новую таблицу: для непрерывной 1h-истории ресемпл 1h→4h/1d (open=first, high=max, low=min, close=last, volume=sum) математически эквивалентен биржевым свечам, поэтому миграции/новые коллекторы не требуются. Это напрямую закрывает претензию плана к старому `create_multitimeframe_features` (брал только close через `iloc[::period]`, терял high/low).

- `**ml_models/mtf_features.py**` (новый, self-contained, без обращения к БД):
  - `add_mtf_features` — per (series, chunk_id) ресемпл + индикаторы + consensus.
  - **Защита от look-ahead:** higher-TF фича мапится на 1h-таймлайн через `merge_asof(direction="backward")` по времени ЗАКРЫТИЯ бара (start + период) → значение появляется только после закрытия 4h/1d-бара.
  - **Chunk-aware:** ресемпл/индикаторы внутри каждой (series, chunk_id) группы, бары не склеиваются через простои сборщика / выключения ПК.
  - Локальные индикаторы (RSI/MACD/BB/ATR/ADX/EMA), чтобы не плодить циклический импорт с feature_engineering.
- **Фичи (Block B):** `mtf_4h_{trend_direction,rsi,macd_signal,bb_position,atr_normalized,adx}`, `mtf_1d_{trend_direction,rsi,above_sma200,bb_width,volume_trend}`, `mtf_consensus_long`/`_short` (0..3 по 1h+4h+1d), `mtf_alignment` (все TF согласны).
- **Block C (MTF confirmation filter):** `mtf_confidence_modifier()` — чистая функция (4h/1d против сигнала → штраф ×0.80/×0.70, полный consensus 3/3 → буст ×1.15). Подключение в `predictions.py`/`live_monitor.py` отложено на Фазу 6.0 (live-интеграция), как и в funding 2.2/2.3.
- **Block D (per-TF модели / cross-horizon consensus):** относится к Фазе 3.2 (multi-horizon) — отложено туда.
- **Интеграция:** `FeatureEngineer.create_real_mtf_features` вызывается в `engineer_features()` (старый `create_multitimeframe_features` сохранён — фичи аддитивные, без коллизий имён).
- **Тесты:** `tests/test_mtf_features.py` — 26 кейсов (no-op без OHLC/date/empty; точная OHLC-агрегация; диапазоны RSI/ADX ∈ [0,100]; trend_direction ∈ {-1,0,1}; up/down тренд → ±1; look-ahead: значение только после закрытия бара; chunk-reset; multi-series независимость; consensus 0..3 + alignment; confidence modifier штрафы/буст/нейтраль; интеграция через FeatureEngineer). **561/561 overall green.**

### Что у вас

`FeatureEngineer._add_multitimeframe_features()` — proxy из 1h свечей: `rolling(4).last()` для "4h" и `rolling(24).last()` для "daily". Это приближение — пропускает open/high/low aggregation, неточно отражает реальные 4h/1d уровни.

### Как делают лучшие

**Исследование (arxiv 2508.02356, Neural Network Multi-Timeframe):**

- Single timeframe: ~42% accuracy
- Multi-timeframe confluence: ~68% accuracy
- - institutional order flow alignment: ~81% accuracy
- - adaptive filters: ~89% accuracy

**Рекомендуемые комбинации (1:4-1:6 ratio):**

- 15m entry + 1h confirmation
- 1h entry + 4h confirmation
- 4h direction + 1d bias

**Freqtrade informative_pairs:**

- Отдельный fetch OHLCV для каждого timeframe
- Features вычисляются на каждом TF
- Higher TF confirms direction, lower TF refines entry

**Quantum Algo (production TradingView):**

- Smart Money Concepts на нескольких TF одновременно
- Higher TF demand/supply zones → lower TF entry
- MTF regime detection

### Что нужно реализовать

**A. Multi-Timeframe Data Fetcher:**

Расширить `data_fetcher.fetch_crypto_data()`:

```python
TIMEFRAMES = {
    '1h': '1h',    # основной (текущий)
    '4h': '4h',    # confirmation
    '1d': '1d',    # bias/regime
}
```

Загружать 4h и 1d свечи параллельно через CCXT. Хранить в `MarketData` с отдельным идентификатором timeframe (добавить поле `timeframe` в модель или отдельная таблица `MarketData4h`, `MarketData1d`).

**B. MTF Feature Engineering (новый блок `_add_real_mtf_features()`):**

```python
# 4h features
mtf_4h_trend_direction     # EMA20_4h > EMA50_4h → 1, else -1
mtf_4h_rsi                 # RSI на 4h свечах
mtf_4h_macd_signal         # MACD histogram sign на 4h
mtf_4h_bb_position         # где цена относительно BB на 4h
mtf_4h_atr_normalized      # волатильность на 4h
mtf_4h_adx                 # сила тренда на 4h

# 1d features
mtf_1d_trend_direction     # EMA20_1d > EMA50_1d
mtf_1d_rsi                 # Daily RSI
mtf_1d_above_sma200        # цена выше 200 SMA (bull market proxy)
mtf_1d_bb_width            # сжатие/расширение BB на daily
mtf_1d_volume_trend        # растёт/падает volume на daily

# MTF consensus
mtf_consensus_long         # 1h_long + 4h_long + 1d_long → 0..3
mtf_consensus_short        # 1h_short + 4h_short + 1d_short → 0..3
mtf_alignment              # все TF agree? (bool)
```

**C. MTF Confirmation Filter (в `predictions.py` и `live_monitor.py`):**

```python
# После ML signal generation:
if signal == "LONG":
    if mtf_4h_trend_direction == -1:  # 4h тренд SHORT
        # Варианты:
        # 1) Block signal completely
        # 2) Reduce confidence by 20%
        # 3) Require very_strong instead of strong
        effective_confidence *= 0.80
    if mtf_1d_trend_direction == -1:  # Daily тренд SHORT
        effective_confidence *= 0.70
    if mtf_consensus_long == 3:       # все TF align
        effective_confidence *= 1.15  # boost
```

**D. Per-Timeframe Models (advanced):**

- Отдельные ML модели для 4h horizon (вход и выход на 4h свечах)
- Cross-horizon consensus: если 1h-модель LONG + 4h-модель LONG → meta-confidence boost
- 4h модель: `MAX_HOLDING_PERIODS["4h"] = 12` (12 четырёхчасовых баров = 48 часов)

---

## [Фаза 2.1d] Multi-Source Sentiment Engine

### ✅ UPDATE 18.04.2026: Feature engineering Block D — DONE + TESTS

`FeatureEngineer.create_sentiment_features` в `ml_models/feature_engineering.py`. Derivatives поверх `sentiment_<src>_{score,volume}` колонок (динамически для news / lunarcrush / reddit / twitter / любых новых источников) + `news_count_1h`. Fear & Greed обработан в 2.1c.

Состав (Smart Money API 5-layer voting + STRIBOG HMM/NLP + Twitter Alpha Tracker v2):

1. **Per-source дериваты (цикл по всем `sentiment_<src>_score`):** `_z_score_24h` (chunk-aware), `_velocity_6h` = `diff(6)`, `_extreme_pos` (>0.60) / `_extreme_neg` (<-0.60)
2. **Aggregate sentiment:** weighted mean с корректным nan-skipping (вес NaN-источника не попадает в знаменатель, renormalise per-row). DEFAULT_WEIGHTS: `news` 0.35 / `lunarcrush` 0.25 / `reddit` 0.20 / `twitter` 0.20 / unknown 0.15. + `sentiment_sources_count` (quality proxy) + `sentiment_aggregate_z_score_24h`
3. **News volume:** `news_count_24h` (rolling sum), `news_count_24h_ma_7d`, `news_velocity_6h` = `diff(6)`, `news_volume_spike` flag (news_24h > 2× 7d_MA)
4. **Price-sentiment divergence:** `sentiment_price_divergence_24h` binary = `(price_chg_24h > 0 & sent_chg_24h < 0) OR (price_chg < 0 & sent_chg > 0)` — warning перед разворотом (crowded positioning signal)
5. **Composite regime:** `sentiment_regime_bullish` = `(aggregate > 0.30) AND (no divergence)`, bearish аналогично. **Divergence блокирует regime-флаг** — защита от входа в crowded trade

News-only mode (без `sentiment_`* колонок) работает и генерирует `news_count_*` / `velocity` / `spike` самостоятельно.

Все rolling — через `_rolling_onchain`. Если ни `sentiment_*`, ни `news_count_1h` не присутствуют — no-op.

**Тесты:** `tests/test_sentiment_features.py` — 22 кейса (noop + unrelated volume-only col + empty; per-source: z/velocity/extreme_pos_neg list + multiple sources all derived; aggregate: weighted mean math (news 0.35 vs reddit 0.20 → 0.273 точно) + skip NaN sources per row + unknown source default weight + all-NaN → aggregate NaN + sources_count=0 + z-score spike; news: 24h sum=24 точно / velocity jump 0→10 / spike flag fires 10× baseline AND не фолсит при baseline; divergence: up-down=1 / up-up=0; composite regime: strong+no-div → bullish / strong neg+no-div → bearish / divergence блокирует bullish даже при aggregate>0.30; news-only mode генерирует news_count_24h БЕЗ aggregate_score; pipeline integration 8 колонок + regression guard). 22/22 green, 268/268 overall.

**Что у вас (исходная картина):**

Fear & Greed Index (alternative.me) → хранится в `MarketData` с `cryptocurrency="FEAR_GREED"`. **Не подаётся** в ML features. Это единственный sentiment source.

### Как делают лучшие

**Smart Money API (68% WR on high confidence):**

- 5 data layers combined: whale tracking + on-chain + derivatives + news/macro + Fear&Greed
- Real-time news classification → auto-adjust signal confidence
- Sentiment alone: 48% prediction. Sentiment + whale consensus + funding: 61% accuracy.

**STRIBOG (Ethereum DEX trading bot):**

- HMM/Transformer-based regime detection
- NLP-scored news → sentiment score per asset
- On-chain sentiment (token flows, DEX volumes)
- MEV-aware execution

**Twitter Alpha Sentiment Tracker v2 (open-source):**

- FinBERT + VADER hybrid scoring
- Tiered account watchlist (smart money vs retail)
- Confidence threshold on sentiment score
- Telegram delivery

### Что нужно реализовать

**A. Fear & Greed Integration (БЫСТРАЯ ПОБЕДА — данные уже в DB!):**

В `FeatureEngineer.engineer_features()` добавить:

```python
def _add_fear_greed_features(self, df, currency):
    """Pull Fear&Greed from MarketData, merge by date."""
    fg = MarketData.objects.filter(
        cryptocurrency="FEAR_GREED"
    ).values('date', 'close_price')  # close_price = FG value
    
    # Features:
    # fear_greed_value: raw 0-100
    # fear_greed_z_score: (value - 30d_mean) / 30d_std
    # fear_greed_change_3d: momentum
    # fear_greed_extreme: value < 20 (extreme fear) or > 80 (extreme greed)
    # fear_greed_reversal: extreme -> значение разворачивается (contrarian)
```

**B. Sentiment API Integration (новый модуль `fetching/sentiment_collector.py`):**

**Только бесплатные источники** (платные TradingVibe/LunarCrush paid tier исключены):

1. **Alternative.me Fear&Greed** (free, без ключа) — уже собирается в `SentimentData`
2. **CoinGecko trending** (free, без ключа) — уже собирается
3. **Reddit r/cryptocurrency + r/Bitcoin** — pushshift / PRAW с read-only OAuth (бесплатный tier, 100 req/min)
4. **RSS news headlines** (CoinTelegraph, CoinDesk, etc.) — уже собирается в `NewsHeadline`, далее на них запускается FinBERT (Фаза 3.3)
5. **Google Trends** (pytrends, free без ключа) — Фаза 0
6. **On-chain proxy sentiment** (Фаза 0: whale net flows, stablecoin supply, ETF flows) — действует как "институциональный" sentiment, лучше retail-твитов

```python
class SentimentCollector:
    """
    Собирает бесплатные sentiment-сигналы, нормализует к [-1, +1],
    сохраняет в SentimentData (source-field позволяет хранить все источники в одной таблице).
    """
    def fetch_fear_greed(self) -> dict:
        """alternative.me FnG index (free, без ключа). → уже работает."""

    def fetch_reddit_mentions(self, symbols) -> dict:
        """PRAW read-only: частота упоминаний + upvote ratio по r/cryptocurrency, r/Bitcoin, r/ethfinance."""

    def fetch_google_trends(self, symbols) -> dict:
        """pytrends (free): per-keyword weekly search interest, proxy для retail attention."""

    def aggregate(self, sources) -> dict:
        """Weighted average: Reddit 0.25, FnG 0.35, GTrends 0.15, on-chain proxy 0.25."""
```

**C. News NLP Pipeline (модуль `fetching/news_analyzer.py`):**

> ### ✅ UPDATE 29.05.2026: Фаза 3.3 DONE + TESTS
>
> Реализовано через существующий sentiment-пайплайн (минимальный blast radius): FinBERT пишет в `SentimentData(source="finbert")`, откуда `get_sentiment_df` автоматически делает колонки `sentiment_finbert_{score,volume}`, а `FeatureEngineer.create_sentiment_features` (2.1d) сам считает z-score / velocity / extreme / вклад в aggregate. **Изменений в feature_engineering не потребовалось**, кроме веса источника.
>
> - `**fetching/news_analyzer.py`** — `CryptoNewsAnalyzer`:
>   - `transformers` импортируется **лениво** (опциональная тяжёлая зависимость; в окружении сейчас стоит только torch). Скорер инъектируется в конструктор (`scorer=...`) → юнит-тесты без модели.
>   - `score_texts` (FinBERT label+prob → signed [-1,1] + confidence), `analyze_headlines` (aggregate), `per_asset_sentiment` (бакетинг по символам).
>   - `extract_symbols`: приоритет `NewsHeadline.symbols_mentioned` (его уже заполняет news_collector), fallback — keyword-матч.
>   - `aggregate_scores`: confidence-weighted mean (neutral тянет к 0), clamp [-1,1], volume = кол-во.
>   - `run_finbert_analysis(...)`: читает `NewsHeadline` в окне → агрегирует per (symbol, hour) → `update_or_create` в `SentimentData(source="finbert")` (идемпотентно). RuntimeError с понятным сообщением, если transformers не установлен.
> - `**management/commands/analyze_news_finbert.py`** — `--days N`, `--dry-run`.
> - **Вес источника:** в `create_sentiment_features.DEFAULT_WEIGHTS` добавлен `"finbert": 0.35` (на уровне `news`).
> - **requirements.txt:** `transformers==4.57.1` (опционально, для FinBERT; torch уже есть).
> - **Тесты:** `tests/test_news_analyzer.py` — 25 кейсов (label→signed; aggregate confidence-weighted/clamp/neutral/empty/volume; extract_symbols приоритет/fallback/none/normalize; analyzer score/analyze/per-asset/multi-symbol; run: пишет SentimentData, dry-run, идемпотентность, hour-бакетинг, пустое окно; интеграция: source=finbert → `sentiment_finbert_`* в `get_sentiment_df`). **612/612 overall green.**
>
> Реальный инференс FinBERT (`ProsusAI/finbert`) запускается, когда установлен `transformers` — код готов и протестирован на инъецированном скорере.

```python
class CryptoNewsAnalyzer:
    """
    FinBERT-based news sentiment analysis.
    Sources: CoinTelegraph RSS, CoinDesk RSS, BlockBeats RSS.
    Runs every 15 minutes.
    """
    def __init__(self):
        self.model = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    
    def analyze_headlines(self, headlines: list[str]) -> float:
        """
        Returns aggregate sentiment [-1..+1].
        Filter by relevance: NER for token/exchange mentions.
        """
    
    def get_per_asset_sentiment(self, asset: str) -> dict:
        """
        Returns: {
            'sentiment': float,     # -1 to +1
            'confidence': float,    # model confidence
            'volume': int,          # number of relevant articles
            'velocity': float,      # % change in article volume (spike = event)
        }
        """
```

Важно: **sentiment velocity** (резкий рост количества новостей) — более сильный сигнал, чем raw sentiment. Spike в news volume = что-то случилось → risk-off или opportunity.

**D. Macro Calendar (модуль `fetching/macro_calendar.py`):**

```python
MACRO_EVENTS = {
    # Recurring events (dates fetched from API or hardcoded)
    'FOMC': {'impact': 'high', 'hours_before_reduce': 6, 'hours_after_reduce': 2},
    'CPI': {'impact': 'high', 'hours_before_reduce': 4, 'hours_after_reduce': 1},
    'NFP': {'impact': 'medium', 'hours_before_reduce': 2, 'hours_after_reduce': 1},
    # Crypto-specific
    'BTC_HALVING': {'impact': 'extreme'},
    'ETH_UPGRADE': {'impact': 'high'},
    'TOKEN_UNLOCK': {'impact': 'medium', 'per_asset': True},
}

class MacroCalendar:
    def is_high_impact_window(self) -> tuple[bool, str]:
        """True if within N hours of high-impact event."""
    
    def get_event_features(self) -> dict:
        """hours_to_next_event, event_impact_level, is_pre_event, is_post_event"""
```

Integration: перед FOMC/CPI → reduce position size 50% или skip new entries. After event → wait 1-2 hours for dust to settle.

**E. 10+ Sentiment Features для ML:**

```python
sentiment_aggregate        # weighted mean across sources
sentiment_z_score          # anomaly detection
sentiment_velocity         # rate of change
sentiment_divergence       # price up + sentiment down = warning
news_volume_spike          # boolean
macro_event_proximity      # hours to next major event
fear_greed_value           # 0-100
fear_greed_extreme         # boolean (< 20 or > 80)
social_volume_change_24h   # LunarCrush
social_engagement_score    # LunarCrush galaxy_score
```

---

## [Фаза 4.3] Adaptive Kelly Position Sizing

### Что у вас

`POSITION_SIZE_PCT = 0.08` (8% баланса), `LEVERAGE_BY_STRENGTH` (1x-2x). Одинаковый размер для confidence 0.36 и 0.95. Нет drawdown throttling. Нет correlation adjustment.

### Как делают лучшие

**Research (Hyper-Quant, 2026):**

- Full Kelly: математически оптимален, но drawdown до 65% при 10-trade losing streak (55% WR)
- **Half-Kelly**: 75% growth, 25% variance — golden standard
- **Quarter-Kelly**: 44% growth, 6% variance — ultra-conservative

**Adjustments (production systems):**

- Volatility scaling: 0.5x-1.5x multiplier based on ATR regime
- Confidence scaling: higher confidence → closer to half-Kelly; lower → closer to quarter-Kelly
- Drawdown throttling: -10% DD → 0.75x; -15% DD → 0.50x; -25% DD → stop trading
- Correlation adjustment: reduce per-position size by up to 30% when positions correlated
- Minimum edge filter: only trade signals with >= 3% estimated edge

**Practical wisdom:**

- Position sizing determines **70-80% of long-term returns**
- Most traders focus on entry signals but ignore sizing — huge mistake

### Что нужно реализовать

**A. `KellyPositionSizer` (новый модуль `trading/kelly_sizer.py`):**

```python
class KellyPositionSizer:
    """
    Adaptive fractional Kelly position sizing.
    
    Base: half-Kelly fraction (f/2)
    Adjusted by: volatility, confidence, drawdown, correlation, regime, edge.
    
    f* = (p * b - q) / b
    where:
        p = rolling win rate (last 50 trades for this pair)
        b = avg_win / avg_loss (payoff ratio)
        q = 1 - p
    
    Final: size_pct = f*/2 * vol_mult * conf_mult * dd_mult * corr_mult * regime_mult
    Clamped to [MIN_SIZE, MAX_SIZE]
    """
    
    KELLY_FRACTION = 0.5        # half-Kelly
    MIN_TRADES_FOR_KELLY = 20   # fallback to fixed if fewer trades
    ROLLING_WINDOW = 50         # last N trades
    
    MIN_SIZE_PCT = 0.02         # 2% minimum
    MAX_SIZE_PCT = 0.15         # 15% maximum (cap)
    FALLBACK_SIZE_PCT = 0.06    # если мало данных
    
    # Volatility scaling
    VOL_BASE_ATR_MULT = 1.0     # reference ATR level
    VOL_SCALE_MIN = 0.5         # low vol → up to 1.5x size
    VOL_SCALE_MAX = 1.5         # high vol → down to 0.5x size
    
    # Confidence scaling
    CONF_BASE = 0.50            # reference confidence
    CONF_SCALE_MIN = 0.6        # low conf → smaller size
    CONF_SCALE_MAX = 1.3        # high conf → bigger size
    
    # Drawdown throttling
    DD_THRESHOLD_1 = 0.10       # -10% → 0.75x
    DD_MULT_1 = 0.75
    DD_THRESHOLD_2 = 0.15       # -15% → 0.50x
    DD_MULT_2 = 0.50
    DD_THRESHOLD_3 = 0.25       # -25% → STOP
    DD_MULT_3 = 0.0
    
    # Correlation adjustment
    CORR_THRESHOLD = 0.70       # positions corr > 0.7 → reduce
    CORR_REDUCTION_PER_POS = 0.10  # -10% per correlated position
    
    # Minimum edge
    MIN_EDGE_PCT = 0.03         # don't trade if estimated edge < 3%
    
    def compute_size(
        self,
        currency: str,
        signal_direction: str,
        confidence: float,
        strength: str,
        current_atr: float,
        baseline_atr: float,
        current_drawdown_pct: float,
        open_positions: list,
        regime: str,
    ) -> PositionSize:
        """
        Returns PositionSize(
            size_pct: float,
            leverage: int,
            kelly_raw: float,
            adjustments: dict,  # breakdown of each multiplier
            skip_reason: str | None,  # if size=0, why
        )
        """
```

**B. Drawdown Tracker (расширение `performance_monitor.py`):**

```python
def get_current_drawdown(self) -> float:
    """
    Peak-to-trough drawdown of equity curve.
    Uses TradeRecord to reconstruct equity.
    Returns negative float (e.g., -0.12 for 12% drawdown).
    """
```

**C. Correlation Matrix (новый helper):**

```python
def compute_position_correlations(open_positions, lookback_hours=168):
    """
    Rolling correlation matrix between open position pairs.
    Returns: average pairwise correlation, max correlation.
    Used to reduce sizing when portfolio is directionally concentrated.
    """
```

**D. Integration:**

- `live_monitor._execute_signal()`: replace `POSITION_SIZE_PCT` with `kelly_sizer.compute_size()`
- `backtest.py`: use Kelly sizer for realistic sizing simulation
- `strategy_config.py`: retain fixed params as fallback; add `KELLY_ENABLED` flag
- Telegram alert: log каждую позицию с breakdown: "BTC LONG 5.2% (Kelly 8.1%, vol 0.85, conf 1.1, dd 0.75)"

---

## [Фаза 3.2] Multi-Horizon (4h + 24h + 7d) (бывшая 5.2 — перенесена ДО Feature Freeze)

### ✅ UPDATE 29.05.2026: DONE + TESTS

Реализован детерминированный/тестируемый core multi-horizon; system-wide активация трёх горизонтов закрыта флагом для controlled rollout (как ENABLE_*-флаги других фаз). Тяжёлое 3-горизонтное обучение/live оплачивается в Фазе 3.6 (bulk-tune) / 6.0 (live).

- `**strategy_config.py` (Block A/B — per-horizon параметры):**
  - `MAX_HOLDING_PERIODS = {"4h": 12, "24h": 36, "7d": 168}`.
  - `ADAPTIVE_SL_MULTIPLIERS_BY_HORIZON` / `ADAPTIVE_TP_MULTIPLIERS_BY_HORIZON`: 4h tighter (SL 1.0/1.5/2.0, TP 0.8/1.0/1.5), 24h = legacy (byte-identical), 7d wider (SL 4.0/5.0/6.0, TP 3.0/4.0/5.0).
  - `TRAILING_ACTIVATION_BY_HORIZON = {"4h": 0.8, "24h": 1.0, "7d": 1.0}` (4h — ранний trailing).
  - `MIN_STRENGTH_BY_HORIZON` (7d → только very_strong), `MAX_LEVERAGE_BY_HORIZON` (7d → 1x).
  - Резолверы `sl_multipliers_for/tp_multipliers_for/trailing_activation_for/horizon_hours_for/min_strength_for/max_leverage_for` — для неизвестного горизонта возвращают 24h-значения.
  - `ALL_HORIZONS = ["4h","24h","7d"]`, `MULTI_HORIZON_ENABLED` (env, default False), `HORIZONS = ALL_HORIZONS if MULTI_HORIZON_ENABLED else ["24h"]` — дефолт не меняет production-поведение.
- `**train_models.py` (horizon-aware target labeling):** path-aware PnL-симуляция теперь берёт `sl_mult/tp_mult` и `trailing_activation` через резолверы по `horizon`, `horizon_hours` через `horizon_hours_for`. Для 24h всё byte-identical (backward-compat).
- `**trading/horizon_consensus.py` (Block C — Cross-Horizon Consensus Engine):** чистый `HorizonConsensus.evaluate(dict[horizon→HorizonSignal]) → ConsensusResult`. Правила: never-trade-against-7d (hard skip), 4h-в-одиночку требует very_strong, 4h+24h согласны → достаточно strong, consensus_score 0..3, full 3/3 → ×1.20 буст. Anchor = 24h→4h→7d. Подключение в predictions/live_monitor отложено на Фазу 6.0.
- **Block D (per-TF модели 4h-выход):** реализуется в Фазе 3.6 bulk-tune (3 горизонта × модели), параметры (max_holding/SL/TP) уже заданы здесь.
- **Тесты:** `tests/test_multi_horizon.py` — 26 кейсов (config: 4h tighter / 7d wider / 24h backward-compat / fallback / holding / trailing / hours / strength / leverage / HORIZONS default; consensus: all-agree boost, against-7d skip, 4h-alone weak skip / very_strong trade, 4h+24h strong sufficient, 24h-only, no-anchor skip, empty, anchor-prefers-24h, lowercase-norm, none-signal-ignored). **587/587 overall green, 0 warnings** (попутно убраны 2 FutureWarning: `pct_change(fill_method=None)` в data_aggregator + фильтр на `tsfracdiff` swapaxes).

### Что у вас

`HORIZONS = ["24h"]` — единственный горизонт. Модели и сигналы только на 24 часа.

### Что нужно реализовать

**A. 4h Horizon (приоритет #1):**

- Target labeling: path-aware PnL simulation с `MAX_HOLDING_PERIODS["4h"] = 12` (12 баров)
- SL/TP multipliers: tighter (ATR × 1.0/1.5/2.0 для SL; ATR × 0.8/1.0/1.5 для TP)
- Advantages: faster feedback loop, больше сделок, меньше exposure time, меньше funding cost
- Trailing: `TRAILING_ACTIVATION_4H = 0.8` (earlier activation for shorter hold)

**B. 7d Horizon (приоритет #2, swing trading):**

- Target: `MAX_HOLDING_PERIODS["7d"] = 168` (7 × 24)
- Wider SL/TP: ATR × 4.0/5.0/6.0 для SL
- Только very_strong signals
- Leverage: 1x only (long holding = funding cost + overnight risk)

**C. Cross-Horizon Consensus Engine:**

```python
class HorizonConsensus:
    """
    4h LONG + 24h LONG + 7d LONG → consensus_score = 3 → boost confidence 20%
    4h LONG + 24h HOLD + 7d SHORT → consensus_score = 0 → skip signal
    4h SHORT + 24h SHORT → score = 2 → normal confidence
    
    Rules:
    - Never trade against 7d signal (daily bias)
    - 4h signal alone requires very_strong
    - 4h + 24h agree → strong sufficient
    """
```

---

## [Фаза 3.5.1] Feature Coverage Audit — чекпоинт ПЕРЕД Feature Freeze

### Зачем эта фаза

К моменту Фазы 3.6 (bulk-tune Optuna) мы должны быть **железно уверены**, что ВСЕ фичи, которые мы добавляли в Фазах 2.1a–e / 2.2 / 2.3 / 3.0 / 3.1 / 3.2 / 3.3 / 3.4 / 3.5, реально доходят до `fit(X_train, y_train)` и до live `make_predictions`. Bulk-tune стоит десятки часов — если хотя бы один блок фич (например `liq_`* или `finbert_*`) molча дропается на этапе `DataTransformer.transform` или отсутствует в `TREE_FEATURES_TEMPLATE`, мы платим за оптимизацию **неполной** модели, после чего её придётся гонять ещё раз.

Уже сейчас добавленные блоки 2.1a–e создают ~90 новых колонок в `FeatureEngineer.engineer_features`. Каждая следующая фаза (2.2 funding, 3.0 fracdiff, 3.1 MTF, 3.2 multi-horizon, 3.3 FinBERT, 3.4 ensemble, 3.5 meta-labeling) добавит ещё десятки признаков. Между их созданием и попаданием в обучающую матрицу есть как минимум пять точек потерь:

1. Забыли вызвать `create_<block>_features` в `engineer_features()` pipeline
2. `DataTransformer` отфильтровал по старому `TREE_FEATURES_TEMPLATE` / `LSTM_FEATURES_TEMPLATE`
3. `feature_store` / `cached columns` не инвалидировался — модель обучается на старом кэше
4. Тренировочный фильтр `.dropna()` выбросил все строки, если новая фича warm-up'ом в 7d попала на короткий датасет
5. Live-путь (`predictions.make_predictions`) не вызывает `engineer_features` — у нас это уже было (фикс в Фазе 1.4), но новые блоки могут повторить историю

### Что нужно реализовать

**A. Feature Registry (`ml_models/feature_registry.py`) — единый источник истины:**

```python
@dataclass(frozen=True)
class FeatureSpec:
    name: str                # e.g. "liq_cascade_risk_score"
    block: str               # e.g. "liquidation" | "orderbook" | "onchain" | ...
    phase: str               # e.g. "2.1a"
    mandatory: bool          # True → отсутствие = CRITICAL failure
    model_families: tuple    # ("tree", "lstm", "logreg", "meta") — какие модели потребляют
    min_history_hours: int   # warm-up window (для проверки dropna wipeout)
    added_at: str            # ISO-дата добавления (для changelog)

FEATURE_REGISTRY: dict[str, FeatureSpec] = {
    # Phase 2.1a — liquidations
    "liq_volume_usd_24h": FeatureSpec(..., block="liquidation", phase="2.1a", mandatory=True, ...),
    "liq_cascade_risk_score": FeatureSpec(..., mandatory=True, ...),
    # Phase 2.1b — orderbook
    "ob_pressure_score": FeatureSpec(..., block="orderbook", phase="2.1b", mandatory=True, ...),
    # ... и так для каждого блока ...
}
```

Регистр пополняется **одновременно** с добавлением новой фичи в `FeatureEngineer` — правило для всех последующих фаз.

**B. Management Command `manage.py audit_feature_coverage`:**

Выход: human-readable report + машинный JSON для CI.

Checks:

1. **Engineering coverage:** для сэмпла per-symbol DataFrame прогоняем `FeatureEngineer.engineer_features(sample)` и сверяем: `REGISTRY.keys() ⊆ sample.columns`. Любая `mandatory=True` не в output → CRITICAL.
2. **Transformer coverage:** прогоняем `DataTransformer.transform(sample)` — все mandatory фичи должны остаться в output (не быть отфильтрованы по `TREE_FEATURES_TEMPLATE`).
3. **Template sync:** `TREE_FEATURES_TEMPLATE ⊇ {f for f in REGISTRY if "tree" in f.model_families}`. Любая mandatory tree-фича не в template → CRITICAL. Обратное (фича в template, но не в registry) → WARN (легаси-фичи).
4. **Training X_train coverage:** эмулируем `train_models._prepare_training_data(currency="BTC/USDT", horizon=24)` и проверяем `set(X_train.columns)`. Дополнительно — `X_train.isna().sum() / len(X_train) < 0.50` (не дропнулось >50% из-за warm-up одной новой фичи).
5. **Live parity:** прогоняем `make_predictions(currency="BTC/USDT", ...)` в dry-run режиме и сверяем `X_live.columns == X_backtest.columns` (продолжение Фазы 1.4 на уровне набора колонок).
6. **SHAP baseline coverage:** если доступен `shap_baseline.json` (Фаза 3.7 может ещё не быть), проверить что он покрывает все mandatory фичи.
7. **Feature warm-up check:** для каждой фичи `f` из registry, имеющей `min_history_hours`, проверить, что на стандартном training window (обычно 90 дней = 2160 часов) NaN-доля < 20%.

Exit codes: `0` — всё OK, `1` — WARN, `2` — CRITICAL. Встраивается в pre-tune CI gate Фазы 3.6 (bulk_tune_all проверяет `audit_feature_coverage --strict` перед стартом Optuna и отказывается стартовать при CRITICAL).

**C. Тесты `tests/test_feature_coverage.py`:**

- Регистр синхронизирован с реальным output `FeatureEngineer.engineer_features` (никаких «фича в registry, но её нет на выходе» и наоборот для mandatory)
- Каждая mandatory tree-фича присутствует в `TREE_FEATURES_TEMPLATE`
- Каждая mandatory lstm-фича присутствует в `LSTM_FEATURES_TEMPLATE`
- `audit_feature_coverage` корректно возвращает CRITICAL, если удалить random фичу из registry-input (искусственный fault injection)
- Smoke-тест: команда проходит на синтетическом in-memory DataFrame без падений

**D. Процесс обновления registry (правило для будущих фаз):**

Любой PR/патч, который добавляет в `FeatureEngineer` новый метод `create_*_features`, ОБЯЗАН:

1. Добавить в `FEATURE_REGISTRY` все новые фичи с заполненными `block` / `phase` / `mandatory`
2. Обновить `TREE_FEATURES_TEMPLATE` и/или `LSTM_FEATURES_TEMPLATE` (в зависимости от `model_families`)
3. Прогнать `manage.py audit_feature_coverage` и приложить отчёт к PR

Это превращает «забыл wire'нуть фичу» из silent failure в compile-time (test-time) ошибку.

**E. Interaction Pre-Check (новый gate перед bulk-tune):**

Перед запуском Optuna (Фаза 3.6) прогнать лёгкий ablation scan — 20 trials Optuna с булевыми on/off флагами на каждый блок — чтобы обнаружить отрицательные взаимодействия ДО многочасового bulk-tune:

```python
# manage.py run_block_interaction_check  (20 trials, ~15-30 min)
def objective(trial):
    blocks = {
        "liq":      trial.suggest_categorical("use_liq",      [True, False]),
        "ob":       trial.suggest_categorical("use_ob",       [True, False]),
        "cross":    trial.suggest_categorical("use_cross",    [True, False]),
        "sent":     trial.suggest_categorical("use_sent",     [True, False]),
        "onchain":  trial.suggest_categorical("use_onchain",  [True, False]),
        "mtf":      trial.suggest_categorical("use_mtf",      [True, False]),
        "finbert":  trial.suggest_categorical("use_finbert",  [True, False]),
        "fracdiff": trial.suggest_categorical("use_fracdiff", [True, False]),
    }
    active_cols = get_active_cols(blocks)
    return walk_forward_sharpe(X[active_cols], y)  # быстрый прогон, 1 fold
```

Если в лучших trials какой-то блок стабильно `False` — он мешает в комбинации, исключить из основного bulk-tune. Это не заменяет полный ablation, но ловит явные конфликты за полчаса.

**F. VIF-Redundancy Check (последний резерв — только если система реально деградирует):**

Применять ТОЛЬКО когда Sharpe на OOF уверенно снижается от ретрейна к ретрейну и interaction check не дал однозначного ответа. Автоматически удаляет конкретные признаки с VIF > 10 внутри проблемного блока — без удаления всего блока:

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor

def vif_prune(X: pd.DataFrame, threshold: float = 10.0) -> list[str]:
    """Итеративно убирает признак с наибольшим VIF, пока max(VIF) > threshold."""
    cols = list(X.columns)
    while True:
        vif_vals = [variance_inflation_factor(X[cols].values, i) for i in range(len(cols))]
        max_vif = max(vif_vals)
        if max_vif <= threshold:
            break
        cols.pop(vif_vals.index(max_vif))
    return cols  # возвращает список оставшихся признаков
```

**Не запускать проактивно** — это инструмент пожаротушения, а не штатная процедура.

**E. Back-fill текущего состояния (Фазы 2.1a–e):**

Первый проход audit'а заполнит registry для уже реализованных блоков:

- `liquidation` (Фаза 2.1a) — 19 фич
- `orderbook` (Фаза 2.1b) — ~25 фич
- `cross_asset` (Фаза 2.1c) — ~30 фич
- `sentiment` (Фаза 2.1d) — динамический набор + news + composite = ~15 фич в базе
- `onchain` (Фаза 2.1e) — ~15 фич

Итого ~100 фич из 2.1 должны оказаться в registry и пройти audit ДО того, как мы начнём добавлять 2.2/2.3/3.x.

### Интеграция с Фазой 3.6

`manage.py bulk_tune_all` **обязан** запускать `audit_feature_coverage --strict` первым шагом. Если audit вернул CRITICAL — Optuna не стартует, в лог пишется список несинхронизированных фич. Это снимает риск дорогостоящей оптимизации на неполной feature matrix.

### Definition of Done

- `ml_models/feature_registry.py` создан, заполнен для всех Фаз 2.1a–e (≥ 100 mandatory-фич)
- `manage.py audit_feature_coverage` работает, выдаёт JSON + markdown report, возвращает правильные exit codes
- `tests/test_feature_coverage.py` — все кейсы зелёные, включая fault-injection
- В `bulk_tune_all` (Фаза 3.6, когда она появится) встроен `audit_feature_coverage --strict` pre-gate
- Правило «новая фича → запись в registry» зафиксировано в CONTRIBUTING.md или в docstring `FeatureEngineer`
- Первый реальный прогон audit'а на текущей кодовой базе: 0 CRITICAL (WARN ок — это легаси-колонки в template без записи в registry)

### ✅ СДЕЛАНО + РЕАЛЬНЫЙ ОТЧЁТ АУДИТА

**Архитектурное уточнение (отличие от исходного плана):**
В коде **нет** статических `TREE_FEATURES_TEMPLATE` / `LSTM_FEATURES_TEMPLATE`.
`DataTransformer.fit` (`ml_models/tree_models.py`) **динамически** берёт ВСЕ числовые
колонки из `engineer_features` (кроме target/price/meta). Значит риск «забыли добавить
фичу в шаблон» **физически отсутствует**. Проверки плана адаптированы под реальную
архитектуру (template-sync заменён на transformer-survival + schema-stability).

**Что проверено в коде (трассировка от создания фичи до обучения и live):**

- ✅ Все 21 `create_*_features` вызываются в `FeatureEngineer.engineer_features`
(включая liquidation/orderbook/onchain/cross/sentiment/funding/real-MTF/fracdiff).
- ✅ Тренинг (`train_models._prepare_training_data`, стр. 604) вызывает
`engineer_features`; `X_all` = все колонки минус target/meta. Далее идёт
**легитимный** feature-selection (low-variance/collinear/unstable/corr-cap-150) —
это осознанный pruning, а не silent-drop.
- ✅ **Live-парити (продолжение Фазы 1.4):** `predictions.make_predictions` (стр. 91)
И `precompute_signals_bulk` (стр. 451) оба вызывают `engineer_features` перед
`transformer.transform` → одинаковый набор колонок в backtest и live.
- ⚠️ **Реальный риск-фактор:** внешние блоки (liq/ob/onchain/sentiment/cross/funding)
создают фичи **только если** `build_unified_dataframe` отдал их source-колонки
(`liq_volume_usd_1h`, `ob_spread_bps`, `onchain_*`, `sentiment_*_score`,
`cross_*`, `funding_rate` …). Это и есть точка, которую закрывает аудит.
- ⚠️ LSTM/seq-модель (`transformer_seq.fit(df_processed)`) обучается на RAW-данных
**до** engineer_features — новые блоки кормят только tree-модели + stacking. Это by
design (LSTM ест последовательности OHLCV), отмечено для будущего expansion.

**Реализовано:**

- `**ml_models/feature_registry.py`** — `FeatureSpec` + `FEATURE_REGISTRY`
(75 mandatory-фич по 9 блокам), `BLOCK_SOURCE_COLUMNS` (source-колонки на блок),
хелперы `mandatory_features` / `features_by_block` / `all_source_columns`.
- `**manage.py audit_feature_coverage**` (`--rows / --json / --nan-threshold / --strict`):
строит синтетический unified-DF со всеми source-колонками, прогоняет
`engineer_features`, проверяет A) engineering coverage, B) transformer survival,
C) schema stability (схема не зависит от длины окна = live-парити на уровне колонок),
D) warm-up/NaN (WARN). Markdown + JSON, exit 0/1/2.
- **Pre-gate в `bulk_tune_all`**: первым шагом `run_audit()`; при CRITICAL Optuna
**не стартует** (`raise SystemExit(2)`), есть `--skip-audit` (на свой риск).
- `**tests/test_feature_coverage.py`** — 10 тестов (registry-sync, transformer-survival,
schema-stability, source-sample, **fault-injection** фантомной фичи → CRITICAL,
smoke management-команды).

**Результат первого прогона (`audit_feature_coverage`, синтетика 120 дней):**
`Status: OK (exit 0)`, 318 колонок на выходе, **0 CRITICAL, 0 WARN**, покрытие по блокам:
liquidation 12/12, orderbook 10/10, cross_asset 9/9, sentiment 9/9, sentiment_finbert 4/4,
onchain 9/9, funding 9/9, mtf 9/9, fracdiff 4/4. Полный pytest зелёный (671).

---

## [Фазы 3.5.2–3.5.4] Math-Analysis Feature Blocks — последний слой фич ПЕРЕД Feature Freeze

### Зачем эти фазы и откуда взялись

После 3.5.1 (аудит покрытия) мы проверили, что весь существующий feature set доходит
до обучения. Прежде чем заморозить фичи и потратить десятки часов на bulk-tune (3.6),
имеет смысл закрыть последний пробел: **разделы матанализа, которые в системе ещё не
применены, но используются топовыми quant-системами 2025–2026** и дают ортогональный
к текущим индикаторам сигнал. Подтверждение из свежих источников:

- **Wavelet (DWT)** — «Wavelet-enhanced multimodel framework» (ScienceDirect 2025):
снижение ошибки прогноза на 20–40% на RF/SVR/LSTM/GRU; DecoKAN (arxiv 2512.20028,
дек 2025) на BTC/ETH/XMR с multi-level DWT превзошёл все baseline.
- **Path Signatures (rough path theory, Terry Lyons)** — Benth/Harang/Straum (2026):
полиномы от сигнатуры универсально аппроксимируют функционалы от путей Ито; arxiv
2505.05332 (segmented signatures) улучшает Sharpe в pair-trading; CFA Institute (2025)
— сигнатурные фичи дают более ранние сигналы на FX, чем lag-индикаторы.
- **Ornstein-Uhlenbeck / half-life** — стандарт pairs-trading (QuestDB / Tradewink
2025): half-life = ln(2)/θ говорит, СТОИТ ЛИ вообще ждать reversion (то, чего нет у
RSI/BB).
- **Transfer Entropy** — направленная нелинейная причинность (Schreiber); НО Toda–
Yamamoto rolling 2025 показал, что BTC→ETH значим лишь в ~6.8% окон после FDR.
- **Copula** — асимметричная хвостовая зависимость BTC/ETH (lower-tail > upper-tail,
Annals of Applied Stats 2022; Bayesian mixture copula 2025). Это инструмент **risk/
sizing**, не фича → вынесен в Фазу 4.4 (см. ниже), не в feature set.

Общие инварианты для всех трёх реализованных блоков (важно для нашей архитектуры):
**look-ahead-safe** (только trailing-окно, zero-pad справа — без затягивания будущего),
**chunk-aware** (окно не пересекает границы `chunk_id` после простоев ПК), флаг
`ENABLE_*` для backward-compat. Все три строятся от OHLC(V) — НЕ требуют новых
коллекторов, поэтому реализуемы СЕЙЧАС (до накопления / до freeze).

### [Фаза 3.5.2] Causal Wavelet Multi-Resolution — ✅ DONE + TESTS (30.05.2026)

**Применение в системе:** цена = тренд (low-freq) + mid-scale волатильность + HF-шум.
Fracdiff (3.0) делает ряд стационарным, но НЕ разделяет масштабы. Вейвлет даёт regime-
сигнал, ортогональный fracdiff.

⚠️ **Look-ahead:** классический DWT/MODWT-MRA на ВСЁМ ряде НЕ causal (симметричный/
периодический padding затягивает будущее в правый край — Percival & Walden 2000;
0zean/MODWT-MARS). Реализация считает разложение по trailing-окну `[i-W+1 .. i]` с
`mode='zero'` (правый край = нули, будущее не участвует) — «trailing proxy с явным
прошлым support» (ml4trading.io).

- `**ml_models/wavelet_features.py`** (`add_wavelet_features`, db4, level 3, окно 64):
per-bar edge-разложение по (series, chunk_id). Фичи (8): `wav_lf_ratio` (доля энергии
тренда), `wav_hf_ratio` (доля шума D1), `wav_energy_d2_ratio`, `wav_energy_d3_ratio`,
`wav_entropy` (нормализованная вейвлет-энтропия 0..1 — низкая = трендовый рынок),
`wav_trend_dev` (логцена − денойзенный тренд = overextension/MR), `wav_trend_regime`,
`wav_noise_regime`.
- Зависимость **PyWavelets 1.9.0** (чистое колесо, добавлено в requirements). При
отсутствии — no-op с warning.
- Флаг `ENABLE_WAVELET_FEATURES` (default True).
- `**tests/test_wavelet_features.py`** — 14 тестов (no-op; energy-ratios sum→1 при
level=3; entropy∈[0,1]; warm-up NaN; гладкий тренд→высокий lf, шум→выше hf;
**look-ahead: значение бара i стабильно при добавлении будущих баров**; chunk reset).

### [Фаза 3.5.3] Depth-2 Path Signatures (Lévy area) — ✅ DONE + TESTS (30.05.2026)

**Применение:** площадь Леви A_{XY} = ½∮(X dY − Y dX) — знаковая площадь между путём и
хордой, кодирует кривизну/вращение траектории (ускорение тренда, lead-lag цена↔объём,
ложные пробои). Это «ДНК формы» движения, ортогональная значениям индикаторов в точке.

- `**ml_models/signature_features.py`** (`add_signature_features`, окно 24): depth-2
сигнатура руками на **numpy** (без iisignature/signatory — чтобы НЕ тянуть C++
компиляцию на Windows). Каналы нормируются внутри окна (безразмерность). Фичи (5):
`sig_total_return` (level-1), `sig_levy_price_time` (выпуклость пути цены),
`sig_levy_price_volume` (lead-lag объём↔цена), `sig_path_length` (полная вариация =
активность), `sig_curvature_sign`. Lévy area сделана translation-invariant (отсчёт от
старта пути → прямая линия даёт 0, петля — охваченную площадь).
- Флаг `ENABLE_SIGNATURE_FEATURES` (default True).
- `**tests/test_signature_features.py`** — 14 тестов (_levy_area: прямая→0, петля≠0;
total_return = Σ logret; постоянный дрейф→curvature≈0; path_length≥0; curvature_sign;
**look-ahead стабильность**; chunk reset).

### [Фаза 3.5.4] Ornstein-Uhlenbeck Mean-Reversion / Half-Life — ✅ DONE + TESTS (30.05.2026)

**Применение:** дискретный OU = AR(1): φ=e^{−θΔt}, θ=−ln φ, half_life=ln(2)/θ, μ_eq=a/(1−φ).
Даёт то, чего нет у RSI/BB — **скорость** возврата к среднему и теоретический MR z-score.
half_life фильтрует: 2–48h торгуемо, >168h — ждать reversion бессмысленно; φ→1 = трендовый/
импульсный режим (флаг переключения).

- `**ml_models/ou_features.py`** (`add_ou_features`, окно 72): rolling AR(1) через rolling-
суммы (closed-form OLS, без statsmodels на каждом баре — дёшево и векторно), chunk-aware.
Фичи (7): `ou_phi`, `ou_theta`, `ou_half_life` (капнут 1000), `ou_zscore` (MR-вход),
`ou_equilibrium_dev`, `ou_is_mean_reverting`, `ou_is_trending` (φ≥0.98).
- Флаг `ENABLE_OU_FEATURES` (default True).
- `**tests/test_ou_features.py**` — 11 тестов (no-op; **AR(1)-recovery: ou_phi≈заданный φ**;
MR-флаг+half_life для φ=0.5; random walk vs MR — распределение φ/half_life; zscore-знак;
look-ahead стабильность; chunk reset). NB: жёсткий unit-root флаг ненадёжен в конечной
выборке (классическая проблема ADF) — поэтому ценность во φ/half_life, не в бинарном флаге.

**Регистр/аудит:** все 20 новых фич добавлены в `feature_registry.py` (блоки wavelet 8 /
signature 5 / ou 7), `audit_feature_coverage` ЗЕЛЁНЫЙ — **95 mandatory-фич в 12 блоках**,
338 колонок на выходе `engineer_features`, все доходят до X_train + переживают трансформер.
Pipeline-порядок: после `create_fracdiff_features`, перед interaction-блоками. Полный
pytest зелёный (**714**, +33 к 681).

### Transfer Entropy cross-asset — ❌ ОТКЛОНЕНА (30.05.2026, объективно не стоит)

Рассматривали TE(BTC→ALT) как regime-фичу, но **решили НЕ делать**:

1. Слабый сигнал после честной статистики: rolling Toda–Yamamoto (IBKR Quant 2025) —
  значимость BTC→ETH лишь в ~6.8% окон **после FDR-коррекции** (без коррекции связей
   много, но они не переживают multiple-testing → false discoveries).
2. Редундантность: `cross_btc_dominance` / `cross_eth_btc_ratio` / rolling-корреляции /
  `cross_corr_breakaway` уже ловят канал «BTC тянет рынок» — TE добавил бы коллинеарную,
   а не ортогональную информацию.
3. Узкий scope: учим BTC/ETH/SOL; для BTC нет «BTC→BTC», фича работает только на ETH/SOL.
4. Худший момент: прямо перед Feature Freeze + дорогим bulk-tune — marginal-фича раздувает
  размерность, разбавляет бюджет Optuna и повышает риск оверфита на малых данных.

Вывод: ценность не оправдывает сложность; копулу (хвостовая зависимость) оставляем как
risk-инструмент в Фазе 4.4, а TE из feature-плана исключаем.

---

## [Фаза 3.6] 🚪 Feature Freeze Gate + 🎯 Single-Pass Bulk Hyperparameter Tuning (бывшая 3.0.5 — расширена на LSTM/LogReg/Meta-secondary + MTF + Multi-Horizon + FinBERT)

### Проблема (зачем вообще нужна эта фаза)

Перебор гиперпараметров — самая долгая часть всего ML-пайплайна. С учётом расширенного scope (после перестановки фаз: MTF / Multi-Horizon / FinBERT / LSTM / LogReg / Meta-secondary теперь ДО freeze):


| Параметр                                           | Dev (с 18.04.2026)                                                                              | Prod (после Фазы 6.0)                                    |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| Пар                                                | **3** (BTC/ETH/SOL)                                                                             | **21** (весь CRYPTOPAIRS)                                |
| Моделей на пару                                    | **7** (XGBoost + LightGBM + CatBoost + Stacking meta + LSTM + LogReg + Meta-labeling secondary) | **7**                                                    |
| Реально тюнятся с полным Optuna                    | **5** (XGB + LightGBM + CatBoost + LSTM + Meta-secondary) — см. ниже                            | **5**                                                    |
| Тюнятся shallow (grid 5-10 значений / ≤ 20 trials) | **2** (LogReg + Stacking meta — 1-2 гиперпараметра, default практически оптимален)              | **2**                                                    |
| Горизонтов                                         | **3** (4h + 24h + 7d — добавлены Фазой 3.2 Multi-Horizon)                                       | **3**                                                    |
| **Studies (полный Optuna + shallow)**              | **3 × 7 × 3 = 63 studies**                                                                      | **21 × 7 × 3 = 441 studies**                             |
| Trials/study (n_iter)                              | LSTM=50, tree=100, LogReg/meta=20 shallow                                                       | то же                                                    |
| CV folds/trial                                     | 5 (purged)                                                                                      | 5 (purged)                                               |
| Реальное время (GPU RTX 5060 Ti)                   | **~12–18 часов** (5 тяжёлых моделей × 3 пары)                                                   | **5–7 суток** (5 тяжёлых × 21 пара, LSTM ~60% wall-time) |


**Почему из 7 моделей полноценный Optuna нужен только 5:**


| Модель                                   | Семейство     | Гиперпараметры Optuna                                                                                                              | Нужен полный tune?                                            | Обоснование                                                                                                                          |
| ---------------------------------------- | ------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| XGBoost                                  | Tree boosting | 8-10 (max_depth, eta, subsample, colsample, reg_alpha/lambda, min_child_weight, gamma, n_estimators)                               | ✅ Да, 100 trials                                              | Большая чувствительность к hyperparams на финансовых данных                                                                          |
| LightGBM                                 | Tree boosting | 8-10 (num_leaves, learning_rate, feature_fraction, bagging_fraction, min_child_samples, reg_alpha/lambda, max_depth, n_estimators) | ✅ Да, 100 trials                                              | Аналогично XGB, но другая оптимальная точка                                                                                          |
| CatBoost                                 | Tree boosting | 6-8 (depth, learning_rate, l2_leaf_reg, bagging_temperature, random_strength, border_count, iterations)                            | ✅ Да, 100 trials                                              | Categorical features + less hyperparam drama, но всё ещё нужен                                                                       |
| LSTM                                     | Deep learning | 8-10 (hidden_dim, num_layers, dropout, attention_heads, learning_rate, batch_size, seq_len, weight_decay)                          | ✅ Да, 50 trials (GPU-bound)                                   | КРИТИЧНО — default от Keras бессмыслен на финансовых рядах                                                                           |
| Meta-secondary (LightGBM/RF)             | Tree boosting | 6-8                                                                                                                                | ✅ Да, 80 trials                                               | На meta-labeling малых выборках hyperparams сильно влияют на F1                                                                      |
| LogReg (ensemble member)                 | Linear        | **2** (C, penalty)                                                                                                                 | ❌ Нет — shallow grid 5-10 значений C × {l1, l2} = ≤ 20 trials | Линейная модель с 2 параметрами, default sklearn + C-scan по logspace достаточен. Полный Optuna = overkill                           |
| Stacking meta (LogReg поверх base preds) | Linear        | **1-2** (C)                                                                                                                        | ❌ Нет — shallow grid 5 значений C                             | По сути та же LogReg на маленьком feature space (вероятности base-моделей). Исторически в стекинге default C=1.0 работает из коробки |


Итог: **5 моделей × Optuna + 2 модели × shallow grid-scan** на study. Это сокращает реальное wall-time на ~25-30% относительно "всё через Optuna".

Примечание: не все studies реально выполнятся на полную.

Механики ускорения (применяются к обеим колонкам таблицы — dev и prod):

- `early-stop 30 flat trials` останавливает study до 100 trials если landscape плоский
- `warm-start от сестринских пар` даёт 30-50% ускорение на альтах (на dev с 3 парами warm-start идёт BTC → ETH → SOL)
- `horizon-sharing` (24h best_params → enqueue для 7d) даёт дополнительные 20-30% ускорения
- `class imbalance skip`: если для (pair, horizon) таргет collapses в one-class (редко для 7d alts), study пропускается
- `shallow scan` для LogReg/Stacking meta (≤ 20 trials фиксированных комбинаций) вместо полного Optuna

**Block On/Off как часть Optuna objective (защита от отрицательных взаимодействий):**

Результаты `run_block_interaction_check` из Фазы 3.5.1E определяют стартовый набор блоков. Если interaction check показал, что блок X стабильно выключен в топ-trials, он исключается из bulk-tune. Если неоднозначно — добавляем `use_X` как булев гиперпараметр прямо в Optuna objective, и она сама найдёт оптимальную комбинацию во время основного тюнинга:

```python
# В bulk_tune_all.py: objective принимает блоки как опциональные гиперпараметры
use_finbert  = trial.suggest_categorical("use_finbert",  [True, False])
use_fracdiff = trial.suggest_categorical("use_fracdiff", [True, False])
use_onchain  = trial.suggest_categorical("use_onchain",  [True, False])
# Блоки с доказанной пользой (liq, ob, mtf) — жёстко True, не тюнятся
```

Это стоит ~10-15% дополнительных trials, но гарантирует что финальная модель использует только те блоки, которые реально помогают **в комбинации**, а не по отдельности.

Если тюнить `force_retune=True` после КАЖДОГО feature/model-шага (Фазы 2.1, 2.1e, 2.2, 2.3, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5), это 10 × 6 = **~60 суток перебора**. Недопустимо → один прогон на финальном стеке.

### Решение: один перебор на финальный feature set + model stack

До этого момента используем cached / default hyperparams и НЕ запускаем Optuna. После того как ВСЁ собрано и стабилизировано (Фазы 0 → 3.5: все features включая MTF/multi-horizon/FinBERT и все модели включая LSTM/LogReg/Meta-secondary) — замораживаем и делаем **один** прогон.

### Feature Freeze Gate (формальный чек-пойнт)

Перед запуском bulk-tuning обязательно:

1. ✅ Все коллекторы Фазы 0 работают 14+ дней, данные валидируются `DataQualityValidator` (Фаза 1.0) с `quality_score >= 0.90` на всех 21 паре.
2. ✅ `data_aggregator.build_unified_dataframe` (Фаза 2.1) интегрирует ВСЕ источники: liquidations, orderbook, derivatives_extra, sentiment, news, cross-asset, on-chain, trades, funding_rate_precise, wall_events.
3. ✅ Backtest = Live parity проверена (Фаза 1.4) — одни и те же features создаются в обоих pipelines.
4. ✅ Funding Cycle Alignment (Фаза 2.3) и Fractional Differentiation / Dollar Bars (Фаза 3.0) применены к итоговому датасету.
5. ✅ **Real MTF (Фаза 3.1)**: 4h/1d свечи загружены, MTF trend consensus фичи стабильны.
6. ✅ **Multi-Horizon (Фаза 3.2)**: 4h + 24h + 7d таргеты определены и не меняются; cross-horizon consensus logic реализован.
7. ✅ **FinBERT NLP (Фаза 3.3)**: NewsHeadline содержит ≥ 60 дней накопленных headlines; FinBERT embedding pipeline стабилен; per-asset sentiment features детерминированы.
8. ✅ **Ensemble (Фаза 3.4)**: LSTM + LogReg + temperature calibration + HMM regime router реализованы и проходят smoke-test.
9. ✅ **Meta-Labeling (Фаза 3.5)**: triple-barrier labels + secondary model (LightGBM/RF) реализованы; calibrated probabilities работают.
10. ✅ `FeatureEngineer` даёт **детерминированный, стабильный** список колонок (не меняется от прогона к прогону).
11. 🔒 После Gate: **любое изменение feature set или model stack требует shallow retune (20 trials) для затронутых комбинаций**, а не полный bulk-run. Крупный retune — только при намеренном expansion (новый класс features, >10 новых колонок) или через 3–6 месяцев alpha-decay.

Для автоматизации добавить проверку в начало `bulk_tune_all`:

```python
# ml_models/feature_freeze.py
FEATURE_FREEZE_VERSION = "2026.08.01-v1"   # bump при осознанных изменениях

def assert_feature_freeze(currency: str, horizon: str):
    """
    Проверяет, что feature set не поменялся с момента последнего snapshot.
    Snapshot = отсортированный список колонок, хэш SHA256, timestamp.
    Если hash не совпадает с сохранённым в hyperparams/{currency}/features_snapshot.json
    и FEATURE_FREEZE_VERSION не bumped → abort с инструкцией bump'ать или откатить.
    """
    ...
```

### Bulk Tuner (новый модуль `ml_models/bulk_tuner.py`)

Единая команда, которая прогоняет до ~441 studies подряд/параллельно (21 пара × 7 моделей × 3 горизонта), переживает падения и умеет переиспользовать знания между парами (warm-start) и между горизонтами (horizon-sharing 24h → 7d).

```python
# ml_models/bulk_tuner.py
import json, os, time, hashlib, logging
from pathlib import Path
import optuna
from optuna.storages import RDBStorage
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, HyperbandPruner

from crypto_analysis.ml_models.hyperparams_tuner import (
    param_grids, train_model_on_fold,
)

logger = logging.getLogger("bulk_tuner")

# SQLite RDB-storage: Optuna пишет все trials в один файл,
# что позволяет (a) resume после падения, (b) запустить несколько
# процессов параллельно с direction="minimize" и общим study_name.
OPTUNA_DB_PATH = "hyperparams/optuna_studies.db"

# Warm-start routing: best_params "родительской" пары
# используются как enqueued trials для "дочерней".
# Смысл: близкие по активности/капитализации пары имеют похожий оптимум.
WARM_START_FROM = {
    # parent → children
    "BTC_USDT": ["ETH_USDT", "BNB_USDT"],
    "ETH_USDT": ["SOL_USDT", "AVAX_USDT", "NEAR_USDT", "ATOM_USDT"],
    "SOL_USDT": ["SUI_USDT", "APT_USDT", "INJ_USDT", "TIA_USDT", "SEI_USDT", "JUP_USDT"],
    "BNB_USDT": ["XRP_USDT", "DOGE_USDT", "ADA_USDT", "DOT_USDT", "LINK_USDT"],
    # прочие наследуют от ETH по умолчанию (универсальный fallback)
}

# Ограничения на один study — ключ к тому, чтобы общий прогон уложился в разумное время.
MAX_TRIALS_PER_STUDY = 100
MAX_WALL_SECONDS_PER_STUDY = 2 * 3600      # 2 часа
EARLY_STOP_NO_IMPROVE_TRIALS = 30          # если 30 trials подряд без улучшения лучшего — стоп


def _study_name(currency: str, horizon: str, model_type: str) -> str:
    return f"{currency}__{horizon}__{model_type}__v{FEATURE_FREEZE_VERSION}"


class _EarlyStoppingCallback:
    """Стоп, если лучший результат не улучшался N trials подряд."""
    def __init__(self, patience: int):
        self.patience = patience
        self.best = float("inf")
        self.counter = 0

    def __call__(self, study: optuna.Study, trial):
        if study.best_value < self.best - 1e-6:
            self.best = study.best_value
            self.counter = 0
        else:
            self.counter += 1
        if self.counter >= self.patience:
            logger.info("[%s] early stop after %d flat trials (best=%.5f)",
                        study.study_name, self.counter, self.best)
            study.stop()


def _warm_start_params(model_type: str, horizon: str, currency: str) -> list[dict]:
    """Если для 'родительской' пары есть сохранённый best_params — предлагаем его как starting point."""
    parents = [p for p, ch in WARM_START_FROM.items() if currency in ch]
    out = []
    for parent in parents:
        path = Path("hyperparams") / parent / f"{model_type}_{horizon}_best_params.json"
        if path.exists():
            try:
                p = json.loads(path.read_text())
                # выкидываем device/objective и прочие не-поисковые ключи
                p = {k: v for k, v in p.items() if k in param_grids[model_type]}
                if p:
                    out.append(p)
            except Exception:
                continue
    return out


def tune_one(currency: str, horizon: str, model_type: str,
             X_train, y_train, n_splits: int = 5) -> dict:
    """Optuna study для одной (currency, horizon, model) — with RDB + warm-start + early-stop."""
    assert_feature_freeze(currency, horizon)

    storage = RDBStorage(f"sqlite:///{OPTUNA_DB_PATH}?timeout=60")
    study = optuna.create_study(
        study_name=_study_name(currency, horizon, model_type),
        storage=storage,
        direction="minimize",
        sampler=TPESampler(seed=42, multivariate=True, group=True),
        pruner=HyperbandPruner(min_resource=1, max_resource=n_splits, reduction_factor=3),
        load_if_exists=True,     # ← resume after crash
    )

    # Warm-start: enqueue 2-3 best_params сестринских пар
    for seed_params in _warm_start_params(model_type, horizon, currency):
        try:
            study.enqueue_trial(seed_params, skip_if_exists=True)
        except Exception:
            pass

    # Если study уже содержит MAX_TRIALS_PER_STUDY trials → пропускаем
    done = sum(1 for t in study.trials if t.state.name == "COMPLETE")
    remaining = max(0, MAX_TRIALS_PER_STUDY - done)
    if remaining == 0:
        logger.info("Study %s already has %d trials, skipping", study.study_name, done)
        return study.best_params

    # Objective — reuse текущего из hyperparams_tuner.get_best_params
    def objective(trial): ...   # тот же код что сейчас в hyperparams_tuner

    callbacks = [_EarlyStoppingCallback(EARLY_STOP_NO_IMPROVE_TRIALS)]
    t0 = time.time()

    def _time_cap_callback(study, trial):
        if time.time() - t0 > MAX_WALL_SECONDS_PER_STUDY:
            logger.warning("[%s] wall-time cap hit, stopping", study.study_name)
            study.stop()
    callbacks.append(_time_cap_callback)

    study.optimize(objective, n_trials=remaining, callbacks=callbacks,
                   show_progress_bar=False, gc_after_trial=True)

    best = study.best_params
    # записываем в тот же файл что читает `get_best_params` → все дальнейшие retrain будут использовать этот кеш
    params_dir = Path("hyperparams") / currency
    params_dir.mkdir(parents=True, exist_ok=True)
    (params_dir / f"{model_type}_{horizon}_best_params.json").write_text(json.dumps(best, indent=2))
    return best


def bulk_tune_all(
    currencies: list[str],
    horizons: list[str] = ("4h", "24h", "7d"),                              # расширено Фазой 3.2 Multi-Horizon
    models: list[str] = ("xgb", "lgb", "catboost", "stacking_meta",
                         "lstm", "logreg", "meta_secondary"),                # расширено Фазами 3.4 (LSTM+LogReg) и 3.5 (Meta-secondary)
    parallel_workers: int = 1,     # можно >1 благодаря RDB storage
):
    """Проход по ВСЕМ комбинациям. Каждая завершённая study попадает в RDB.
    Падение процесса → при следующем запуске studies продолжатся с того же места.
    """
    queue = [(c, h, m) for c in currencies for h in horizons for m in models]
    logger.info("bulk_tune_all: %d studies queued", len(queue))

    # Сортировка: сначала "родительские" пары (их best_params нужны для warm-start остальных)
    parents = set(WARM_START_FROM.keys())
    queue.sort(key=lambda x: (x[0] not in parents, x[0], x[1], x[2]))

    # (дальше либо последовательно, либо через ProcessPoolExecutor(parallel_workers))
```

Новая management command:

```python
# management/commands/bulk_tune_all.py
class Command(BaseCommand):
    help = "Single-pass bulk hyperparameter tuning for all (currency, model, horizon) combos"

    def add_arguments(self, parser):
        parser.add_argument("--pairs", default="")
        parser.add_argument("--horizons", default="4h,24h,7d")
        parser.add_argument("--models", default="xgb,lgb,catboost,stacking_meta,lstm,logreg,meta_secondary")
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument("--resume", action="store_true",
                            help="продолжить существующие studies (load_if_exists)")
        parser.add_argument("--dry-run", action="store_true",
                            help="показать очередь и выйти")
```

### Как это работает по времени (оценка)

Расширенный scope: 21 пара × 7 моделей × 3 горизонта = **до 441 studies**. Реалистичная оценка:


| Группа моделей                              | Studies          | Avg time/study | Итого (без оптимизаций)             |
| ------------------------------------------- | ---------------- | -------------- | ----------------------------------- |
| Tree (XGB, LGB, CatBoost)                   | 21 × 3 × 3 = 189 | ~2 ч           | 378 ч                               |
| Stacking meta (LightGBM)                    | 21 × 1 × 3 = 63  | ~1 ч           | 63 ч                                |
| LSTM (BiLSTM+Attention)                     | 21 × 1 × 3 = 63  | ~4 ч           | 252 ч                               |
| LogReg                                      | 21 × 1 × 3 = 63  | ~20 мин        | 21 ч                                |
| Meta-secondary (LightGBM на triple-barrier) | 21 × 1 × 3 = 63  | ~1 ч           | 63 ч                                |
| **Итого без оптимизаций**                   | **441**          |                | **~777 ч ≈ 32 суток** — недопустимо |


С оптимизациями:


| Оптимизация                                                                      | Экономия                                            |
| -------------------------------------------------------------------------------- | --------------------------------------------------- |
| HyperbandPruner вместо MedianPruner                                              | 1.5–2× (больше раннего pruning)                     |
| Warm-start от сестринских пар (enqueue_trial)                                    | 20–35% (лучший оптимум за меньше trials)            |
| **Horizon-sharing**: 24h best_params → enqueue для 7d и 4h                       | дополнительные 20-30%                               |
| `EARLY_STOP_NO_IMPROVE_TRIALS=30`                                                | ~25% (большинство studies сойдутся за 50–70 trials) |
| `MAX_WALL_SECONDS_PER_STUDY=2h` hard cap (4h для LSTM)                           | защита от патологий                                 |
| `n_iter=50` для LSTM, 100 для tree, 30 для LogReg (per-model tuning of n_trials) | 30-40%                                              |
| `parallel_workers=2` на 1 GPU (tree-модели + LogReg могут шарить устройство)     | до 2×                                               |
| **Итого ожидаемо**                                                               | **~5–7 суток** (вместо 32)                          |


Критично: LSTM — самая дорогая часть (~60% wall-time). Если ресурсы ограничены, первый bulk-run можно сделать без LSTM (`--models xgb,lgb,catboost,stacking_meta,logreg,meta_secondary`), а LSTM добавить отдельным прогоном после paper trading для champion challenger.

### После gate: что делать при retrain

- **Scheduled auto-retrain** (`auto_retrain.py`): `force_retune=False` — только refit на свежих данных с cached params. Это уже текущее поведение, оставляем.
- **Drift alert** (SHAP tau < 0.60 или PSI > 0.4 на конкретной (currency, horizon, model)): запустить `manage.py bulk_tune_all --pairs X/USDT --horizons 24h --models xgb,lgb,catboost --shallow` — 20 trials, 3 folds, только целевые studies. ~30 минут vs полный run.
- **Намеренный новый feature class** (добавили ещё одну группу из 5+ колонок): bump `FEATURE_FREEZE_VERSION` и запустить полный `bulk_tune_all` (новые studies, не мержатся с предыдущими).

### ✅ UPDATE 17.04.2026: Pre-Gate Warm-Up + инкрементальная накопительная студия

Изначальная формулировка «до Gate вообще не запускаем Optuna» — слишком жёсткая. Данные реального времени копятся до 07.07.2026 (feature freeze), но большая часть фич уже стабильна с 17.04 (on-chain, funding, stables, cross-asset, market/deriv — всё backfilled). Можно начать набирать TPE-prior заранее и к моменту Gate выйти на финальную прямую с уже «умной» студией вместо random-init.

**Схема:**


| Дата                                                    | Что запускаем                                                          | n_trials                  | Цель                                                |
| ------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------- | --------------------------------------------------- |
| **~07.06.2026** (за месяц до freeze)                    | `bulk_tune_all --warmup` на текущем feature set                        | **50/study**              | накопить TPE prior, грубая оценка зон               |
| **07.07.2026** (Feature Freeze Gate)                    | `bulk_tune_all` без `--warmup`, тот же `study_name`                    | **+50/study → 100 total** | финальная донастройка на полном датасете            |
| Далее (drift alert, сентябрь / октябрь / …)             | `bulk_tune_all --pairs … --shallow`                                    | **+20–30/study**          | подхват свежих trials в ту же студию                |
| При bump `FEATURE_FREEZE_VERSION` (новый feature class) | новая студия `…__v2026.12.01` + `enqueue_trial` best-params из прежней | fresh 100                 | новый landscape, но со стартом от прошлого оптимума |


Главное: **trials никогда не выбрасываются**. Оптюна — это SQLite-файл `hyperparams/optuna_studies.db`, в нём живут все trials всех studies за всё время проекта. Запустил 100 в июне → 50 в июле → 50 в октябре — получишь study с 200 trials и TPE, обученным на всей истории. Каждый следующий запуск эффективнее предыдущего, потому что prior жирнее.

**Условие корректности накопления:** `FEATURE_FREEZE_VERSION` (= имя study) та же **и таргет не менялся** (тот же горизонт + те же пороги классов). Смена фич без смены таргета накопление не ломает — landscape гиперов модели от состава фич почти не зависит. Смена таргета → bump версии.

**Почему warm-up безопасен, хотя датасет меньше:**

- Real-time фич (orderbook/liquidation-derived) к 07.06 будет ~66% от финального объёма — достаточно для TPE, чтобы сузить зону.
- Historical-фичи (on-chain, funding, stables, cross-asset, market, derivatives) уже на ~100% объёма — по ним прогон полноценный.
- TPE не переобучается на warm-up: он только строит prior-распределение, который финальный проход уточнит на полном датасете.

**Правки в коде (минимально необходимые для warm-up уже сейчас):**

1. В `hyperparams_tuner.get_best_params` (текущий одиночный тюнер) добавить persistent storage:

```python
   storage_url = f"sqlite:///hyperparams/optuna_studies.db?timeout=60"
   study = optuna.create_study(
       study_name=f"{currency}__{horizon}__{model_type}__v{FEATURE_FREEZE_VERSION}",
       storage=storage_url,
       direction="minimize",
       sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, group=True),
       pruner=optuna.pruners.MedianPruner(),
       load_if_exists=True,
   )
   

```

   Без этого prior не копится даже внутри одной сессии.
2. `bulk_tuner.tune_one` (из раздела выше) уже спроектирован правильно — RDBStorage + `load_if_exists=True`. Нужно только добавить флаг `--warmup` в management-команду, который ставит `MAX_TRIALS_PER_STUDY=50` и не применяет early-stop patience.
3. Гайдpage в `hyperparams/README.md`: как посмотреть накопленную историю (`optuna-dashboard sqlite:///hyperparams/optuna_studies.db`).

**TL;DR для себя в будущем:** запускай `bulk_tune_all --warmup` 07.06, потом `bulk_tune_all` 07.07 (finalize), потом при любом drift/retune — тот же модуль с `--shallow`. Trials копятся в SQLite, optuna становится «умнее» с каждым годом проекта. Ничего не удаляй вручную — даже если study проработала 2 года, её история ценна как prior для следующего bump'а feature freeze.

### ✅ КОД ГОТОВ (сам перебор — за пользователем, data-gated)

Инфраструктура реализована; запуск Optuna откладывается до накопления данных
(пользователь запустит сам). Что сделано:

- `**ml_models/feature_freeze.py`** — единый источник `FEATURE_FREEZE_VERSION`
(`2026.04.17`), `reference_feature_columns()` (детерминированная схема фич на
эталонном входе), `schema_hash()`, `save_feature_snapshot()`, `assert_feature_freeze()`
(drift схемы без bump версии → `FeatureFreezeError` с диффом added/removed).
- `**manage.py freeze_features**` (`--check / --force`) — снять/проверить snapshot
(`hyperparams/features_snapshot_<version>.json`).
- `**hyperparams_tuner.get_best_params**` — `FEATURE_FREEZE_VERSION` теперь
импортируется из `feature_freeze` (был inline-хардкод). SQLite RDB-storage +
versioned study_name + `load_if_exists` + инкрементальное накопление trials — уже было.
- `**manage.py bulk_tune_all**` — приведена в рабочее состояние:
  - **Исправлен баг**: импортировалась несуществующая `prepare_data_for_training`
  (команда вообще не загружалась). Теперь X/y строятся через
  `train_all_models(..., prepare_only=True)` — та же target+FE матрица, что и обучение
  (без дублирования target-логики; добавлен параметр `prepare_only`).
  - **Pre-gate 1/2**: `audit_feature_coverage` (Фаза 3.5.1) — CRITICAL → `SystemExit(2)`.
  - **Pre-gate 2/2**: `assert_feature_freeze` — drift схемы → `SystemExit(3)`.
  - Флаги: `--dry-run` (показать очередь), `--shallow` (20 trials / 3 фолда для drift-retune),
  `--warmup` (50 trials), `--skip-audit`, `--pairs/--horizons/--models`.
- **Тесты**: `tests/test_feature_freeze.py` — 10 (schema_hash, reference_columns,
snapshot round-trip, tampered → error, autocreate, bulk dry-run). Полный pytest 681.
- **README**: добавлена шпаргалка «порядок команд (что и когда)» + разделы по аудиту,
freeze, перебору гиперов (warmup/finalize/shallow/dry-run) и optuna-dashboard.

Не сделано (осознанно, за пользователем): сам запуск `bulk_tune_all` (нужны
накопленные данные), warm-start от сестринских пар / horizon-sharing enqueue
(оптимизация скорости, не блокер), `--workers` параллелизм.

---

## [Фаза 3.7] SHAP Production Pipeline (бывшая 3.1 — baseline снимается после Feature Freeze)

### Что у вас

Feature selection: `remove_collinear_features`, `remove_low_variance_features`, `remove_unstable_features` в `hyperparams_tuner.py`. Нет runtime мониторинга feature importance. Нет drift detection.

### Как делают лучшие

**Google (saved one of their largest ML services):**

- Monitoring SHAP value distributions caught feature degradation that raw metrics missed
- Automated alerts → quick retraining → service saved

**SHAP-based drift detection (research, 26-35% MSE reduction vs scheduled retraining):**

- Baseline: SHAP distribution при training
- Monitor: deviations в feature importance patterns
- Trigger retrain only when meaningful shift detected (not on schedule)
- Outperforms ADWIN, Kolmogorov-Smirnov tests

`**shap-monitor` (pip package):**

- Production-ready SHAP monitoring
- Track explanation drift over time
- Alerts on significant shifts

### Что нужно реализовать

**A. Post-Train SHAP Analysis (расширение `train_models.py`):**

```python
import shap

def compute_shap_report(model, X_test, currency, horizon):
    """
    After each training:
    1. Compute SHAP values on test set
    2. Save top-30 features + their mean |SHAP| values
    3. Save SHAP summary plot as PNG
    4. Save baseline distribution for drift monitoring
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Per-class feature importance
    for class_idx, class_name in enumerate(['SHORT', 'HOLD', 'LONG']):
        importance = np.abs(shap_values[class_idx]).mean(axis=0)
        top_features = sorted(zip(feature_names, importance), key=lambda x: -x[1])[:30]
        save_shap_report(currency, horizon, class_name, top_features)
    
    # Save baseline for drift detection
    save_shap_baseline(currency, horizon, shap_values, feature_names)
```

**B. SHAP Drift Detector (новый модуль `ml_models/shap_monitor.py`):**

```python
class ShapDriftDetector:
    """
    Monitors SHAP value distributions between training baseline and live predictions.
    
    Detection methods:
    1. Feature ranking stability: Kendall tau correlation between train and live top-K
    2. Distribution shift: KS test on per-feature SHAP distributions
    3. Importance magnitude: if top feature's SHAP < 50% of baseline → degradation
    """
    
    KENDALL_TAU_THRESHOLD = 0.60    # < 0.60 = significant rank change
    KS_P_VALUE_THRESHOLD = 0.01     # < 0.01 = significant distribution shift
    MAGNITUDE_DROP_THRESHOLD = 0.50  # top feature lost 50%+ importance
    
    def check_drift(self, live_shap_values, baseline) -> DriftResult:
        """
        Returns DriftResult(
            has_drift: bool,
            severity: 'none' | 'mild' | 'severe',
            drifted_features: list,
            recommendation: 'continue' | 'retrain_soon' | 'retrain_now' | 'stop_trading',
        )
        """
    
    def compute_live_shap(self, model, recent_X, n_samples=100):
        """Compute SHAP on last N live predictions for comparison."""
```

**C. Integration in Auto-Retrain Pipeline:**

- Every retrain: compare new SHAP vs previous → if Kendall tau < 0.60 → warning alert
- Live: every 6 hours compute live SHAP on recent predictions → compare vs training baseline
- If severe drift → trigger early retrain (don't wait for schedule)
- Telegram: "SHAP DRIFT ALERT: BTC_USDT model — top features shifted: funding_rate dropped from #2 to #15, liq_imbalance appeared at #3"

**D. Feature Attribution Dashboard (logging):**

- After each retrain: log to `models/shap_reports/{currency}_{horizon}_{date}.json`
- Include: top-30 features per class, Kendall tau vs previous, summary stats
- Visualize in Telegram as periodic report (weekly)

**E. Alpha Decay & Signal Performance Drift (добавление к SHAP monitoring):**

SHAP мониторит **structural drift** (какие features важны). Но отдельно нужен monitoring **actual signal quality** — это разные диагностики.

Research ([stockalpha.ai Concept Drift Alarms](https://stockalpha.ai/alpha-learning/concept-drift-alarms-for-quant-signals-detecting-when-alpha-decays)): профессиональные quant signals мониторят по следующим KPI:

- **IC (Information Coefficient)**: Spearman correlation между prediction и actual return, rolling 30 bars. Target > 0.02; < 0 = signal inverted, немедленно stop.
- **Hit rate per decile**: точность в top/bottom 10% confidence. Если точность в top decile < baseline overall → confidence calibration broken.
- **Rolling Sharpe 30d** of signal P&L (независимо от execution)
- **Turnover**: trades per time unit — если растёт без объяснения = signal стал шумным
- **PSI (Population Stability Index)** per feature и для self-prediction distribution:
  - PSI < 0.10: no change
  - 0.10-0.20: moderate concern (warn)
  - **> 0.20: significant shift (alarm)**
- **Change-point detection** (PELT алгоритм, pypi `ruptures`) на time series IC → точный момент начала деградации

```python
# ml_models/alpha_decay_monitor.py
class AlphaDecayMonitor:
    IC_MIN_ACCEPTABLE = 0.02
    IC_STOP_THRESHOLD = -0.01       # negative IC = inverted signal
    PSI_WARN = 0.10
    PSI_ALARM = 0.20
    ROLLING_WINDOW_TRADES = 50

    def compute_ic(self, predictions, actual_returns) -> float: ...
    def compute_psi(self, baseline_dist, live_dist, n_bins=10) -> float: ...
    def detect_change_points(self, ic_series) -> list[int]:
        """PELT algorithm via ruptures package."""

    def check_drift(self) -> AlphaDecayReport:
        """Returns full diagnostic + recommended action."""
```

**Integration:**

- After каждого closed trade: compute fresh IC → update rolling metric
- Every 6 hours: full drift check → Telegram alert если PSI > 0.20 или IC < 0.02
- IC < STOP_THRESHOLD для 48 часов подряд → **auto-halt trading** (не just warning)
- PELT change-point обнаружен → trigger early retrain (не ждать scheduled)

---

## [Фаза 3.4] Ensemble Diversity: Beyond Gradient Boosting (бывшая 3.2 — LSTM/LogReg тюнятся в bulk 3.6)

### ✅ UPDATE 29.05.2026: DONE + TESTS

Реализована детерминированная/тестируемая инфраструктура ensemble-diversity; тяжёлое обучение (Optuna для LSTM, 4× regime-specific стэки) — это Фаза 3.6.

- **Уже было в `advanced_stacking.py` (зачтено):** **C. Temperature/probability calibration** — `CalibratedClassifierCV(method="isotonic", cv="prefit")` на отдельном temporal hold-out (метод `AdvancedStacking.calibrate`). **A.1 LogReg** присутствует как meta-алгоритм (+ структурная диверсификация через выбор лучшего meta по purged-CV).
- **B. `ml_models/ensemble_metrics.py` — `EnsembleDiversityMonitor`** (new): `compute_prediction_correlation` (матрица + warning для пар > 0.90), `average_pairwise_correlation`, `compute_disagreement_rate` (доля сэмплов с разным argmax), `compute_kappa_diversity` (Fleiss' kappa), `summary` (healthy = avg_corr < 0.85 И disagreement ≥ 0.20). Чистый numpy.
- **D. `ml_models/dynamic_weights.py` — `DynamicEnsembleWeights`** (new): пересчёт весов по свежей OOF-производительности (лучшая → max_weight 0.40, худшая → min 0.15, линейно, renorm до суммы 1), `apply()` — взвешенное усреднение вероятностей. Чистый numpy.
- **E. `ml_models/regime_routing.py` — `RegimeRouter`** (new): HMM как **router**, не gate. `select/route/route_proba` маршрутизируют к регим-специфичной модели; при высокой `normalized_entropy(state_proba) > threshold` или неизвестном ключе → fallback на baseline. Опциональный `state_to_key` маппинг (HMM low/med/high-vol → regime-ключи). Модели подаются готовыми (обучаются в 3.6).
- **A.2 `ml_models/lstm_model.py` — `CryptoLSTM` + `LSTMClassifier`** (new): 3-layer BiLSTM + multi-head self-attention (residual+LayerNorm, mean-pool, FC head), дефолты по плану (hidden 256 / heads 4 / dropout 0.3); sklearn-подобный wrapper (`fit/predict/predict_proba`, `make_sequences`, early-stop, auto cuda/cpu, label-mapping). Полный tuning (OneCycleLR/mixed-precision/VRAM-лимиты) и врезка в stacking base-preds — в Фазе 3.6.
- **Тесты:** `tests/test_ensemble_diversity.py` — 27 кейсов (diversity: corr-matrix/диагональ, disagreement 0/0.5, kappa full-agreement=1 / диверс < 1, summary-ключи, mismatch/empty raises; dynamic weights: best>worst, sum=1, single, equal, invalid bounds, empty, apply weighted/equal; router: entropy bounds 0/1, route-to-regime, high-entropy fallback, unknown-key fallback, state_to_key map, route_proba, no-proba skip; LSTM: forward shape, make_sequences (+too-short), fit→predict_proba softmax smoke). **639/639 overall green.**

### Что у вас

XGBoost + LightGBM + CatBoost — три структурно похожие gradient boosting модели (все деревья). Stacking помогает, но prediction correlation между ними высокая (типично > 0.85-0.95).

### Как делают лучшие

**Research (Journal of Big Data, 2025):**

- Ensemble of LSTM + Decision Tree + XGBoost + Random Forest + Logistic Regression: **60.14%** directional accuracy
- Homogeneous ensemble (все деревья): **52.80%**
- Error correlation: heterogeneous ρ ≈ 0.38, homogeneous ρ ≈ 0.61
- **Structural diversity >> dataset diversity**

**MarketRegimeNet (production ensemble):**

- 4 models: LSTM-GRU, LuTransformer, Informer, LightGBM
- Weighted voting: squared AUC-PR per prediction horizon
- Temperature calibration (LBFGS) → reliable probabilities for position sizing
- Voting ensemble delivered superior returns vs any individual model

**Best practice findings:**

- 4-6 base learners optimal (diminishing returns beyond 6)
- Must include: at least 1 tree-based, 1 linear, 1 sequential (LSTM/GRU)
- Meta-learner should be simpler than base learners (prevent overfitting the overfit)

### Что нужно реализовать

**A. Новые Base Models (расширение pipeline в `train_models.py`):**

1. **Logistic Regression (L2-regularized, class-balanced):**
  - Structurally different (linear decision boundary)
  - Fast training, acts as "sanity check" — если LR сильно disagrees с tree models → suspicious signal
  - Features: normalized/z-scored (уже есть в pipeline)
2. **LSTM (Enhanced, PyTorch, RTX 5060 Ti optimized):**

```python
   class CryptoLSTM(nn.Module):
       """
       3-layer Bidirectional LSTM + 4-head Self-Attention.
       ~4.2M parameters. VRAM: ~3-4 GB из 16 GB RTX 5060 Ti.
       Training: ~15-25 min. Inference: <5ms.
       
       Advantage: captures temporal dependencies that boosting misses.
       Boosting treats each bar independently; LSTM sees sequences.
       Bidirectional + Attention = фокус на ключевых барах в обе стороны.
       """
       # Architecture
       LAYERS = 3                  # max 3 (diminishing returns beyond)
       HIDDEN_SIZE = 256           # 4x baseline — оптимум для ~100-300K samples
       SEQUENCE_LEN = 48           # 48 часов истории (2 суток, ловит дневные циклы)
       DROPOUT = 0.3
       BIDIRECTIONAL = True        # видит паттерн в обе стороны
       ATTENTION_HEADS = 4         # self-attention после LSTM
       
       # Training
       BATCH_SIZE = 512            # хороший GPU utilization
       LR = 1e-3
       SCHEDULER = "OneCycleLR"    # warmup + cosine decay
       MIXED_PRECISION = True      # FP16 — 2x быстрее, 2x меньше памяти
       EARLY_STOPPING_PATIENCE = 10
       MAX_EPOCHS = 100
       
       # Hardware limits (RTX 5060 Ti 16GB, i5-14600KF, 32GB RAM)
       VRAM_FRACTION = 0.5         # max 50% VRAM (8 GB)
       CPU_THREADS = 8             # DataLoader workers (из 14 ядер)
```

- Input: sequence of last 48 bars x N features
- Output: 3-class probabilities (softmax) — same target as tree models
- Training: OneCycleLR scheduler, early stopping patience=10, mixed precision FP16
- Important: same 3-class target as tree models

1. **TabNet (optional, if compute allows):**
  - Attention-based tabular model (interpretable, captures feature interactions differently from trees)
  - `pytorch-tabnet` package

**B. Diversity Metric (новый модуль `ml_models/ensemble_metrics.py`):**

```python
class EnsembleDiversityMonitor:
    def compute_prediction_correlation(self, base_predictions: dict) -> pd.DataFrame:
        """
        Correlation matrix between base model predictions.
        Warning if any pair > 0.90.
        Alert if average > 0.85.
        """
    
    def compute_disagreement_rate(self, base_predictions: dict) -> float:
        """% of samples where models disagree on argmax class."""
    
    def compute_kappa_diversity(self, base_predictions: dict) -> float:
        """Fleiss' kappa among base model class predictions."""
```

Target: average prediction correlation < 0.80, disagreement rate > 20%.

**C. Temperature Calibration:**

```python
from sklearn.calibration import CalibratedClassifierCV

# After stacking, apply temperature scaling:
# Ensures probabilities are well-calibrated → reliable for Kelly sizing
calibrated_stacking = CalibratedClassifierCV(
    stacking_model, method='isotonic', cv=PurgedKFold(n_splits=3, embargo=36)
)
```

**D. Dynamic Weighting by Recent Performance:**

```python
class DynamicEnsembleWeights:
    """
    Base model weights updated based on last-30-day OOF performance.
    Model with highest recent accuracy gets 40% weight; worst gets 15%.
    Prevents stale models from dragging ensemble down.
    
    Updated at each retrain cycle.
    """
```

**E. Regime-Specific Models (Router, не Gate):**

HMM сейчас работает как **gate** — блокирует торговлю в некоторых states. Одна модель обучена на ВСЕХ режимах одновременно → компромисс на каждом из них.

Better architecture ([Cremonix Regime Switching](https://blog.cremonix.com/regime-switching-models-explained/), [Medium Akash Kumar HMMs + LSTMs](https://medium.com/@akashdevbuilds/how-i-built-a-market-regime-classifier-for-crypto-using-hmms-and-lstms-8151047582f7)):

- 3 специализированных pipelines, каждый обучен только на барах своего режима:
  - **trending_up_model** — momentum features (RSI breakouts, volume surges, MTF alignment)
  - **trending_down_model** — momentum short-side
  - **ranging_model** — mean-reversion (BB position, RSI divergence, support/resistance)
  - **volatile_model** — conservative, только very_strong signals, tighter SL
- HMM `detect_regime_change` → **router** к нужной модели (не gate)
- Fallback на baseline ensemble если regime uncertain (HMM state probability entropy > threshold)

**Production evidence** ([aimspress DSFE](https://www.aimspress.com/aimspress-data/dsfe/2025/4/PDF/DSFE-05-04-019.pdf)): Ensemble-HMM voting (XGBoost + Bagging + HMM-routing) vs standalone HMM на Russell 3000/S&P 500 ETFs: Sharpe **1.68 vs 1.12**, меньше drawdowns, 40% fewer false signals.

```python
# ml_models/regime_routing.py
class RegimeRouter:
    """
    Routes ML inference к нужной регим-специфичной модели based on HMM state.
    """
    MODELS = {
        'trending_up':   'stacking_trending_up_24h.pkl',
        'trending_down': 'stacking_trending_down_24h.pkl',
        'ranging':       'stacking_ranging_24h.pkl',
        'volatile':      'stacking_volatile_24h.pkl',
        'transition':    'stacking_baseline_24h.pkl',  # fallback = current
    }
    ENTROPY_THRESHOLD = 0.5   # high entropy = uncertain regime → fallback

    def route(self, features, hmm_state, hmm_state_probs) -> Prediction:
        if entropy(hmm_state_probs) > ENTROPY_THRESHOLD:
            return self.baseline_model.predict(features)
        return self.MODELS[hmm_state].predict(features)
```

Training: same `train_all_models` но запускается 4 раза — каждый раз train на subset баров своего режима. Storage: models/ растёт в 4x, но RTX 5060 Ti 16GB может загрузить все одновременно (tree models очень компактны).

---

## [Фаза 4.2] Dynamic Trailing Stop

### Что у вас

Фиксированные lock ratios в `strategy_config.py`:

- `TRAILING_ACTIVATION = 1.0` (100% TP reached)
- `TRAILING_LOCK_RATIO = 0.50` (lock 50%)
- `TRAILING_LOCK_150 = 0.60`, `TRAILING_LOCK_200 = 0.70`

Одинаковые для всех монет, всех режимов, всей волатильности.

### Как делают лучшие

**Adaptive Trend Following (forexexperts.com research):**

- **Chandelier Exit**: `highest_high_since_entry - k * ATR` (k typically 2-3 for crypto)
- Stop only ratchets up (never moves down for LONG)
- k adapts to regime: trending → k=3 (wider, let profits run); ranging → k=1.5 (tight, take profit)

**ATR Method Testing (dev.to/trendrider, 4 methods compared):**

- Fixed -2% stop: 41% WR (too tight for crypto)
- Fixed -6% stop: better WR but excessive losses
- **ATR-based**: 62%+ WR, adaptable across volatility regimes
- ATR reduces false breakouts by **67%** vs fixed stops

**Best practice (livevolatile.com, 2026 guide):**

- BTC: ATR ~12.4% of price → need 1.5-2.5 ATR stops
- ETH: ATR ~15.8% → wider stops needed
- Altcoins: 25-45% ATR → much wider
- Regime-dependent: high vol → wider trail; low vol → tighter trail

### Что нужно реализовать

**A. Chandelier Trailing Stop:**

```python
class ChandelierTrailingStop:
    """
    Trailing stop based on highest high (LONG) or lowest low (SHORT) since entry,
    minus k * current ATR.
    
    k = base_k * regime_mult * asset_vol_mult
    
    For LONG:
        trail_level = max(highest_high_since_entry - k * ATR, previous_trail_level)
    For SHORT:
        trail_level = min(lowest_low_since_entry + k * ATR, previous_trail_level)
    """
    
    BASE_K = {
        'weak': 2.0,
        'strong': 2.5,
        'very_strong': 3.0,
    }
    
    REGIME_K_MULT = {
        'trending_up': 1.3,      # wider trail in trend (let profits run)
        'trending_down': 1.3,
        'ranging': 0.7,           # tighter trail in range (take profit)
        'volatile': 1.0,          # normal
        'transition': 0.9,
    }
    
    ACTIVATION_MULT = {
        'trending_up': 0.7,       # activate earlier in trends (70% TP)
        'trending_down': 0.7,
        'ranging': 1.2,           # activate later in ranges (120% TP — more conservative)
        'volatile': 0.9,
    }
```

**B. Partial Profit-Taking Tiers:**

```python
PROFIT_TIERS = [
    {'at_pct_of_tp': 1.0, 'close_pct': 0.30},   # at TP: close 30%
    {'at_pct_of_tp': 1.5, 'close_pct': 0.30},   # at 150% TP: close 30% more
    {'at_pct_of_tp': 2.0, 'close_pct': 0.20},   # at 200% TP: close 20% more
    # remaining 20% runs with Chandelier trailing
]
```

- Reduces exposure progressively
- Locks profit while leaving runner for big moves
- Implementation via `bybit_executor.close_position(qty=partial_amount)`

**C. Per-Asset Calibration:**

```python
ASSET_TRAIL_OVERRIDES = {
    'BTC_USDT': {'base_k_mult': 1.0},     # reference asset
    'ETH_USDT': {'base_k_mult': 1.15},    # slightly more volatile
    'SOL_USDT': {'base_k_mult': 1.3},     # more volatile
    'ADA_USDT': {'base_k_mult': 1.2},
    # Meme coins: 1.5-2.0x if ever traded
}
```

---

## [Фаза 2.2] Funding Rate as Signal + Cost

> ⚠️ **Важно отделять от Фазы 2.3.** Это фаза про использование funding как (a) ML-feature и (b) корректный учёт funding-costs в backtest/SL/TP. Это **НЕ торговля funding-payment**. Комиссии Bybit VIP 0 здесь роли не играют: мы не открываем сделку ради funding, мы только корректно используем funding как сигнал и как часть expected P&L уже существующих ML-сделок.
>
> См. блок «🚫 Decision: collect/farming-режим УДАЛЁН навсегда» в Фазе 2.3 — Фаза 2.2 совместима с этим запретом и остаётся в плане без изменений.

### ✅ UPDATE 10.05.2026: Phase 2.2 — DONE + TESTS

**A. Features.** `FeatureEngineer.create_funding_features` в `ml_models/feature_engineering.py` — отдельный Phase 2.2-specific layer **поверх** базовых фич, которые уже создавал `create_derivatives_features` (`funding_rate_abs`, `_ma8`, `_zscore` 8h, `_extreme_pos/_neg`, `funding_oi_interaction`, `funding_crowd_signal`). Базу не трогаем — она пригодится моделям как low-frequency сигнал. Поверх добавляем:


| Фича                        | Смысл                                                                                                                                                        |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `funding_rate_direction`    | `sign(fr) ∈ {-1, 0, +1}` — отдельный numeric для tree-моделей                                                                                                |
| `funding_rate_z_score_7d`   | **Chunk-aware** 168h rolling z через `_rolling_onchain` — правильная extreme-detection vs 8h zscore. На постоянном funding std=0 → NaN; на 50× spike → z > 5 |
| `funding_rate_streak`       | Signed consecutive same-sign count. Сбрасывается на sign-flip + chunk_id boundary + series boundary (мульти-парный DF)                                       |
| `funding_expected_cost_24h` | `fr × 3.0` (3 платежа за 24h) — для skip-фильтра при cost > expected TP                                                                                      |
| `funding_expected_cost_36h` | `fr × 4.5` (max-holding) — для `adjust_tp_for_funding`                                                                                                       |
| `funding_crowding_long`     | flag (`fr > +0.0001`) — refined contrarian                                                                                                                   |
| `funding_crowding_short`    | flag (`fr < -0.0001`) — refined contrarian                                                                                                                   |
| `funding_payment_imminent`  | `hour ∈ {0, 8, 16} UTC` (Bybit cutoffs). Phase 2.3 avoidance + публикация как feature                                                                        |
| `funding_signal_score`      | `-tanh(fr × 200) ∈ [-1, +1]` — composite contrarian. Положительный funding → score<0 (longs crowded), магнитуда растёт с extremity                           |


❌ `**funding_carry_edge` явно НЕ создаём** — при VIP 0 carry-trade минусовой и feature опасна (может заставить модель пытаться carry). Если когда-то VIP 3+ — добавим отдельно.

Wire: `create_funding_features` вызывается в `engineer_features` сразу после `create_derivatives_features`. Если `funding_rate` отсутствует — no-op, backward-compat сохраняется.

**B+C. Trading utilities.** `crypto_analysis/trading/funding_adjuster.py`:

```python
adjust_tp_for_funding(tp_pct, funding_rate, holding_bars, signal_direction) -> float
```

- LONG positive funding → платим → `tp_pct + cost` (TP шире)
- LONG negative funding → получаем → `tp_pct + cost` (cost<0, TP уже)
- SHORT positive funding → получаем → `tp_pct - cost` (TP уже)
- SHORT negative funding → платим → `tp_pct - cost` (cost<0, TP шире)

```python
funding_confidence_modifier(
    funding_rate, signal_direction,
    extreme_threshold=0.0001,
    carry_boost_enabled=None,  # None → берём strategy_config.FUNDING_CARRY_BOOST_ENABLED
) -> float
```

**⚠️ Дефолт VIP 0-safe (penalty-only):**

- LONG  + funding > +0.0001 → `0.85` (CROWDED_PENALTY) — longs crowded → squeeze risk
- SHORT + funding < -0.0001 → `0.85` (CROWDED_PENALTY) — shorts crowded → squeeze risk
- **остальные комбинации → `1.0` (NEUTRAL) — никакого boost противоположной стороне**
- `|funding| ≤ threshold` / NaN / None → `1.0`

**Альтернативный режим (только VIP 3+ / native rebate):** при `FUNDING_CARRY_BOOST_ENABLED=True` (env-флаг) ИЛИ `carry_boost_enabled=True` (явный аргумент) симметрично включается boost противоположной стороны:

- SHORT + funding > +0.0001 → `1.10` (COUNTER_TREND_BOOST)
- LONG  + funding < -0.0001 → `1.10`

**🚨 Почему дефолт без boost при VIP 0 (10.05.2026 fix):** при Bybit VIP 0 round-trip 0.075% > typical funding 0.01-0.03% → "carry edge" математически отрицательный. Boost 1.10 на SHORT при positive funding фактически стимулировал бы скрытый funding-farming (заходить чаще в шорт ради комбинации carry+squeeze, эмпирически минусовой). См. блок «Decision: collect/farming-режим УДАЛЁН навсегда» в Фазе 2.3. Включать `FUNDING_CARRY_BOOST_ENABLED=True` ТОЛЬКО одновременно с переходом на VIP 3+.

`adjust_tp_for_funding` не трогали — это математически корректная коррекция breakeven, magnitude ≤ 0.045% за 36h не стимулирует farming, просто чинит P&L.

Aliases: `buy/sell/1/-1/+1/bull/bear` (case-insensitive). `extreme_threshold ≤ 0` → ValueError. Неизвестное направление → ValueError.

**Тесты:** **70 кейсов** в `tests/test_funding_features.py` (21) и `tests/test_funding_adjuster.py` (49 — после VIP-0 fix добавлены классы TestFundingConfidenceModifierVip0Default, TestFundingConfidenceModifierVip3Plus, TestVip0LockoutFlagDefault). Полный pytest **422/422 green**.

### Что у вас

`FUNDING_RATE_DEFAULT = 0.0001`. Funding в `DerivativesData`. `funding_paid` tracked в `TradeRecord`. Но funding **не влияет** на signal decisions, position sizing, SL/TP.

### Как делают лучшие

**Funding Rate Strategies (2026 research, совместимо с VIP 0):**

- **Crowding indicator**: extreme positive funding = longs crowded → higher probability of long squeeze (contrarian сигнал, НЕ carry trade)
- **Cost integration**: at 0.03% per 8h, 36-bar hold = 4.5 payments = 0.135% cost, eating into TP — это обязательно учитывать в backtest и в adjust_tp_for_funding
- **Reversal signal**: extremely high/low funding precedes reversals (часто работает как фильтр, не как самостоятельный entry)
- ❌ **Carry trade bias** (short при positive funding ради funding-payment) — **ИЗ ИСПОЛЬЗОВАНИЯ ИСКЛЮЧЁН**: при VIP 0 комиссии съедают весь carry (см. блок в Фазе 2.3). Оставляем только crowding-detection, не carry-trade.

### Что нужно реализовать

**A. Funding Features (в `FeatureEngineer`):**

```python
funding_rate_current           # текущий funding rate
funding_rate_z_score           # vs 7d mean/std (extreme detection)
funding_rate_direction         # положительный или отрицательный
funding_rate_streak            # сколько подряд положительных/отрицательных
funding_expected_cost_36h      # projected cost for max holding period (для adjust_tp_for_funding и skip-фильтра, если cost > expected TP)
funding_crowding_signal        # extreme funding = crowded → contrarian signal
# ❌ funding_carry_edge НЕ создаём: при VIP 0 нет прибыльного carry, feature бесполезна и опасна (может заставить модель пытаться carry).
```

**B. Funding-Adjusted SL/TP:**

```python
def adjust_tp_for_funding(tp_pct, funding_rate, holding_bars, signal_direction):
    """
    If LONG and funding positive: TP must be wider to cover funding cost.
    If SHORT and funding positive: TP can be tighter (funding helps).
    
    expected_funding_cost = funding_rate * (holding_bars / 8)  # 8h intervals
    
    LONG: adjusted_tp = tp_pct + expected_funding_cost
    SHORT: adjusted_tp = tp_pct - expected_funding_cost (tighter, helped by funding)
    """
```

**C. Funding-Based Confidence Adjustment:**

```python
def funding_confidence_modifier(funding_rate, signal_direction):
    """
    LONG + extreme positive funding (> 0.01%) → confidence *= 0.85 (crowded, squeeze risk)
    SHORT + extreme positive funding → confidence *= 1.10 (carry edge + potential squeeze)
    LONG + extreme negative funding → confidence *= 1.10 (carry edge + short squeeze potential)
    SHORT + extreme negative funding → confidence *= 0.85 (crowded shorts, squeeze risk)
    
    Moderate funding: no adjustment.
    """
```

---

## [Фаза 6.1] Champion-Challenger Model Deployment

### Что у вас

`model_version` hash в `TradeRecord`. Нет A/B testing, нет shadow mode, нет canary.

### Как делают лучшие

**4 Production Deployment Strategies (MarkTechPost, 2026):**

1. **Shadow Mode**: новая модель обрабатывает real traffic, predictions logged but not acted upon. Catches failures invisible to offline metrics.
2. **Canary**: 10% traffic → new model, 90% → old. Gradual increase based on metrics.
3. **A/B Testing**: formal statistical comparison, non-uniform split.
4. **Champion-Challenger**: production model (champion) vs candidate (challenger). Switch when challenger proves superior over N days.

**PPO TradingAgent**: 52% model updates accepted after automated validation; 48% rolled back. This means nearly half of "improved" models actually perform worse in production.

### Что нужно реализовать

**A. Shadow Mode Pipeline:**

```python
class ShadowModelRunner:
    """
    Runs challenger model in parallel with champion.
    Challenger generates signals → logged to shadow_predictions.csv (NOT executed).
    
    After N days (configurable, default 7):
    Compare:
    - Shadow WR vs Champion WR
    - Shadow PF vs Champion PF  
    - Shadow Sharpe vs Champion Sharpe
    - Shadow max DD vs Champion max DD
    
    Auto-promote if ALL:
    - Shadow WR >= Champion WR - 2%
    - Shadow PF >= Champion PF * 0.95
    - Shadow Sharpe >= 0.5
    - Shadow max DD <= Champion max DD * 1.10
    """
```

**B. Canary Mode (optional, more complex):**

- Split capital: 10% → challenger, 90% → champion
- Requires duplicate position management
- More data, faster decisions vs shadow mode
- Higher implementation complexity

**C. Automatic Rollback:**

```python
class ModelHealthGate:
    """
    Monitors champion model in production.
    If degradation_score > CRITICAL for > 24 hours:
    1. Check if previous model version exists
    2. If yes: rollback to previous version
    3. Alert via Telegram
    4. Trigger emergency retrain
    """
```

---

## [Фаза 4.1] Multi-Layer Circuit Breaker

### Что у вас

Бэктест: circuit breaker на rolling 5-bar vol > 3x expanding vol. Live: `ModelHealth.stop_trading`. Но нет comprehensive protection system.

### Как делают лучшие

**Production bots (dev.to, Hummingbot, CryptoRobot):**

- Daily loss limit: 2% of portfolio → halt all trading
- Max drawdown: -15% → halt, require manual review
- Consecutive losses: 3+ → cooldown period (24 hours)
- Volatility spike: flash crash detection → immediate halt
- API error rate: > 3 errors per minute → halt (exchange issues)
- Kill switch: one-click emergency shutdown

**CryptoRobot multi-layer protection:**

- Layer 1: Per-trade risk (position sizing, SL)
- Layer 2: Per-day risk (daily P&L limit)
- Layer 3: Per-week risk (weekly drawdown)
- Layer 4: Portfolio-level (total exposure, correlation)
- Layer 5: System health (API, latency, data freshness)

**Real-world impact:** Bot with 83% backtest returns lost 8% in volatile live session without circuit breaker. After implementation: -80% paper trading losses in volatile sessions.

### Что нужно реализовать

**A. `CircuitBreaker` (новый модуль `trading/circuit_breaker.py`):**

```python
class CircuitBreaker:
    """
    Multi-layer protection system.
    Checks run BEFORE every signal evaluation and position entry.
    """
    
    # Layer 1: Intraday P&L
    DAILY_LOSS_LIMIT_PCT = 0.03         # -3% daily → halt
    DAILY_LOSS_WARNING_PCT = 0.02       # -2% → reduce size 50%
    
    # Layer 2: Drawdown
    MAX_DRAWDOWN_PCT = 0.15             # -15% from peak → halt + manual review
    DRAWDOWN_WARNING_PCT = 0.10         # -10% → reduce size 50%
    
    # Layer 3: Consecutive losses
    MAX_CONSECUTIVE_LOSSES = 5          # 5 losses → 24h cooldown
    CONSECUTIVE_LOSS_WARNING = 3        # 3 losses → reduce size 50%
    
    # Layer 4: Volatility
    VOL_SPIKE_MULTIPLIER = 4.0          # current ATR > 4x 30d mean → halt
    FLASH_CRASH_PCT = 0.05              # 5% move in 5 min → halt
    
    # Layer 5: Liquidation cascade
    CASCADE_VELOCITY_HALT = 100         # > 100 liquidations per 5 min → halt
    CASCADE_VELOCITY_WARNING = 50       # > 50 → reduce size
    
    # Layer 6: System health
    MAX_API_ERRORS_PER_MINUTE = 3       # exchange issues
    MAX_DATA_STALE_MINUTES = 30         # data freshness
    
    # Recovery
    COOLDOWN_HOURS = 24                 # after halt, wait 24h
    RESUME_MODE = 'observe'             # after cooldown: observe (no trades) for 4h
    
    def check_all_layers(self) -> CircuitBreakerStatus:
        """
        Returns CircuitBreakerStatus(
            can_trade: bool,
            active_breakers: list[str],   # which layers triggered
            size_multiplier: float,        # 0.0 = halt, 0.5 = reduced, 1.0 = normal
            resume_at: datetime | None,
            message: str,
        )
        """
    
    def check_emergency(self, symbol) -> EmergencyAction:
        """
        Real-time cascade/flash crash check.
        Returns: 'none' | 'tighten_trailing' | 'close_against_cascade' | 'close_all'
        """
```

**B. Emergency Position Management:**

```python
# In live_monitor, during position check:
emergency = circuit_breaker.check_emergency(symbol)
if emergency == 'tighten_trailing':
    # Move trailing stop to lock 80% of current profit
    pass
elif emergency == 'close_against_cascade':
    # If position direction matches cascade → close immediately
    pass
elif emergency == 'close_all':
    # Flash crash / extreme event → market close everything
    pass
```

**C. Telegram Integration:**

- Alert on every breaker trigger with level + reason
- Alert on cooldown start/end
- Daily summary: "Circuit breaker triggered 2 times today: daily_loss_warning at 14:32, cascade_velocity at 18:15"

---

## Порядок реализации (фазы 0-6)

Пункты расположены **в порядке выполнения** по принципу: *всё, что добавляет features или модели — ДО Feature Freeze (3.6); всё, что меняет execution stack — ДО Paper Trading (6.0); monitoring — ПОСЛЕ freeze*. Это гарантирует, что **bulk hyperparameter tune запускается один раз** на финальном feature/model set.

```
ФАЗА 0 — РАСШИРЕНИЕ СБОРА ДАННЫХ (СТАРТ НЕМЕДЛЕННО, deadline 7 июля):
├── 0.A Raw Trades WS stream          ── БЛОКЕР для Фаз 3.0, 5.1
├── 0.B On-chain collector (daily)
├── 0.C Funding на точных 8h cutoffs + predicted
├── 0.D BTC ETF flow + Stablecoin supply
├── 0.E Orderbook L2 incremental (если сейчас snapshot)
├── 0.F Wall/spoofing events log
├── 0.G Cross-exchange funding (Binance/OKX)
├── 0.H Borrow rates (nice-to-have)
├── 0.I Google Trends (nice-to-have)
└── 0.J Whale wallet log (nice-to-have)

ФАЗА 1 — ФУНДАМЕНТ (параллельно со сбором):
├── 1.0 Data Quality Pipeline ............................. ✅ DONE (БЛОКЕР для Фаз 2-3)
├── 1.1 Django-модели: WalkForwardResult + ModelVersion + RetrainEvent ..... ✅ DONE
├── 1.2 Stacking Leakage Fix (nested temporal CV) ......... ✅ DONE
├── 1.3 Walk-Forward + Auto-Retrain + Rollback ............. ✅ DONE
├── 1.4 Backtest/Live Feature Parity Fix .................. БЛОКЕР достоверности
└── 1.5 Realistic Slippage Model + partial fills + funding/borrow

ФАЗА 2 — ИНТЕГРАЦИЯ ДАННЫХ (коллекторы уже работают + Фаза 0):
├── 2.1  Feature Integration (требует рефакторинга data_aggregator):
│         liquidation (15+) + orderbook (12) + cross-asset (20+)
│         + sentiment + news + derivatives_extra
├── 2.1e On-chain features (15+) ← самый крупный недостающий edge
├── 2.2  Funding Rate Signal + Cost (НЕ farming, только ML-feature + cost adjustment)
└── 2.3  Funding Avoidance (AVOIDANCE only при VIP 0 Bybit — не входить в -15 мин окно
        до cutoff на невыгодной стороне. ❌ collect/farming удалён навсегда до VIP 3+)

ФАЗА 3 — FEATURES / MODELS → FREEZE / MONITORING:
├── 3.0   Fractional Differentiation + Dollar/Volume Bars (AFML foundation)
├── 3.1   Real Multi-Timeframe (4h/1d OHLCV через CCXT + MTF consensus filter)  ← бывш. 5.1
├── 3.2   Multi-Horizon (4h + 24h + 7d модели + cross-horizon consensus)         ← бывш. 5.2
├── 3.3   FinBERT NLP (анализ накопленных headlines из NewsHeadline, per-asset)  ← бывш. 6.2
├── 3.4   Ensemble Diversity + Regime Routing (LogReg + LSTM + calibration,
│         HMM router к regime-specific models)                                   ← бывш. 3.2
├── 3.5   Meta-Labeling (triple-barrier + secondary model) ← second biggest gap  ← бывш. 3.3
│         ─── ПОСЛЕДНИЕ ФИЧИ/МОДЕЛИ ПЕРЕД FREEZE ───
│
├── 3.6   🚪 FEATURE FREEZE GATE + 🎯 SINGLE-PASS BULK HYPERPARAMETER TUNING  ← бывш. 3.0.5
│         └── manage.py bulk_tune_all: ОДИН прогон на
│             21 пара × 7 моделей (XGB+LGB+Cat+Stacking meta+LSTM+LogReg+Meta-secondary)
│             × 3 горизонта (4h+24h+7d) = до ~440 studies.
│             Optuna RDB (resume), warm-start сестринскими парами и horizon-sharing,
│             HyperbandPruner, early-stop 30 flat trials, 2h wall-cap/study.
│             Все последующие auto-retrain: force_retune=False (cached params).
│             Точечный shallow retune (20 trials) только при drift alert.
│         ─── после этой точки features/модели НЕ меняются без bump FEATURE_FREEZE_VERSION ───
│
└── 3.7   Alpha Decay & Drift Pipeline (SHAP + IC + PSI + PELT)  ← бывш. 3.1
          (baseline снимается с финальных tuned моделей)

ФАЗА 4 — TRADING LOGIC (независимо от ML):
├── 4.1 Circuit Breaker (6 layers + cascade emergency)
├── 4.2 Dynamic Trailing (Chandelier + regime-adaptive + partial TP)
├── 4.2b Intelligent Stop Placement (mental + jitter + logical + liq-avoid)
├── 4.3 Kelly Position Sizing (half-Kelly + DD throttle)
├── 4.4 Portfolio Optimizer (HRP + crash corr detector + BTC hedge)
└── 4.5 Separate Exit Policy (RL/PPO, ON TOP of Chandelier safety net)

ФАЗА 5 — EXECUTION / ЗАЩИТА (ДО paper trading, чтобы paper валидировал финальный stack):
├── 5.1 Execution Layer (Maker-Taker + TWAP/VWAP + TCA + VPIN)        ← бывш. 6.4
└── 5.2 Adversarial Detection (spoofing + pump-dump + kill switch,     ← бывш. 6.5
       без wash-filter — он уже в Фазе 1.0)

ФАЗА 6 — DEPLOYMENT:
├── 6.0 Paper Trading Infrastructure (Bybit Testnet 4-8 недель)
└── 6.1 Champion-Challenger Deployment (shadow mode + auto-promote)
```

### Зависимости между фазами

```mermaid
flowchart TB
    P0[Фаза 0: Data Collection<br/>raw trades + on-chain + funding cutoffs]
    P10[Фаза 1.0: Data Quality ✅]
    P14[Фаза 1.4: Backtest Parity Fix]
    P15[Фаза 1.5: Slippage Model]

    P21[Фаза 2.1: Feature Integration<br/>+ data_aggregator refactor]
    P21e[Фаза 2.1e: On-chain Features]
    P22[Фаза 2.2: Funding Signal<br/>feature + cost only]
    P23[Фаза 2.3: Funding Avoidance<br/>AVOIDANCE only, VIP 0]

    P30[Фаза 3.0: Fracdiff + Dollar Bars]
    P31[Фаза 3.1: Real MTF features]
    P32[Фаза 3.2: Multi-Horizon models]
    P33[Фаза 3.3: FinBERT NLP]
    P34[Фаза 3.4: Ensemble LSTM+LogReg]
    P35[Фаза 3.5: Meta-Labeling secondary]
    GATE["🚪🎯 Фаза 3.6<br/>FEATURE FREEZE +<br/>Single-Pass Bulk Tuning<br/>(~440 studies, 1 прогон<br/>все модели × пары × горизонты)"]
    P37[Фаза 3.7: Alpha Decay/SHAP]

    P41[Фаза 4.1: Circuit Breaker]
    P42[Фаза 4.2: Trailing + 4.2b Stops]
    P43[Фаза 4.3: Kelly Sizing]
    P44[Фаза 4.4: Portfolio HRP]
    P45[Фаза 4.5: Exit Policy RL]

    P51[Фаза 5.1: Execution Layer<br/>Maker-Taker + TWAP/VWAP]
    P52[Фаза 5.2: Adversarial Detection]

    P60[Фаза 6.0: Paper Trading]
    P61[Фаза 6.1: Champion-Challenger]

    P0 --> P21
    P0 --> P21e
    P0 --> P23
    P0 --> P30
    P0 --> P51

    P10 --> P21
    P10 --> P30
    P14 --> P30
    P14 --> P45

    P22 --> P23
    P15 --> P45

    %% ВСЁ, что добавляет features или модели → ДО GATE
    P21 --> GATE
    P21e --> GATE
    P22 --> GATE
    P23 --> GATE
    P30 --> GATE
    P31 --> GATE
    P32 --> GATE
    P33 --> GATE
    P34 --> GATE
    P35 --> GATE
    P34 --> P35

    %% После GATE — cached best_params, никаких новых features
    GATE --> P37
    GATE --> P43
    GATE --> P60

    P43 --> P44
    P45 --> P51

    %% Execution + Adversarial → ДО Paper Trading
    P51 --> P60
    P52 --> P60
    P0 -.-> P52

    P60 --> P61
```



### Быстрый путь (Max ROI Track)

Принцип: **до Feature Freeze (3.6) НЕ тюним**. Все features/модели добавляются с default/cached params. Один большой bulk_tune_all запускается ПОСЛЕ финализации feature set и модельного стека.

```
Week 1-2: Фаза 0 (все must-have коллекторы) ✅ done + Фаза 1.0 (Data Quality) ✅ done
          + Фаза 1.1/1.2/1.3 ✅ done + Фаза 1.4 (Parity fix) + Фаза 1.5 (Slippage)
          → Надёжный foundation, backtest соответствует live, realistic costs
          ⚠️ Hyperparams: НЕ тюним (force_retune=False)

Week 3-4: Фаза 2.1 (agg refactor: liquidation + orderbook + cross-asset)
          + Фаза 2.1e (on-chain features — самый крупный независимый edge)
          + Фаза 2.2 (funding signal + cost, БЕЗ carry trade)
          + Фаза 2.3 (funding AVOIDANCE only, farming запрещён)
          → Базовый feature set от raw data до funding
          ⚠️ Hyperparams: НЕ тюним — features ещё растут

Week 5-6: Фаза 3.0 (fracdiff/dollar bars) + Фаза 3.1 (Real MTF 4h/1d)
          + Фаза 3.2 (Multi-Horizon 4h/24h/7d модели)
          + Фаза 3.3 (FinBERT NLP — к этому моменту накопится ≥ 60-90 дней headlines)
          → Расширенный feature set: alt bars + MTF + multi-horizon + sentiment NLP
          ⚠️ Hyperparams: НЕ тюним, финализируем stack

Week 7:   Фаза 3.4 (Ensemble LSTM+LogReg+calibration+HMM router)
          + Фаза 3.5 (Meta-Labeling secondary model на triple-barrier labels)
          → Финальный модельный стек: 7 моделей × 21 пара × 3 горизонта
          ⚠️ Последние добавления ПЕРЕД Feature Freeze Gate

Week 8:   🚪 FEATURE FREEZE GATE (Фаза 3.6, часть 1)
          + 🎯 manage.py bulk_tune_all (часть 2) — ОДИН большой прогон
          → до ~440 studies на финальном feature set + model stack,
            ~5-7 суток на RTX 5060 Ti (LSTM занимает больше всего)
          → все cached best_params сохраняются в hyperparams/{pair}/*.json
          → FEATURE_FREEZE_VERSION фиксируется

Week 9-10: Фаза 3.7 (SHAP baseline + IC/PSI drift pipeline) на финальных tuned моделях
          + Фаза 4.2b (stops jitter) + Фаза 4.1 (Circuit Breaker)
          ✅ Hyperparams: ТОЛЬКО cached. Retrain = refit без search.

Week 11-12: Фаза 4.2 (Trailing) + Фаза 4.3 (Kelly) + Фаза 4.4 (HRP)
          + Фаза 4.5 (Exit Policy RL)
          → Risk / position sizing / exits finalized

Week 13-14: Фаза 5.1 (Execution Layer: Maker-Taker + TWAP/VWAP + TCA + VPIN)
          + Фаза 5.2 (Adversarial Detection: spoofing + pump-dump + kill switch)
          → Финальный execution stack — СТРОГО ПЕРЕД paper trading
          → Иначе после Фазы 5.1 потребуется ВТОРОЙ круг paper-раунда
            (taker-only → maker-post-only меняет slippage/fees/fills)

Week 15-22: Фаза 6.0 (Paper Trading Bybit Testnet 4-8 недель на финальном stack)
          → Paper vs backtest divergence > 20% = не идём в live, возвращаемся к fix
          ⚠️ При drift alert во время paper: shallow retune (20 trials) на
             конкретной (pair, horizon, model), НЕ полный bulk_tune_all.

Week 23+: Фаза 6.1 (Champion-Challenger shadow mode + auto-promote/rollback)
          → Live deployment только после положительного paper результата
```

### Что уже сделано

**Фаза 1.3 (Walk-Forward)** — DONE:

- Walk-Forward Validation: `walk_forward.py` (PurgedWalkForwardSplit + WalkForwardTrainer + CSCV + ValidationGate)
- Auto-Retrain: `auto_retrain.py` (AutoRetrainer + backup/rollback + Telegram)
- Command: `manage.py walk_forward_backtest`
- Интеграция в `live_monitor.py`: `--auto-retrain --retrain-interval 24 --max-model-age 72`
- Feature selection thresholds: ужесточены (collinearity 0.90, variance 1e-4, unstable 0.30)

**Фаза 0 (Data Collection)** — CORE DONE (17.04.2026):

- 12 коллекторов в `_launcher.py` (liquidations, binance_liquidations, orderbook, trades, extra_derivatives, cross_asset, sentiment, news, onchain, funding_rates, google_trends + live_monitor)
- Новые модели: `TradeAggregate`, `DollarBar`, `OnchainData`, `WallEvent`, `FundingRatePrecise`, `GoogleTrendsData` (миграции 0009-0010)
- FarSide BTC ETF flows через `cloudscraper` (Cloudflare bypass)
- Cross-exchange funding: Bybit + Binance + OKX в единой таблице `FundingRatePrecise`
- Orderbook L2: snapshot+delta, 50 уровней, OFI/microprice/imbalance_top1/5/10
- WallEvent с per-coin порогами (BTC 800k … default 75k)
- Миграция `FEAR_GREED` из `MarketData` в `SentimentData` (management command `migrate_feargreed`)
- Отложено: H (borrow rates), J (whale wallets) — nice-to-have на июнь

**Фаза 1.0 (Data Quality Pipeline)** — DONE (17.04.2026):

- Модель `DataQualityEvent` + migration `0011`
- `preprocess/data_quality.py`: `DataQualityValidator` (gaps, IQR+Z outliers, timestamp sanity, cross-exchange drift, stale-data, wash-volume flag) + `compute_quality_score` + `is_retrain_allowed` API
- Management command `check_data_quality` с markdown-отчётом в `logs/`
- Integration gates: `train_models` (quality_score ≥ 0.90, флаг `--force`) + `live_monitor._is_data_fresh_enough` (stale > `MAX_DATA_STALE_MINUTES`, пишет `stale_data` событие в `DataQualityEvent`)
- **Wash-volume filter (D)**: модель `CoinGeckoAdjustedVolume` + migration `0012`, коллектор `fetching/coingecko_volume_collector.py` + команда `collect_cg_volume` (backfill 90d + loop 6h), добавлен в `_launcher.py`. Покрытие на старте: 21 пара × 90 дней = 1890 строк raw-volume из CoinGecko `/coins/{id}/market_chart`. Adjusted volume + wash_ratio начнут копиться с первого live-cycle (CoinGecko `/coins/{id}/tickers`, filter `is_anomaly=False && is_stale=False`). Валидатор `validate_wash_volume` интегрирован в `check_data_quality [4/4]` (warn ≥ 2.0, critical ≥ 5.0). Фичи `wash_ratio`, `volume_adjusted_usd`, `volume_wash_penalty = 1/max(ratio,1)` добавлены в `build_unified_dataframe` через merge_asof по (series, date)
- Первый прогон: 12 реальных событий, gate корректно заблокировал ретрейн из-за stale MarketData

**Фаза 1.1 (Model Registry + Retrain Log)** — DONE (17.04.2026):

- Модели `ModelVersion`, `WalkForwardResult`, `RetrainEvent` + migration `0013_model_registry_phase1_1`
- `ModelVersion`: реестр champion/candidate/challenger/archived/rejected/rolled_back с `feature_freeze_version`, `backtest_validity`, `parent_version` (self FK), `hyperparams` + `feature_columns` (JSON), уникальность по `(currency, horizon, model_type, version_hash)`
- `WalkForwardResult`: полные метрики wf-прогона (f1/precision/recall/cscv/IC/PSI, gate_passed + reasons, recommendation, raw_metrics) с FK на `ModelVersion`
- `RetrainEvent`: полный лог auto-retrain (trigger: age/scheduled/drift/degradation/manual/feature_freeze_bump, action: promoted/rejected/rolled_back/failed/blocked) с FK на previous/new версии и wf-отчёт, +`data_quality_score` от Фазы 1.0
- `walk_forward.save_wf_report()`: пишет JSON (fallback) + зеркалит в `WalkForwardResult` (graceful на ошибках)
- `auto_retrain.AutoRetrainer.retrain_currency()`: создаёт candidate `ModelVersion`, промоутит champion атомарно (prev→archived, new→champion), помечает rejected при fail gate, пишет `RetrainEvent` на каждый цикл (включая `train_failed` и `validate=False`). Telegram-уведомления сохранены
- Management commands: `list_model_versions`, `show_retrain_history --summary/--days/--action`, `import_wf_reports` (идемпотентный бэкфилл JSON→БД, уникальность по `report_path`)
- Smoke-test (create→query→cleanup) прошёл — ловит unique constraint и cascade-поведение правильно (`on_delete=SET_NULL` не теряет историю при удалении версии)

---

## Ключевые принципы

**Data Quality First** — Garbage in, garbage out. 50-80% крипто-volume фейк, timestamps дрейфуют, bars пропадают. Без Фазы 1.0 все остальные fancy components работают на мусоре. Это фундамент, не optimization.

**Backtest = Live или ничего не значит** — Фаза 1.4 (parity fix) должна быть сделана ПЕРВОЙ из optimization-блока. Backtest который не отражает реальный inference pipeline генерирует ложные метрики и ложную уверенность.

**Validation > Model** — Walk-forward с purged CV и auto-rollback важнее любой модели.

**One Tuning Run, Many Retrains** — Перебор гиперпараметров это 21 × 3 × 2 = 126 Optuna studies, каждая ~2 часа на GPU. Делать его после каждого feature-изменения = 10+ суток впустую. Правило: все feature additions (Фазы 0 → 3.0) идут с cached/default hyperparams (`force_retune=False`). После финализации feature set — ОДИН большой прогон через `manage.py bulk_tune_all` с Optuna RDB storage (resume), warm-start от сестринских пар, HyperbandPruner, early-stop. Дальше все регулярные auto-retrain = просто refit на свежих данных с cached params. Точечный shallow retune (20 trials) только при drift alert для конкретной пары/горизонта.

**Unique Data = Unique Edge** — OHLCV + индикаторы = то же что у 1000 ботов. Orderbook (IC 0.065), liquidation cascades, cross-asset correlations, **on-chain flows (24-48h lead)** = уникальный edge, который не копируется.

**Two Decisions, Not One** — Meta-labeling (Фаза 3.5) разделяет "куда идти" и "стоит ли вообще идти" на независимые модели. AFML core insight, отсутствующий в 99% retail pipelines.

**Execution Is 70-80% of Alpha у institutional** — Maker-taker optimization, TWAP/VWAP slicing, TCA feedback loop. Retail optimizes entry signals and ignores execution — institutional делает наоборот. Фаза 5.1 often даёт больше edge, чем все ML-улучшения вместе.

**Size the Bet, Not the Signal** — Position sizing определяет 70-80% long-term returns. Kelly criterion с DD throttling + meta-labeling probabilities кардинально меняет equity curve.

**Portfolio > Position** — Correlation в crash идёт в 1.0, per-position Kelly с corr adjustment не спасает. HRP + BTC hedge (Фаза 4.4) — обязательно при 5+ pairs.

**Enter Less, Win More** — MTF confluence + orderbook alignment + meta-labeling: до 81% accuracy vs 42% single TF. Fewer trades, higher conviction.

**Exits = 60-150% of Unrealized Profit** — Entry 81% accurate, но heuristic exits захватывают только 25% of available profit. Separate exit policy (Фаза 4.5) часто даёт больший impact чем улучшение entry.

**Defense = 80% of Alpha** — Circuit breakers, cascade detection, drawdown throttling. Один каскад может уничтожить месяцы прибыли.

**Instruments, Not Indicators** — Pipeline retraining, drift detection (SHAP + IC + PSI + PELT), A/B testing, circuit breakers. Инфраструктура остаётся, alpha decays.

**Paper Before Real** — Pros никогда не идут из backtest в live напрямую. 4-8 недель paper trading (Фаза 6.0), divergence < 20% → only then scaled live.

**Pros Don't Use Hard Stops** — Jane Street, Jump. Retail stops get hunted. Mental stops + randomized jitter + invalidation-based exits (Фаза 4.2b).

---

## [Дополнение 16.06.2026] Новые источники, фичи и инструменты (Группы A/B/C/D/E)

> **Откуда взялось:** research-проход (web-источники 2024–2026 + adversarial-сверка с реальным кодом) ПЕРЕД Feature Freeze (Фаза 3.6, ещё не запущена). Цель — закрыть оставшиеся бесплатные ортогональные пробелы, пока окно «добавить фичу в единый bulk-tune бесплатно» ещё открыто.
>
> **Решение владельца (16.06.2026):**
> - **Группа A** — да (КРОМЕ **A2 Binance top-trader L/S** — регион-блок Binance data API, скип, невелика потеря). Коллекторы стартуем оперативно: их данные **не бэкфиллятся**.
> - **Группы B и C** — да, целиком («фичи никогда не будут лишними на плавающем рынке»).
> - **Группы D и E** — выборочно по ROI (решение делегировано), с планом аккуратного внедрения + методикой проверки на живых тестах.
> - **7 июля 2026** — мягкий дедлайн (владелец и так к нему не готов) → времени накопить новые потоки достаточно, но коллекторы Группы A всё равно стартуем сразу.
>
> **Инварианты для ВСЕХ новых фич** (как блоки 3.5.2–3.5.4): look-ahead-safe (только trailing-окно, никакого затягивания будущего) + chunk-aware (rolling-окна reset на границах `chunk_id`, non-24/7) + `ENABLE_*`-флаг (backward-compat) + запись в `ml_models/feature_registry.py` + тесты (`no-op`/`schema`/`look-ahead`/`chunk-reset`).
>
> **Перед запуском bulk-tune (3.6):** все новые блоки → `feature_registry.py`; `manage.py audit_feature_coverage --strict` обязан остаться **зелёным**; `FEATURE_FREEZE_VERSION` bump + `freeze_features --force` (пересоздать snapshot). Иначе новые фичи не попадут в перебор.

### Куда что ложится (карта фаза → пункт)

| Фаза | Что добавляется |
| ---- | --------------- |
| **0** (сбор) | A1 (правка `OrderbookSnapshot` под OFI), A3 (коллектор Coinbase premium), A4/C2 (коллектор Deribit options), C1 (коллектор miner/mempool) |
| **2.1b** (orderbook) | A1 OFI-фичи |
| **2.1c** (cross-asset) | A3 Coinbase premium-фичи |
| **2.1e** (on-chain) | B3 SSR/NVT, C1 miner/hash-ribbon |
| **2.1f** (НОВЫЙ блок «options-implied») | A4/C2 DVOL/skew/VRP |
| **2.2** (funding) | B2 perp-basis + funding term structure |
| **3.5.5** (НОВЫЙ под-блок волатильности) | B1 range-based vol (GK/RS/Parkinson) |
| **3.5.6** (НОВЫЙ мат-блок) | B4 Hurst/fractal + B5 entropy |
| **3.5 + train pipeline** | D1 uniqueness-weights |
| **1.3/3.6/3.7** (валидация) | D2 Deflated Sharpe, D4a MDA/clustered importance |
| **3.4 → 4.3** | D3 conformal → sizing |
| **3.5.1/3.7/6.0/6.1** | Общая методология верификации |
| **4.3** | E1 vol-targeting sizing |
| **4.4 (+4.1)** | E2 CVaR/CDaR |
| **5.1** (TCA) | E4 markout/adverse-selection |

---

### Группа A — время критично (нельзя бэкфиллить)

#### A1. Order Flow Imbalance (OFI, Cont–Kukanov) — Фаза 0 (сбор, СРОЧНО) → 2.1b
**Проблема:** `orderbook_collector` применяет snapshot+delta в памяти, но `OrderbookSnapshot` персистит только агрегаты (`imbalance_top*`, depth totals, microprice) раз в `AGGREGATE_SEC` (~60с). Многоуровневый OFI требует ПОСЛЕДОВАТЕЛЬНЫХ снимков цены+объёма каждого уровня (чтобы отличить размещение/отмену ордеров от сделок) — из текущего хранения **не восстановить**, а L2-дельты **не бэкфиллятся**.
**Что сделать (сейчас):** добавить в персист хотя бы:
- `best_bid_px/sz`, `best_ask_px/sz` (для best-level OFI) — минимум;
- опционально top-N=10 массивы price+size (для честного многоуровневого OFI).
**Фичи (2.1b):** `ofi_best`, `ofi_topN` (Cont: ΔBidDepth − ΔAskDepth по уровням между снимками), `ofi_zscore` (trailing, chunk-reset), `ofi_ma_6h`, `ofi_sign_persistence`.
**Ортогональность:** `ob_pressure_score`/`ob_imbalance_*` — статичный СНИМОК дисбаланса; OFI — ПОТОК (изменение между снимками). Cont–Kukanov OFI — один из сильнейших краткосрочных предикторов цены по микроструктуре.
**look-ahead/chunk:** разности между t и t−1 + trailing z-score с reset на `chunk_id`. Питается только прошлым.
**Маркер VPIN:** настоящий VPIN остаётся в Фазе 5.1 — по свежим данным (2024–2025) на BTC он полезен в основном УСЛОВНО при высокой волатильности (срабатывает ~1–2 раза/мес), это режим-зависимая фича, не постоянный edge. Без завышенных ожиданий.

#### A3. Coinbase Premium Index (self-computed via ccxt) — Фаза 0 → 2.1c
**Что:** `premium_bps = (coinbase_USD − offshore_USDT)/offshore_USDT × 1e4`. Coinbase USD-цена — публичный `fetch_ticker` (без ключа), offshore — уже тянущаяся цена Bybit/Binance. Прокси спроса институционалов США (+ компонента де-пега USDT/USD).
**Сбор:** новый лёгкий коллектор (добавить `coinbase` в ccxt), тикеры BTC/ETH/SOL-USD каждый цикл; хранить point-in-time. **Ряд НЕ бэкфиллится** → старт сейчас (цены sub-second, любая частота ок).
**Фичи (2.1c):** `cb_premium_bps`, `cb_premium_ma_4h/24h`, `cb_premium_zscore` (chunk-reset), `cb_premium_streak`, `cb_premium_sign_flip`.
**Ортогональность:** не funding (перп-позиционирование), не ETF-flows (T+1, лаг), не cross-asset SPX/DXY. Реальный intraday сигнал US-сессии, аналога нет.
**Evidence:** ainvest/bitcoinworld 2025 (позитивные переходы premium предшествуют апсайду), ccxt docs (публичный Coinbase).

#### A4 + C2. Deribit options-implied (BTC/ETH) — Фаза 0 → НОВЫЙ блок 2.1f
**Что:** новый `deribit_options_collector` (публичный REST, без ключа).
- **A4 (live-only, копить сейчас):** 25-delta risk-reversal `skew_25d = CallIV − PutIV`, put/call OI — из `public/get_book_summary_by_currency`, группировка по ближней экспирации.
- **C2 (бэкфиллится до 2021):** `DVOL` через `public/get_volatility_index_data` (resolution 1D/3600).
**Модель:** `OptionsImplied(symbol, ts, dvol, skew_25d, pc_oi_ratio, …)`.
**Фичи (новый блок «options-implied», 2.1f):** `dvol_level`, `dvol_zscore`, `dvol_change`, **`vrp = dvol − realized_vol`** (variance risk premium — ключевая, ортогональна всему), `skew_25d`, `skew_zscore`, `pc_oi_ratio`.
**Ортогональность:** в системе НЕТ implied-vol вообще. Implied = forward-looking (ATR/wavelet = backward); skew = направленный спрос на хвостовой риск (vs линейное перп-позиционирование). SOL опционов на Deribit нет → только BTC/ETH (2 из 3 торгуемых).
**Evidence:** docs.deribit.com (оба эндпоинта публичны, DVOL с 2021-04-01); Deribit insights 2025 (skew-режимы).
**Решение по options-OI/max-pain как отдельному коллектору:** ❌ skip (пересекается со skew, маржинальная ценность).

---

### Группа B — фичи из УЖЕ собираемых данных (бэкфиллятся, идеал перед freeze)

#### B1. Range-based оценки волатильности (GK/RS/Parkinson) — Фаза 3.5.5 (новый под-блок)
**Проблема:** `create_volatility_features` — только close-to-close `std` + ATR. ATR = средний true range (УРОВЕНЬ), не оценка дисперсии. Range-оценки из O/H/L/C дают в 5–7× эффективнее оценку вариации.
**Реализация:** `ml_models/range_vol_features.py::add_range_vol_features` + wrapper `create_range_vol_features` + `ENABLE_RANGE_VOL_FEATURES` (default True).
**Фичи:** `rv_parkinson`, `rv_garman_klass`, `rv_rogers_satchell`, ratio к close-to-close std (vol-of-vol proxy).
**Нюанс:** 24/7 крипта без overnight gap → **GK/RS лучше**, Yang-Zhang почти не добавляет (open-jump член) — добавить как опцию, не как основной.
**look-ahead/chunk:** rolling по trailing-окну O/H/L/C, chunk-aware.

#### B2. Perp-spot basis + cross-venue funding term structure — Фаза 2.2
**Что (почти всё из готового):** `mark_price_at_funding` (`FundingRatePrecise`: Bybit/Binance/OKX) + spot OHLCV.
**Фичи:** `perp_basis = (mark−spot)/spot`, `basis_annualized = funding × periods/yr`, `funding_dispersion` (std по 3 биржам), `basis_zscore` (chunk-reset), `basis_momentum`, `contango_backwardation_regime` (флаг).
**Ортогональность:** basis = УРОВЕНЬ премии фьючерса, не ставка funding. «Один из чистейших индикаторов настроений фьючерсного рынка» (норма 5–15% годовых, эйфория 25–40%, стресс — в минус).
**Backfill:** да, из хранимой mark/spot/funding-истории.

#### B3. SSR + NVT/NVT-Signal — Фаза 2.1e (ноль новых коллекторов)
**Что:** `SSR = BTC mcap / total stablecoin supply` (mcap CoinGecko + supply DefiLlama, обе уже есть). `NVT = mcap / on-chain transfer volume`; `NVT-signal = mcap / 90d-MA transfer value` (`CapMrktCurUSD` + transfer value CoinMetrics community).
**Фичи:** `ssr`, `ssr_zscore`, `ssr_oscillator` (откл. от 200d тренда), `nvt`, `nvt_signal`, `nvt_zscore`.
**Backfill:** полностью (все входы уже хранятся исторически). Самая дешёвая добавка.

#### B4 + B5. Hurst/fractal + энтропия доходностей — Фаза 3.5.6 (новый мат-блок)
**Что:** `ml_models/complexity_features.py` + `ENABLE_COMPLEXITY_FEATURES`.
- **Hurst (R/S) / fractal dimension** — долгая память/персистентность через self-similarity scaling. **НЕ дубль OU** (OU = скорость возврата θ/half_life/φ=AR1; Hurst = другой матобъект; для BTC H≈0.32 антиперсистентность, дрейф к 0.5 = эффективность рынка).
- **Permutation / sample entropy** — предсказуемость самого ряда доходностей. **NB:** проверить коллинеарность с `wav_entropy` (та — энтропия ЭНЕРГИИ по полосам, не ряда; ожидается ортогональность, но измерить).
**Приоритет:** умеренный (ортогонально, но ROI ниже B1–B3).

---

### Группа C — новые бесплатные источники (бэкфиллятся)

#### C1. Bitcoin miner economics (mempool.space / blockchain.info) — Фаза 0 → 2.1e
**Что:** новый `miner_collector` (free, без ключа, история на годы → бэкфиллится): hashrate, difficulty, mempool fees/size.
**Фичи (BTC-макро, раздаётся на ETH/SOL как фон):** `hash_ribbon` (30d vs 60d MA hashrate → `miner_capitulation` флаг), `difficulty_change`, `mempool_congestion` (median fee z + mempool vbytes z), `fee_to_reward` (стресс майнеров → риск форс-продаж).
**look-ahead/chunk:** медленная daily-метрика; MA look-ahead-safe + chunk-reset; PC-off gaps легко добиваются бэкфиллом.
**Evidence:** mempool.space REST (multi-year history); Hash Ribbons дал 3 buy-сигнала в 2025 (CoinDesk/Cointelegraph).
**Приоритет:** умеренный (можно не срочно — бэкфилл закрывает дыры).

*(C2 DVOL — см. A4 выше, реализуется в том же коллекторе.)*

---

### Группа D — методология ML (выборочно; решения зафиксированы)

> Для D/E у каждого пункта: **почему профит → аккуратная интеграция → как проверять на реальных тестах**.

#### D1. AFML веса уникальности/конкуррентности меток (+ опц. sequential bootstrap) — ✅ ВКЛЮЧАЕМ (желательно ДО bulk-tune) — Фаза 3.5 + train pipeline
**Почему профит:** primary-метки fixed-horizon `shift(-24)`, горизонт 24 бара → метки **сильно перекрываются** (нарушение IID). Текущие `sample_weights = class-balance × time-decay × regime × trend` НЕ учитывают concurrency (López de Prado Ch.4). Перекрытые метки → переоценка уверенности, искажённая важность фич и **плохая калибровка** (а она кормит Kelly).
**Аккуратная интеграция:**
1. `ml_models/sample_uniqueness.py`: из горизонта построить span каждой метки `[t0, t1]`; `concurrency[t]` = число активных меток на баре `t`; `avgUniqueness(label) = mean(1/concurrency[t])` по её span.
2. В `train_models.py` (~826) домножить `sample_weights_final *= avgUniqueness` (нормировать к mean=1). В `meta_labeler.fit` — то же для secondary.
3. (Опц.) sequential bootstrap для bagging-моделей.
4. Флаг `ENABLE_UNIQUENESS_WEIGHTS` для A/B.
**Проверка на реальных тестах:** WF A/B (флаг on/off) на BTC/ETH/SOL → сравнить OOS F1/precision, **Brier/calibration error** (главное), CSCV PBO, Deflated Sharpe; затем paper champion-challenger (D-инструменты валидируются как и фичи, см. общую методологию ниже). Включаем в live только если калибровка/OOS не хуже, а лучше.
**Риск:** это правка ОБУЧЕНИЯ, не безопасная новая фича → внедрять за флагом, держать старый путь как fallback.

#### D2. Deflated Sharpe Ratio (DSR) — ✅ ВКЛЮЧАЕМ (дёшево) — Фаза 1.3/3.6 (gate) + 3.7
**Почему профит:** есть CSCV/PBO, но DSR нет. DSR корректирует Sharpe на число испытаний + skew/kurtosis. bulk-tune = сотни Optuna trials → классический selection bias; DSR отсекает «лучший trial = удача».
**Интеграция:** функция в `walk_forward`/`ValidationGate` (вход — OOS-returns фолдов + число trials N из Optuna study). Поле в `WalkForwardResult` + мягкий критерий в gate (DSR>0 при N).
**Проверка:** применять к результатам bulk-tune — studies с высоким PBO / низким DSR не промоутить в champion.

#### D3. Conformal prediction — ✅ ВКЛЮЧАЕМ за флагом (приоритет умеренный) — Фаза 3.4 → 4.3
**Почему профит:** сейчас точечная калибровка (temperature/isotonic). Conformal (split/Mondrian) даёт интервалы/множества с гарантией покрытия → честная неопределённость в Kelly (шире интервал = меньше ставка).
**Интеграция:** тонкий слой поверх калиброванных proba; nonconformity на purged calibration hold-out (уже выделен в 3-level split). `ENABLE_CONFORMAL`. На старте — только логировать ширину/coverage; в sizing включать ПОСЛЕ paper-валидации.
**Проверка:** OOS coverage = заявленному (напр. 90%); paper A/B sizing с/без → Sharpe/Calmar/maxDD.

#### D4. Дополнительная методология — ✅ ВКЛЮЧАЕМ — Фаза 3.5.1/3.7/3.5
- ✅ **MDA / clustered feature importance под purged CV** — сейчас только corr/variance/collinearity фильтры. MDA нужен прямо для **верификации новых фич** (доказать вклад, а не коллинеарность) → встроить в Фазу 3.7 + 3.5.1. Дёшево и полезно.
- ✅ **Trend-scanning labels** (AFML) — берём как флаг-эксперимент: альтернативный генератор primary-меток. A/B vs fixed-horizon на BTC/ETH/SOL; в live только если OOS строго лучше. Фаза 3.5, за флагом `ENABLE_TREND_SCAN_LABELS`.

*(CPCV и quantile/distributional голова — вынесены в раздел «❌ Неподходящие» ниже с причинами.)*

---

### Группа E — риск / исполнение (фазы 4–6)

#### E1. Volatility-targeting sizing (размер ~ 1/прогноз-vol) — ✅ ВКЛЮЧАЕМ — Фаза 4.3
**Почему профит:** сейчас фикс `POSITION_SIZE_PCT=0.08` + Kelly по p + leverage-by-strength; нет масштабирования по прогнозной волатильности. Vol-targeting стабилизирует риск на сделку → выше risk-adjusted (Sharpe/Calmar), ниже maxDD (сильная доказательная база).
**Интеграция:** прогноз vol (HAR-RV из realized-компонент B1 или лёгкий GARCH — он же полезен как фича); `size_mult = clip(target_vol/forecast_vol, lo, hi)` домножается на Kelly-fraction в `position_sizing.py`.
**Проверка:** backtest/paper A/B vs baseline — realized vol позиций ближе к target, Sharpe/Calmar выше, maxDD ниже.

#### E2. CVaR/CDaR drawdown-control sizing — ✅ ВКЛЮЧАЕМ (умеренный) — Фаза 4.4 (+4.1)
**Почему профит:** portfolio-tail ограничение на размер; отличается от линейного DD-throttle (уже в Kelly) и от HRP. Контроль хвоста просадки при нескольких позициях. Ref: open-source `oronimbus/drawdown-control`.
**Интеграция:** поверх HRP+copula (4.4) — ограничение суммарного риска по CVaR/CDaR-таргету.
**Проверка:** paper/backtest — фактический maxDD/CDaR ≤ таргет, Calmar выше baseline.

#### E4. Markout / adverse-selection кривая (maker-vs-taker) — ✅ ВКЛЮЧАЕМ (ВАЖНО на VIP 0) — Фаза 5.1 (TCA)
**Почему профит:** `markout = (mid через t сек после fill − fill_price)` со знаком стороны; отрицательный = adverse selection (нас выбирают информированные). Прямо влияет на fee-экономику (round-trip 0.075% taker vs maker rebate) — на VIP 0 это крупный скрытый левередж.
**Интеграция:** в TCA-аналайзер (5.1) считать markout по горизонтам 5s/30s/60s из execution-данных; правило: maker-first если ожидаемый markout-cost < экономии на комиссии, иначе taker.
**Проверка:** paper — realized cost (slippage+fee+markout) maker-first vs taker-only; A/B.

*(E3 Almgren–Chriss вынесен в раздел «❌ Неподходящие» ниже.)*

---

### ❌ Неподходящие / отклонённые из этого дополнения (больше НЕ предлагать)

Принцип владельца: пункт либо **берём**, либо **выписываем сюда с причиной** — как funding-farming и Transfer Entropy. Никакого промежуточного «отложено». Возврат — только при явном изменении условий из колонки «условие пересмотра».

| Пункт | Причина отклонения | Условие пересмотра |
| ----- | ------------------ | ------------------ |
| **A2. Binance top-trader Long/Short ratio** | Регион-блок Binance data API (эндпоинты не отдаются по региону владельца). | Смена региона/прокси-политики — не делаем. |
| **Deribit options-OI / max-pain как отдельный коллектор** | Пересекается со skew (A4), маржинальная ценность поверх неё. | — |
| **Yang–Zhang volatility** | В 24/7 крипте нет overnight gap → open-jump член почти не добавляет; GK/RS строго лучше (берём их в B1). | — |
| **CPCV (Combinatorial Purged CV)** | purged-WF + CSCV/PBO + новый Deflated Sharpe (D2) уже закрывают overfit-диагностику; CPCV комбинаторно тяжелее, выигрыш маржинальный на объёме данных BTC/ETH/SOL. | Кратный рост истории и вычислительного бюджета. |
| **Quantile / distributional голова прогноза** | Conformal (D3) + vol-targeting (E1) уже дают неопределённость для sizing дешевле; полноценная распределённая голова — крупная правка модельного стека с меньшим ROI. | — |
| **E3. Almgren–Chriss optimal execution** | При малом размере (VIP 0, текущий капитал) market impact мал → ROI низкий. | Рост размера ордеров до значимого market impact. |

*(Отклонённые ВНЕ этого дополнения и остающиеся отклонёнными: Transfer Entropy cross-asset, платные источники, funding farming/carry, 24/7 сервер.)*

### ❌ Отклонено позже (после Feature Freeze 2026.06.17)

| Пункт | Причина отклонения | Условие пересмотра |
| ----- | ------------------ | ------------------ |
| **TimesFM (google-research) — TS foundation-модель как модель или фича** *(оценено 19.06.2026: web-research + adversarial-разбор)* | **(1) Не дубль, но другая природа** — univariate **zero-shot point/quantile ФОРЕКАСТЕР** будущих значений ряда, а наш стек — 3-классовые triple-barrier **КЛАССИФИКАТОРЫ** на 410 кросс-модальных фичах (TimesFM их нативно не ест; XReg-ковариаты — это «известное будущее», не наши фичи). **(2) Эмпирика 2025-26 (мультиисточник)** — zero-shot TSFM на финансах/крипте проигрывают **CatBoost/LightGBM И AR(1)**; у TimesFM-500M directional accuracy **<50%**, R²≈−2.8%; по крипте/валютам «significantly underperforming AR1» ⇒ как фича направления его IC≈0/отрицателен (добавил бы худшую версию того, что уже есть). **(3)** Единственная ниша с потенциалом (прогноз волатильности, и то с файнтюном) уже покрыта дешевле: range-vol GK/RS/Parkinson, ATR, wavelet, OU, DVOL/VRP, план HAR-RV/GARCH под E1. **(4) Стоимость >> выгода:** тяжёлая зависимость + VRAM/латентность (делит бюджет с LSTM/FinBERT), **ломает Feature Freeze**, нужен LoRA-файнтюн ради любой пользы; quantile-фича пересекает уже отклонённую «quantile/distributional голову»; приоритет плана — execution/risk (70-80% альфы), не больше форекастеров. | (а) Если когда-нибудь берём foundation-TS — предпочесть **финансо-специфичные** (Kronos / FinCast / vol-FM), НЕ generic TimesFM. (б) Перед любой интеграцией — дешёвый офлайн **pre-screen**: IC/DA zero-shot прогноза (return / gap / quantile-spread) к forward-returns и triple-barrier меткам на BTC/ETH/SOL walk-forward (look-ahead-safe) + коллинеарность с momentum/MTF/OU; интегрировать ТОЛЬКО при IC заметно >0 и ортогональности (литература предсказывает провал порога). |

---

### Общая методология верификации — «инструмент даёт профит, а не тянет вниз»

> Применяется к **любым** новым фичам/инструментам (не только из этого дополнения). Принцип: **ни одна добавка не идёт в live без прохождения уровней 1–3.**

**Уровень 1 — PRE-FREEZE, feature-level (дёшево, до bulk-tune):**
- Ablation через `ENABLE_*`-флаг: WF с/без блока на BTC/ETH/SOL.
- **IC** фичи к forward-returns (30d) + знак стабилен.
- **MDA / clustered importance** под purged CV (D4a) — вклад, а не коллинеарность.
- **PSI**-стабильность фичи во времени; коллинеарность к существующим (drop при corr>0.90 — уже есть порог).

**Уровень 2 — BACKTEST / Walk-Forward:**
- A/B (с/без) → OOS F1/precision/Sharpe/PF/maxDD.
- **CSCV PBO** + **Deflated Sharpe** (D2). Высокий PBO / низкий DSR → не промоутить.

**Уровень 3 — PAPER (Фаза 6.0):**
- Champion-challenger shadow A/B; divergence paper-vs-backtest < 20%.
- Ablation в paper (вариант с фичей vs без) на одинаковом окне.

**Уровень 4 — LIVE:**
- Champion-challenger постепенно (shadow → частичный → полный).
- Мониторинг **IC-decay / PSI / PELT** (Фаза 3.7) + kill-switch при деградации.

**Для риск/исполнения (D1/E1/E2/E4) — отдельные метрики, всегда A/B vs baseline:**
- realized slippage / **markout**, Sharpe / **Calmar**, maxDD / **CDaR**, fee-ratio, realized-vol-vs-target.

**Связь с «One Tuning Run, Many Retrains»:** новые фичи входят в ЕДИНЫЙ bulk-tune (с default params до freeze). Уровень 1 — частично ДО freeze (IC/ablation на default-моделях), полная атрибуция (SHAP/MDA/IC) — на финальных tuned-моделях в Фазе 3.7. Это не нарушает правило одного перебора.

---

## [Дополнение 17.06.2026] Подготовка к Фазе 3.6: bulk-tune readiness + scope (Вариант А)

Сессия 17.06.2026: коллекторы Группы A/B/C запущены и копят (проверено live: A1 OFI пишет best-size, Coinbase 18 пар, Deribit BTC/ETH, miner backfill 1095д). Затем — полная проверка готовности к перебору гиперов (adversarial-аудит bulk-tune пути) + scope-доработка.

### 🐞 Найдено и исправлено (иначе перебор был бы фикцией)

1. **`bulk_tune_all` упал бы на 1-м trial** — `param_grids[model_type]` в objective ожидал полный словарь, а `bulk_tune_all` передавал грид ОДНОЙ модели (`get_param_grid(model_type)`) → KeyError. Никогда не всплывало, т.к. перебор ни разу не запускался. Фикс: нормализация `grid_for_model` в `get_best_params` (поддержка обоих форматов).
2. **Устаревший кэш best_params (апрель) делал перебор no-op'ом** — `get_best_params` при `force_retune=False` возвращает кэш-JSON ДО создания Optuna-студии. JSON'ы были от 04.04 (до freeze 410-фич), `optuna_studies.db` не существовал → все studies брали кэш и выходили за секунды, тюнингуя НИЧЕГО. Фикс: добавлен флаг `bulk_tune_all --force-retune` (обходит кэш; SQLite-студия всё равно резюмируется). Для перебора на новом freeze запускать С этим флагом ИЛИ заархивировать старые JSON.
3. **`data_exports/*.csv` были от 18.05, 122 колонки, БЕЗ новых фич** — тюнер читает CSV с диска, не живую БД. Пересозданы (`save_csv_files_by_currency`) → **308 колонок**, все новые блоки на месте. ПОБОЧНО вскрылся латентный баг: `build_unified_dataframe` падал на wash-volume `merge_asof` (`left keys must be sorted`) — сортировка по `["series","date"]` ломает глобальную монотонность ключа `date`; всплыло когда наполнилась `CoinGeckoAdjustedVolume`. Фикс: сортировка по `date` (mergesort), как в `_merge_per_series_asof`.
4. **DVOL backfill брал лишь 42 дня** (hourly, без пагинации) → переписан на daily + `continuation` → **3 года** BTC/ETH. Self-healing на каждом старте коллектора.
5. **Deflated Sharpe Ratio (D2)** — `ml_models/deflated_sharpe.py` (PSR/DSR/expected_max_sharpe) + 12 тестов. Готов к врезке в ValidationGate/bulk_tuner.

### 🎯 Scope-доработка (Вариант А — владелец одобрил 17.06.2026)

Проблема: `bulk_tune_all` тюнил только **xgb/lgb/catboost** (гриды только для них); LSTM/LogReg/Meta-secondary/Stacking-meta в Optuna-путь не подключены. Решение:
- ✅ **LogReg** — добавлен в `param_grids` (C log + penalty) + ветка в `tree_models.train_model_on_fold` (Pipeline StandardScaler+LogReg, saga) + routing в objective. Тесты `tests/test_logreg_tuning.py` (4, вкл. end-to-end smoke get_best_params).
- ✅ **LSTM** — `param_grids["lstm"]` (hidden/layers/dropout/lr/heads/seq_len) + sequence-track в objective (`_lstm_fold_loss`: scale → `LSTMClassifier.make_sequences` → fit `LSTM_TUNE_EPOCHS=25` → log_loss; `_expand_proba_to_3` на случай неполных классов). Тесты `tests/test_lstm_tuning.py` (5, вкл. CPU-smoke). Запускать с малым `--trials` (GPU-дорого).
- ⏸️ **Meta-secondary** — ОТЛОЖЕН до Фазы 6.0 ОБОСНОВАННО: `MetaLabeler` (`meta_labeler.py`) ещё НЕ интегрирован в `train_all_models` (мета-датасет на triple-barrier не строится при обучении; врезка — Фаза 6.0). Тюнить нечего, пока мета-модель не в pipeline. Его LGBM-дефолты (200/depth4/lr0.05/balanced) разумны; точечный shallow-тюн — вместе с интеграцией в 6.0.
- ✅ **Stacking-meta / LogReg-meta** — не цель bulk-tune: meta-learner стэкинга авто-выбирается `advanced_stacking.select_best_meta_model` (purged CV). Документируем как есть.

Итог scope: `bulk_tune_all --models xgb,lgb,catboost,logreg,lstm --horizons 4h,24h,7d` = **5 моделей × 3 горизонта × 3 пары = 45 studies** (dry-run подтверждён). Полный pytest **807 зелёный**.

### 🚦 Готовность к 3.6 и КОГДА запускать

GATE1 audit `--strict` OK (128 mandatory) · GATE2 freeze **2026.06.17** (410 фич, snapshot пересоздан) · CSV свежие (308 кол.) · pre-gates enforced в `bulk_tune_all` · UTF-8 + SQLite-resume на месте.

**Данных достаточно:** warm-up — ДА сейчас (OHLCV ~54k баров/пара с 2020; DVOL/miner бэкфилл 3г). Полный перебор ЗА КАЧЕСТВОМ новых live-фич — НЕТ сегодня: ~18 новых колонок готовы (OHLC-based + бэкфилл), но **~20 live-only** (cb_premium/skew/OI/ofi_best/mempool) начали копиться 17.06 → пока константный шум.

**КОГДА полный перебор:** **~30 дней после старта коллекторов → цель ~17 июля** (минимум 14д ~1 июля, идеал 45д ~1 авг). Сбор идёт сам — ждать выгоднее, чем печь ~20 инертных колонок в кэш и потом перетюнивать.

### 📋 Команды (из корня `crypto_project`)

```
# ПРОГРЕВ сейчас (валидация пайплайна, 50 trials):
manage.py bulk_tune_all --warmup --force-retune
# ПОЛНЫЙ перебор (~17 июля): сначала освежить CSV, потом
manage.py prepare_data                 # пересоздаёт CSV из живой БД
manage.py audit_feature_coverage --strict     # GATE1 (должен быть OK)
manage.py bulk_tune_all --force-retune --models xgb,lgb,catboost,logreg,lstm --horizons 4h,24h,7d
# РЕЗЮМ после выключения ПК: та же команда из той же папки (Optuna докрутит остаток).
#   НЕ бампать FEATURE_FREEZE_VERSION посреди перебора.
# ПЕРЕД стартом разово: остановить лаунчер → переименовать logs/crypto_analysis.log (10МБ, лочится) → запустить лаунчер.
```
NB по `prepare_data`: запускать как management-команду (multiprocessing-safe), НЕ через stdin-heredoc (Windows spawn падает на `<stdin>`).