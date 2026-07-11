"""
Единый источник истины для констант торговых стратегий.

Все параметры, разделяемые между backtest / live_monitor / make_predictions,
определяются здесь и импортируются из этого модуля.
Модуль-специфичные параметры (например, INITIAL_BALANCE_USD для бэктеста)
остаются в соответствующих файлах.
"""
from __future__ import annotations

import os

# =====================================================================
# Комиссии Bybit (VIP 0, актуальные на 2026)
# Источник: https://www.bybit.com/en/help-center/article/Trading-Fee-Structure
# =====================================================================

# --- Futures (Perpetual) ---
MAKER_FEE = 0.0002        # 0.02%  — лимитные ордера
TAKER_FEE = 0.00055       # 0.055% — рыночные ордера

# --- Spot (для grid trading) ---
SPOT_MAKER_FEE = 0.0010   # 0.10%
SPOT_TAKER_FEE = 0.0010   # 0.10%
GRID_FEE_PER_FILL = SPOT_MAKER_FEE * 2  # buy + sell round trip

DEFAULT_SLIPPAGE = 0.0002  # 0.02% расчётное проскальзывание (fallback — см. Фазу 1.5)

# =====================================================================
# Включение / отключение стратегий (live)
# Бэктест всегда прогоняет обе стратегии.
# Переменные окружения: SIGNAL_ENABLED_LIVE, GRID_ENABLED_LIVE
#   — "1"/"true"/"yes"/"on" или "0"/"false"/"no"/"off"
# =====================================================================


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


SIGNAL_ENABLED_LIVE = _env_bool("SIGNAL_ENABLED_LIVE", False)   # сигнальная стратегия (ML-driven futures)
GRID_ENABLED_LIVE = _env_bool("GRID_ENABLED_LIVE", True)        # grid trading (spot)

# Многослойный circuit breaker (Фаза 4.1). Пороги — в trading/circuit_breaker.py.
# OFF до paper trading (6.0): пороги/маппинг действий не валидированы на live.
ENABLE_CIRCUIT_BREAKER = _env_bool("ENABLE_CIRCUIT_BREAKER", False)

# ATR Chandelier trailing (Фаза 4.2) — альтернатива profit-lock trailing_sl.
# Константы (k по режиму, активация) — в trading/chandelier_trailing.py. OFF до paper (6.0).
ENABLE_CHANDELIER_TRAILING = _env_bool("ENABLE_CHANDELIER_TRAILING", False)

# Mental stops (Фаза 4.2b) — SL держит бот, не биржа (jitter/structure/liq-avoid
# в trading/intelligent_stops.py считают ЦЕНУ; этот флаг — режим исполнения). OFF до paper (6.0).
ENABLE_MENTAL_STOPS = _env_bool("ENABLE_MENTAL_STOPS", False)

# Adaptive Kelly sizing (Фаза 4.3) — vol-targeting + conf/DD/corr scaling поверх
# фракционного Kelly. Константы — в trading/position_sizing.py. OFF до paper (6.0).
ENABLE_ADAPTIVE_KELLY = _env_bool("ENABLE_ADAPTIVE_KELLY", False)

# HRP portfolio allocation (Фаза 4.4) — веса по коррелированным парам (López de
# Prado). trading/hrp_allocation.py. OFF до paper (6.0; multi-pair портфель).
ENABLE_HRP_ALLOCATION = _env_bool("ENABLE_HRP_ALLOCATION", False)

# Tail-aware sizing (Фаза 4.4) — copula λ_L (lower-tail dependence) → снижение
# размера при совместном крахе. trading/tail_dependence.py. OFF до paper (6.0).
ENABLE_TAIL_AWARE_SIZING = _env_bool("ENABLE_TAIL_AWARE_SIZING", False)

# CVaR/CDaR drawdown-control sizing (Фаза 4.4, E2) — portfolio-tail лимит на
# размер. Константы/таргеты — в trading/drawdown_control.py. OFF до paper (6.0).
ENABLE_DRAWDOWN_CONTROL = _env_bool("ENABLE_DRAWDOWN_CONTROL", False)

# Correlation-regime + BTC-hedge (Фаза 4.4) — в crash corr→1.0, авто BTC-хедж в
# risk-off. Пороги — в trading/correlation_regime.py. OFF до paper (6.0).
ENABLE_CORR_REGIME_HEDGE = _env_bool("ENABLE_CORR_REGIME_HEDGE", False)

# RL exit policy (Фаза 4.5) — обученная PPO-политика выхода поверх Chandelier
# safety-net. trading/exit_policy.py (scaffold+эвристика; PPO-обучение → 6.0+). OFF.
ENABLE_RL_EXIT = _env_bool("ENABLE_RL_EXIT", False)

# Smart execution (Фаза 5.1) — VPIN-toxicity гейт + post-trade TCA/markout (E4) +
# решение maker-vs-taker. trading/vpin.py + trading/execution_tca.py (чистые ядра).
# Live post-only роутинг / TWAP / fetcher execution-list / врезка в live_monitor
# и weekly-калибровка slippage — Фаза 6.0. OFF.
ENABLE_SMART_EXECUTION = _env_bool("ENABLE_SMART_EXECUTION", False)

# Adversarial detection (Фаза 5.2) — spoof-детектор (поверх WallEvent) + pump-dump
# фильтр. trading/spoof_detector.py + trading/pump_dump_filter.py (чистые ядра).
# Врезка в live_monitor (skip-сигнал при spoof-давлении / pump-dump) и Telegram
# kill-switch (расширение _watchdog.py) — Фаза 6.0. OFF.
ENABLE_ADVERSARIAL_DETECTION = _env_bool("ENABLE_ADVERSARIAL_DETECTION", False)

# =====================================================================
# Отсев нестационарных фич из модельного входа (перед bulk-tune / обучением).
# Adversarial validation дал AUC=1.0 — монотонные УРОВНИ (эмиссия стейблов,
# сложность/хешрейт, кумулятивные OBV/CVD, уровень цены/OI, сырая дата/час)
# позволяют модели запоминать эпоху. Дроп применяется к X ПОСЛЕ engineer_features
# (freeze/audit не затрагивает). Список — ml_models/nonstationary_features.py.
# =0 → вернуть старое поведение (для A/B). См. check_adversarial_validation.
# =====================================================================
ENABLE_DROP_NONSTATIONARY = _env_bool("ENABLE_DROP_NONSTATIONARY", True)

# =====================================================================
# Экономический ValidationGate (промоут champion по деньгам, не только F1).
# F1/precision ≠ PnL. При включённом гейте ValidationGate дополнительно
# требует Deflated Sharpe / Profit Factor >= порога (проверка срабатывает,
# только если метрики есть в wf_metrics; их поставляет врезка OOS-returns).
# По умолчанию ON: без денежного порога auto_retrain задеплоил бы money-loser
# (PF<1). Пока нет реального after-cost эджа, гейт корректно отклоняет всех
# кандидатов и держит текущий champion (rollback) — это желаемая защита.
# =====================================================================
ENABLE_ECONOMIC_GATE = _env_bool("ENABLE_ECONOMIC_GATE", True)
ECONOMIC_GATE_MIN_DSR = float(os.getenv("ECONOMIC_GATE_MIN_DSR", "0.90"))
ECONOMIC_GATE_MIN_PROFIT_FACTOR = float(os.getenv("ECONOMIC_GATE_MIN_PROFIT_FACTOR", "1.0"))

# =====================================================================
# Realistic Slippage Model (Фаза 1.5)
# Если REALISTIC_SLIPPAGE_ENABLED=1 — backtest и live_monitor используют
# RealisticSlippageModel из trading/slippage_model.py (Talos TMI:
# spread + sqrt-impact + time risk + session multiplier).
# Отсутствие входов (spread/depth/ATR) автоматически падает во fallback
# на DEFAULT_SLIPPAGE, поэтому бэктест остаётся backward-compatible.
# SLIPPAGE_CALIBRATION_PATH — путь к JSON-калибровке (см. Фазу 5.1 TCA).
# =====================================================================
REALISTIC_SLIPPAGE_ENABLED = _env_bool("REALISTIC_SLIPPAGE_ENABLED", False)
SLIPPAGE_CALIBRATION_PATH = os.getenv("SLIPPAGE_CALIBRATION_PATH", "").strip()

# =====================================================================
# Realistic P&L toolkit (Фаза 1.5)
# Если BACKTEST_FUNDING_COST_ENABLED=1 — бэктест вычитает интегрированный
# funding cost из P&L (см. trading/execution_cost.compute_realistic_pnl).
# =====================================================================
BACKTEST_FUNDING_COST_ENABLED = _env_bool("BACKTEST_FUNDING_COST_ENABLED", False)

# =====================================================================
# Fractional Differentiation (Фаза 3.0)
# =====================================================================
# FFD (Fixed-Width Window Fractional Differentiation, AFML Ch. 5)
# применяется к non-stationary колонкам перед обучением, чтобы сохранить
# long-term memory и одновременно пройти ADF-тест на стационарность.
#
# ENABLE_FRACTIONAL_DIFF=0 → no-op (полный backward-compat с моделями,
# обученными до Фазы 3.0).
#
# FRACDIFF_ORDERS_PATH — путь к JSON с per-(series, feature) оптимальными
# d. Заполняется отдельным fit-шагом (Фаза 3.6 bulk-tune). При отсутствии
# файла или записи используется FRACDIFF_DEFAULT_D.
#
# Применяется chunk-aware: окна не пересекают границы chunk_id (важно для
# non-24/7 окружения, см. preprocess/dataset_stitching.py).
# =====================================================================
ENABLE_FRACTIONAL_DIFF = _env_bool("ENABLE_FRACTIONAL_DIFF", True)
FRACDIFF_ORDERS_PATH = os.getenv(
    "FRACDIFF_ORDERS_PATH", "hyperparams/fracdiff_orders.json",
).strip()
try:
    FRACDIFF_DEFAULT_D = float(os.getenv("FRACDIFF_DEFAULT_D", "0.4"))
except (TypeError, ValueError):
    FRACDIFF_DEFAULT_D = 0.4

# =====================================================================
# Mathematical-analysis feature blocks (Фазы 3.5.2 / 3.5.3 / 3.5.4)
# =====================================================================
# Все три блока строятся от OHLC(V), look-ahead-safe (только trailing-окно)
# и chunk-aware (не пересекают границы chunk_id). Флаг =0 → no-op блока
# (backward-compat с моделями до соответствующей фазы).
#
# * ENABLE_WAVELET_FEATURES  (3.5.2) — causal wavelet multi-resolution
#   (energy тренд/шум, вейвлет-энтропия, отклонение от денойза). Требует
#   PyWavelets; при отсутствии библиотеки блок делает no-op с warning.
# * ENABLE_SIGNATURE_FEATURES (3.5.3) — depth-2 path signatures (площадь
#   Леви, кривизна, lead-lag цена↔объём). Чистый numpy.
# * ENABLE_OU_FEATURES (3.5.4) — Ornstein-Uhlenbeck mean-reversion:
#   φ / θ / half_life / MR z-score / trending-флаг. Rolling AR(1).
# =====================================================================
ENABLE_WAVELET_FEATURES = _env_bool("ENABLE_WAVELET_FEATURES", True)
ENABLE_SIGNATURE_FEATURES = _env_bool("ENABLE_SIGNATURE_FEATURES", True)
ENABLE_OU_FEATURES = _env_bool("ENABLE_OU_FEATURES", True)

# =====================================================================
# Range-based volatility (Фаза 3.5.5, дополнение 16.06.2026 — Группа B1)
# =====================================================================
# Garman-Klass / Rogers-Satchell / Parkinson из полного бара O/H/L/C —
# в ~5-7× эффективнее close-to-close std. Look-ahead-safe + chunk-aware.
# ENABLE_RANGE_VOL_FEATURES=0 → no-op (backward-compat).
# =====================================================================
ENABLE_RANGE_VOL_FEATURES = _env_bool("ENABLE_RANGE_VOL_FEATURES", True)

# =====================================================================
# Complexity features (Фаза 3.5.6, дополнение 16.06.2026 — Группа B4)
# =====================================================================
# Hurst (R/S) / fractal dimension / permutation & sample entropy из OHLC.
# Hurst = долгая память (ортогонально OU = скорость возврата). Энтропия
# доходностей = предсказуемость ряда. Look-ahead-safe + chunk-aware.
# ENABLE_COMPLEXITY_FEATURES=0 → no-op.
# =====================================================================
ENABLE_COMPLEXITY_FEATURES = _env_bool("ENABLE_COMPLEXITY_FEATURES", True)

# =====================================================================
# On-chain valuation: SSR + NVT (Фаза 2.1e расширение, 16.06.2026 — Группа B3)
# =====================================================================
# SSR = BTC mcap / stablecoin supply (cross-asset + DefiLlama); NVT = mcap /
# transfer value (CoinMetrics, no-op если TxTfrValAdjUSD пуст на free-tier).
# Из уже собираемых данных, chunk-aware. ENABLE_ONCHAIN_VALUATION_FEATURES=0 → no-op.
# =====================================================================
ENABLE_ONCHAIN_VALUATION_FEATURES = _env_bool(
    "ENABLE_ONCHAIN_VALUATION_FEATURES", True,
)

# =====================================================================
# Coinbase Premium (Группа A3, 16.06.2026) — прокси спроса институционалов США
# =====================================================================
# Derivative-фичи поверх cb_premium_bps (get_coinbase_premium_df → unified).
# Данные НЕ бэкфиллятся — коллектор collect_coinbase_premium копит с запуска.
# ENABLE_COINBASE_PREMIUM_FEATURES=0 → no-op.
# =====================================================================
ENABLE_COINBASE_PREMIUM_FEATURES = _env_bool(
    "ENABLE_COINBASE_PREMIUM_FEATURES", True,
)

# =====================================================================
# Deribit options-implied (Группа A4/C2, 16.06.2026) — DVOL/skew/VRP, BTC/ETH
# =====================================================================
# VRP = DVOL (implied, forward) − realized vol. Источники dvol/skew_25d/
# put_call_oi_ratio (get_deribit_options_df → unified). DVOL бэкфиллится,
# skew/OI — live-only. ENABLE_DERIBIT_OPTIONS_FEATURES=0 → no-op.
# =====================================================================
ENABLE_DERIBIT_OPTIONS_FEATURES = _env_bool(
    "ENABLE_DERIBIT_OPTIONS_FEATURES", True,
)

# =====================================================================
# Order Flow Imbalance (Группа A1, 16.06.2026) — Cont–Kukanov
# =====================================================================
# Depth-OFI из ob_total_*_depth (сразу) + best-level Cont OFI из новых
# best-size полей OrderbookSnapshot (после накопления, L2 не бэкфиллится).
# ENABLE_OFI_FEATURES=0 → no-op.
# =====================================================================
ENABLE_OFI_FEATURES = _env_bool("ENABLE_OFI_FEATURES", True)

# =====================================================================
# Bitcoin miner/network (Группа C1, 16.06.2026) — Hash Ribbons / mempool
# =====================================================================
# Из miner_* (get_miner_df → unified, BTC-макро). hashrate/difficulty
# бэкфиллятся, mempool/fees live-only. ENABLE_MINER_FEATURES=0 → no-op.
# =====================================================================
ENABLE_MINER_FEATURES = _env_bool("ENABLE_MINER_FEATURES", True)

# =====================================================================
# Perp basis / funding term structure (Группа B2, 16.06.2026)
# =====================================================================
# basis_annualized / funding_dispersion / spreads из FundingRatePrecise
# (Bybit/Binance/OKX). Из уже собираемых данных. ENABLE_PERP_BASIS_FEATURES=0
# → no-op.
# =====================================================================
ENABLE_PERP_BASIS_FEATURES = _env_bool("ENABLE_PERP_BASIS_FEATURES", True)

# =====================================================================
# Alternative Bar Sampling (Фаза 3.0)
# =====================================================================
# Включает walk-forward A/B harness для time-bars vs dollar-bars vs
# time-bars+fracdiff (см. management/commands/compare_bar_sampling.py).
# Сам live-pipeline по умолчанию остаётся на time-bars; alt-bars
# становятся production-ветвью только после положительного A/B
# результата на BTC/ETH/SOL.
# =====================================================================
ENABLE_ALT_BARS_COMPARE = _env_bool("ENABLE_ALT_BARS_COMPARE", False)

# --- Funding (Perpetual) ---
FUNDING_RATE_DEFAULT = 0.0001
FUNDING_INTERVAL_HOURS = 8

# =====================================================================
# Funding Cycle Alignment — AVOIDANCE-only (Фаза 2.3)
# =====================================================================
# Правило: если ML-сигнал пришёл в окне -FUNDING_AVOIDANCE_WINDOW_MIN
# минут до ближайшего 8h cutoff (00:00 / 08:00 / 16:00 UTC) И funding
# на нашей стороне невыгодный (LONG при positive funding / SHORT при
# negative) — откладываем вход до +FUNDING_AVOIDANCE_RESUME_DELAY_MIN
# минут после cutoff. Это avoidance, не carry-trade.
#
# Источник истины: trading/funding_timer.py::FundingCycleManager.
# =====================================================================
FUNDING_AVOIDANCE_WINDOW_MIN = 15   # окно проверки funding sign перед cutoff
FUNDING_AVOIDANCE_RESUME_DELAY_MIN = 1  # сдвиг входа после cutoff

# =====================================================================
# Funding Farming Lockout — НАВСЕГДА на VIP 0 (Фаза 2.3)
# =====================================================================
# При Bybit VIP 0 round-trip 0.075%+ делает любой "сбор" funding
# заведомо отрицательным (см. блок в плане Фаза 2.3). Любая функция
# с префиксом 'capture_funding' / 'farm_funding' / 'collect_funding'
# ЗАПРЕЩЕНА в коде trading/*. Проверяется тестом
# tests/test_no_funding_farming.py.
#
# Разблокировать ТОЛЬКО при VIP 3+ (≥$10M 30d volume) или native
# maker-rebate, и только через ручной bump флага + git blame.
# =====================================================================
FUNDING_FARMING_ENABLED = False
FUNDING_FARMING_MIN_VIP_TIER = 3

# =====================================================================
# Funding Carry Boost — выключен на VIP 0 (Фаза 2.2 / 2.3)
# =====================================================================
# Контролирует поведение `funding_adjuster.funding_confidence_modifier`:
#   * False (default, VIP 0-safe): только penalty crowded-стороне
#     (longs crowded → confidence LONG × 0.85). Противоположная
#     сторона множитель НЕ получает (× 1.0). Это убирает скрытый
#     funding-farming bias — boost SHORT при positive funding на VIP 0
#     фактически толкает в минусовый carry-trade.
#   * True (VIP 3+ или native maker rebate): symmetric boost
#     противоположной стороне × 1.10 (real carry edge + squeeze fuel).
# Включать одновременно с FUNDING_FARMING_ENABLED=True.
# =====================================================================
FUNDING_CARRY_BOOST_ENABLED = _env_bool("FUNDING_CARRY_BOOST_ENABLED", False)

# =====================================================================
# Размер позиции и портфельные ограничения
# =====================================================================
POSITION_SIZE_PCT = 0.08   # 8% баланса на ордер
MIN_ORDER_USD = 5.0        # минимальный notional Bybit

MAX_NEW_ENTRIES_PER_CYCLE = 2

try:
    MAX_SIDE_EXPOSURE_SHARE = float(
        os.getenv("MAX_SIDE_EXPOSURE_SHARE", "0.75")
    )
except Exception:
    MAX_SIDE_EXPOSURE_SHARE = 0.75
MAX_SIDE_EXPOSURE_SHARE = min(0.95, max(0.50, MAX_SIDE_EXPOSURE_SHARE))

# =====================================================================
# Lookback и удержание
# =====================================================================
DEFAULT_LOOKBACK = 48

MAX_HOLDING_PERIODS: dict[str, int] = {
    "4h": 12,     # ≤ 12 баров (1h) ≈ 48h — быстрый фидбек, меньше funding (Фаза 3.2)
    "24h": 36,
    "7d": 168,    # 7 × 24 — swing (Фаза 3.2)
}

# Полный набор горизонтов (Фаза 3.2 Multi-Horizon).
# Активируется флагом MULTI_HORIZON_ENABLED. По умолчанию система работает на
# одном 24h-горизонте (production-стабильность, минимальный blast radius).
# Bulk-tune (Фаза 3.6) включает все три горизонта одним прогоном.
ALL_HORIZONS = ["4h", "24h", "7d"]
MULTI_HORIZON_ENABLED = _env_bool("MULTI_HORIZON_ENABLED", False)
HORIZONS = list(ALL_HORIZONS) if MULTI_HORIZON_ENABLED else ["24h"]

# =====================================================================
# Фильтры сигналов
# =====================================================================
MIN_STRENGTH_FOR_LONG_24H: tuple[str, ...] = ("strong", "very_strong")
MIN_STRENGTH_FOR_SHORT_24H: tuple[str, ...] = ("strong", "very_strong")

MIN_CONFIDENCE_LONG_24H = 0.35
MIN_CONFIDENCE_SHORT_24H = 0.35

REGIME_CONF_MULT: dict[str, dict[str, float]] = {
    "LONG":  {"trending_up": 0.95, "trending_down": 1.08, "transition": 1.03},
    "SHORT": {"trending_up": 1.08, "trending_down": 0.95, "transition": 1.03},
}

# =====================================================================
# Ранг силы сигнала (для приоритизации кандидатов)
# =====================================================================
STRENGTH_RANK: dict[str, int] = {
    "weak": 1,
    "strong": 2,
    "very_strong": 3,
}

# =====================================================================
# Плечо по силе сигнала
# =====================================================================
LEVERAGE_BY_STRENGTH: dict[str, int] = {
    "weak": 1,
    "strong": 2,
    "very_strong": 2,
}

# =====================================================================
# Адаптивные SL/TP — множители ATR и границы безопасности
#
# Используются в бэктесте напрямую и как DEFAULT для adaptive_sl_tp.py.
# Логика: SL = ATR × sl_mult, TP = ATR × tp_mult, затем clamp в границы.
#
# Стратегия «широкий SL, узкий TP»: модель имеет слабый directional edge
# (~59% WR), поэтому широкий SL даёт сделке «дышать» (не выбивает на шуме),
# а узкий TP быстро фиксирует прибыль. R/R < 1, но компенсируется WR.
# =====================================================================
ADAPTIVE_SL_MULTIPLIERS: dict[str, float] = {
    "weak": 1.5,
    "strong": 2.5,
    "very_strong": 3.0,
}
ADAPTIVE_TP_MULTIPLIERS: dict[str, float] = {
    "weak": 1.0,
    "strong": 1.5,
    "very_strong": 2.0,
}

ADAPTIVE_SL_MIN = 0.005   # 0.5%
ADAPTIVE_SL_MAX = 0.05    # 5%
ADAPTIVE_TP_MIN = 0.003   # 0.3%
ADAPTIVE_TP_MAX = 0.08    # 8%

# =====================================================================
# Per-horizon SL/TP/trailing/strength/leverage (Фаза 3.2 Multi-Horizon)
#
# 4h  — tighter SL/TP, ранний trailing (быстрый фидбек, меньше exposure).
# 24h — текущие production-значения (backward-compat, byte-identical).
# 7d  — wider SL/TP, только very_strong, плечо 1x (funding + overnight risk).
# Резолверы ниже возвращают 24h-значения для неизвестных горизонтов.
# =====================================================================
ADAPTIVE_SL_MULTIPLIERS_BY_HORIZON: dict[str, dict[str, float]] = {
    "4h":  {"weak": 1.0, "strong": 1.5, "very_strong": 2.0},
    "24h": ADAPTIVE_SL_MULTIPLIERS,
    "7d":  {"weak": 4.0, "strong": 5.0, "very_strong": 6.0},
}
ADAPTIVE_TP_MULTIPLIERS_BY_HORIZON: dict[str, dict[str, float]] = {
    "4h":  {"weak": 0.8, "strong": 1.0, "very_strong": 1.5},
    "24h": ADAPTIVE_TP_MULTIPLIERS,
    "7d":  {"weak": 3.0, "strong": 4.0, "very_strong": 5.0},
}

TRAILING_ACTIVATION_BY_HORIZON: dict[str, float] = {
    "4h": 0.8,
    "24h": 1.0,   # = TRAILING_ACTIVATION (определяется ниже; литерал во избежание order-deps)
    "7d": 1.0,
}

MIN_STRENGTH_BY_HORIZON: dict[str, tuple[str, ...]] = {
    "4h":  ("strong", "very_strong"),
    "24h": ("strong", "very_strong"),
    "7d":  ("very_strong",),
}

MAX_LEVERAGE_BY_HORIZON: dict[str, int] = {
    "4h": 2,
    "24h": 2,
    "7d": 1,
}

_HORIZON_HOURS: dict[str, int] = {"1h": 1, "4h": 4, "24h": 24, "7d": 168}


def sl_multipliers_for(horizon: str) -> dict[str, float]:
    return ADAPTIVE_SL_MULTIPLIERS_BY_HORIZON.get(horizon, ADAPTIVE_SL_MULTIPLIERS)


def tp_multipliers_for(horizon: str) -> dict[str, float]:
    return ADAPTIVE_TP_MULTIPLIERS_BY_HORIZON.get(horizon, ADAPTIVE_TP_MULTIPLIERS)


def trailing_activation_for(horizon: str) -> float:
    return TRAILING_ACTIVATION_BY_HORIZON.get(horizon, 1.0)


def horizon_hours_for(horizon: str) -> int:
    return _HORIZON_HOURS.get(horizon, 24)


def min_strength_for(horizon: str) -> tuple[str, ...]:
    return MIN_STRENGTH_BY_HORIZON.get(horizon, ("strong", "very_strong"))


def max_leverage_for(horizon: str) -> int:
    return MAX_LEVERAGE_BY_HORIZON.get(horizon, 2)

# =====================================================================
# Trailing Stop
#
# Активируется когда цена прошла >= TRAILING_ACTIVATION × TP.
# Lock-уровень зависит от степени продвижения.
# =====================================================================
TRAILING_ACTIVATION = 1.0    # 100% TP
TRAILING_LOCK_RATIO = 0.50   # lock 50% профита при 100-149% TP
TRAILING_LOCK_150 = 0.60     # lock 60% при 150-199% TP
TRAILING_LOCK_200 = 0.70     # lock 70% при 200%+ TP

# =====================================================================
# Режим TP на бирже (live)
# =====================================================================
EXCHANGE_KEEP_TP_WITH_TRAILING = os.getenv(
    "EXCHANGE_KEEP_TP_WITH_TRAILING",
    os.getenv("EXCHANGE_HARD_TP_ENABLED", "1"),
).lower() in ("1", "true", "yes")

# =====================================================================
# Пути к данным
# =====================================================================
DATA_DIR = "data_exports"
MODEL_DIR = "models"
PREDICTIONS_DIR = "predictions"
