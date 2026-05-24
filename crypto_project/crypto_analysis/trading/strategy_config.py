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
    "24h": 36,
}

HORIZONS = ["24h"]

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
