"""
Grid Trading — спотовый грид для боковика (HMM state 0).

Условие входа (синхрон с backtest.py):
  - HMM state == 0 (low-vol regime)
  - BB width >= GRID_MIN_RANGE_PCT (3%)

Механика:
  - Уровни сетки внутри Bollinger Bands, шаг = max(BB_step, ATR)
  - Лимитные buy-ордера ниже текущей цены
  - Когда buy заполняется — ставит sell на buy_price + step
  - Когда sell заполняется — фиксирует профит и снова ставит buy

Все ордера — лимитные на Bybit Spot (работают 24/7).
При появлении сигнала грид автоматически не закрывается.
"""

import json
import logging
from dataclasses import dataclass, asdict, replace
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

import pandas as pd

from crypto_analysis.trading.bybit_executor import (
    get_session,
    get_spot_instrument_info,
    check_balance,
    place_spot_limit_order,
    place_spot_market_order,
    cancel_all_spot_orders,
    cancel_spot_order,
    get_spot_open_orders,
    get_spot_order_detail,
    calc_order_qty,
    get_coin_balance,
    get_coin_available_balance,
)

from crypto_analysis.trading.strategy_config import (
    SPOT_MAKER_FEE,
    SPOT_TAKER_FEE,
    GRID_FEE_PER_FILL,
    DATA_DIR,
)

logger = logging.getLogger(__name__)

# =====================================================================
# Константы грида — единый источник истины для live и backtest
# =====================================================================
GRID_ORDER_SIZE_USD = 5.0       # размер ордера на уровень ($)
GRID_NUM_LEVELS = 10            # макс. кол-во уровней
GRID_MAX_OPEN_FILLS = 3         # макс. незакрытых buy-fills (контроль риска)
GRID_BB_WINDOW = 20             # окно Bollinger Bands
GRID_MIN_RANGE_PCT = 0.03       # мин. ширина BB для активации (3%)
GRID_ATR_WINDOW = 14            # окно ATR для мин. grid spacing
GRID_MIN_STEP_ATR_MULT = 1.0   # мин. step = ATR × множитель
GRID_STALE_HOURS = 24           # TTL bought-уровня: после этого — market sell и сброс
GRID_BUY_PENDING_STALE_HOURS = 48  # TTL неисполненного buy-ордера: после этого — отмена
GRID_RECENTER_BB_MULT = 2.0     # если цена ушла > 2× BB width — перестроить сетку
_GRID_DIR = Path(__file__).resolve().parent.parent.parent / DATA_DIR
GRID_POSITIONS_FILE = str(_GRID_DIR / "grid_positions.json")

# =====================================================================
# Grid: ADX-фильтр + адаптивный sizing
# =====================================================================
GRID_MAX_ADX = 30.0                # не грид, если ADX > порога (тренд)
GRID_BLOCK_STRONG_SIGNAL = False   # ML-фильтр отключён

# Адаптивный sizing: раз ADX отсёк плохие бары, в оставшихся можно быть агрессивнее
GRID_SIZE_SCALE_MIN = 0.7          # мин. множитель размера ордера (не ниже 70% от базы)
GRID_SIZE_SCALE_MAX = 2.5          # макс. множитель (до $5 при широком канале)
GRID_FILLS_SCALE_MIN = 3           # мин. одновременных fill-ов (как в старой версии)
GRID_FILLS_SCALE_MAX = 5           # макс. одновременных fill-ов при низком ADX

GRID_IDEAL_BB_WIDTH_PCT = 0.04     # BB width при котором order_size = 1× базы
GRID_IDEAL_ATR_PRICE_PCT = 0.02    # ATR/price при котором step_mult = 1×

# Per-currency overrides: {"BTC_USDT": {"order_size_usd": 3.0, "max_fills": 4, "max_adx": 25}}
GRID_CURRENCY_CONFIG: dict[str, dict] = {}

# =====================================================================
# G0.4 — Fee-floor guard
# Спот round-trip ≈ GRID_FEE_PER_FILL (maker buy + maker sell). Шаг сетки
# должен покрывать комиссии + минимальный чистый edge, иначе каждый круг в
# минус. Узкие сетки раздвигаются до прибыльного шага (не отключаются).
# =====================================================================
GRID_FEE_FLOOR_ENABLED = True
GRID_MIN_NET_EDGE = 0.0005          # доп. чистый edge сверх round-trip-fee (0.05%)

# =====================================================================
# G0.5 — Shadow режим-фичи (OU half-life / Hurst), ТОЛЬКО ЛОГ
# Считаем на хвосте df и логируем, что решил бы augment-гейт. Поведение
# грида НЕ меняем (пороги подберёт харнесс в G1). Окно Hurst=128 — нижняя
# граница надёжности, поэтому опираемся и на hurst_regime, не только сырое H.
# =====================================================================
GRID_SHADOW_REGIME_ENABLED = True
GRID_SHADOW_TAIL_BARS = 400         # хвост для расчёта (покрывает окно Hurst=128 + warm-up)
GRID_SHADOW_HALF_LIFE_LO = 2.0      # торгуемый коридор half-life (бары) — нижняя
GRID_SHADOW_HALF_LIFE_HI = 48.0     # верхняя
GRID_SHADOW_HURST_MR_MAX = 0.45     # H < порог → mean-reverting (анти-персистентный)


# =====================================================================
# G0.1 — GridParams: единая инжектируемая точка параметров для тюнера (G0.3)
# Дефолты == модульные константы ⇒ поведение БЕЗ params не меняется.
# =====================================================================
@dataclass(frozen=True)
class GridParams:
    """Тюнящиеся параметры грида. Дефолты повторяют модульные константы."""
    order_size_usd: float = GRID_ORDER_SIZE_USD
    num_levels: int = GRID_NUM_LEVELS
    max_fills: int = GRID_MAX_OPEN_FILLS
    bb_window: int = GRID_BB_WINDOW
    min_range_pct: float = GRID_MIN_RANGE_PCT
    atr_window: int = GRID_ATR_WINDOW
    min_step_atr_mult: float = GRID_MIN_STEP_ATR_MULT
    stale_hours: int = GRID_STALE_HOURS
    recenter_bb_mult: float = GRID_RECENTER_BB_MULT
    max_adx: float = GRID_MAX_ADX
    size_scale_min: float = GRID_SIZE_SCALE_MIN
    size_scale_max: float = GRID_SIZE_SCALE_MAX
    fills_scale_min: int = GRID_FILLS_SCALE_MIN
    fills_scale_max: int = GRID_FILLS_SCALE_MAX
    ideal_bb_width_pct: float = GRID_IDEAL_BB_WIDTH_PCT
    ideal_atr_price_pct: float = GRID_IDEAL_ATR_PRICE_PCT
    block_strong_signal: bool = GRID_BLOCK_STRONG_SIGNAL
    # G0.4 fee-floor (в params, чтобы тюнер мог подбирать)
    fee_per_fill: float = GRID_FEE_PER_FILL
    min_net_edge: float = GRID_MIN_NET_EDGE


DEFAULT_GRID_PARAMS = GridParams()


def apply_fee_floor(
    grid_step: float, reference_price: float, params: "GridParams" = DEFAULT_GRID_PARAMS
) -> float:
    """G0.4: гарантирует, что round-trip шага покрывает комиссии + min edge.

    Возвращает не меньший шаг (раздвигает узкие сетки до прибыльного шага).
    No-op при выключенном флаге / некорректной цене.
    """
    if not GRID_FEE_FLOOR_ENABLED or reference_price <= 0:
        return grid_step
    min_step = reference_price * (params.fee_per_fill + params.min_net_edge)
    return max(grid_step, min_step)


def _shadow_f(val) -> float | None:
    """Безопасно привести значение фичи к float или None (для лога shadow)."""
    try:
        if val is None or pd.isna(val):
            return None
        return round(float(val), 4)
    except (TypeError, ValueError):
        return None


def _compute_shadow_regime(df: pd.DataFrame) -> dict | None:
    """G0.5: посчитать OU half-life + Hurst на хвосте df и вернуть, что решил бы
    augment-гейт. ЛОГ-ОНЛИ — грид не меняет. None при ошибке/нехватке данных."""
    try:
        from crypto_analysis.ml_models.ou_features import add_ou_features
        from crypto_analysis.ml_models.complexity_features import add_complexity_features
    except Exception as e:  # pragma: no cover - зависит от окружения
        logger.debug(f"[GRID-SHADOW] импорт фич не удался: {e}")
        return None
    try:
        tail = df.tail(GRID_SHADOW_TAIL_BARS).copy()
        if len(tail) < 30 or "close_price" not in tail.columns:
            return None
        tail = add_ou_features(tail)
        tail = add_complexity_features(tail)
        last = tail.iloc[-1]
        hl = last.get("ou_half_life")
        is_mr = last.get("ou_is_mean_reverting")
        hurst = last.get("hurst_rs")
        hurst_regime = last.get("hurst_regime")

        hl_ok = (
            hl is not None and not pd.isna(hl)
            and GRID_SHADOW_HALF_LIFE_LO <= float(hl) <= GRID_SHADOW_HALF_LIFE_HI
        )
        mr_ok = bool(is_mr) if (is_mr is not None and not pd.isna(is_mr)) else False
        hurst_ok = (
            hurst is not None and not pd.isna(hurst) and float(hurst) < GRID_SHADOW_HURST_MR_MAX
        )
        return {
            "ou_half_life": _shadow_f(hl),
            "ou_is_mean_reverting": _shadow_f(is_mr),
            "hurst_rs": _shadow_f(hurst),
            "hurst_regime": _shadow_f(hurst_regime),
            "augment_would_allow": bool(hl_ok and mr_ok and hurst_ok),
        }
    except Exception as e:
        logger.debug(f"[GRID-SHADOW] расчёт не удался: {e}")
        return None


def compute_grid_params(
    bb_width_pct: float,
    atr_pct: float,
    adx_value: float | None,
    hmm_state: int,
    ml_signal: str = "HOLD",
    ml_signal_strength: str = "weak",
    currency: str = "",
    params: "GridParams | None" = None,
) -> dict:
    """
    ML-enhanced grid parameter calculator.

    Фильтры (все должны пройти для active=True):
      1. HMM state == 0 (боковик)
      2. BB width >= порог
      3. ADX < порог (не тренд)
      4. Нет сильного ML-сигнала (strong/very_strong LONG/SHORT)

    Адаптивный sizing:
      - order_size_usd масштабируется по BB width (шире → крупнее)
      - max_fills масштабируется по ADX (ниже ADX → больше fills)
      - step_mult масштабируется по ATR/price (выше vol → шире шаг)

    Returns:
        active, order_size_usd, max_fills, step_mult, block_reason
    """
    p = params if params is not None else DEFAULT_GRID_PARAMS
    cur_cfg = GRID_CURRENCY_CONFIG.get(currency, {})
    base_size = cur_cfg.get("order_size_usd", p.order_size_usd)
    base_fills = cur_cfg.get("max_fills", p.max_fills)
    min_bb = cur_cfg.get("min_bb_pct", p.min_range_pct)
    max_adx = cur_cfg.get("max_adx", p.max_adx)

    result = {
        "active": False,
        "order_size_usd": base_size,
        "max_fills": base_fills,
        "step_mult": 1.0,
        "block_reason": "",
    }

    if hmm_state != 0:
        result["block_reason"] = "hmm"
        return result

    if bb_width_pct < min_bb:
        result["block_reason"] = "bb_narrow"
        return result

    if adx_value is not None and adx_value > max_adx:
        result["block_reason"] = "adx"
        return result

    if (
        p.block_strong_signal
        and ml_signal in ("LONG", "SHORT")
        and ml_signal_strength in ("strong", "very_strong")
    ):
        result["block_reason"] = "ml_signal"
        return result

    # --- Все фильтры пройдены: адаптивный sizing ---
    result["active"] = True

    # Order size ∝ BB width (шире канал → больше ордер)
    bb_ratio = bb_width_pct / p.ideal_bb_width_pct
    size_mult = max(p.size_scale_min, min(p.size_scale_max, bb_ratio))
    result["order_size_usd"] = round(base_size * size_mult, 2)

    # Max fills ∝ (1 - ADX) (чем меньше ADX → тем увереннее боковик → больше fills)
    if adx_value is not None and adx_value > 0:
        adx_factor = max(0.0, min(1.0, 1.0 - (adx_value - 10) / 20))
        fills_range = p.fills_scale_max - p.fills_scale_min
        result["max_fills"] = int(p.fills_scale_min + fills_range * adx_factor)
    else:
        result["max_fills"] = base_fills

    # Step mult ∝ ATR/price (высокая vol → шире шаг, избегаем whipsaws)
    if atr_pct > 0:
        atr_ratio = atr_pct / p.ideal_atr_price_pct
        result["step_mult"] = max(0.8, min(1.5, atr_ratio))

    return result


# HMM model cache (loaded once per currency per process lifetime)
_hmm_cache: dict = {}


# =====================================================================
# HMM state detection
# =====================================================================
def get_hmm_state(currency: str, df: pd.DataFrame) -> int:
    """
    Получить HMM-состояние рынка (0=low-vol/ranging, 1=medium, 2=high-vol).
    Использует обученную HMM модель. Кэширует модель в памяти.
    Возвращает -1 при ошибке.
    """
    global _hmm_cache

    if currency not in _hmm_cache:
        try:
            from crypto_analysis.ml_models.hmm_regime import load_hmm
            model = load_hmm(currency, "24h")
            _hmm_cache[currency] = model
        except Exception as e:
            logger.warning(f"[GRID] Не удалось загрузить HMM для {currency}: {e}")
            _hmm_cache[currency] = None

    model = _hmm_cache[currency]
    if model is None:
        return -1

    try:
        from crypto_analysis.ml_models.hmm_regime import predict_regime
        result = predict_regime(model, df)
        return result["state"]
    except Exception as e:
        logger.warning(f"[GRID] HMM predict failed для {currency}: {e}")
        return -1


# =====================================================================
# Bollinger Bands & ATR (синхрон с backtest._compute_bb / _compute_atr)
# =====================================================================
def _compute_bb(prices: list[float], window: int = GRID_BB_WINDOW) -> tuple[float, float] | None:
    """BB из последних window цен. Возвращает (lower, upper) или None."""
    if len(prices) < window:
        return None
    recent = prices[-window:]
    mean = sum(recent) / len(recent)
    variance = sum((p - mean) ** 2 for p in recent) / len(recent)
    std = variance ** 0.5
    if std <= 0:
        return None
    return mean - 2 * std, mean + 2 * std


def _compute_atr(highs: list[float], lows: list[float], closes: list[float],
                 window: int = GRID_ATR_WINDOW) -> float | None:
    """ATR из последних window баров."""
    if len(closes) < window + 1:
        return None
    trs = []
    for i in range(-window, 0):
        hl = highs[i] - lows[i]
        hc = abs(highs[i] - closes[i - 1])
        lc = abs(lows[i] - closes[i - 1])
        trs.append(max(hl, hc, lc))
    return sum(trs) / len(trs)


# =====================================================================
# Persistence: grid positions file
# =====================================================================
def get_grid_positions() -> dict:
    """Текущее состояние грида {currency: {active, step, levels, ...}}."""
    path = Path(GRID_POSITIONS_FILE)
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"[GRID] Ошибка чтения позиций: {e}")
        return {}


def _save_grid(data: dict) -> None:
    path = Path(GRID_POSITIONS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.warning(f"[GRID] Ошибка сохранения: {e}")


# =====================================================================
# Close all
# =====================================================================
def close_all_grid_positions() -> list[str]:
    """
    Экстренно закрыть весь грид: отменить все лимитные ордера,
    продать весь инвентарь по рынку.
    Возвращает список закрытых валют.
    """
    data = get_grid_positions()
    if not data:
        return []

    session = get_session()
    if not session:
        logger.warning("[GRID] Нет сессии — не удалось закрыть grid")
        return []

    closed = []
    for currency, ginfo in list(data.items()):
        try:
            cancelled = cancel_all_spot_orders(session, currency)
            if cancelled:
                logger.info(f"[GRID] Отменено {cancelled} ордеров {currency}")

            inventory_qty = ginfo.get("inventory_qty", 0)
            sold_ok = False
            if inventory_qty and float(inventory_qty) > 0:
                base_coin = currency.replace("_USDT", "").replace("/USDT", "")
                actual_balance = get_coin_balance(base_coin) or 0
                to_sell = min(float(inventory_qty), actual_balance)
                if to_sell > 0:
                    result = place_spot_market_order(session, currency, "Sell", str(to_sell))
                    if result:
                        logger.info(f"[GRID] Продан инвентарь {currency} qty={to_sell}")
                        sold_ok = True
                    else:
                        logger.warning(f"[GRID] {currency}: market sell не выполнен, оставляем в состоянии для повтора")
                    if to_sell < float(inventory_qty):
                        logger.warning(f"[GRID] {currency}: в состоянии было {inventory_qty}, на балансе {actual_balance} — продано {to_sell}")
                else:
                    logger.warning(f"[GRID] {currency}: в состоянии инвентарь {inventory_qty}, на балансе 0 — возможно уже продан")
                    sold_ok = True
            else:
                sold_ok = True

            if sold_ok:
                closed.append(currency)
        except Exception as e:
            logger.error(f"[GRID] Ошибка закрытия {currency}: {e}")

    if closed:
        remaining = {k: v for k, v in data.items() if k not in closed}
        _save_grid(remaining)

    return closed


# =====================================================================
# Main grid cycle
# =====================================================================
def _compute_adx(df: pd.DataFrame, window: int = 14) -> float | None:
    """ADX из DataFrame (последнее значение). Используется для фильтра грида."""
    try:
        import ta
        adx_indicator = ta.trend.ADXIndicator(
            df["high_price"], df["low_price"], df["close_price"], window=window,
        )
        adx_series = adx_indicator.adx()
        val = adx_series.iloc[-1]
        return float(val) if not pd.isna(val) else None
    except Exception:
        return None


def run_grid_cycle(
    currency: str,
    df: pd.DataFrame,
    open_currencies: set[str],
    max_new_grid_usdt: float | None = None,
    params: "GridParams | None" = None,
) -> dict:
    """
    Один цикл грид-торговли для одной монеты.

    Фильтры (через compute_grid_params, синхрон с backtest v4):
      - HMM state == 0  (low-vol / боковик)
      - BB width >= GRID_MIN_RANGE_PCT
      - ADX < GRID_MAX_ADX (не тренд)

    Адаптивный sizing:
      - order_size масштабируется по BB width
      - max_fills масштабируется по ADX
      - grid step масштабируется по ATR

    Args:
        currency: пара (e.g. "BTC_USDT")
        df: DataFrame с close_price, high_price, low_price (минимум 50 строк)
        open_currencies: множество валют с открытыми направленными позициями
        max_new_grid_usdt: лимит USDT для открытия НОВОЙ сетки в этом цикле

    Returns: {"action": "opened"|"managed"|"skipped"|"closed", "details": str, "reserved_usd": float}
    """
    p = params if params is not None else DEFAULT_GRID_PARAMS

    if currency in open_currencies:
        return {"action": "skipped", "details": "есть направленная позиция", "reserved_usd": 0.0}

    session = get_session()
    if not session:
        return {"action": "skipped", "details": "нет сессии", "reserved_usd": 0.0}

    if len(df) < max(GRID_BB_WINDOW, GRID_ATR_WINDOW + 1, 50):
        return {"action": "skipped", "details": "мало данных", "reserved_usd": 0.0}

    # --- Вычисляем все фичи для compute_grid_params ---
    hmm_state = get_hmm_state(currency, df)

    closes = df["close_price"].tolist()[-50:]
    highs = df["high_price"].tolist()[-50:]
    lows = df["low_price"].tolist()[-50:]

    bb = _compute_bb(closes)
    if not bb:
        return {"action": "skipped", "details": "мало данных для BB", "reserved_usd": 0.0}

    bb_lower, bb_upper = bb
    current_price = closes[-1]
    bb_width_pct = (bb_upper - bb_lower) / current_price if current_price > 0 else 0

    atr = _compute_atr(highs, lows, closes)
    atr_pct = atr / current_price if atr and current_price > 0 else 0

    adx_value = _compute_adx(df)

    # --- Единый вызов compute_grid_params (синхрон с бэктестом) ---
    gp = compute_grid_params(
        bb_width_pct=bb_width_pct,
        atr_pct=atr_pct,
        adx_value=adx_value,
        hmm_state=hmm_state,
        currency=currency,
        params=p,
    )

    # --- G0.5 SHADOW: логируем, что решил бы augment-гейт (поведение НЕ меняем) ---
    if GRID_SHADOW_REGIME_ENABLED:
        shadow = _compute_shadow_regime(df)
        if shadow is not None:
            disagree = shadow["augment_would_allow"] != bool(gp["active"])
            msg = (
                f"[GRID-SHADOW] {currency}: augment_allow={shadow['augment_would_allow']} "
                f"vs actual_active={bool(gp['active'])} | hl={shadow['ou_half_life']} "
                f"mr={shadow['ou_is_mean_reverting']} hurst={shadow['hurst_rs']} "
                f"hregime={shadow['hurst_regime']}"
            )
            (logger.info if disagree else logger.debug)(msg)

    # --- Существующая сетка: ВСЕГДА управляем (проверяем fills, ставим sell),
    #     даже если фильтры сейчас не пускают открытие новой сетки.
    data = get_grid_positions()
    existing_grid = data.get(currency)

    # Orphan cleanup: снять всё, что висит на бирже, но не числится в state.
    # Защита от потерянных grid_positions.json или недочищенных close/recenter.
    try:
        _reconcile_orphan_orders(session, currency, existing_grid)
    except Exception as e:
        logger.warning(f"[GRID] {currency}: orphan reconcile failed: {e}")

    if not gp["active"]:
        reason = gp["block_reason"]
        if existing_grid:
            spot_info = get_spot_instrument_info(session, currency)
            if not spot_info:
                logger.info(f"[GRID] {currency}: блок ({reason}), сетка есть, но нет spot info")
                return {"action": "skipped", "details": f"блок: {reason}", "reserved_usd": 0.0}
            grid_step = existing_grid.get("grid_step", (bb_upper - bb_lower) / (p.num_levels + 1))
            order_size_usd = existing_grid.get("order_size_usd", gp["order_size_usd"])
            logger.info(f"[GRID] {currency}: блок ({reason}), но управляем существующей сеткой")
            return _manage_existing_grid(
                session, currency, data, existing_grid,
                grid_step,
                spot_info["qty_step"], spot_info["min_qty"],
                spot_info["tick_size"], spot_info.get("min_notional", 1),
                order_size_usd, current_price,
            )
        return {"action": "skipped", "details": f"блок: {reason}", "reserved_usd": 0.0}

    order_size_usd = gp["order_size_usd"]
    max_fills = gp["max_fills"]
    step_mult = gp["step_mult"]

    # --- Instrument info ---
    spot_info = get_spot_instrument_info(session, currency)
    if not spot_info:
        return {"action": "skipped", "details": "нет spot info", "reserved_usd": 0.0}

    min_qty = spot_info["min_qty"]
    qty_step = spot_info["qty_step"]
    tick_size = spot_info["tick_size"]
    min_notional = spot_info.get("min_notional", 1)

    test_qty = calc_order_qty(current_price, order_size_usd, qty_step, min_qty)
    if not test_qty or float(test_qty) * current_price < min_notional:
        return {"action": "skipped", "details": f"qty < min для ${order_size_usd:.1f}", "reserved_usd": 0.0}

    # --- Grid step calculation (с адаптивным step_mult) ---
    bb_step = (bb_upper - bb_lower) / (p.num_levels + 1)
    min_step = atr * p.min_step_atr_mult * step_mult if atr else bb_step
    grid_step = max(bb_step, min_step)
    grid_step = apply_fee_floor(grid_step, current_price, p)  # G0.4

    num_levels = max(2, int((bb_upper - bb_lower) / grid_step) - 1)
    num_levels = min(num_levels, p.num_levels)
    levels = [bb_lower + grid_step * (k + 1) for k in range(num_levels)]
    buy_levels = [lvl for lvl in levels if lvl < current_price]

    if not existing_grid:
        return _open_new_grid(
            session, currency, data, buy_levels,
            grid_step, bb_lower, bb_upper,
            qty_step, min_qty, tick_size,
            min_notional, order_size_usd, max_fills, max_new_grid_usdt,
        )

    return _manage_existing_grid(
        session, currency, data, existing_grid,
        grid_step, qty_step, min_qty, tick_size, min_notional,
        order_size_usd, current_price,
    )


# =====================================================================
# Open new grid
# =====================================================================
def _open_new_grid(
    session, currency, data, buy_levels,
    grid_step, bb_lower, bb_upper,
    qty_step, min_qty, tick_size,
    min_notional: float = 1.0,
    order_size_usd: float = GRID_ORDER_SIZE_USD,
    max_fills: int = GRID_MAX_OPEN_FILLS,
    max_new_grid_usdt: float | None = None,
) -> dict:
    """Открыть новую сетку: разместить buy-ордера на уровнях ниже цены."""
    balance = check_balance()
    available = (
        balance.get("usdt_available", balance.get("available", 0))
        if balance else 0
    )
    if max_new_grid_usdt is not None:
        available = min(float(available), float(max_new_grid_usdt))
    effective_order_usd = max(order_size_usd, float(min_notional or 0))
    needed = effective_order_usd * min(len(buy_levels), max_fills)
    if available < needed:
        return {
            "action": "skipped",
            "details": f"мало баланса: {available:.1f} < {needed:.0f}",
            "reserved_usd": 0.0,
        }

    placed_levels = []
    for lvl in buy_levels[:max_fills]:
        qty = calc_order_qty(lvl, order_size_usd, qty_step, min_qty, min_notional)
        if not qty:
            continue
        price_str = _format_price(lvl, tick_size)
        result = place_spot_limit_order(session, currency, "Buy", qty, price_str)
        if result:
            placed_levels.append({
                "price": lvl,
                "qty": qty,
                "buy_order_id": result["order_id"],
                "status": "buy_pending",
                "sell_order_id": None,
                "placed_at": datetime.now(timezone.utc).isoformat(),
            })

    if not placed_levels:
        return {"action": "skipped", "details": "не удалось разместить ордера", "reserved_usd": 0.0}

    data[currency] = {
        "active": True,
        "grid_step": grid_step,
        "bb_lower": bb_lower,
        "bb_upper": bb_upper,
        "order_size_usd": order_size_usd,
        "levels": placed_levels,
        "inventory_qty": 0.0,
        "opened_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_grid(data)
    logger.info(
        f"[GRID] {currency}: сетка открыта, {len(placed_levels)} уровней, "
        f"step={grid_step:.2f}, BB=[{bb_lower:.2f}, {bb_upper:.2f}], "
        f"order=${order_size_usd:.1f}, max_fills={max_fills}"
    )
    reserved_usd = effective_order_usd * len(placed_levels)
    return {
        "action": "opened",
        "details": f"{len(placed_levels)} уровней, ${order_size_usd:.1f}/ордер",
        "reserved_usd": float(reserved_usd),
    }


# =====================================================================
# Orphan order reconciliation
# =====================================================================
def _collect_known_order_ids(grid_info: dict | None) -> set[str]:
    """Все order_id, про которые знает state (buy_order_id + sell_order_id)."""
    known: set[str] = set()
    if not grid_info:
        return known
    for lvl in grid_info.get("levels", []) or []:
        for key in ("buy_order_id", "sell_order_id"):
            oid = lvl.get(key)
            if oid:
                known.add(str(oid))
    return known


def _reconcile_orphan_orders(
    session, currency: str, grid_info: dict | None,
) -> tuple[int, list[dict]]:
    """
    Снять с биржи все открытые лимитные ордера по паре, которых нет в state.

    Это защита от сирот: если grid_positions.json потерян/сброшен, или
    recenter / close_grid раньше не дочистили ордер — он может висеть днями.
    Реальный кейс: ордер от 08.04 висел 10 дней, пришлось закрывать руками.

    Возвращает (число отменённых, список всех открытых ордеров ДО отмены).
    Второй элемент нужен вызывающему коду, чтобы не делать повторный API call.
    """
    open_orders = get_spot_open_orders(session, currency)
    if not open_orders:
        return 0, []
    known_ids = _collect_known_order_ids(grid_info)
    cancelled = 0
    for order in open_orders:
        oid = str(order.get("orderId") or "")
        if not oid or oid in known_ids:
            continue
        side = order.get("side", "?")
        price = order.get("price") or order.get("orderPrice") or "?"
        if cancel_spot_order(session, currency, oid):
            cancelled += 1
            logger.warning(
                f"[GRID] {currency}: orphan {side} @ {price} "
                f"(id={oid[:10]}...) отменён — нет в state"
            )
        else:
            logger.warning(
                f"[GRID] {currency}: orphan {side} @ {price} "
                f"(id={oid[:10]}...) отмена FAILED"
            )
    return cancelled, open_orders


# =====================================================================
# Stale level policy
# =====================================================================
def _handle_stale_buy_pending_levels(
    session, currency: str, levels_data: list, open_order_ids: set[str],
    grid_opened_at: str | None = None,
) -> int:
    """
    buy_pending-ордера старше GRID_BUY_PENDING_STALE_HOURS → cancel + inactive.
    Fallback на opened_at сетки, если у уровня нет placed_at.
    Возвращает число отменённых.
    """
    now = datetime.now(timezone.utc)
    cancelled = 0
    for lvl in levels_data:
        if lvl.get("status") != "buy_pending":
            continue
        buy_oid = lvl.get("buy_order_id")
        # Если ордера нет среди open — им разберётся основной цикл
        # (через _check_order_filled), не наше дело.
        if not buy_oid or buy_oid not in open_order_ids:
            continue

        placed_at_str = lvl.get("placed_at") or grid_opened_at
        if not placed_at_str:
            continue
        try:
            placed_at = datetime.fromisoformat(placed_at_str)
            if placed_at.tzinfo is None:
                placed_at = placed_at.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue

        hours = (now - placed_at).total_seconds() / 3600
        if hours < GRID_BUY_PENDING_STALE_HOURS:
            continue

        if cancel_spot_order(session, currency, buy_oid):
            lvl["status"] = "inactive"
            lvl["buy_order_id"] = None
            cancelled += 1
            logger.info(
                f"[GRID] {currency}: STALE buy_pending @ {lvl['price']:.4f} "
                f"(висел {hours:.0f}h > {GRID_BUY_PENDING_STALE_HOURS}h), отменён"
            )
        else:
            logger.warning(
                f"[GRID] {currency}: STALE buy_pending @ {lvl['price']:.4f} "
                f"отмена FAILED (hours={hours:.0f})"
            )
    return cancelled


def _handle_stale_bought_levels(session, currency: str, levels_data: list, inventory_qty: float,
                                qty_step: float, min_qty: float,
                                grid_opened_at: str | None = None) -> float:
    """
    bought-уровни старше GRID_STALE_HOURS → market sell и сброс.
    Fallback: если у уровня нет bought_at, берём opened_at сетки.
    Возвращает обновлённый inventory_qty.
    """
    now = datetime.now(timezone.utc)
    for lvl in levels_data:
        if lvl.get("status") != "bought":
            continue
        bought_at_str = lvl.get("bought_at") or grid_opened_at
        if not bought_at_str:
            continue
        try:
            bought_at = datetime.fromisoformat(bought_at_str)
            if bought_at.tzinfo is None:
                bought_at = bought_at.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue

        hours_held = (now - bought_at).total_seconds() / 3600
        if hours_held < GRID_STALE_HOURS:
            continue

        sell_qty = _get_sell_qty_by_balance(currency, lvl["qty"], qty_step, min_qty)
        if not sell_qty:
            logger.warning(
                f"[GRID] {currency}: stale-уровень {lvl['price']:.4f} ({hours_held:.0f}h), "
                f"нет доступного баланса для market sell"
            )
            continue

        result = place_spot_market_order(session, currency, "Sell", sell_qty)
        if result:
            exec_qty = float(sell_qty)
            inventory_qty = max(0, inventory_qty - exec_qty)
            lvl["status"] = "inactive"
            lvl["sell_order_id"] = None
            logger.info(
                f"[GRID] {currency}: STALE market sell @ {lvl['price']:.4f} "
                f"(held {hours_held:.0f}h > {GRID_STALE_HOURS}h), qty={sell_qty}"
            )
        else:
            logger.warning(
                f"[GRID] {currency}: stale market sell FAILED для {lvl['price']:.4f}"
            )
    return inventory_qty


# =====================================================================
# Dynamic order: free base balance by cancelling farthest buy
# =====================================================================
def _cancel_farthest_buy_to_free_balance(
    session, currency: str, levels_data: list, current_price: float, open_order_ids: set
) -> bool:
    """
    Если все bought-уровни не могут выставить sell из-за нехватки base coin,
    отменяем самый дальний (от цены) buy_pending ордер, чтобы высвободить USDT.
    Не освобождает base-coin напрямую, но снижает нагрузку на баланс.
    Возвращает True, если ордер отменён.
    """
    buy_pending = [
        lvl for lvl in levels_data
        if lvl.get("status") == "buy_pending" and lvl.get("buy_order_id") in open_order_ids
    ]
    if not buy_pending:
        return False

    farthest = min(buy_pending, key=lambda l: l["price"])
    oid = farthest["buy_order_id"]
    ok = cancel_spot_order(session, currency, oid)
    if ok:
        farthest["status"] = "inactive"
        farthest["buy_order_id"] = None
        logger.info(
            f"[GRID] {currency}: отменён дальний buy @ {farthest['price']:.4f} "
            f"для освобождения баланса"
        )
    return ok


# =====================================================================
# Grid re-center check
# =====================================================================
def _should_recenter_grid(grid_info: dict, current_price: float) -> bool:
    """
    True, если цена ушла за пределы BB-диапазона сетки
    более чем на GRID_RECENTER_BB_MULT × ширину канала.
    """
    bb_lower = grid_info.get("bb_lower", 0)
    bb_upper = grid_info.get("bb_upper", 0)
    if not bb_lower or not bb_upper or bb_upper <= bb_lower:
        return False
    bb_width = bb_upper - bb_lower
    threshold = bb_width * GRID_RECENTER_BB_MULT
    if current_price > bb_upper + threshold or current_price < bb_lower - threshold:
        return True
    return False


def _recenter_grid(session, currency: str, data: dict, grid_info: dict,
                   current_price: float) -> dict:
    """
    Пересоздать сетку: отменить все buy-ордера, market sell инвентарь,
    удалить запись — следующий цикл откроет новую сетку с актуальными BB.
    """
    bb_lower = grid_info.get("bb_lower", 0)
    bb_upper = grid_info.get("bb_upper", 0)
    logger.info(
        f"[GRID] {currency}: RE-CENTER — цена {current_price:.4f} далеко от "
        f"BB [{bb_lower:.4f}, {bb_upper:.4f}], закрываем сетку"
    )

    cancelled = cancel_all_spot_orders(session, currency)
    if cancelled:
        logger.info(f"[GRID] {currency}: отменено {cancelled} ордеров при re-center")

    inventory_qty = float(grid_info.get("inventory_qty", 0))
    if inventory_qty > 0:
        base_coin = currency.replace("_USDT", "").replace("/USDT", "")
        available = get_coin_available_balance(base_coin) or 0
        to_sell = min(inventory_qty, available)
        if to_sell > 0:
            result = place_spot_market_order(session, currency, "Sell", str(to_sell))
            if result:
                logger.info(f"[GRID] {currency}: re-center market sell qty={to_sell:.8f}")

    del data[currency]
    _save_grid(data)
    return {"action": "recentered", "details": f"цена ушла от BB, сетка пересоздаётся", "reserved_usd": 0.0}


# =====================================================================
# Manage existing grid
# =====================================================================
def _manage_existing_grid(
    session, currency, data, grid_info,
    grid_step, qty_step, min_qty, tick_size, min_notional,
    order_size_usd: float = GRID_ORDER_SIZE_USD,
    current_price: float = 0.0,
) -> dict:
    """Управление существующей сеткой: проверка fills, stale policy, re-center."""
    levels_data = grid_info.get("levels", [])
    g_step = grid_info.get("grid_step", grid_step)
    g_order_size = grid_info.get("order_size_usd", order_size_usd)
    inventory_qty = float(grid_info.get("inventory_qty", 0))
    updated = False

    # Re-center: цена далеко от BB → закрыть сетку, следующий цикл откроет новую
    if current_price > 0 and _should_recenter_grid(grid_info, current_price):
        return _recenter_grid(session, currency, data, grid_info, current_price)

    # Один вызов API — получить все открытые ордера
    open_orders = get_spot_open_orders(session, currency)
    open_order_ids = {o["orderId"] for o in open_orders}

    # Stale policy (1): buy_pending > GRID_BUY_PENDING_STALE_HOURS → cancel
    # (если цена 48h не коснулась уровня — ордер потерял актуальность)
    _handle_stale_buy_pending_levels(
        session, currency, levels_data, open_order_ids,
        grid_opened_at=grid_info.get("opened_at"),
    )

    # Stale policy (2): bought > GRID_STALE_HOURS → market sell
    inventory_qty = _handle_stale_bought_levels(
        session, currency, levels_data, inventory_qty, qty_step, min_qty,
        grid_opened_at=grid_info.get("opened_at"),
    )

    for lvl_info in levels_data:
        status = lvl_info.get("status")

        if status == "buy_pending":
            buy_oid = lvl_info["buy_order_id"]
            if buy_oid in open_order_ids:
                continue

            fill_status, filled_qty = _check_order_filled(session, currency, buy_oid)

            if fill_status == "filled":
                exec_qty = filled_qty if filled_qty and filled_qty > 0 else float(lvl_info["qty"])
                lvl_info["status"] = "bought"
                lvl_info["bought_at"] = datetime.now(timezone.utc).isoformat()
                lvl_info["qty"] = _format_qty(exec_qty)
                inventory_qty += exec_qty
                sell_price = lvl_info["price"] + g_step
                price_str = _format_price(sell_price, tick_size)
                existing_sell_id = _find_existing_open_sell_order_id(open_orders, price_str)
                if existing_sell_id:
                    lvl_info["sell_order_id"] = existing_sell_id
                    lvl_info["status"] = "sell_pending"
                    logger.info(
                        f"[GRID] {currency}: buy filled @ {lvl_info['price']:.2f}, "
                        f"обнаружен существующий sell @ {sell_price:.2f}"
                    )
                    updated = True
                    continue
                sell_qty = _get_sell_qty_by_balance(currency, lvl_info["qty"], qty_step, min_qty)
                if not sell_qty:
                    logger.warning(
                        f"[GRID] {currency}: buy filled @ {lvl_info['price']:.2f}, "
                        "недостаточно свободного баланса для sell"
                    )
                    _cancel_farthest_buy_to_free_balance(
                        session, currency, levels_data, current_price, open_order_ids,
                    )
                    updated = True
                    continue
                sell_result = place_spot_limit_order(
                    session, currency, "Sell", sell_qty, price_str
                )
                if sell_result:
                    lvl_info["qty"] = sell_qty
                    lvl_info["sell_order_id"] = sell_result["order_id"]
                    lvl_info["status"] = "sell_pending"
                    logger.info(
                        f"[GRID] {currency}: buy filled @ {lvl_info['price']:.2f}, "
                        f"sell @ {sell_price:.2f}"
                    )
                updated = True

            elif fill_status == "cancelled":
                logger.info(f"[GRID] {currency}: buy отменён @ {lvl_info['price']:.2f}, сброс уровня")
                lvl_info["status"] = "inactive"
                updated = True

            # fill_status == "unknown" → не трогаем (консервативно)

        elif status == "bought":
            sell_price = lvl_info["price"] + g_step
            price_str = _format_price(sell_price, tick_size)
            existing_sell_id = _find_existing_open_sell_order_id(open_orders, price_str)
            if existing_sell_id:
                lvl_info["sell_order_id"] = existing_sell_id
                lvl_info["status"] = "sell_pending"
                logger.info(
                    f"[GRID] {currency}: найден уже выставленный sell @ {sell_price:.2f} "
                    f"для bought-уровня {lvl_info['price']:.2f}"
                )
                updated = True
                continue
            sell_qty = _get_sell_qty_by_balance(currency, lvl_info["qty"], qty_step, min_qty)
            if not sell_qty:
                freed = _cancel_farthest_buy_to_free_balance(
                    session, currency, levels_data, current_price, open_order_ids,
                )
                if freed:
                    sell_qty = _get_sell_qty_by_balance(currency, lvl_info["qty"], qty_step, min_qty)
                if not sell_qty:
                    logger.warning(
                        f"[GRID] {currency}: bought-уровень {lvl_info['price']:.2f} "
                        "ожидает доступный баланс для sell"
                    )
                    continue
            sell_result = place_spot_limit_order(
                session, currency, "Sell", sell_qty, price_str
            )
            if sell_result:
                lvl_info["qty"] = sell_qty
                lvl_info["sell_order_id"] = sell_result["order_id"]
                lvl_info["status"] = "sell_pending"
                logger.info(
                    f"[GRID] {currency}: retry sell @ {sell_price:.2f} "
                    f"для bought-уровня {lvl_info['price']:.2f}"
                )
                updated = True

        elif status == "sell_pending":
            sell_oid = lvl_info["sell_order_id"]
            if sell_oid in open_order_ids:
                continue

            fill_status, filled_qty = _check_order_filled(session, currency, sell_oid)

            if fill_status == "filled":
                exec_qty = filled_qty if filled_qty and filled_qty > 0 else float(lvl_info["qty"])
                inventory_qty -= exec_qty
                inventory_qty = max(0, inventory_qty)
                pnl_est = (g_step / lvl_info["price"]) * g_order_size
                fee_est = GRID_FEE_PER_FILL * g_order_size
                logger.info(
                    f"[GRID] {currency}: sell filled, уровень {lvl_info['price']:.2f} "
                    f"завершён, ~${pnl_est - fee_est:.3f} профит (fee ${fee_est:.4f})"
                )
                new_buy_price = lvl_info["price"]
                price_str = _format_price(new_buy_price, tick_size)
                qty = calc_order_qty(new_buy_price, g_order_size, qty_step, min_qty, min_notional)
                if qty:
                    buy_result = place_spot_limit_order(
                        session, currency, "Buy", qty, price_str
                    )
                    if buy_result:
                        lvl_info["buy_order_id"] = buy_result["order_id"]
                        lvl_info["sell_order_id"] = None
                        lvl_info["qty"] = qty
                        lvl_info["status"] = "buy_pending"
                        lvl_info["placed_at"] = datetime.now(timezone.utc).isoformat()
                    else:
                        lvl_info["status"] = "inactive"
                else:
                    lvl_info["status"] = "inactive"
                updated = True

            elif fill_status == "cancelled":
                logger.warning(
                    f"[GRID] {currency}: sell отменён @ {lvl_info['price']:.2f}+step, "
                    f"инвентарь не продан — пробуем переставить"
                )
                sell_price = lvl_info["price"] + g_step
                price_str = _format_price(sell_price, tick_size)
                sell_qty = _get_sell_qty_by_balance(currency, lvl_info["qty"], qty_step, min_qty)
                if not sell_qty:
                    logger.warning(
                        f"[GRID] {currency}: sell-cancelled уровень {lvl_info['price']:.2f} "
                        "ожидает доступный баланс для повторного sell"
                    )
                    continue
                sell_result = place_spot_limit_order(
                    session, currency, "Sell", sell_qty, price_str
                )
                if sell_result:
                    lvl_info["qty"] = sell_qty
                    lvl_info["sell_order_id"] = sell_result["order_id"]
                    lvl_info["status"] = "sell_pending"
                else:
                    # Сеть/API могли отвалиться в момент ответа.
                    # Не переводим уровень в inactive: оставляем bought,
                    # чтобы в следующем цикле снова попробовать выставить sell.
                    lvl_info["sell_order_id"] = None
                    lvl_info["status"] = "bought"
                updated = True

    if updated:
        grid_info["inventory_qty"] = inventory_qty
        grid_info["levels"] = levels_data
        data[currency] = grid_info
        _save_grid(data)

    active_count = sum(
        1 for l in levels_data if l["status"] in ("buy_pending", "sell_pending", "bought")
    )
    return {
        "action": "managed",
        "details": f"{active_count} активных уровней, инвентарь={inventory_qty:.6f}",
        "reserved_usd": 0.0,
    }


# =====================================================================
# Helpers
# =====================================================================
def _check_order_filled(session, currency: str, order_id: str) -> tuple[str, float]:
    """
    Проверить реальный статус ордера через Bybit Order History API.
    Returns: (status, cum_exec_qty)
      status: "filled" | "cancelled" | "unknown"
    """
    detail = get_spot_order_detail(session, currency, order_id)
    if detail is None:
        return "unknown", 0.0

    status = detail["status"]
    cum_exec_qty = float(detail.get("cum_exec_qty", 0) or 0)
    if status == "Filled":
        return "filled", cum_exec_qty
    if status in ("Cancelled", "Rejected", "Deactivated"):
        return "cancelled", cum_exec_qty
    if status == "PartiallyFilledCanceled":
        if cum_exec_qty > 0:
            return "filled", cum_exec_qty
        return "cancelled", cum_exec_qty
    return "unknown", cum_exec_qty


def _find_existing_open_sell_order_id(open_orders: list[dict], target_price_str: str) -> str | None:
    """Найти уже открытый Sell-ордер по цене уровня (защита от дублей после таймаутов)."""
    if not open_orders:
        return None
    try:
        target = Decimal(str(target_price_str))
    except Exception:
        return None

    for order in open_orders:
        side = str(order.get("side", "")).lower()
        if side != "sell":
            continue
        raw_price = order.get("price") or order.get("orderPrice") or order.get("triggerPrice")
        if raw_price in (None, ""):
            continue
        try:
            order_price = Decimal(str(raw_price))
        except Exception:
            continue
        if order_price == target:
            return str(order.get("orderId") or "")
    return None


def _get_sell_qty_by_balance(currency: str, requested_qty: str | float, qty_step: float, min_qty: float) -> str | None:
    """
    Для sell используем минимум из запрошенного qty и СВОБОДНОГО (не залоченного) баланса.
    get_coin_available_balance возвращает walletBalance - locked, что исключает 170131.
    """
    base_coin = currency.replace("_USDT", "").replace("/USDT", "")
    available = get_coin_available_balance(base_coin) or 0
    req = float(requested_qty)
    sell_qty = min(req, float(available))
    if sell_qty < float(min_qty):
        logger.debug(
            f"[GRID] {currency}: sell_qty={sell_qty:.8f} < min_qty={min_qty}, "
            f"available={available:.8f}, requested={req:.8f}"
        )
        return None

    d_step = Decimal(str(qty_step))
    d_qty = Decimal(str(sell_qty))
    floored = (d_qty / d_step).to_integral_value(rounding=ROUND_DOWN) * d_step
    if float(floored) < float(min_qty):
        return None
    return f"{floored:f}"


def _format_qty(qty: float) -> str:
    """Нормализовать qty в строку без экспоненциальной формы."""
    return f"{Decimal(str(qty)):f}"


def _format_price(price: float, tick_size: float) -> str:
    """Округлить цену до tick_size."""
    d_tick = Decimal(str(tick_size))
    d_price = Decimal(str(price))
    result = (d_price / d_tick).to_integral_value(rounding=ROUND_DOWN) * d_tick
    return f"{result:f}"
