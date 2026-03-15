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
При появлении сигнала — close_all_grid_positions() отменяет ордера и продаёт инвентарь.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from crypto_analysis.trading.bybit_executor import (
    get_session,
    get_spot_instrument_info,
    check_balance,
    place_spot_limit_order,
    place_spot_market_order,
    cancel_all_spot_orders,
    get_spot_open_orders,
    get_spot_order_detail,
    calc_order_qty,
)

logger = logging.getLogger(__name__)

# =====================================================================
# Константы грида — единый источник истины для live и backtest
# =====================================================================
GRID_ORDER_SIZE_USD = 2.0       # размер ордера на уровень ($)
GRID_NUM_LEVELS = 10            # макс. кол-во уровней
GRID_MAX_OPEN_FILLS = 3         # макс. незакрытых buy-fills (контроль риска)
GRID_BB_WINDOW = 20             # окно Bollinger Bands
GRID_MIN_RANGE_PCT = 0.03       # мин. ширина BB для активации (3%)
GRID_ATR_WINDOW = 14            # окно ATR для мин. grid spacing
GRID_MIN_STEP_ATR_MULT = 1.0   # мин. step = ATR × множитель
GRID_POSITIONS_FILE = "data_exports/grid_positions.json"

# Комиссии Bybit Spot (maker лимитный ордер), VIP 0:
SPOT_MAKER_FEE = 0.0010         # 0.10%
GRID_FEE_PER_FILL = SPOT_MAKER_FEE * 2  # buy + sell = 0.20% за круг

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
            if inventory_qty and float(inventory_qty) > 0:
                result = place_spot_market_order(session, currency, "Sell", str(inventory_qty))
                if result:
                    logger.info(f"[GRID] Продан инвентарь {currency} qty={inventory_qty}")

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
def run_grid_cycle(
    currency: str,
    df: pd.DataFrame,
    open_currencies: set[str],
) -> dict:
    """
    Один цикл грид-торговли для одной монеты.

    Условие активации (синхрон с backtest.py):
      - HMM state == 0  (low-vol / боковик)
      - BB width >= GRID_MIN_RANGE_PCT

    Args:
        currency: пара (e.g. "BTC_USDT")
        df: DataFrame с close_price, high_price, low_price (минимум 50 строк)
        open_currencies: множество валют с открытыми направленными позициями

    Returns: {"action": "opened"|"managed"|"skipped"|"closed", "details": str}
    """
    if currency in open_currencies:
        return {"action": "skipped", "details": "есть направленная позиция"}

    session = get_session()
    if not session:
        return {"action": "skipped", "details": "нет сессии"}

    if len(df) < max(GRID_BB_WINDOW, GRID_ATR_WINDOW + 1, 50):
        return {"action": "skipped", "details": "мало данных"}

    # --- HMM state check (синхрон с backtest: hmm_st == 0) ---
    hmm_state = get_hmm_state(currency, df)
    if hmm_state != 0:
        data = get_grid_positions()
        if currency in data:
            logger.info(f"[GRID] {currency}: HMM state={hmm_state} (не боковик), сетка заморожена")
        return {"action": "skipped", "details": f"HMM state={hmm_state} (нужен 0)"}

    # --- BB & ATR ---
    closes = df["close_price"].tolist()[-50:]
    highs = df["high_price"].tolist()[-50:]
    lows = df["low_price"].tolist()[-50:]

    bb = _compute_bb(closes)
    if not bb:
        return {"action": "skipped", "details": "мало данных для BB"}

    bb_lower, bb_upper = bb
    current_price = closes[-1]
    bb_width_pct = (bb_upper - bb_lower) / current_price if current_price > 0 else 0

    if bb_width_pct < GRID_MIN_RANGE_PCT:
        return {"action": "skipped", "details": f"BB узкий ({bb_width_pct:.1%} < {GRID_MIN_RANGE_PCT:.0%})"}

    # --- Instrument info ---
    spot_info = get_spot_instrument_info(session, currency)
    if not spot_info:
        return {"action": "skipped", "details": "нет spot info"}

    min_qty = spot_info["min_qty"]
    qty_step = spot_info["qty_step"]
    tick_size = spot_info["tick_size"]
    min_notional = spot_info.get("min_notional", 1)

    test_qty = calc_order_qty(current_price, GRID_ORDER_SIZE_USD, qty_step, min_qty)
    if not test_qty or float(test_qty) * current_price < min_notional:
        return {"action": "skipped", "details": f"qty < min для ${GRID_ORDER_SIZE_USD}"}

    # --- Grid step calculation (синхрон с backtest) ---
    atr = _compute_atr(highs, lows, closes)
    bb_step = (bb_upper - bb_lower) / (GRID_NUM_LEVELS + 1)
    min_step = atr * GRID_MIN_STEP_ATR_MULT if atr else bb_step
    grid_step = max(bb_step, min_step)

    num_levels = max(2, int((bb_upper - bb_lower) / grid_step) - 1)
    num_levels = min(num_levels, GRID_NUM_LEVELS)
    levels = [bb_lower + grid_step * (k + 1) for k in range(num_levels)]
    buy_levels = [lvl for lvl in levels if lvl < current_price]

    data = get_grid_positions()
    grid_info = data.get(currency)

    if not grid_info:
        return _open_new_grid(
            session, currency, data, buy_levels,
            grid_step, bb_lower, bb_upper,
            qty_step, min_qty, tick_size,
        )

    return _manage_existing_grid(
        session, currency, data, grid_info,
        grid_step, qty_step, min_qty, tick_size,
    )


# =====================================================================
# Open new grid
# =====================================================================
def _open_new_grid(
    session, currency, data, buy_levels,
    grid_step, bb_lower, bb_upper,
    qty_step, min_qty, tick_size,
) -> dict:
    """Открыть новую сетку: разместить buy-ордера на уровнях ниже цены."""
    balance = check_balance()
    available = balance["available"] if balance else 0
    needed = GRID_ORDER_SIZE_USD * min(len(buy_levels), GRID_MAX_OPEN_FILLS)
    if available < needed:
        return {"action": "skipped", "details": f"мало баланса: {available:.1f} < {needed:.0f}"}

    placed_levels = []
    for lvl in buy_levels[:GRID_MAX_OPEN_FILLS]:
        qty = calc_order_qty(lvl, GRID_ORDER_SIZE_USD, qty_step, min_qty)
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
            })

    if not placed_levels:
        return {"action": "skipped", "details": "не удалось разместить ордера"}

    data[currency] = {
        "active": True,
        "grid_step": grid_step,
        "bb_lower": bb_lower,
        "bb_upper": bb_upper,
        "levels": placed_levels,
        "inventory_qty": 0.0,
        "opened_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_grid(data)
    logger.info(
        f"[GRID] {currency}: сетка открыта, {len(placed_levels)} уровней, "
        f"step={grid_step:.2f}, BB=[{bb_lower:.2f}, {bb_upper:.2f}]"
    )
    return {"action": "opened", "details": f"{len(placed_levels)} уровней"}


# =====================================================================
# Manage existing grid
# =====================================================================
def _manage_existing_grid(
    session, currency, data, grid_info,
    grid_step, qty_step, min_qty, tick_size,
) -> dict:
    """Управление существующей сеткой: проверка fills, размещение новых ордеров."""
    levels_data = grid_info.get("levels", [])
    g_step = grid_info.get("grid_step", grid_step)
    inventory_qty = float(grid_info.get("inventory_qty", 0))
    updated = False

    # Один вызов API — получить все открытые ордера
    open_orders = get_spot_open_orders(session, currency)
    open_order_ids = {o["orderId"] for o in open_orders}

    for lvl_info in levels_data:
        status = lvl_info.get("status")

        if status == "buy_pending":
            buy_oid = lvl_info["buy_order_id"]
            if buy_oid in open_order_ids:
                continue  # ордер ещё активен

            # Ордера нет в открытых — проверяем реальный статус через API
            fill_status = _check_order_filled(session, currency, buy_oid)

            if fill_status == "filled":
                lvl_info["status"] = "bought"
                inventory_qty += float(lvl_info["qty"])
                sell_price = lvl_info["price"] + g_step
                price_str = _format_price(sell_price, tick_size)
                sell_result = place_spot_limit_order(
                    session, currency, "Sell", lvl_info["qty"], price_str
                )
                if sell_result:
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

        elif status == "sell_pending":
            sell_oid = lvl_info["sell_order_id"]
            if sell_oid in open_order_ids:
                continue

            fill_status = _check_order_filled(session, currency, sell_oid)

            if fill_status == "filled":
                inventory_qty -= float(lvl_info["qty"])
                inventory_qty = max(0, inventory_qty)
                pnl_est = (g_step / lvl_info["price"]) * GRID_ORDER_SIZE_USD
                fee_est = GRID_FEE_PER_FILL * GRID_ORDER_SIZE_USD
                logger.info(
                    f"[GRID] {currency}: sell filled, уровень {lvl_info['price']:.2f} "
                    f"завершён, ~${pnl_est - fee_est:.3f} профит (fee ${fee_est:.4f})"
                )
                new_buy_price = lvl_info["price"]
                price_str = _format_price(new_buy_price, tick_size)
                qty = calc_order_qty(new_buy_price, GRID_ORDER_SIZE_USD, qty_step, min_qty)
                if qty:
                    buy_result = place_spot_limit_order(
                        session, currency, "Buy", qty, price_str
                    )
                    if buy_result:
                        lvl_info["buy_order_id"] = buy_result["order_id"]
                        lvl_info["sell_order_id"] = None
                        lvl_info["qty"] = qty
                        lvl_info["status"] = "buy_pending"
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
                sell_result = place_spot_limit_order(
                    session, currency, "Sell", lvl_info["qty"], price_str
                )
                if sell_result:
                    lvl_info["sell_order_id"] = sell_result["order_id"]
                else:
                    lvl_info["status"] = "inactive"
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
    }


# =====================================================================
# Helpers
# =====================================================================
def _check_order_filled(session, currency: str, order_id: str) -> str:
    """
    Проверить реальный статус ордера через Bybit Order History API.
    Returns: "filled" | "cancelled" | "unknown"
    """
    detail = get_spot_order_detail(session, currency, order_id)
    if detail is None:
        return "unknown"

    status = detail["status"]
    if status == "Filled":
        return "filled"
    if status in ("Cancelled", "Rejected", "Deactivated"):
        return "cancelled"
    if status == "PartiallyFilledCanceled":
        if detail["cum_exec_qty"] > 0:
            return "filled"
        return "cancelled"
    return "unknown"


def _format_price(price: float, tick_size: float) -> str:
    """Округлить цену до tick_size."""
    from decimal import Decimal, ROUND_DOWN
    d_tick = Decimal(str(tick_size))
    d_price = Decimal(str(price))
    result = (d_price / d_tick).to_integral_value(rounding=ROUND_DOWN) * d_tick
    return f"{result:f}"
