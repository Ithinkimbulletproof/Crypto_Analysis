"""
Grid Trading — спотовый грид для боковика (HMM state 0).

Выставляет лимитные buy-ордера на уровнях сетки внутри Bollinger Bands.
Когда buy заполняется — ставит sell на уровень выше (buy_price + step).
Когда sell заполняется — фиксирует профит и снова ставит buy.

Все ордера — лимитные на Bybit Spot (работают 24/7 даже при выключенном ПК).
При появлении сигнала — close_all_grid_positions() отменяет ордера и продаёт инвентарь.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from crypto_analysis.trading.bybit_executor import (
    get_session,
    get_current_price,
    get_spot_instrument_info,
    check_balance,
    place_spot_limit_order,
    place_spot_market_order,
    cancel_all_spot_orders,
    get_spot_open_orders,
    calc_order_qty,
    get_coin_balance,
)

logger = logging.getLogger(__name__)

GRID_SIZE_USD = 2.0         # размер ордера на уровень
GRID_MAX_OPEN_BUYS = 3      # макс. открытых buy-уровней (контроль риска)
GRID_MIN_RANGE_PCT = 0.03   # мин. ширина BB для активации (3%)
GRID_POSITIONS_FILE = "data_exports/grid_positions.json"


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


def _compute_bb(prices: list[float], window: int = 20) -> tuple[float, float] | None:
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
                 window: int = 14) -> float | None:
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


def run_grid_cycle(
    currency: str,
    close_prices: list[float],
    high_prices: list[float],
    low_prices: list[float],
    open_currencies: set[str],
) -> dict:
    """
    Один цикл грид-торговли для одной монеты.
    Вызывается только когда HMM state == 0 (боковик).

    Returns: {"action": "opened"|"managed"|"skipped"|"closed", "details": str}
    """
    if currency in open_currencies:
        return {"action": "skipped", "details": "есть направленная позиция"}

    session = get_session()
    if not session:
        return {"action": "skipped", "details": "нет сессии"}

    data = get_grid_positions()
    grid_info = data.get(currency)

    bb = _compute_bb(close_prices)
    if not bb:
        return {"action": "skipped", "details": "мало данных для BB"}

    bb_lower, bb_upper = bb
    current_price = close_prices[-1]
    bb_width_pct = (bb_upper - bb_lower) / current_price if current_price > 0 else 0

    if bb_width_pct < GRID_MIN_RANGE_PCT:
        if grid_info:
            logger.info(f"[GRID] {currency}: BB слишком узкий ({bb_width_pct:.1%}), пауза")
        return {"action": "skipped", "details": f"BB узкий ({bb_width_pct:.1%})"}

    spot_info = get_spot_instrument_info(session, currency)
    if not spot_info:
        return {"action": "skipped", "details": "нет spot info"}

    min_qty = spot_info["min_qty"]
    qty_step = spot_info["qty_step"]
    tick_size = spot_info["tick_size"]
    min_notional = spot_info.get("min_notional", 1)

    test_qty = calc_order_qty(current_price, GRID_SIZE_USD, qty_step, min_qty)
    if not test_qty or float(test_qty) * current_price < min_notional:
        return {"action": "skipped", "details": f"qty < min для ${GRID_SIZE_USD}"}

    atr = _compute_atr(high_prices, low_prices, close_prices)
    bb_step = (bb_upper - bb_lower) / 11  # ~10 levels
    min_step = atr if atr else bb_step
    grid_step = max(bb_step, min_step)

    num_levels = max(2, int((bb_upper - bb_lower) / grid_step) - 1)
    num_levels = min(num_levels, 10)
    levels = [bb_lower + grid_step * (k + 1) for k in range(num_levels)]
    buy_levels = [lvl for lvl in levels if lvl < current_price]

    if not grid_info:
        # === Новая сетка ===
        balance = check_balance()
        available = balance["available"] if balance else 0
        needed = GRID_SIZE_USD * min(len(buy_levels), GRID_MAX_OPEN_BUYS)
        if available < needed:
            return {"action": "skipped", "details": f"мало баланса: {available:.1f} < {needed:.0f}"}

        placed_levels = []
        inventory_qty = 0.0
        for lvl in buy_levels[:GRID_MAX_OPEN_BUYS]:
            qty = calc_order_qty(lvl, GRID_SIZE_USD, qty_step, min_qty)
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

    # === Управление существующей сеткой ===
    levels_data = grid_info.get("levels", [])
    g_step = grid_info.get("grid_step", grid_step)
    updated = False
    inventory_qty = float(grid_info.get("inventory_qty", 0))

    for lvl_info in levels_data:
        status = lvl_info.get("status")

        if status == "buy_pending":
            open_orders = get_spot_open_orders(session, currency)
            order_ids = {o["orderId"] for o in open_orders}
            if lvl_info["buy_order_id"] not in order_ids:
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

        elif status == "sell_pending":
            open_orders = get_spot_open_orders(session, currency)
            order_ids = {o["orderId"] for o in open_orders}
            if lvl_info["sell_order_id"] not in order_ids:
                inventory_qty -= float(lvl_info["qty"])
                inventory_qty = max(0, inventory_qty)
                pnl_est = (g_step / lvl_info["price"]) * GRID_SIZE_USD
                logger.info(
                    f"[GRID] {currency}: sell filled, уровень {lvl_info['price']:.2f} "
                    f"завершён, ~${pnl_est:.3f} профит"
                )
                new_buy_price = lvl_info["price"]
                price_str = _format_price(new_buy_price, tick_size)
                qty = calc_order_qty(new_buy_price, GRID_SIZE_USD, qty_step, min_qty)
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


def _format_price(price: float, tick_size: float) -> str:
    """Округлить цену до tick_size."""
    from decimal import Decimal, ROUND_DOWN
    d_tick = Decimal(str(tick_size))
    d_price = Decimal(str(price))
    result = (d_price / d_tick).to_integral_value(rounding=ROUND_DOWN) * d_tick
    return f"{result:f}"
