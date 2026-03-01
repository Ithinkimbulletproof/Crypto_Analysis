"""
Исполнение ордеров на Bybit через V5 API (pybit).

Функции:
  - get_session()        — создать сессию Bybit
  - get_current_price()  — текущая цена инструмента
  - get_instrument_info()— мин. qty, шаг цены, шаг qty
  - calc_order_qty()     — рассчитать qty из суммы $
  - place_market_order() — открыть позицию Market + SL/TP
  - close_position()     — закрыть открытую позицию
  - get_position()       — получить открытую позицию с биржи
  - get_wallet_balance() — баланс USDT

Конфигурация через .env:
  BYBIT_API_KEY=...
  BYBIT_API_SECRET=...
  BYBIT_TESTNET=True/False
"""

import logging
import math
from decimal import Decimal, ROUND_DOWN

from django.conf import settings

logger = logging.getLogger(__name__)

# Конфигурация — единый источник из Django settings
BYBIT_API_KEY = settings.BYBIT_API_KEY
BYBIT_API_SECRET = settings.BYBIT_API_SECRET
BYBIT_API_KEY_2 = getattr(settings, "BYBIT_API_KEY_2", "") or ""
BYBIT_API_SECRET_2 = getattr(settings, "BYBIT_API_SECRET_2", "") or ""
BYBIT_TESTNET = settings.BYBIT_TESTNET

# Код ошибки Bybit: IP не совпадает с привязкой ключа (например при VPN)
BYBIT_ERR_UNMATCHED_IP = 10010

# Кэш рабочей сессии (после успешной проверки в make_predictions — primary или fallback)
_cached_session = None


def set_working_session(session) -> None:
    """Запомнить сессию, с которой удалось подключиться (для последующих вызовов get_session())."""
    global _cached_session
    _cached_session = session

# Размер ордера по умолчанию
DEFAULT_ORDER_SIZE_USD = 5.0

# Маппинг валютных пар на символы Bybit
SYMBOL_MAP = {
    "BTC_USDT": "BTCUSDT",
    "SOL_USDT": "SOLUSDT",
    "XRP_USDT": "XRPUSDT",
    # slash variants
    "BTC/USDT": "BTCUSDT",
    "SOL/USDT": "SOLUSDT",
    "XRP/USDT": "XRPUSDT",
}


def _is_configured() -> bool:
    """Проверить, настроен ли Bybit API (хотя бы один ключ)."""
    return bool(BYBIT_API_KEY and BYBIT_API_SECRET) or bool(BYBIT_API_KEY_2 and BYBIT_API_SECRET_2)


def _is_fallback_configured() -> bool:
    """Есть ли второй ключ для fallback при Unmatched IP."""
    return bool(BYBIT_API_KEY_2 and BYBIT_API_SECRET_2)


def _to_bybit_symbol(currency: str) -> str:
    """Преобразовать наш формат валюты в символ Bybit."""
    symbol = SYMBOL_MAP.get(currency)
    if symbol:
        return symbol
    # Попробовать убрать разделители
    return currency.replace("_", "").replace("/", "")


def get_session(use_secondary: bool = False):
    """
    Создать или вернуть сессию Bybit.
    Если ранее была установлена рабочая сессия (set_working_session), возвращает её.
    use_secondary=True — принудительно второй ключ (для проверки при Unmatched IP).
    """
    global _cached_session
    if not use_secondary and _cached_session is not None:
        return _cached_session

    if use_secondary and _is_fallback_configured():
        key, secret = BYBIT_API_KEY_2, BYBIT_API_SECRET_2
        label = "fallback"
    elif BYBIT_API_KEY and BYBIT_API_SECRET:
        key, secret = BYBIT_API_KEY, BYBIT_API_SECRET
        label = "primary"
    else:
        logger.warning("[BYBIT] API не настроен — ключи отсутствуют")
        return None

    try:
        from pybit.unified_trading import HTTP
        session = HTTP(
            api_key=key,
            api_secret=secret,
            testnet=BYBIT_TESTNET,
        )
        if use_secondary:
            logger.info("[BYBIT] Используется второй API-ключ (fallback)")
        return session
    except ImportError:
        logger.error("[BYBIT] pybit не установлен. pip install pybit")
        return None
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка создания сессии ({label}): {e}")
        return None


def get_current_price(session, currency: str) -> float | None:
    """Получить текущую цену инструмента."""
    symbol = _to_bybit_symbol(currency)
    try:
        result = session.get_tickers(category="linear", symbol=symbol)
        if result["retCode"] == 0 and result["result"]["list"]:
            return float(result["result"]["list"][0]["lastPrice"])
        logger.error(f"[BYBIT] Ошибка получения цены {symbol}: {result}")
        return None
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_current_price({symbol}): {e}")
        return None


def get_instrument_info(session, currency: str) -> dict | None:
    """
    Получить параметры инструмента: мин. qty, шаг qty, шаг цены.
    Возвращает dict с ключами:
      min_qty, qty_step, min_notional, tick_size, max_leverage
    """
    symbol = _to_bybit_symbol(currency)
    try:
        result = session.get_instruments_info(category="linear", symbol=symbol)
        if result["retCode"] != 0 or not result["result"]["list"]:
            logger.error(f"[BYBIT] Ошибка получения info {symbol}: {result}")
            return None

        info = result["result"]["list"][0]
        lot = info["lotSizeFilter"]
        price_filter = info["priceFilter"]
        leverage = info.get("leverageFilter", {})

        return {
            "symbol": symbol,
            "min_qty": float(lot["minOrderQty"]),
            "max_qty": float(lot["maxOrderQty"]),
            "qty_step": float(lot["qtyStep"]),
            "min_notional": float(lot.get("minNotionalValue", 0)),
            "tick_size": float(price_filter["tickSize"]),
            "max_leverage": float(leverage.get("maxLeverage", 1)),
        }
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_instrument_info({symbol}): {e}")
        return None


def _round_step(value: float, step: float) -> str:
    """Округлить значение до ближайшего шага вниз, вернуть как строку."""
    if step <= 0:
        return str(value)
    d_step = Decimal(str(step))
    d_value = Decimal(str(value))
    # Определяем точность на основе шага
    result = (d_value / d_step).to_integral_value(rounding=ROUND_DOWN) * d_step
    # Форматирование без лишних нулей, но с сохранением точности шага
    return f"{result:f}"


def calc_order_qty(
    price: float,
    order_size_usd: float = DEFAULT_ORDER_SIZE_USD,
    qty_step: float = 0.001,
    min_qty: float = 0.001,
) -> str | None:
    """
    Рассчитать qty для ордера на заданную сумму в USD.
    Возвращает строку с правильным округлением, или None если qty < min.
    """
    if price <= 0:
        return None

    raw_qty = order_size_usd / price
    rounded = _round_step(raw_qty, qty_step)

    if float(rounded) < min_qty:
        logger.warning(
            f"[BYBIT] Рассчитанный qty ({rounded}) < min ({min_qty}). "
            f"Сумма ${order_size_usd} слишком мала для цены {price}"
        )
        # Используем минимальный размер ордера
        rounded = _round_step(min_qty, qty_step)

    return rounded


def place_market_order(
    session,
    currency: str,
    direction: str,
    qty: str,
    sl_price: float | None = None,
    tp_price: float | None = None,
    tick_size: float = 0.01,
) -> dict | None:
    """
    Разместить рыночный ордер с опциональными SL/TP.

    Args:
        session: сессия Bybit
        currency: валютная пара (BTC_USDT)
        direction: "LONG" или "SHORT"
        qty: размер позиции (строка)
        sl_price: цена стоп-лосса
        tp_price: цена тейк-профита
        tick_size: шаг цены инструмента

    Returns:
        dict с orderId и данными или None при ошибке
    """
    if not session:
        logger.error("[BYBIT] Нет сессии — ордер не выставлен")
        return None

    symbol = _to_bybit_symbol(currency)
    side = "Buy" if direction == "LONG" else "Sell"

    params = {
        "category": "linear",
        "symbol": symbol,
        "side": side,
        "orderType": "Market",
        "qty": qty,
        "positionIdx": 0,  # one-way mode
    }

    # Добавляем SL/TP
    if sl_price is not None:
        params["stopLoss"] = _round_step(sl_price, tick_size)
        params["slTriggerBy"] = "MarkPrice"
    if tp_price is not None:
        params["takeProfit"] = _round_step(tp_price, tick_size)
        params["tpTriggerBy"] = "MarkPrice"

    try:
        logger.info(
            f"[BYBIT] Выставляю ордер: {symbol} {side} qty={qty} "
            f"SL={sl_price} TP={tp_price}"
        )
        result = session.place_order(**params)

        if result["retCode"] == 0:
            order_id = result["result"]["orderId"]
            logger.info(f"[BYBIT] Ордер выставлен: {order_id}")
            return {
                "order_id": order_id,
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "raw_response": result,
            }
        else:
            logger.error(f"[BYBIT] Ошибка ордера: {result['retMsg']} (code={result['retCode']})")
            return None

    except Exception as e:
        logger.error(f"[BYBIT] Исключение при выставлении ордера: {e}", exc_info=True)
        if "10005" in str(e):
            logger.error(
                "[BYBIT] 10005 = нет прав на торговлю контрактами. "
                "Bybit → API Management → твой ключ → включи «Contract» (или «Trade» для деривативов)."
            )
        return None


def close_position(session, currency: str) -> dict | None:
    """
    Закрыть открытую позицию рыночным ордером.
    Автоматически определяет направление и размер.
    """
    if not session:
        return None

    symbol = _to_bybit_symbol(currency)

    try:
        # Получаем текущую позицию
        pos = get_position(session, currency)
        if not pos or pos["size"] == 0:
            logger.info(f"[BYBIT] Нет открытой позиции по {symbol}")
            return None

        # Закрываем в обратном направлении
        close_side = "Sell" if pos["side"] == "Buy" else "Buy"
        qty = _round_step(abs(pos["size"]), pos.get("qty_step", 0.001))

        result = session.place_order(
            category="linear",
            symbol=symbol,
            side=close_side,
            orderType="Market",
            qty=qty,
            reduceOnly=True,
            positionIdx=0,  # one-way mode
        )

        if result["retCode"] == 0:
            order_id = result["result"]["orderId"]
            logger.info(f"[BYBIT] Позиция закрыта: {order_id}")
            return {
                "order_id": order_id,
                "symbol": symbol,
                "side": close_side,
                "qty": qty,
                "raw_response": result,
            }
        else:
            logger.error(f"[BYBIT] Ошибка закрытия: {result['retMsg']}")
            return None

    except Exception as e:
        logger.error(f"[BYBIT] Ошибка закрытия позиции {symbol}: {e}", exc_info=True)
        return None


def get_position(session, currency: str) -> dict | None:
    """
    Получить текущую открытую позицию.
    Returns: dict с size, side, entry_price, unrealised_pnl или None.
    """
    if not session:
        return None

    symbol = _to_bybit_symbol(currency)
    try:
        result = session.get_positions(category="linear", symbol=symbol)
        if result["retCode"] != 0:
            logger.error(f"[BYBIT] Ошибка получения позиции: {result['retMsg']}")
            return None

        positions = result["result"]["list"]
        for pos in positions:
            size = float(pos["size"])
            if size > 0:
                return {
                    "symbol": symbol,
                    "side": pos["side"],
                    "size": size,
                    "entry_price": float(pos["avgPrice"]),
                    "unrealised_pnl": float(pos["unrealisedPnl"]),
                    "leverage": pos["leverage"],
                    "tp_price": float(pos["takeProfit"]) if pos["takeProfit"] else None,
                    "sl_price": float(pos["stopLoss"]) if pos["stopLoss"] else None,
                }

        return {"symbol": symbol, "side": None, "size": 0}

    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_position({symbol}): {e}", exc_info=True)
        return None


def get_wallet_balance(session) -> dict | None:
    """Получить баланс USDT кошелька."""
    if not session:
        return None

    try:
        result = session.get_wallet_balance(accountType="UNIFIED", coin="USDT")
        if result["retCode"] != 0:
            logger.error(f"[BYBIT] Ошибка баланса: {result['retMsg']}")
            return None

        accounts = result["result"]["list"]
        if not accounts:
            return None

        def _safe_float(v, default: float = 0.0) -> float:
            if v is None or v == "":
                return default
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        acc = accounts[0]

        # --- Только USDT (BTC не трогаем — долгосрочный холд) ---
        usdt_info = {}
        for coin_info in acc.get("coin", []):
            if coin_info.get("coin") == "USDT":
                usdt_info = coin_info
                break

        usdt_wallet = _safe_float(usdt_info.get("walletBalance"))
        usdt_equity = _safe_float(usdt_info.get("equity"))
        usdt_position_im = _safe_float(usdt_info.get("totalPositionIM"))
        usdt_order_im = _safe_float(usdt_info.get("totalOrderIM"))
        usdt_locked = _safe_float(usdt_info.get("locked"))
        usdt_upnl = _safe_float(usdt_info.get("unrealisedPnl"))

        # Доступно для ордеров = кошелёк - маржа позиций - маржа ордеров - заблок.
        usdt_available = usdt_wallet - usdt_position_im - usdt_order_im - usdt_locked

        return {
            "total": usdt_wallet,
            "available": usdt_available,
            "equity": usdt_equity,
            "unrealised_pnl": usdt_upnl,
            # Для лога
            "usdt_wallet": usdt_wallet,
            "usdt_available": usdt_available,
        }

    except Exception as e:
        # Ошибка 10010 = Unmatched IP (ключ привязан к другому IP, например при VPN) — пробросить для fallback
        if "10010" in str(e):
            logger.warning("[BYBIT] Unmatched IP (10010) — пробуем второй ключ")
            raise
        logger.error(f"[BYBIT] Ошибка get_wallet_balance: {e}", exc_info=True)
        return None


def set_leverage(session, currency: str, leverage: int = 1) -> bool:
    """Установить плечо для инструмента (по умолчанию 1x = без плеча)."""
    if not session:
        return False

    symbol = _to_bybit_symbol(currency)
    try:
        result = session.set_leverage(
            category="linear",
            symbol=symbol,
            buyLeverage=str(leverage),
            sellLeverage=str(leverage),
        )
        if result["retCode"] == 0:
            logger.info(f"[BYBIT] Плечо {symbol} установлено: {leverage}x")
            return True
        elif result["retCode"] == 110043:
            # "Set leverage not modified" — уже установлено
            return True
        elif result["retCode"] == 10005:
            logger.warning(
                "[BYBIT] set_leverage: нет прав (10005). "
                "Включи «Contract» в настройках API-ключа на Bybit. Пробуем выставить ордер без смены плеча."
            )
            return False
        else:
            logger.warning(f"[BYBIT] Ошибка set_leverage: {result['retMsg']}")
            return False
    except Exception as e:
        if "10005" in str(e):
            logger.warning(
                "[BYBIT] set_leverage: нет прав (10005). "
                "Включи «Contract» в настройках API-ключа. Пробуем ордер без смены плеча."
            )
        else:
            logger.error(f"[BYBIT] Ошибка set_leverage({symbol}): {e}")
        return False


# ============================================================
# Высокоуровневые функции
# ============================================================

def open_position(
    currency: str,
    direction: str,
    sl_price: float,
    tp_price: float,
    order_size_usd: float = DEFAULT_ORDER_SIZE_USD,
    leverage: int = 1,
) -> dict | None:
    """
    Полный цикл открытия позиции:
      1. Создать сессию
      2. Получить параметры инструмента
      3. Получить текущую цену
      4. Рассчитать qty
      5. Установить плечо (leverage)
      6. Выставить ордер с SL/TP

    Returns:
        dict с order_id, entry_price, qty, etc. или None при ошибке
    """
    session = get_session()
    if not session:
        return None

    # 1. Параметры инструмента
    info = get_instrument_info(session, currency)
    if not info:
        return None

    # 2. Текущая цена
    price = get_current_price(session, currency)
    if not price:
        return None

    # 3. Рассчитать qty
    qty = calc_order_qty(
        price=price,
        order_size_usd=order_size_usd,
        qty_step=info["qty_step"],
        min_qty=info["min_qty"],
    )
    if not qty:
        return None

    # 4. Плечо
    set_leverage(session, currency, leverage=leverage)

    # 5. Ордер
    result = place_market_order(
        session=session,
        currency=currency,
        direction=direction,
        qty=qty,
        sl_price=sl_price,
        tp_price=tp_price,
        tick_size=info["tick_size"],
    )

    if result:
        result["entry_price"] = price  # Приблизительная цена входа (маркет)
        result["order_size_usd"] = float(qty) * price
        result["info"] = info

    return result


def close_existing_position(currency: str) -> dict | None:
    """Закрыть существующую позицию на бирже."""
    session = get_session()
    if not session:
        return None
    return close_position(session, currency)


def check_exchange_position(currency: str) -> dict | None:
    """Проверить состояние позиции на бирже."""
    session = get_session()
    if not session:
        return None
    return get_position(session, currency)


def check_balance() -> dict | None:
    """Проверить баланс кошелька."""
    session = get_session()
    if not session:
        return None
    return get_wallet_balance(session)
