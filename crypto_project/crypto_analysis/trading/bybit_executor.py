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
import time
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
BYBIT_ERR_NOT_MODIFIED = 34040

# Кэш рабочей сессии (после успешной проверки в make_predictions — primary или fallback)
_cached_session = None


def set_working_session(session) -> None:
    """Запомнить сессию, с которой удалось подключиться (для последующих вызовов get_session())."""
    global _cached_session
    _cached_session = session

# Размер ордера по умолчанию
DEFAULT_ORDER_SIZE_USD = 5.0

def _is_configured() -> bool:
    """Проверить, настроен ли Bybit API (хотя бы один ключ)."""
    return bool(BYBIT_API_KEY and BYBIT_API_SECRET) or bool(BYBIT_API_KEY_2 and BYBIT_API_SECRET_2)


def _is_fallback_configured() -> bool:
    """Есть ли второй ключ для fallback при Unmatched IP."""
    return bool(BYBIT_API_KEY_2 and BYBIT_API_SECRET_2)


# На Bybit для дешёвых мем-коинов linear perpetual идёт как 1000XXXUSDT
BYBIT_1000_PREFIX_BASE = {"PEPE", "SHIB", "FLOKI", "BONK"}


def _to_bybit_symbol(currency: str) -> str:
    """Преобразовать наш формат валюты в символ Bybit (BTC_USDT -> BTCUSDT).
    Для мем-коинов — 1000PEPEUSDT и т.д."""
    raw = currency.replace("_", "").replace("/", "")
    base = raw.removesuffix("USDT")
    if base in BYBIT_1000_PREFIX_BASE:
        return "1000" + raw
    return raw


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
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        # recv_window: окно в мс, в котором сервер принимает запрос (по умолчанию 5000).
        # При ReadTimeout (15s) повторный запрос приходит с уже «устаревшим» timestamp → 10002.
        # Увеличиваем до 30s, чтобы ретраи после таймаута не падали по timestamp.
        session = HTTP(
            api_key=key,
            api_secret=secret,
            testnet=BYBIT_TESTNET,
            force_retry=True,   # pybit: retry on ConnectionError/ReadTimeout/SSLError
            timeout=25,        # читать ответ до 25s — реже обрыв по ReadTimeout
            recv_window=30000, # 30s — ретраи после таймаута не вылетают с 10002
        )
        # Retry на уровне requests: повтор при RemoteDisconnected / connection aborted
        retry = Retry(
            total=3,
            connect=2,
            read=2,
            backoff_factor=1.5,
            status_forcelist=(500, 502, 503, 504),
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.client.mount("https://", adapter)
        session.client.mount("http://", adapter)

        if use_secondary:
            logger.info("[BYBIT] Используется второй API-ключ (fallback)")
        return session
    except ImportError:
        logger.error("[BYBIT] pybit не установлен. pip install pybit")
        return None
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка создания сессии ({label}): {e}")
        return None


_TRANSIENT_MARKERS = (
    "remotedisconnected",
    "connection aborted",
    "connectionreset",
    "brokenpipeerror",
    "max retries exceeded",
    "readtimeout",
    "connecttimeout",
)


def _with_retry(api_call, *args, max_retries: int = 2, base_delay: float = 1.5,
                label: str = "api_call", **kwargs):
    """
    Обёртка для Bybit API-вызовов с retry при transient ошибках соединения.
    Не повторяет бизнес-ошибки (retCode != 0) — только сетевые обрывы.
    """
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return api_call(*args, **kwargs)
        except Exception as e:
            last_exc = e
            err_lower = str(e).lower()
            is_transient = any(m in err_lower for m in _TRANSIENT_MARKERS)
            if is_transient and attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    f"[BYBIT] {label}: transient error (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retry in {delay:.1f}s — {e}"
                )
                time.sleep(delay)
                continue
            raise
    raise last_exc


def get_current_price(session, currency: str) -> float | None:
    """Получить текущую цену инструмента."""
    symbol = _to_bybit_symbol(currency)
    try:
        result = _with_retry(
            session.get_tickers,
            category="linear", symbol=symbol,
            label=f"get_current_price({symbol})",
        )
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
        result = _with_retry(
            session.get_instruments_info,
            category="linear", symbol=symbol,
            label=f"get_instrument_info({symbol})",
        )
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
    min_notional: float = 5.0,
) -> str | None:
    """
    Рассчитать qty для ордера на заданную сумму в USD.
    Гарантирует: qty >= min_qty И qty * price >= min_notional (обычно $5 на Bybit).
    Возвращает строку с правильным округлением, или None если невозможно.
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
        rounded = _round_step(min_qty, qty_step)

    # Гарантируем min_notional (Bybit требует notional >= $5)
    notional = float(rounded) * price
    if min_notional > 0 and notional < min_notional:
        needed_qty = min_notional / price
        # Округляем ВВЕРХ до qty_step
        if qty_step > 0:
            d_step = Decimal(str(qty_step))
            d_needed = Decimal(str(needed_qty))
            import math as _math
            rounded_up = float(Decimal(str(_math.ceil(float(d_needed / d_step)))) * d_step)
            rounded = _round_step(max(rounded_up, min_qty), qty_step)
        else:
            rounded = _round_step(max(needed_qty, min_qty), qty_step)
        logger.info(
            f"[BYBIT] Notional ${notional:.2f} < min ${min_notional:.0f}, "
            f"увеличен qty → {rounded} (notional=${float(rounded) * price:.2f})"
        )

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
        result = _with_retry(
            session.place_order,
            label=f"place_market_order({symbol})",
            **params,
        )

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
        if "110007" in str(e):
            logger.error(
                "[BYBIT] 110007 = недостаточно маржи/баланса для ордера. "
                "Увеличьте баланс USDT или уменьшите размер ордера/плечо."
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
        info = get_instrument_info(session, currency)
        qty_step = info["qty_step"] if info else 0.001
        qty = _round_step(abs(pos["size"]), qty_step)

        result = _with_retry(
            session.place_order,
            category="linear",
            symbol=symbol,
            side=close_side,
            orderType="Market",
            qty=qty,
            reduceOnly=True,
            positionIdx=0,  # one-way mode
            label=f"close_position({symbol})",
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
        result = _with_retry(
            session.get_positions,
            category="linear", symbol=symbol,
            label=f"get_position({symbol})",
        )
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
        result = _with_retry(
            session.get_wallet_balance,
            accountType="UNIFIED", coin="USDT",
            label="get_wallet_balance",
        )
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
        err_str = str(e)
        if "110043" in err_str:
            logger.debug(f"[BYBIT] Плечо {symbol} уже {leverage}x (110043)")
            return True
        elif "10005" in err_str:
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

    # 3. Рассчитать qty (с учётом min_notional — обычно $5 на Bybit)
    qty = calc_order_qty(
        price=price,
        order_size_usd=order_size_usd,
        qty_step=info["qty_step"],
        min_qty=info["min_qty"],
        min_notional=info.get("min_notional", 5.0),
    )
    if not qty:
        return None

    # 3b. Проверка достаточности маржи (избегаем 110007 "ab not enough")
    notional = float(qty) * price
    required_margin = notional / leverage
    balance_data = get_wallet_balance(session)
    available = balance_data["available"] if balance_data else 0.0
    if required_margin > available:
        logger.warning(
            f"[BYBIT] Недостаточно маржи для {currency}: нужно ~${required_margin:.2f} "
            f"(qty={qty}, notional=${notional:.2f}, leverage={leverage}x), доступно ${available:.2f}"
        )
        return None

    # 4. Плечо (не выше лимита инструмента)
    max_lev = max(1, int(info.get("max_leverage", 1)))
    if leverage > max_lev:
        logger.warning(
            f"[BYBIT] {currency}: leverage {leverage}x > max {max_lev}x, ограничиваем до {max_lev}x"
        )
        leverage = max_lev
    set_leverage(session, currency, leverage=leverage)

    # 5. Проверяем TP/SL валидность относительно ТЕКУЩЕЙ цены
    #    (цена могла измениться за время расчёта сигнала)
    if direction == "SHORT" and tp_price and tp_price >= price:
        old_tp = tp_price
        tp_price = price * 0.998  # TP чуть ниже текущей цены
        logger.warning(
            f"[BYBIT] TP {old_tp:.2f} >= текущей цены {price:.2f} для SHORT. "
            f"Скорректирован → {tp_price:.2f}"
        )
    elif direction == "LONG" and tp_price and tp_price <= price:
        old_tp = tp_price
        tp_price = price * 1.002
        logger.warning(
            f"[BYBIT] TP {old_tp:.2f} <= текущей цены {price:.2f} для LONG. "
            f"Скорректирован → {tp_price:.2f}"
        )

    if direction == "SHORT" and sl_price and sl_price <= price:
        old_sl = sl_price
        sl_price = price * 1.002
        logger.warning(
            f"[BYBIT] SL {old_sl:.2f} <= текущей цены {price:.2f} для SHORT. "
            f"Скорректирован → {sl_price:.2f}"
        )
    elif direction == "LONG" and sl_price and sl_price >= price:
        old_sl = sl_price
        sl_price = price * 0.998
        logger.warning(
            f"[BYBIT] SL {old_sl:.2f} >= текущей цены {price:.2f} для LONG. "
            f"Скорректирован → {sl_price:.2f}"
        )

    # 6. Ордер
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
        result["entry_price"] = price
        result["order_size_usd"] = float(qty) * price
        result["info"] = info

    return result


def update_trading_stop(
    currency: str,
    sl_price: float,
    tp_price: float | None = None,
) -> bool:
    """
    Обновить SL/TP на открытой позиции через set_trading_stop.
    tp_price=None — убрать TP с биржи (позиция продолжает жить с trailing SL).
    """
    session = get_session()
    if not session:
        return False

    symbol = _to_bybit_symbol(currency)

    try:
        info = get_instrument_info(session, currency)
        tick_size = info["tick_size"] if info else 0.01

        params = {
            "category": "linear",
            "symbol": symbol,
            "stopLoss": _round_step(sl_price, tick_size),
            "slTriggerBy": "MarkPrice",
        }
        if tp_price is not None:
            params["takeProfit"] = _round_step(tp_price, tick_size)
            params["tpTriggerBy"] = "MarkPrice"
        else:
            params["takeProfit"] = "0"

        result = session.set_trading_stop(**params)
        if result["retCode"] == 0:
            logger.info(
                f"[BYBIT] Trading stop обновлён {symbol}: "
                f"SL={sl_price}, TP={tp_price}"
            )
            return True
        elif result.get("retCode") == BYBIT_ERR_NOT_MODIFIED:
            logger.debug(
                f"[BYBIT] Trading stop без изменений {symbol}: "
                f"SL={sl_price}, TP={tp_price} (code={BYBIT_ERR_NOT_MODIFIED})"
            )
            return True
        else:
            logger.error(
                f"[BYBIT] Ошибка set_trading_stop: "
                f"{result['retMsg']} (code={result['retCode']})"
            )
            return False
    except Exception as e:
        # Bybit retCode=34040: стоп уже установлен на эти же значения.
        # pybit иногда выбрасывает это как исключение InvalidRequestError.
        err_text = str(e)
        if f"ErrCode: {BYBIT_ERR_NOT_MODIFIED}" in err_text or "not modified" in err_text.lower():
            logger.debug(
                f"[BYBIT] Trading stop без изменений {symbol}: "
                f"SL={sl_price}, TP={tp_price} (code={BYBIT_ERR_NOT_MODIFIED})"
            )
            return True
        logger.error(
            f"[BYBIT] Ошибка update_trading_stop({symbol}): {e}",
            exc_info=True,
        )
        return False


def place_spot_market_order(
    session,
    currency: str,
    side: str,
    qty: str,
) -> dict | None:
    """
    Разместить рыночный спотовый ордер.
    side: "Buy" или "Sell", qty: в базовой валюте (например 0.001 BTC).
    """
    if not session:
        return None
    symbol = _to_bybit_symbol(currency)
    try:
        result = _with_retry(
            session.place_order,
            category="spot",
            symbol=symbol,
            side=side,
            orderType="Market",
            qty=qty,
            marketUnit="baseCoin",
            timeInForce="IOC",
            label=f"place_spot_market_order({symbol})",
        )
        if result["retCode"] == 0:
            return {"order_id": result["result"]["orderId"], "symbol": symbol}
        logger.error(f"[BYBIT] Ошибка spot ордера: {result['retMsg']}")
        return None
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка place_spot_market_order({symbol}): {e}")
        return None


def place_spot_limit_order(
    session,
    currency: str,
    side: str,
    qty: str,
    price: str,
) -> dict | None:
    """Лимитный ордер на споте. side: 'Buy'/'Sell', qty/price — строки."""
    if not session:
        return None
    symbol = _to_bybit_symbol(currency)
    try:
        result = _with_retry(
            session.place_order,
            category="spot",
            symbol=symbol,
            side=side,
            orderType="Limit",
            qty=qty,
            price=price,
            timeInForce="GTC",
            label=f"place_spot_limit_order({symbol})",
        )
        if result["retCode"] == 0:
            oid = result["result"]["orderId"]
            logger.info(f"[BYBIT] Spot limit {side} {symbol} qty={qty} price={price} → {oid}")
            return {"order_id": oid, "symbol": symbol}
        logger.error(f"[BYBIT] Ошибка spot limit: {result['retMsg']}")
        return None
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка place_spot_limit_order({symbol}): {e}")
        return None


def cancel_spot_order(session, currency: str, order_id: str) -> bool:
    """Отменить спотовый ордер по ID."""
    if not session:
        return False
    symbol = _to_bybit_symbol(currency)
    try:
        result = session.cancel_order(category="spot", symbol=symbol, orderId=order_id)
        if result["retCode"] == 0:
            return True
        logger.warning(f"[BYBIT] Ошибка отмены spot ордера {order_id}: {result['retMsg']}")
        return False
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка cancel_spot_order({symbol}, {order_id}): {e}")
        return False


def get_spot_open_orders(session, currency: str) -> list[dict]:
    """Список открытых спотовых ордеров по паре."""
    if not session:
        return []
    symbol = _to_bybit_symbol(currency)
    try:
        result = session.get_open_orders(category="spot", symbol=symbol)
        if result["retCode"] == 0:
            return result["result"].get("list", [])
        return []
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_spot_open_orders({symbol}): {e}")
        return []


def get_spot_order_detail(session, currency: str, order_id: str) -> dict | None:
    """
    Получить детали спотового ордера по ID (из истории).
    Возвращает статус: Filled, Cancelled, PartiallyFilled, New, Rejected и т.д.
    """
    if not session:
        return None
    symbol = _to_bybit_symbol(currency)
    try:
        result = _with_retry(
            session.get_order_history,
            category="spot", symbol=symbol, orderId=order_id,
            label=f"get_spot_order_detail({symbol}, {order_id})",
        )
        if result["retCode"] == 0 and result["result"].get("list"):
            order = result["result"]["list"][0]
            return {
                "order_id": order["orderId"],
                "status": order["orderStatus"],
                "cum_exec_qty": float(order.get("cumExecQty", 0)),
                "avg_price": float(order.get("avgPrice", 0)),
            }
        return None
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_spot_order_detail({symbol}, {order_id}): {e}")
        return None


def cancel_all_spot_orders(session, currency: str) -> int:
    """Отменить все спотовые ордера по паре. Возвращает кол-во отменённых."""
    orders = get_spot_open_orders(session, currency)
    cancelled = 0
    for o in orders:
        if cancel_spot_order(session, currency, o["orderId"]):
            cancelled += 1
    return cancelled


def get_spot_instrument_info(session, currency: str) -> dict | None:
    """Параметры спотового инструмента: min_qty, qty_step, tick_size."""
    symbol = _to_bybit_symbol(currency)
    try:
        result = _with_retry(
            session.get_instruments_info,
            category="spot", symbol=symbol,
            label=f"get_spot_instrument_info({symbol})",
        )
        if result["retCode"] != 0 or not result["result"]["list"]:
            return None
        info = result["result"]["list"][0]
        lot = info["lotSizeFilter"]
        pf = info["priceFilter"]
        return {
            "min_qty": float(lot.get("minOrderQty", 0)),
            # Для Spot шаг количества корректно брать из qtyStep (basePrecision только fallback)
            "qty_step": float(lot.get("qtyStep", lot.get("basePrecision", 0.001))),
            "tick_size": float(pf.get("tickSize", 0.01)),
            "min_notional": float(lot.get("minNotionalValue", lot.get("minOrderAmt", 1))),
        }
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_spot_instrument_info({symbol}): {e}")
        return None


def get_coin_balance(coin: str = "BTC") -> float:
    """Получить баланс монеты (например BTC) на Unified счёте."""
    session = get_session()
    if not session:
        return 0.0
    try:
        result = _with_retry(
            session.get_wallet_balance,
            accountType="UNIFIED",
            coin=coin,
            label=f"get_coin_balance({coin})",
        )
        if result["retCode"] != 0 or not result["result"]["list"]:
            return 0.0
        for c in result["result"]["list"][0].get("coin", []):
            if c.get("coin") == coin:
                return float(c.get("walletBalance", 0) or 0)
        return 0.0
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_coin_balance({coin}): {e}")
        return 0.0


def get_coin_available_balance(coin: str = "BTC") -> float:
    """Доступный баланс монеты (walletBalance - locked) для sell без 170131."""
    session = get_session()
    if not session:
        return 0.0
    try:
        result = _with_retry(
            session.get_wallet_balance,
            accountType="UNIFIED",
            coin=coin,
            label=f"get_coin_available_balance({coin})",
        )
        if result["retCode"] != 0 or not result["result"]["list"]:
            return 0.0
        for c in result["result"]["list"][0].get("coin", []):
            if c.get("coin") == coin:
                wallet = float(c.get("walletBalance", 0) or 0)
                locked = float(c.get("locked", 0) or 0)
                return max(0.0, wallet - locked)
        return 0.0
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_coin_available_balance({coin}): {e}")
        return 0.0


def get_funding_rate(currency: str) -> float | None:
    """Получить текущий funding rate с Bybit."""
    session = get_session()
    if not session:
        return None

    symbol = _to_bybit_symbol(currency)
    try:
        result = _with_retry(
            session.get_tickers,
            category="linear", symbol=symbol,
            label=f"get_funding_rate({symbol})",
        )
        if result["retCode"] == 0 and result["result"]["list"]:
            return float(result["result"]["list"][0]["fundingRate"])
        logger.error(f"[BYBIT] Ошибка получения funding rate {symbol}: {result}")
        return None
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_funding_rate({symbol}): {e}")
        return None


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


def get_recent_closed_pnl(currency: str, limit: int = 5) -> dict | None:
    """
    Получить последнюю закрытую сделку по инструменту (для определения реальной цены выхода).
    Returns: dict с avgExitPrice, closedPnl, side, updatedTime или None.
    """
    session = get_session()
    if not session:
        return None
    symbol = _to_bybit_symbol(currency)
    try:
        result = session.get_closed_pnl(
            category="linear",
            symbol=symbol,
            limit=limit,
        )
        if result.get("retCode") != 0:
            return None
        lst = result.get("result", {}).get("list", [])
        if not lst:
            return None
        # Список отсортирован по createdTime по убыванию — первая запись самая свежая
        rec = lst[0]
        return {
            "avgExitPrice": float(rec.get("avgExitPrice", 0) or 0),
            "closedPnl": float(rec.get("closedPnl", 0) or 0),
            "side": rec.get("side"),
            "updatedTime": int(rec.get("updatedTime", 0) or 0),
            "closedSize": float(rec.get("closedSize", 0) or 0),
        }
    except Exception as e:
        logger.debug(f"[BYBIT] get_recent_closed_pnl({symbol}): {e}")
        return None


def check_balance() -> dict | None:
    """Проверить баланс кошелька (только USDT)."""
    session = get_session()
    if not session:
        return None
    return get_wallet_balance(session)


def get_full_account_balance() -> dict | None:
    """
    Получить полный баланс UNIFIED-счёта в USD (все монеты: USDT, ARB, ADA и т.д.).
    Возвращает totalEquity, totalAvailableBalance и разбивку по монетам (coins).
    """
    session = get_session()
    if not session:
        return None
    try:
        result = _with_retry(
            session.get_wallet_balance,
            accountType="UNIFIED",
            label="get_wallet_balance(full)",
        )
        if result["retCode"] != 0 or not result.get("result", {}).get("list"):
            return None
        acc = result["result"]["list"][0]
        total_equity = float(acc.get("totalEquity") or 0)
        total_available = float(acc.get("totalAvailableBalance") or 0)
        coins = []
        for c in acc.get("coin", []):
            coin = c.get("coin") or ""
            wb = float(c.get("walletBalance") or 0)
            uv = float(c.get("usdValue") or 0)
            if coin and (wb > 0 or uv > 0):
                coins.append({
                    "coin": coin,
                    "wallet_balance": wb,
                    "usd_value": uv,
                })
        return {
            "total": total_equity,
            "available": total_available,
            "usdt_wallet": total_equity,
            "usdt_available": total_available,
            "coins": coins,
        }
    except Exception as e:
        logger.error(f"[BYBIT] Ошибка get_full_account_balance: {e}")
        return None


# Минимальная сумма в USD для попытки продажи (Bybit min order ~1 USDT)
MIN_USD_TO_SELL = 0.9


def _round_qty_to_lot_step(value: float, qty_step: float) -> str:
    """
    Округлить qty вниз до шага объёма (lot size) биржи.
    Bybit ErrCode 170137 = too many decimals — нужна эта округлённая qty.
    """
    if value <= 0 or qty_step <= 0:
        return "0"
    d = Decimal(str(value))
    step_d = Decimal(str(qty_step))
    n = (d / step_d).to_integral_value(rounding=ROUND_DOWN) * step_d
    if n <= 0:
        return "0"
    s = str(n).rstrip("0").rstrip(".")
    return s or "0"


def sell_all_to_usdt() -> list[str]:
    """
    Продать все монеты (кроме USDT) в USDT рыночными ордерами.
    Возвращает список монет, по которым ордер успешно отправлен (например ["ARB", "ADA"]).
    Монеты с балансом < MIN_USD_TO_SELL USD пропускаются.
    Qty округляется по lot size инструмента (избегаем ErrCode 170137).
    """
    session = get_session()
    if not session:
        return []
    data = get_full_account_balance()
    if not data or not data.get("coins"):
        return []
    sold = []
    for item in data["coins"]:
        coin = item.get("coin", "")
        if coin == "USDT":
            continue
        wb = item.get("wallet_balance") or 0
        uv = item.get("usd_value") or 0
        if wb <= 0:
            continue
        if uv < MIN_USD_TO_SELL:
            logger.info(f"[BYBIT] Пропуск {coin}: сумма ${uv:.2f} < ${MIN_USD_TO_SELL}")
            continue
        currency = f"{coin}_USDT"
        info = get_spot_instrument_info(session, currency)
        if info:
            qty_step = info.get("qty_step") or 0.001
            min_qty = info.get("min_qty") or 0
            qty = _round_qty_to_lot_step(wb, qty_step)
        else:
            qty = _round_qty_to_lot_step(wb, 0.01)
            min_qty = 0
        if not qty or qty == "0":
            continue
        if min_qty > 0 and float(qty) < min_qty:
            logger.info(f"[BYBIT] Пропуск {coin}: qty {qty} < min {min_qty}")
            continue
        try:
            res = place_spot_market_order(session, currency, "Sell", qty)
            if res:
                sold.append(coin)
                logger.info(f"[BYBIT] Продано {coin} -> USDT, qty={qty}")
            else:
                logger.warning(f"[BYBIT] Не удалось продать {coin} (qty={qty})")
        except Exception as e:
            logger.warning(f"[BYBIT] Ошибка продажи {coin}: {e}")
    return sold
