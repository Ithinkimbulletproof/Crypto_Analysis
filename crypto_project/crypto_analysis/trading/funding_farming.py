"""
Funding Rate Farming — delta-neutral стратегия для сбора funding rate.

Когда funding rate > 0.05%: SHORT linear + LONG spot (получаем funding, хедж по цене).
Когда rate падает ниже порога — закрываем обе ноги.

Работает параллельно с сигнальной торговлей. Не открывает funding farm,
если по этой паре уже есть направленная позиция.
При появлении сигнала — все farming-позиции закрываются автоматически,
освобождая капитал для направленного ордера (close_all_funding_farms).
"""

import json
from datetime import datetime, timezone
import logging
from pathlib import Path

from crypto_analysis.trading.bybit_executor import (
    get_session,
    get_funding_rate,
    get_current_price,
    get_instrument_info,
    check_balance,
    close_existing_position,
    place_spot_market_order,
    place_market_order,
    calc_order_qty,
    set_leverage,
)

logger = logging.getLogger(__name__)

FUNDING_FARM_THRESHOLD = 0.0005   # 0.05%
FUNDING_FARM_SIZE_USD = 5.0       # размер позиции в USD (для $10 депо)
FUNDING_FARM_POSITIONS_FILE = "data_exports/funding_farm_positions.json"


def get_funding_positions() -> dict:
    """Текущие открытые funding farm позиции {currency: {qty, opened_at}}."""
    path = Path(FUNDING_FARM_POSITIONS_FILE)
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"[FUNDING] Ошибка чтения позиций: {e}")
        return {}


def _save_positions(positions: dict) -> None:
    path = Path(FUNDING_FARM_POSITIONS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(positions, f, indent=2)
    except Exception as e:
        logger.warning(f"[FUNDING] Ошибка сохранения позиций: {e}")


def close_all_funding_farms() -> list[str]:
    """
    Экстренно закрыть все открытые funding farm позиции (обе ноги).
    Вызывается перед выставлением сигнального ордера, чтобы освободить капитал.
    Returns: список закрытых валют.
    """
    positions = get_funding_positions()
    if not positions:
        return []

    session = get_session()
    if not session:
        logger.warning("[FUNDING] Нет сессии — не удалось закрыть farming позиции")
        return []

    closed = []
    for currency, pos in list(positions.items()):
        qty = pos.get("qty", "0")
        try:
            close_existing_position(currency)
            place_spot_market_order(session, currency, "Sell", qty)
            closed.append(currency)
            logger.info(f"[FUNDING] Экстренно закрыт farming {currency} (освобождаем капитал)")
        except Exception as e:
            logger.error(f"[FUNDING] Ошибка закрытия farming {currency}: {e}")

    if closed:
        remaining = {k: v for k, v in positions.items() if k not in closed}
        _save_positions(remaining)

    return closed


def run_funding_farm_cycle(currencies: list[str], open_currencies: set[str]) -> dict:
    """
    Один цикл funding farming.
    currencies: список пар (BTC_USDT, ...)
    open_currencies: валюты с открытыми направленными позициями (пропускаем)

    Returns: {"opened": [...], "closed": [...], "skipped": [...]}
    """
    session = get_session()
    if not session:
        return {"opened": [], "closed": [], "skipped": []}

    positions = get_funding_positions()
    balance = check_balance()
    available = balance["available"] if balance else 0.0

    opened = []
    closed = []
    skipped = []

    for currency in currencies:
        if currency in open_currencies:
            skipped.append(f"{currency} (есть направленная позиция)")
            continue

        rate = get_funding_rate(currency)
        if rate is None:
            continue

        if currency in positions:
            # Есть открытый funding farm — проверяем, закрывать ли
            if abs(rate) < FUNDING_FARM_THRESHOLD:
                pos = positions[currency]
                qty = pos.get("qty", "0")
                close_existing_position(currency)
                spot_result = place_spot_market_order(session, currency, "Sell", qty)
                if spot_result:
                    del positions[currency]
                    _save_positions(positions)
                    closed.append(f"{currency} (rate={rate:.4%})")
                    logger.info(f"[FUNDING] Закрыт funding farm {currency}")
                else:
                    logger.warning(f"[FUNDING] Не удалось закрыть spot {currency}")
            continue

        # Нет позиции — открываем при rate > threshold
        if rate < FUNDING_FARM_THRESHOLD:
            continue

        # Нужно: spot_size_usd + margin для short (1x) = 2 * size.
        # Резерв не нужен — при появлении сигнала farming закрывается автоматически.
        required = 2 * FUNDING_FARM_SIZE_USD
        if available < required:
            skipped.append(f"{currency} (мало баланса: {available:.1f} < {required:.1f})")
            continue

        price = get_current_price(session, currency)
        if not price:
            continue

        info = get_instrument_info(session, currency)
        if not info:
            continue

        qty = calc_order_qty(
            price=price,
            order_size_usd=FUNDING_FARM_SIZE_USD,
            qty_step=info["qty_step"],
            min_qty=info["min_qty"],
        )
        if not qty:
            skipped.append(f"{currency} (qty < min)")
            continue

        # 1. BUY spot (hedge)
        spot_result = place_spot_market_order(session, currency, "Buy", qty)
        if not spot_result:
            logger.warning(f"[FUNDING] Не удалось купить spot {currency}")
            continue

        # 2. SHORT linear (получаем funding), плечо 1x для хеджа
        set_leverage(session, currency, 1)
        linear_result = place_market_order(
            session, currency, "SHORT", qty,
            sl_price=None, tp_price=None,
            tick_size=info["tick_size"],
        )
        if not linear_result:
            logger.warning(f"[FUNDING] Не удалось открыть short {currency}, откатываем spot")
            # Пытаемся продать обратно
            place_spot_market_order(session, currency, "Sell", qty)
            continue

        positions[currency] = {"qty": qty, "opened_at": datetime.now(timezone.utc).isoformat()}
        _save_positions(positions)
        opened.append(f"{currency} (rate={rate:.4%})")
        available -= required
        logger.info(f"[FUNDING] Открыт funding farm {currency} qty={qty} rate={rate:.4%}")

    return {"opened": opened, "closed": closed, "skipped": skipped}
