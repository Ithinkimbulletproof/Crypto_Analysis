"""
Исполнение ордеров на Bybit: чистая арифметика и контракты `bybit_executor`.

Файл на 1166 строк, через который проходят ВСЕ реальные деньги, до сих пор
не имел ни одного теста. Здесь покрыто то, что можно проверить без сети:

* округление qty/цены до шага биржи (неверное даёт ErrCode 170137);
* дотягивание notional до минимума округлением ВВЕРХ;
* отодвигание SL/TP на верную сторону от цены;
* разбор кода ошибки биржи (раньше было ``"10005" in str(e)`` — код мог
  совпасть с ценой или orderId в тексте сообщения);
* контракт `close_position`: раньше ВСЕ четыре ветки возвращали None,
  и вызывающий код не мог отличить «позиции нет» от «закрыть не удалось»;
* отсутствие ретраев на торговых вызовах (ретрай на таймауте отправки
  ордера — это второй ордер на бирже, а не повтор чтения).

Сессия всюду — заглушка; сетевых вызовов нет.
"""

from __future__ import annotations

from unittest import mock

import pytest

from crypto_analysis.trading import bybit_executor as bx

# ════════════════════════════════════════════════════════════════
# Округление до шага биржи
# ════════════════════════════════════════════════════════════════


class TestStepRounding:
    @pytest.mark.parametrize(
        ("value", "step", "expected"),
        [
            (1.23456, 0.001, "1.234"),
            (1.239, 0.001, "1.239"),
            (1.2399, 0.001, "1.239"),  # вниз, не к ближайшему
            (100.0, 0.01, "100.0"),
            (0.00012345, 0.00001, "0.00012"),
        ],
    )
    def test_round_step_floors(self, value, step, expected):
        assert bx._round_step(value, step) == expected

    def test_zero_step_returns_raw_string(self):
        assert bx._round_step(1.23456, 0) == "1.23456"
        assert bx._round_step(1.23456, -1) == "1.23456"

    def test_floor_to_step_is_exact_decimal(self):
        from decimal import Decimal

        assert bx.floor_to_step(1.23456, 0.001) == Decimal("1.234")
        assert bx.floor_to_step(0.29, 0.1) == Decimal("0.2")

    @pytest.mark.parametrize(
        ("value", "step", "expected"),
        [
            (1.23456, 0.001, "1.234"),
            (10.0, 0.01, "10"),  # без хвостовых нулей
            (0.5, 0.1, "0.5"),
            (0.0, 0.001, "0"),
            (-1.0, 0.001, "0"),
            (1.0, 0.0, "0"),
            (0.0005, 0.001, "0"),  # меньше шага → нечего продавать
        ],
    )
    def test_round_qty_to_lot_step(self, value, step, expected):
        assert bx._round_qty_to_lot_step(value, step) == expected


# ════════════════════════════════════════════════════════════════
# Расчёт qty под минимальный notional
# ════════════════════════════════════════════════════════════════


class TestCalcOrderQty:
    def test_notional_is_rounded_up_to_minimum(self):
        """$5 минимума при цене 100 → 0.05, а не 0.049 округлением вниз."""
        qty = bx.calc_order_qty(
            price=100.0,
            order_size_usd=5.0,
            qty_step=0.001,
            min_qty=0.001,
            min_notional=5.0,
        )
        assert qty == "0.05"
        assert float(qty) * 100.0 >= 5.0

    def test_notional_shortfall_is_topped_up(self):
        """Сумма заведомо ниже минимума — qty поднимается до него."""
        qty = bx.calc_order_qty(
            price=100.0,
            order_size_usd=1.0,
            qty_step=0.001,
            min_qty=0.001,
            min_notional=5.0,
        )
        assert float(qty) * 100.0 >= 5.0

    def test_qty_raised_to_min_qty(self):
        qty = bx.calc_order_qty(
            price=100_000.0,
            order_size_usd=1.0,
            qty_step=0.001,
            min_qty=0.01,
            min_notional=0.0,
        )
        assert float(qty) >= 0.01

    def test_nonpositive_price_returns_none(self):
        assert bx.calc_order_qty(price=0.0) is None
        assert bx.calc_order_qty(price=-1.0) is None

    def test_large_order_is_not_inflated(self):
        qty = bx.calc_order_qty(
            price=100.0,
            order_size_usd=1000.0,
            qty_step=0.001,
            min_qty=0.001,
            min_notional=5.0,
        )
        assert float(qty) == pytest.approx(10.0)


# ════════════════════════════════════════════════════════════════
# Символы Bybit
# ════════════════════════════════════════════════════════════════


class TestSymbolMapping:
    @pytest.mark.parametrize(
        ("currency", "expected"),
        [
            ("BTC_USDT", "BTCUSDT"),
            ("BTC/USDT", "BTCUSDT"),
            ("ETH_USDT", "ETHUSDT"),
            ("PEPE_USDT", "1000PEPEUSDT"),
            ("SHIB_USDT", "1000SHIBUSDT"),
            ("FLOKI_USDT", "1000FLOKIUSDT"),
            ("BONK_USDT", "1000BONKUSDT"),
        ],
    )
    def test_to_bybit_symbol(self, currency, expected):
        assert bx._to_bybit_symbol(currency) == expected

    def test_regular_altcoin_gets_no_prefix(self):
        assert bx._to_bybit_symbol("SOL_USDT") == "SOLUSDT"


# ════════════════════════════════════════════════════════════════
# SL/TP на верной стороне от цены
# ════════════════════════════════════════════════════════════════


class TestClampSlTp:
    def test_long_pushes_both_levels_to_correct_sides(self):
        sl, tp = bx.clamp_sl_tp("LONG", price=100.0, sl_price=101.0, tp_price=99.0)
        assert sl == pytest.approx(100.0 * (1 - bx.TP_SL_MIN_GAP_PCT))
        assert tp == pytest.approx(100.0 * (1 + bx.TP_SL_MIN_GAP_PCT))
        assert sl == pytest.approx(99.8)
        assert tp == pytest.approx(100.2)

    def test_short_is_mirrored(self):
        sl, tp = bx.clamp_sl_tp("SHORT", price=100.0, sl_price=99.0, tp_price=101.0)
        assert sl == pytest.approx(100.2)
        assert tp == pytest.approx(99.8)

    def test_correct_levels_are_untouched(self):
        sl, tp = bx.clamp_sl_tp("LONG", price=100.0, sl_price=95.0, tp_price=105.0)
        assert (sl, tp) == (95.0, 105.0)

        sl, tp = bx.clamp_sl_tp("SHORT", price=100.0, sl_price=105.0, tp_price=95.0)
        assert (sl, tp) == (105.0, 95.0)

    @pytest.mark.parametrize("direction", ["HOLD", "", "long"])
    def test_unknown_direction_is_passthrough(self, direction):
        assert bx.clamp_sl_tp(direction, 100.0, 101.0, 99.0) == (101.0, 99.0)

    def test_nonpositive_price_is_passthrough(self):
        assert bx.clamp_sl_tp("LONG", 0.0, 101.0, 99.0) == (101.0, 99.0)
        assert bx.clamp_sl_tp("LONG", -5.0, 101.0, 99.0) == (101.0, 99.0)

    def test_none_levels_survive(self):
        sl, tp = bx.clamp_sl_tp("LONG", 100.0, None, None)
        assert sl is None
        assert tp is None


# ════════════════════════════════════════════════════════════════
# Код ошибки биржи
# ════════════════════════════════════════════════════════════════


class _ExcWithStatus(Exception):
    def __init__(self, message: str, status_code):
        super().__init__(message)
        self.status_code = status_code


class TestErrCode:
    def test_reads_status_code_attribute(self):
        assert bx._err_code(_ExcWithStatus("anything", 110007)) == 110007

    def test_reads_marker_from_message(self):
        assert bx._err_code(Exception("request failed (ErrCode: 10005) ...")) == 10005
        assert bx._err_code(Exception("retCode=110043 leverage not modified")) == 110043

    def test_does_not_match_stray_digits(self):
        """«qty=110005» без маркера — это не код ошибки, а объём.

        Раньше проверка была ``"10005" in str(e)``, и такое сообщение
        классифицировалось как «недостаточно маржи».
        """
        assert bx._err_code(Exception("order rejected: qty=110005 too large")) is None

    def test_no_code_at_all(self):
        assert bx._err_code(Exception("connection reset by peer")) is None

    def test_non_numeric_attribute_falls_through_to_message(self):
        exc = _ExcWithStatus("ErrCode: 34040 not modified", "not-a-number")
        assert bx._err_code(exc) == 34040


# ════════════════════════════════════════════════════════════════
# close_position: контракт ok/reason
# ════════════════════════════════════════════════════════════════


class _FakeSession:
    """Заглушка pybit-сессии: считает вызовы place_order."""

    def __init__(self, ret_code: int = 0, raise_on_order: Exception | None = None):
        self.ret_code = ret_code
        self.raise_on_order = raise_on_order
        self.place_order_calls: list[dict] = []

    def place_order(self, **kwargs):
        self.place_order_calls.append(kwargs)
        if self.raise_on_order is not None:
            raise self.raise_on_order
        return {
            "retCode": self.ret_code,
            "retMsg": "OK" if self.ret_code == 0 else "rejected",
            "result": {"orderId": "ORD-1"},
        }


@pytest.fixture
def patched_market(monkeypatch):
    """get_position/get_instrument_info подменены — сети нет."""
    state = {"position": {"size": 1.0, "side": "Buy", "entry_price": 100.0}}
    monkeypatch.setattr(bx, "get_position", lambda s, c: state["position"])
    monkeypatch.setattr(bx, "get_instrument_info", lambda s, c: {"qty_step": 0.001})
    return state


class TestClosePositionContract:
    def test_no_session(self):
        res = bx.close_position(None, "BTC_USDT")
        assert res["ok"] is False
        assert res["reason"] == "no_session"

    def test_unknown_position_is_not_treated_as_empty(self, patched_market, monkeypatch):
        """get_position() -> None означает ошибку API, а не «позиции нет».

        Раньше обе ситуации сваливались в одну ветку, и журнал помечал
        сделку закрытой, пока позиция оставалась на бирже.
        """
        monkeypatch.setattr(bx, "get_position", lambda s, c: None)
        session = _FakeSession()
        res = bx.close_position(session, "BTC_USDT")
        assert res["ok"] is False
        assert res["reason"] == "position_unknown"
        assert session.place_order_calls == []

    def test_zero_size_is_no_position(self, patched_market):
        patched_market["position"] = {"size": 0, "side": "Buy", "entry_price": 0.0}
        session = _FakeSession()
        res = bx.close_position(session, "BTC_USDT")
        assert res["ok"] is True
        assert res["reason"] == "no_position"
        assert session.place_order_calls == []

    def test_exchange_rejection(self, patched_market):
        session = _FakeSession(ret_code=110007)
        res = bx.close_position(session, "BTC_USDT")
        assert res["ok"] is False
        assert res["reason"].startswith("retCode=")

    def test_success(self, patched_market):
        session = _FakeSession(ret_code=0)
        res = bx.close_position(session, "BTC_USDT")
        assert res["ok"] is True
        assert res["reason"] == "closed"
        assert res["order_id"] == "ORD-1"

        call = session.place_order_calls[0]
        assert call["orderLinkId"], "ордер ушёл без ключа идемпотентности"
        assert call["reduceOnly"] is True
        assert call["side"] == "Sell"  # закрываем длинную позицию

    def test_exception_is_reported_not_raised(self, patched_market):
        session = _FakeSession(raise_on_order=RuntimeError("read timeout"))
        res = bx.close_position(session, "BTC_USDT")
        assert res["ok"] is False
        assert res["reason"].startswith("exception:")

    def test_order_is_sent_exactly_once_on_timeout(self, patched_market):
        """Регрессия на снятый ретрай.

        Ретрай на таймауте ОТПРАВКИ ордера — это второй ордер на бирже:
        первый мог исполниться, а ответ потеряться. Торговые вызовы больше
        не заворачиваются в `_with_retry`.
        """
        session = _FakeSession(raise_on_order=TimeoutError("read timed out"))
        bx.close_position(session, "BTC_USDT")
        assert len(session.place_order_calls) == 1, (
            f"place_order вызван {len(session.place_order_calls)} раз(а) — "
            "вернулся ретрай на торговом вызове"
        )


class TestRetryScopeIsReadOnly:
    def test_with_retry_docstring_limits_scope(self):
        doc = bx._with_retry.__doc__ or ""
        assert "read" in doc.lower() or "чтен" in doc.lower(), (
            "докстринга _with_retry обязана явно ограничивать применение read-only запросами"
        )


# ════════════════════════════════════════════════════════════════
# sell_all_to_usdt
# ════════════════════════════════════════════════════════════════


class TestSellAllToUsdt:
    @pytest.fixture
    def patched_balance(self, monkeypatch):
        monkeypatch.setattr(bx, "get_session", lambda *a, **kw: _FakeSession())
        monkeypatch.setattr(
            bx,
            "get_full_account_balance",
            lambda: {
                "coins": [
                    {"coin": "USDT", "wallet_balance": 500.0, "usd_value": 500.0},
                    {"coin": "BTC", "wallet_balance": 0.01, "usd_value": 600.0},
                    {"coin": "ETH", "wallet_balance": 1.0, "usd_value": 3000.0},
                    {"coin": "DOGE", "wallet_balance": 2.0, "usd_value": 0.3},
                ]
            },
        )
        monkeypatch.setattr(
            bx,
            "get_spot_instrument_info",
            lambda s, c: {"qty_step": 0.0001, "min_qty": 0.0},
        )

    def test_dry_run_keeps_btc_and_usdt(self, patched_balance):
        sold = bx.sell_all_to_usdt(dry_run=True)
        assert "USDT" not in sold
        assert "BTC" not in sold
        assert "ETH" in sold

    def test_dust_below_minimum_is_skipped(self, patched_balance):
        sold = bx.sell_all_to_usdt(dry_run=True)
        assert "DOGE" not in sold, f"монета дешевле ${bx.MIN_USD_TO_SELL} не должна продаваться"

    def test_dry_run_sends_no_orders(self, patched_balance):
        with mock.patch.object(bx, "place_spot_market_order") as place:
            bx.sell_all_to_usdt(dry_run=True)
            assert place.call_count == 0, "dry-run отправил реальный ордер"

    def test_keep_list_contains_quote_and_hold(self):
        assert "USDT" in bx.SELL_ALL_KEEP_COINS
        assert "BTC" in bx.SELL_ALL_KEEP_COINS
