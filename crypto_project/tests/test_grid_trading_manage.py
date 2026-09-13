"""
Управление живой сеткой: `trading.grid_trading` (всё на заглушках сессии).

Что здесь закреплено:

* `_place_sell_for_level` — единый порядок действий вместо трёх скопированных
  блоков. Копии успели разойтись: в одной при нехватке баланса отменялся
  дальний buy БЕЗ повтора, в другой — с повтором, в третьей не отменялся
  вовсе. То есть одинаковая ситуация обрабатывалась по-разному в зависимости
  от того, каким путём цикл дошёл до уровня.
* `_record_closed_round` — круг логируется по ФАКТИЧЕСКИМ ценам и дописывается
  в CSV; при неизвестной цене исполнения берутся цены уровня и это помечается.
* `_reconcile_orphan_orders` — возвращает только ОСТАВШИЕСЯ открытыми ордера,
  а `_manage_existing_grid` не делает второй запрос за тот же цикл.

Сетевых вызовов нет: сессия — заглушка, а все обращения к бирже подменены.
"""

from __future__ import annotations

import csv

import pytest

from crypto_analysis.trading import grid_trading as gt


class _Session:
    """Минимальная заглушка спотовой сессии."""

    def __init__(self):
        self.calls: list[tuple[str, tuple, dict]] = []

    def __repr__(self):  # pragma: no cover — диагностика в отчёте pytest
        return f"<_Session calls={len(self.calls)}>"


def _level(price: float, qty: float = 1.0, **extra) -> dict:
    lvl = {
        "price": price,
        "qty": qty,
        "status": "bought",
        "buy_order_id": None,
        "sell_order_id": None,
    }
    lvl.update(extra)
    return lvl


# ════════════════════════════════════════════════════════════════
# _place_sell_for_level
# ════════════════════════════════════════════════════════════════


class TestPlaceSellForLevel:
    def _call(self, monkeypatch, *, lvl, open_orders=None, balance_qty="1", **patches):
        """Вызвать _place_sell_for_level с подменёнными обращениями к бирже."""
        monkeypatch.setattr(
            gt,
            "_get_sell_qty_by_balance",
            patches.get("get_qty", lambda *a, **kw: balance_qty),
        )
        monkeypatch.setattr(
            gt,
            "_cancel_farthest_buy_to_free_balance",
            patches.get("cancel_farthest", lambda *a, **kw: False),
        )
        monkeypatch.setattr(
            gt,
            "place_spot_limit_order",
            patches.get("place", lambda *a, **kw: {"order_id": "SELL-1"}),
        )
        return gt._place_sell_for_level(
            session=_Session(),
            currency="BTC_USDT",
            lvl_info=lvl,
            sell_price=101.0,
            tick_size=0.01,
            qty_step=0.001,
            min_qty=0.001,
            levels_data=[lvl],
            open_orders=open_orders or [],
            open_order_ids=set(),
            current_price=100.0,
        )

    def test_existing_exchange_sell_is_adopted(self, monkeypatch):
        """На бирже уже висит sell по целевой цене → новый НЕ ставится."""
        placed = []
        lvl = _level(100.0)
        existing = [{"orderId": "FOREIGN-9", "side": "Sell", "price": "101.00"}]

        changed = self._call(
            monkeypatch,
            lvl=lvl,
            open_orders=existing,
            place=lambda *a, **kw: placed.append(a) or {"order_id": "NEW"},
        )

        assert changed is True
        assert lvl["status"] == "sell_pending"
        assert lvl["sell_order_id"] == "FOREIGN-9"
        assert placed == [], "поверх уже висящего ордера поставлен второй"

    def test_insufficient_balance_cancels_farthest_buy_and_retries(self, monkeypatch):
        """Порядок: нет баланса → отменить дальний buy → ПОВТОРИТЬ расчёт qty."""
        lvl = _level(100.0)
        qty_calls = {"n": 0}
        cancel_calls = {"n": 0}

        def qty(*a, **kw):
            qty_calls["n"] += 1
            return None if qty_calls["n"] == 1 else "0.5"

        def cancel(*a, **kw):
            cancel_calls["n"] += 1
            return True

        changed = self._call(monkeypatch, lvl=lvl, get_qty=qty, cancel_farthest=cancel)

        assert cancel_calls["n"] == 1
        assert qty_calls["n"] == 2, "после отмены дальнего buy баланс не пересчитан"
        assert changed is True
        assert lvl["status"] == "sell_pending"
        assert lvl["sell_order_id"] == "SELL-1"

    def test_still_no_balance_keeps_level_bought(self, monkeypatch):
        lvl = _level(100.0)
        changed = self._call(
            monkeypatch,
            lvl=lvl,
            get_qty=lambda *a, **kw: None,
            cancel_farthest=lambda *a, **kw: False,
        )
        assert changed is False
        assert lvl["status"] == "bought"
        assert lvl["sell_order_id"] is None

    def test_failed_order_keeps_level_bought(self, monkeypatch):
        """Биржа/сеть не ответили — уровень остаётся bought и попробует снова."""
        lvl = _level(100.0)
        changed = self._call(monkeypatch, lvl=lvl, place=lambda *a, **kw: None)
        assert changed is False
        assert lvl["status"] == "bought"
        assert lvl["sell_order_id"] is None

    def test_success_updates_qty_from_balance(self, monkeypatch):
        lvl = _level(100.0, qty=1.0)
        self._call(monkeypatch, lvl=lvl, balance_qty="0.75")
        assert lvl["qty"] == "0.75"
        assert lvl["status"] == "sell_pending"


# ════════════════════════════════════════════════════════════════
# _record_closed_round
# ════════════════════════════════════════════════════════════════


class TestRecordClosedRound:
    @pytest.fixture
    def csv_path(self, tmp_path, monkeypatch):
        path = tmp_path / "grid_trades.csv"
        monkeypatch.setattr(gt, "GRID_TRADES_CSV", str(path))
        return path

    def _rows(self, path):
        with open(path, encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_exact_prices_and_net_formula(self, csv_path):
        gt._record_closed_round(
            currency="BTC_USDT",
            lvl_info={"price": 100.0, "buy_price_fact": 99.5},
            sell_price=101.5,
            qty=2.0,
            grid_step=1.0,
            order_size_usd=200.0,
        )

        rows = self._rows(csv_path)
        assert len(rows) == 1
        row = rows[0]
        assert float(row["buy_price"]) == pytest.approx(99.5)
        assert float(row["sell_price"]) == pytest.approx(101.5)
        assert float(row["qty"]) == pytest.approx(2.0)

        gross = (101.5 - 99.5) * 2.0
        fee = gt.GRID_FEE_PER_FILL * 99.5 * 2.0
        assert float(row["gross_pnl_usd"]) == pytest.approx(gross)
        assert float(row["fee_usd"]) == pytest.approx(fee)
        assert float(row["net_pnl_usd"]) == pytest.approx(gross - fee)

    def test_unknown_execution_prices_fall_back_to_level(self, csv_path, caplog):
        import logging

        with caplog.at_level(logging.INFO):
            gt._record_closed_round(
                currency="BTC_USDT",
                lvl_info={"price": 100.0},  # buy_price_fact нет
                sell_price=0.0,  # биржа не вернула avg_price
                qty=1.0,
                grid_step=1.5,
                order_size_usd=100.0,
            )

        row = self._rows(csv_path)[0]
        assert float(row["buy_price"]) == pytest.approx(100.0)
        assert float(row["sell_price"]) == pytest.approx(101.5)
        assert any("цены уровня" in r.message for r in caplog.records), (
            "приблизительный круг обязан быть помечен в логе"
        )

    def test_degenerate_round_is_not_written(self, csv_path):
        gt._record_closed_round(
            currency="BTC_USDT",
            lvl_info={"price": 100.0, "buy_price_fact": 99.0},
            sell_price=101.0,
            qty=0.0,
            grid_step=1.0,
            order_size_usd=100.0,
        )
        assert not csv_path.exists() or self._rows(csv_path) == []

    def test_header_columns(self, csv_path):
        gt._record_closed_round(
            currency="BTC_USDT",
            lvl_info={"price": 100.0, "buy_price_fact": 99.0},
            sell_price=101.0,
            qty=1.0,
            grid_step=1.0,
            order_size_usd=100.0,
        )
        with open(csv_path, encoding="utf-8") as f:
            header = next(csv.reader(f))
        assert header == [
            "closed_at",
            "currency",
            "level_price",
            "buy_price",
            "sell_price",
            "qty",
            "gross_pnl_usd",
            "fee_usd",
            "net_pnl_usd",
        ]


# ════════════════════════════════════════════════════════════════
# _reconcile_orphan_orders
# ════════════════════════════════════════════════════════════════


class TestReconcileOrphanOrders:
    def test_cancelled_orphan_is_excluded_from_remaining(self, monkeypatch):
        orders = [
            {"orderId": "KNOWN-1", "side": "Buy", "price": "99"},
            {"orderId": "ORPHAN-1", "side": "Buy", "price": "98"},
            {"orderId": "ORPHAN-2", "side": "Sell", "price": "102"},
        ]
        monkeypatch.setattr(gt, "get_spot_open_orders", lambda s, c: orders)
        monkeypatch.setattr(gt, "_collect_known_order_ids", lambda gi: {"KNOWN-1"})
        # ORPHAN-1 отменяется успешно, ORPHAN-2 — нет
        monkeypatch.setattr(gt, "cancel_spot_order", lambda s, c, oid: oid == "ORPHAN-1")

        cancelled, remaining = gt._reconcile_orphan_orders(_Session(), "BTC_USDT", {})

        assert cancelled == 1
        ids = {o["orderId"] for o in remaining}
        assert ids == {"KNOWN-1", "ORPHAN-2"}, (
            "успешно отменённый сирота остался в списке — управление сеткой "
            "может подхватить уже снятый ордер как свой"
        )

    def test_no_open_orders(self, monkeypatch):
        monkeypatch.setattr(gt, "get_spot_open_orders", lambda s, c: [])
        assert gt._reconcile_orphan_orders(_Session(), "BTC_USDT", {}) == (0, [])

    def test_manage_does_not_refetch_when_orders_passed(self, monkeypatch):
        """`open_orders` передан параметром → второго запроса к бирже нет."""
        calls = {"n": 0}

        def counting(session, currency):
            calls["n"] += 1
            return []

        monkeypatch.setattr(gt, "get_spot_open_orders", counting)
        monkeypatch.setattr(gt, "_save_grid", lambda *a, **kw: None)

        data = {"BTC_USDT": {"levels": [], "step": 1.0, "opened_at": None}}
        gt._manage_existing_grid(
            session=_Session(),
            currency="BTC_USDT",
            data=data,
            grid_info=data["BTC_USDT"],
            grid_step=1.0,
            qty_step=0.001,
            min_qty=0.001,
            tick_size=0.01,
            min_notional=5.0,
            current_price=100.0,
            open_orders=[],
        )
        assert calls["n"] == 0, "get_spot_open_orders вызван повторно за тот же цикл"
