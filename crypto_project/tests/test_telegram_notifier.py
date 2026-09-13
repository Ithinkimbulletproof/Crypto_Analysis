"""
Telegram-канал: `trading.telegram_notifier` и `strategy_utils.format_price`.

Правки:

* ``TELEGRAM_ENABLED`` читается из окружения, а не захардкожен в False.
  Раньше молчали ВСЕ алерты («оба ключа Bybit не прошли», «торговля
  приостановлена», деградация моделей), а диагностика при этом жаловалась
  на отсутствие токена в .env — то есть указывала не туда.
* Появились публичная `is_configured()` и `has_credentials()`: первая
  отвечает «канал включён И настроен», вторая — только про наличие токена,
  чтобы отличить «выключен флагом» от «нет токена».
* Цены печатаются через `format_price`: фиксированный ``:.2f`` превращал
  1000PEPE/BONK/SHIB в «0.00», и лог денежной операции оставался без цены.
"""

from __future__ import annotations

import importlib

import pytest

from crypto_analysis.trading import telegram_notifier as tg
from crypto_analysis.trading.strategy_utils import format_price


class TestFormatPrice:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0.0000123, "0.0000123"),
            (1234.5678, "1234.57"),
            (2.5, "2.5"),
            (100.0, "100"),
            (0.5, "0.5"),
            (0.012345678, "0.012346"),
            (None, "-"),
        ],
    )
    def test_digits_depend_on_magnitude(self, value, expected):
        assert format_price(value) == expected

    def test_cheap_coin_is_not_flattened_to_zero(self):
        """Регрессия: фиксированные два знака печатали «0.00» для мем-коинов."""
        assert format_price(0.0000123) != "0.00"
        assert float(format_price(0.0000123)) == pytest.approx(0.0000123)

    def test_non_numeric_is_returned_as_is(self):
        assert format_price("n/a") == "n/a"


class TestIsConfigured:
    def _set(self, monkeypatch, *, enabled: bool, token: str, chat_id: str):
        from django.conf import settings

        monkeypatch.setattr(tg, "TELEGRAM_ENABLED", enabled)
        monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", token, raising=False)
        monkeypatch.setattr(settings, "TELEGRAM_CHAT_ID", chat_id, raising=False)

    def test_enabled_without_token_is_not_configured(self, monkeypatch):
        self._set(monkeypatch, enabled=True, token="", chat_id="123")
        assert tg.is_configured() is False
        assert tg.has_credentials() is False

    def test_disabled_with_token_is_not_configured_but_has_credentials(self, monkeypatch):
        self._set(monkeypatch, enabled=False, token="tok", chat_id="123")
        assert tg.is_configured() is False
        assert tg.has_credentials() is True, (
            "диагностика обязана отличать «выключен флагом» от «нет токена»"
        )

    def test_enabled_with_token_is_configured(self, monkeypatch):
        self._set(monkeypatch, enabled=True, token="tok", chat_id="123")
        assert tg.is_configured() is True

    def test_missing_chat_id_is_not_configured(self, monkeypatch):
        self._set(monkeypatch, enabled=True, token="tok", chat_id="")
        assert tg.is_configured() is False

    def test_private_alias_points_to_public(self):
        assert tg._is_configured is tg.is_configured


class TestEnabledFlagComesFromEnv:
    def test_flag_is_read_via_env_bool(self, monkeypatch):
        """Флаг обязан читаться из окружения, а не быть литералом False."""
        monkeypatch.setenv("TELEGRAM_ENABLED", "1")
        reloaded = importlib.reload(tg)
        try:
            assert reloaded.TELEGRAM_ENABLED is True
        finally:
            monkeypatch.delenv("TELEGRAM_ENABLED", raising=False)
            importlib.reload(tg)

    def test_default_is_off(self, monkeypatch):
        monkeypatch.delenv("TELEGRAM_ENABLED", raising=False)
        reloaded = importlib.reload(tg)
        assert reloaded.TELEGRAM_ENABLED is False
