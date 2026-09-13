"""
Журнал сделок: `trading.trade_journal`.

Главная правка — `compute_model_version` возвращает None, когда ни одного
``*_meta.json`` нет. Раньше в этом случае возвращался md5 ПУСТОЙ строки:
одна и та же «версия» для всех пар и всех переобучений, из-за чего фильтр
«считать деградацию только по сделкам текущей модели» молча переставал
работать — сделки старой модели попадали в статистику новой.

Функция переименована из `_compute_model_version` в публичную (старое имя
оставлено алиасом, оно импортируется из live_monitor).
"""

from __future__ import annotations

import json

import pytest

from crypto_analysis.trading import trade_journal as tj

CURRENCY = "BTC_USDT"
HORIZON = "24h"


def _write_meta(model_dir, family: str, payload: dict) -> None:
    path = model_dir / f"{family}_{HORIZON}_{CURRENCY}_meta.json"
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    d = tmp_path / "models"
    d.mkdir()
    monkeypatch.setattr(tj, "MODEL_DIR", str(d))
    return d


class TestComputeModelVersion:
    def test_no_meta_files_returns_none(self, model_dir):
        """Раньше здесь был md5('')[:16] — одна «версия» на весь проект."""
        assert tj.compute_model_version(CURRENCY, HORIZON) is None

    def test_single_meta_gives_stable_16_char_hash(self, model_dir):
        _write_meta(model_dir, "xgb", {"updated_at": "2026-01-01T00:00:00Z"})
        v1 = tj.compute_model_version(CURRENCY, HORIZON)
        v2 = tj.compute_model_version(CURRENCY, HORIZON)

        assert isinstance(v1, str)
        assert len(v1) == 16
        assert all(c in "0123456789abcdef" for c in v1)
        assert v1 == v2

    def test_different_content_gives_different_version(self, model_dir):
        _write_meta(model_dir, "xgb", {"updated_at": "2026-01-01T00:00:00Z"})
        first = tj.compute_model_version(CURRENCY, HORIZON)

        _write_meta(model_dir, "xgb", {"updated_at": "2026-06-01T00:00:00Z"})
        second = tj.compute_model_version(CURRENCY, HORIZON)

        assert first != second

    def test_different_pairs_are_not_confused(self, model_dir):
        _write_meta(model_dir, "xgb", {"updated_at": "2026-01-01T00:00:00Z"})
        btc = tj.compute_model_version(CURRENCY, HORIZON)
        eth = tj.compute_model_version("ETH_USDT", HORIZON)
        assert btc is not None
        assert eth is None, "для другой пары мета-файла нет — версия неизвестна"

    def test_private_alias_is_the_same_function(self):
        assert tj._compute_model_version is tj.compute_model_version

    def test_model_dir_comes_from_strategy_config(self):
        from crypto_analysis.trading import strategy_config

        assert tj.MODEL_DIR == strategy_config.MODEL_DIR

    def test_removed_sltp_helper_is_gone(self):
        assert not hasattr(tj, "get_trades_for_sltp_optimization"), (
            "функция осталась без вызовов после чистки adaptive_sl_tp"
        )


@pytest.mark.django_db
class TestGetRecentTradesVersionFilter:
    def _mk_trade(self, *, model_version, pnl=1.0):
        from datetime import timedelta

        from django.utils import timezone

        from crypto_analysis.models import TradeRecord

        now = timezone.now()
        return TradeRecord.objects.create(
            currency="BTC/USDT",
            horizon=HORIZON,
            direction="LONG",
            signal_strength="strong",
            confidence=0.6,
            agreement_ratio=1.0,
            num_agreeing_models=3,
            entry_price=100.0,
            entry_time=now - timedelta(hours=2),
            exit_price=100.0 + pnl,
            exit_time=now,
            sl_price=95.0,
            tp_price=105.0,
            sl_percent=0.05,
            tp_percent=0.05,
            model_version=model_version,
        )

    def test_none_version_does_not_filter(self):
        self._mk_trade(model_version="aaaaaaaaaaaaaaaa")
        self._mk_trade(model_version="bbbbbbbbbbbbbbbb")

        got = tj.get_recent_trades(currency="BTC/USDT", model_version=None)
        assert len(got) == 2, (
            "model_version=None означает «версия неизвестна» — фильтровать нечем, "
            "и отбрасывать сделки нельзя"
        )

    def test_explicit_version_filters(self):
        self._mk_trade(model_version="aaaaaaaaaaaaaaaa")
        self._mk_trade(model_version="bbbbbbbbbbbbbbbb")

        got = tj.get_recent_trades(currency="BTC/USDT", model_version="aaaaaaaaaaaaaaaa")
        assert len(got) == 1
        assert got[0].model_version == "aaaaaaaaaaaaaaaa"
