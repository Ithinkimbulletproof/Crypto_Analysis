"""
Адаптивные SL/TP: `trading.adaptive_sl_tp`.

Правки:

* Дефолтные проценты SL/TP зажаты в ADAPTIVE_SL_MIN/MAX и ADAPTIVE_TP_MIN/MAX.
  Раньше very_strong=7.5% был ВЫШЕ жёсткой границы ADAPTIVE_SL_MAX=5%, и в
  БД жила строка с SL, который система никогда не выставит: лог и отчёт
  показывали одно, торговля шла с другим.
* Из результата `compute_adaptive_sl_tp` убран ключ ``source`` — его никто
  не читал, а после удаления оптимизатора он навсегда был бы 'default'.
* Удалены optimize_sl_tp / optimize_all / _simulate_sltp_on_trades: модель
  контрфактического исхода в них была неверной (гипотетические SL/TP
  оценивались по ФАКТИЧЕСКОЙ цене выхода, траектория между входом и выходом
  игнорировалась).
"""

from __future__ import annotations

import pytest

from crypto_analysis.trading import adaptive_sl_tp as ast_mod
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MAX,
    ADAPTIVE_SL_MIN,
    ADAPTIVE_TP_MAX,
    ADAPTIVE_TP_MIN,
)


class _FakeConfig:
    """Строка AdaptiveSLTPConfig без БД."""

    def __init__(self, sl_mult=3.0, tp_mult=2.0):
        self.sl_multiplier = sl_mult
        self.tp_multiplier = tp_mult
        self.sl_min = ADAPTIVE_SL_MIN
        self.sl_max = ADAPTIVE_SL_MAX
        self.tp_min = ADAPTIVE_TP_MIN
        self.tp_max = ADAPTIVE_TP_MAX


@pytest.fixture
def no_db_config(monkeypatch):
    def _install(sl_mult=3.0, tp_mult=2.0):
        monkeypatch.setattr(
            ast_mod,
            "get_or_create_config",
            lambda *a, **kw: _FakeConfig(sl_mult, tp_mult),
        )

    return _install


class TestDefaultsRespectHardBounds:
    @pytest.mark.parametrize("strength", ["weak", "strong", "very_strong"])
    def test_sl_pct_within_bounds(self, strength):
        sl = ast_mod.DEFAULT_MULTIPLIERS[strength]["sl_pct"]
        assert ADAPTIVE_SL_MIN <= sl <= ADAPTIVE_SL_MAX

    @pytest.mark.parametrize("strength", ["weak", "strong", "very_strong"])
    def test_tp_pct_within_bounds(self, strength):
        tp = ast_mod.DEFAULT_MULTIPLIERS[strength]["tp_pct"]
        assert ADAPTIVE_TP_MIN <= tp <= ADAPTIVE_TP_MAX

    def test_very_strong_sl_is_clamped_to_max(self):
        """Регрессия: сырой дефолт 7.5% выше жёсткой границы 5%."""
        assert ast_mod._RAW_DEFAULT_SL_PCT["very_strong"] > ADAPTIVE_SL_MAX
        assert ast_mod.DEFAULT_MULTIPLIERS["very_strong"]["sl_pct"] == pytest.approx(
            ADAPTIVE_SL_MAX
        )

    def test_all_strengths_present(self):
        assert set(ast_mod.DEFAULT_MULTIPLIERS) == set(ast_mod.SIGNAL_STRENGTHS)


class TestComputeAdaptiveSlTp:
    def test_result_is_clamped_from_above(self, no_db_config):
        no_db_config(sl_mult=100.0, tp_mult=100.0)  # огромные множители
        res = ast_mod.compute_adaptive_sl_tp("BTC/USDT", "24h", "very_strong", 50.0, 100.0)
        assert res["sl_percent"] == pytest.approx(ADAPTIVE_SL_MAX)
        assert res["tp_percent"] == pytest.approx(ADAPTIVE_TP_MAX)

    def test_result_is_clamped_from_below(self, no_db_config):
        no_db_config(sl_mult=0.001, tp_mult=0.001)
        res = ast_mod.compute_adaptive_sl_tp("BTC/USDT", "24h", "weak", 0.01, 100.0)
        assert res["sl_percent"] == pytest.approx(ADAPTIVE_SL_MIN)
        assert res["tp_percent"] == pytest.approx(ADAPTIVE_TP_MIN)

    @pytest.mark.parametrize("atr", [0.5, 1.0, 2.0, 5.0, 20.0])
    def test_always_inside_bounds(self, no_db_config, atr):
        no_db_config()
        res = ast_mod.compute_adaptive_sl_tp("BTC/USDT", "24h", "strong", atr, 100.0)
        assert ADAPTIVE_SL_MIN <= res["sl_percent"] <= ADAPTIVE_SL_MAX
        assert ADAPTIVE_TP_MIN <= res["tp_percent"] <= ADAPTIVE_TP_MAX

    def test_offsets_are_price_times_percent(self, no_db_config):
        no_db_config()
        price = 250.0
        res = ast_mod.compute_adaptive_sl_tp("BTC/USDT", "24h", "strong", 2.0, price)
        assert res["sl_price_offset"] == pytest.approx(price * res["sl_percent"])
        assert res["tp_price_offset"] == pytest.approx(price * res["tp_percent"])

    def test_no_source_key(self, no_db_config):
        no_db_config()
        res = ast_mod.compute_adaptive_sl_tp("BTC/USDT", "24h", "strong", 2.0, 100.0)
        assert set(res) == {
            "sl_percent",
            "tp_percent",
            "sl_price_offset",
            "tp_price_offset",
        }


class TestOptimiserIsGone:
    @pytest.mark.parametrize(
        "name",
        [
            "optimize_sl_tp",
            "optimize_all",
            "_simulate_sltp_on_trades",
            "MULT_MIN",
            "MULT_MAX",
            "MULT_STEP",
            "ADAPTATION_RATE",
            "MAX_CHANGE_PER_STEP",
            "MIN_TRADES_FOR_OPTIMIZATION",
        ],
    )
    def test_symbol_removed(self, name):
        assert not hasattr(ast_mod, name), (
            f"{name} относится к удалённому оптимизатору: его модель "
            "контрфактического исхода была неверной"
        )
