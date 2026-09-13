"""
Семантика флагов ENABLE_*: `FeatureEngineer._optional_block`.

До правки каждый из двенадцати опциональных блоков фич читал флаг
собственной строкой ``os.getenv(flag, "1") in ("0", "false", "False")``.
Эта грамматика понимала ровно три написания «выключено» и не понимала
``FALSE``/``no``/``off`` — то есть попытка выключить блок такими значениями
молча оставляла его ВКЛЮЧЁННЫМ, и состав фич между прогонами расходился
без единого сообщения в логе.

Теперь флаг читает общий `strategy_config.env_bool`, и тест фиксирует
обе стороны: что выключает, что включает.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from tests.factories import hourly_skeleton

TRUTHY = ["1", "true", "TRUE", "True", "yes", "YES", "on", "ON"]
FALSY = ["0", "false", "FALSE", "False", "no", "NO", "off", "OFF", ""]

MARKER_COLUMN = "_optional_block_marker"


def _marker_block(df: pd.DataFrame) -> pd.DataFrame:
    """Блок-пустышка: только помечает, что его действительно вызвали."""
    out = df.copy()
    out[MARKER_COLUMN] = 1.0
    return out


class TestOptionalBlockFlagSemantics:
    @pytest.mark.parametrize("raw", FALSY)
    def test_falsy_values_disable_block(self, monkeypatch, raw):
        monkeypatch.setenv("ENABLE_TEST_BLOCK", raw)
        out = FeatureEngineer._optional_block(
            hourly_skeleton(24), "ENABLE_TEST_BLOCK", _marker_block
        )
        assert MARKER_COLUMN not in out.columns, f"{raw!r} обязано выключать блок"

    @pytest.mark.parametrize("raw", TRUTHY)
    def test_truthy_values_enable_block(self, monkeypatch, raw):
        monkeypatch.setenv("ENABLE_TEST_BLOCK", raw)
        out = FeatureEngineer._optional_block(
            hourly_skeleton(24), "ENABLE_TEST_BLOCK", _marker_block
        )
        assert MARKER_COLUMN in out.columns, f"{raw!r} обязано включать блок"

    def test_missing_variable_enables_block(self, monkeypatch):
        """Дефолт — «включено»: состав фич не должен зависеть от чистоты env."""
        monkeypatch.delenv("ENABLE_TEST_BLOCK", raising=False)
        out = FeatureEngineer._optional_block(
            hourly_skeleton(24), "ENABLE_TEST_BLOCK", _marker_block
        )
        assert MARKER_COLUMN in out.columns

    def test_empty_frame_short_circuits(self, monkeypatch):
        monkeypatch.setenv("ENABLE_TEST_BLOCK", "1")
        out = FeatureEngineer._optional_block(pd.DataFrame(), "ENABLE_TEST_BLOCK", _marker_block)
        assert out.empty
        assert MARKER_COLUMN not in out.columns


class TestWaveletFlagRegression:
    """Именно `FALSE` раньше оставлял блок включённым — самый вредный кейс.

    Он выглядит как выключение (и в .env писался именно так), а на деле
    фичи оставались в матрице.
    """

    def _frame(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        return hourly_skeleton(400).assign(close_price=100.0 + np.cumsum(rng.normal(0.0, 0.5, 400)))

    def test_uppercase_false_actually_disables(self, monkeypatch):
        pytest.importorskip("pywt")
        from crypto_analysis.ml_models.wavelet_features import WAVELET_FEATURE_COLUMNS

        fe = FeatureEngineer()
        monkeypatch.setenv("ENABLE_WAVELET_FEATURES", "FALSE")
        out = fe.create_wavelet_features(self._frame())
        assert not any(c in out.columns for c in WAVELET_FEATURE_COLUMNS), (
            "ENABLE_WAVELET_FEATURES=FALSE обязано выключать блок; раньше "
            "проверка понимала только '0'/'false'/'False'"
        )

    def test_one_enables(self, monkeypatch):
        pytest.importorskip("pywt")
        from crypto_analysis.ml_models.wavelet_features import WAVELET_FEATURE_COLUMNS

        fe = FeatureEngineer()
        monkeypatch.setenv("ENABLE_WAVELET_FEATURES", "1")
        out = fe.create_wavelet_features(self._frame())
        assert any(c in out.columns for c in WAVELET_FEATURE_COLUMNS)
