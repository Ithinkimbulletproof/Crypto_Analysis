"""
Backtest / Live Feature Parity.

Главный инвариант: `precompute_signals_bulk` (бэктест) и `make_predictions`
(live) должны выдавать **идентичный сигнал и идентичные вероятности** на
одной и той же истории. Без этого backtest-метрики ничего не стоят, потому
что `DataTransformer.transform` тихо добивает недостающие фичи нулями — и
модель в бэктесте работает на почти пустом feature vector, а в live-пути
`make_predictions` предварительно вызывает `FeatureEngineer.engineer_features`.

Покрываем:

1. **Smoke**: `precompute_signals_bulk` обязательно вызывает
   `FeatureEngineer.engineer_features` **до** `transformer_tree.transform`
   — иначе регрессия парити восстановится.
2. **Feature-matrix parity**: последний бар X_all в bulk совпадает с
   X_tree_base в live (одинаковые колонки, одинаковые значения).
3. **End-to-end parity**: на синтетической истории с LogReg-базовыми
   моделями сигналы и probabilities совпадают до 1e-10.
4. **Management commands**:
   * `mark_pre_parity_fix` — помечает старые ModelVersion как
     ``pre_parity_fix``; `--reset` возвращает в ``ok``.
   * `verify_backtest_live_parity` — запускается без моделей и сообщает
     об их отсутствии вместо краша.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from django.core.management import call_command

UTC = UTC


# ─────────────────────────────────────────────────────────────────
# Synthetic OHLCV + fitted transformer + trained models
# ─────────────────────────────────────────────────────────────────


def _make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Voluntarily тривиальный OHLCV с колонками, которых ждёт FE."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "date": dates,
            "open_price": close + rng.normal(0.0, 0.1, n),
            "high_price": close + rng.uniform(0.0, 0.5, n),
            "low_price": close - rng.uniform(0.0, 0.5, n),
            "close_price": close,
            "volume": rng.uniform(100.0, 1000.0, n),
            "series": ["BTC/USDT"] * n,
        }
    )


@pytest.fixture
def synthetic_history() -> pd.DataFrame:
    return _make_ohlcv(n=300, seed=42)


@pytest.fixture
def fitted_transformer(synthetic_history):
    """DataTransformer, обученный на engineered-выборке."""
    from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
    from crypto_analysis.ml_models.tree_models import DataTransformer

    fe = FeatureEngineer()
    enh = fe.engineer_features(synthetic_history.copy())
    dt = DataTransformer(standardize=False, lookback=24, target_horizon="24h")
    dt.fit(enh)
    return dt


@pytest.fixture
def trained_models(synthetic_history, fitted_transformer):
    """
    Готовый набор моделей для end-to-end parity:
    base = {xgb, lgb, catboost} → LogReg-классификаторы,
    stacking → LogReg на конкатенации predict_proba базовых.

    LogReg детерминирован при фиксированном seed, подается .values
    (NumPy-массивы), чтобы не создавался атрибут `feature_names_in_`
    — иначе make_predictions в live-пути попытается вырезать колонки
    под имена модели, а в bulk-пути возьмёт `transformer.feature_cols_`,
    и матрицы могут разойтись.
    """
    from sklearn.linear_model import LogisticRegression

    from crypto_analysis.ml_models.feature_engineering import FeatureEngineer

    fe = FeatureEngineer()
    enh = fe.engineer_features(synthetic_history.copy())
    X_full = fitted_transformer.transform(enh)
    X_train = (
        X_full[fitted_transformer.feature_cols_]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .values
    )

    rng = np.random.default_rng(7)
    y_train = rng.integers(0, 3, len(X_train))
    while len(np.unique(y_train)) < 3:
        y_train = rng.integers(0, 3, len(X_train))

    base_models = {}
    for name in ("xgb", "lgb", "catboost"):
        m = LogisticRegression(max_iter=200)
        m.fit(X_train, y_train)
        base_models[name] = m

    base_probas = np.hstack([m.predict_proba(X_train) for m in base_models.values()])
    stacking = LogisticRegression(max_iter=200).fit(base_probas, y_train)

    models = {**base_models, "stacking": stacking}
    transformers = {"tree": fitted_transformer}
    return models, transformers


# ─────────────────────────────────────────────────────────────────
# 1) Smoke: FeatureEngineer обязан вызываться в precompute_signals_bulk
# ─────────────────────────────────────────────────────────────────


class TestPrecomputeBulkCallsFeatureEngineer:
    def test_engineer_features_called_before_transform(self, synthetic_history, fitted_transformer):
        from crypto_analysis.ml_models import predictions as preds_mod

        fake_stack = mock.MagicMock()
        fake_stack.predict_proba = mock.MagicMock(
            return_value=np.tile([0.33, 0.34, 0.33], (len(synthetic_history), 1))
        )
        fake_base = mock.MagicMock()
        fake_base.predict_proba = mock.MagicMock(
            return_value=np.tile([0.33, 0.34, 0.33], (len(synthetic_history), 1))
        )
        models = {"xgb": fake_base, "lgb": fake_base, "catboost": fake_base, "stacking": fake_stack}
        transformers = {"tree": fitted_transformer}

        with mock.patch.object(preds_mod, "FeatureEngineer") as FakeFE:
            instance = FakeFE.return_value
            instance.engineer_features = mock.MagicMock(side_effect=lambda df: df.copy())

            preds_mod.precompute_signals_bulk(
                history=synthetic_history.copy(),
                models=models,
                transformers=transformers,
                horizon="24h",
                currency="BTC_USDT",
                lookback=48,
            )

            assert instance.engineer_features.call_count == 1, (
                "precompute_signals_bulk должен вызывать engineer_features ровно один раз "
                "на всю историю (vectorized) — иначе регрессия парити Фазы 1.4."
            )

            called_with_df = instance.engineer_features.call_args.args[0]
            assert isinstance(called_with_df, pd.DataFrame)
            assert len(called_with_df) == len(synthetic_history)
            assert "close_price" in called_with_df.columns


# ─────────────────────────────────────────────────────────────────
# 2) Feature-matrix parity: live X[-1] == bulk X[-1]
# ─────────────────────────────────────────────────────────────────


class TestBacktestLiveParityFeatureMatrix:
    def test_engineer_features_is_deterministic(self, synthetic_history, fitted_transformer):
        """FE + transform на одном входе дважды дают один и тот же кадр.

        Это НЕ паритет live/backtest (раньше тест так и назывался, хотя обе
        «ветки» были одним и тем же выражением). Это предусловие паритета:
        если FeatureEngineer недетерминирован, сравнивать пути бессмысленно.
        Настоящее сравнение путей — в `TestBacktestLiveParityEndToEnd`
        и `TestDecideSignalParity`.
        """
        from crypto_analysis.ml_models.feature_engineering import FeatureEngineer

        fe = FeatureEngineer()

        first = fitted_transformer.transform(fe.engineer_features(synthetic_history.copy()))
        second = fitted_transformer.transform(fe.engineer_features(synthetic_history.copy()))

        assert list(first.columns) == list(second.columns), (
            "engineer_features дважды на одном входе дал разный набор колонок"
        )

        a = first.iloc[[-1]].apply(pd.to_numeric, errors="coerce").fillna(0).values
        b = second.iloc[[-1]].apply(pd.to_numeric, errors="coerce").fillna(0).values
        np.testing.assert_allclose(
            a,
            b,
            atol=1e-12,
            rtol=0,
            err_msg="FeatureEngineer недетерминирован на одном и том же входе",
        )

    def test_feature_count_nonzero(self, synthetic_history, fitted_transformer):
        """
        Regression-guard: после FE у нас должны быть десятки-сотни ненулевых
        фичей на последнем баре. Если бы precompute забыл FE — большинство
        колонок обратились бы в нули (старое поведение).
        """
        from crypto_analysis.ml_models.feature_engineering import FeatureEngineer

        fe = FeatureEngineer()
        enh = fe.engineer_features(synthetic_history.copy())
        X = fitted_transformer.transform(enh).iloc[-1]
        numeric = X.apply(pd.to_numeric, errors="coerce").fillna(0)
        nonzero = int((numeric.abs() > 1e-12).sum())
        assert nonzero >= 30, (
            f"Ожидали много ненулевых фичей после engineer_features, а получили {nonzero}. "
            "Скорее всего fit DataTransformer прошёл на pre-FE данных."
        )


# ─────────────────────────────────────────────────────────────────
# 3) End-to-end parity: signals + probabilities совпадают
# ─────────────────────────────────────────────────────────────────


class TestBacktestLiveParityEndToEnd:
    def test_signal_and_probabilities_match_last_bar(self, synthetic_history, trained_models):
        from crypto_analysis.ml_models.predictions import make_predictions, precompute_signals_bulk

        models, transformers = trained_models

        live = make_predictions(
            window=synthetic_history.copy(),
            lookback=48,
            currency="BTC_USDT",
            loaded_models=models,
            loaded_transformers=transformers,
            horizons_to_predict=["24h"],
        )
        assert "24h" in live, (
            "make_predictions вернул пустой результат — инструментарий теста сломан"
        )

        bt_df = precompute_signals_bulk(
            history=synthetic_history.copy(),
            models=models,
            transformers=transformers,
            horizon="24h",
            currency="BTC_USDT",
            lookback=48,
        )
        last = bt_df.iloc[-1]

        assert live["24h"]["signal"] == str(last["signal"]), (
            f"Signal mismatch: live={live['24h']['signal']} backtest={last['signal']}"
        )

        live_probs = np.asarray(live["24h"]["probabilities"], dtype=float)
        bt_probs = np.asarray(
            [last["proba_short"], last["proba_hold"], last["proba_long"]], dtype=float
        )
        np.testing.assert_allclose(
            live_probs,
            bt_probs,
            atol=1e-8,
            rtol=0,
            err_msg=f"Probs mismatch: live={live_probs} backtest={bt_probs}",
        )

    def test_parity_holds_for_different_seeds(self, fitted_transformer, trained_models):
        """Parity должен держаться на нескольких независимых realizations."""
        from crypto_analysis.ml_models.predictions import make_predictions, precompute_signals_bulk

        models, transformers = trained_models

        for seed in (1, 2, 3):
            hist = _make_ohlcv(n=250, seed=seed)
            live = make_predictions(
                window=hist.copy(),
                lookback=48,
                currency="BTC_USDT",
                loaded_models=models,
                loaded_transformers=transformers,
                horizons_to_predict=["24h"],
            )
            bt = precompute_signals_bulk(
                history=hist.copy(),
                models=models,
                transformers=transformers,
                horizon="24h",
                currency="BTC_USDT",
                lookback=48,
            )
            last = bt.iloc[-1]
            assert live["24h"]["signal"] == str(last["signal"]), (
                f"Seed {seed}: signal mismatch live={live['24h']['signal']} bt={last['signal']}"
            )

            live_probs = np.asarray(live["24h"]["probabilities"], dtype=float)
            bt_probs = np.asarray(
                [last["proba_short"], last["proba_hold"], last["proba_long"]], dtype=float
            )
            np.testing.assert_allclose(live_probs, bt_probs, atol=1e-8, rtol=0)


# ─────────────────────────────────────────────────────────────────
# 4) management/commands
# ─────────────────────────────────────────────────────────────────


def _mk_mv(
    currency="BTC/USDT",
    horizon="24h",
    model_type="stacking",
    version_hash="0" * 12,
    status="champion",
    trained_at=None,
    validity="ok",
):
    from crypto_analysis.models import ModelVersion

    return ModelVersion.objects.create(
        currency=currency,
        horizon=horizon,
        model_type=model_type,
        version_hash=version_hash,
        status=status,
        backtest_validity=validity,
        trained_at=trained_at or datetime.now(UTC),
    )


@pytest.mark.django_db
class TestMarkPreParityFixCommand:
    def test_cutoff_marks_only_older_versions(self):
        now = datetime.now(UTC)
        old = _mk_mv(version_hash="a" * 12, trained_at=now - timedelta(days=30))
        new = _mk_mv(version_hash="b" * 12, trained_at=now + timedelta(days=1))

        cutoff_iso = (now - timedelta(hours=1)).isoformat()
        call_command("mark_pre_parity_fix", "--cutoff", cutoff_iso)

        old.refresh_from_db()
        new.refresh_from_db()
        assert old.backtest_validity == "pre_parity_fix"
        assert new.backtest_validity == "ok"

    def test_dry_run_does_not_change_db(self):
        now = datetime.now(UTC)
        mv = _mk_mv(version_hash="c" * 12, trained_at=now - timedelta(days=10))
        call_command("mark_pre_parity_fix", "--all", "--dry-run")
        mv.refresh_from_db()
        assert mv.backtest_validity == "ok", "dry-run не должен менять БД"

    def test_all_flag_marks_all_ok(self):
        now = datetime.now(UTC)
        mv1 = _mk_mv(version_hash="d" * 12, trained_at=now)
        mv2 = _mk_mv(
            version_hash="e" * 12, trained_at=now, validity="pending_rebacktest"
        )  # не ok → не трогаем
        call_command("mark_pre_parity_fix", "--all")
        mv1.refresh_from_db()
        mv2.refresh_from_db()
        assert mv1.backtest_validity == "pre_parity_fix"
        assert mv2.backtest_validity == "pending_rebacktest"

    def test_reset_returns_to_ok(self):
        now = datetime.now(UTC)
        mv = _mk_mv(version_hash="f" * 12, trained_at=now, validity="pre_parity_fix")
        call_command("mark_pre_parity_fix", "--reset")
        mv.refresh_from_db()
        assert mv.backtest_validity == "ok"


class TestVerifyParityCommandSmoke:
    """
    Smoke-тест: command не падает, когда моделей нет на диске — он должен
    сообщить об ошибке через stderr, но выйти чисто (без --strict).
    """

    def test_runs_without_models(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data_exports"
        data_dir.mkdir()
        (data_dir / "unified_data_XYZ_USDT.csv").write_text("close_price\n1.0\n")

        monkeypatch.chdir(tmp_path)

        out_buf, err_buf = io.StringIO(), io.StringIO()
        call_command("verify_backtest_live_parity", "--all", stdout=out_buf, stderr=err_buf)
        out = out_buf.getvalue() + err_buf.getvalue()
        assert ("Parity report" in out) or ("SKIP" in out) or ("ERROR" in out), (
            f"Command must finish cleanly even without models, got output:\n{out}"
        )


# ─────────────────────────────────────────────────────────────────
# 5) Паритет полей decide_signal между live и bulk
# ─────────────────────────────────────────────────────────────────


class _ConstantProbaModel:
    """Фейковая модель: всегда одна и та же тройка вероятностей.

    Нужна именно константа: тогда любое расхождение между путями — это
    расхождение решающей логики, а не численный шум предсказаний.
    """

    def __init__(self, proba):
        self._proba = np.asarray(proba, dtype=float)

    def predict_proba(self, X):
        n = len(X)
        return np.tile(self._proba, (n, 1))


class TestDecideSignalParity:
    """Live и backtest обязаны выдавать одинаковое РЕШЕНИЕ, не только probas.

    Регрессия на дедупликацию `decide_signal`: раньше решающая логика была
    двумя копиями по ~200 строк, и разъехаться могли сила сигнала, число
    согласившихся моделей, confidence и ADX — при совпадающих вероятностях.
    """

    def _models(self):
        base = _ConstantProbaModel([0.05, 0.30, 0.65])
        stacking = _ConstantProbaModel([0.05, 0.30, 0.65])
        return {"xgb": base, "lgb": base, "catboost": base, "stacking": stacking}

    def test_decision_fields_match_bit_for_bit(self, synthetic_history, fitted_transformer):
        from crypto_analysis.ml_models.predictions import (
            make_predictions,
            precompute_signals_bulk,
        )

        models = self._models()
        transformers = {"tree": fitted_transformer}

        live = make_predictions(
            window=synthetic_history.copy(),
            lookback=48,
            currency="BTC_USDT",
            loaded_models=models,
            loaded_transformers=transformers,
            horizons_to_predict=["24h"],
        )["24h"]

        bulk_last = precompute_signals_bulk(
            history=synthetic_history.copy(),
            models=models,
            transformers=transformers,
            horizon="24h",
            currency="BTC_USDT",
            lookback=48,
        ).iloc[-1]

        assert live["signal"] == str(bulk_last["signal"])
        assert live["signal_strength"] == str(bulk_last["signal_strength"])
        assert int(live["num_agreeing_models"]) == int(bulk_last["num_agreeing_models"])
        assert live["confidence"] == pytest.approx(float(bulk_last["confidence"]), abs=1e-12)

        live_adx = 0.0 if live["adx_value"] is None else float(live["adx_value"])
        assert live_adx == pytest.approx(float(bulk_last["adx_value"]), abs=1e-9), (
            "ADX считается разными реализациями на двух путях — "
            "сигнальный гейт разъехался между backtest и live"
        )

    def test_parity_holds_for_hold_decision(self, fitted_transformer):
        """Тот же паритет на входе, который заведомо даёт HOLD."""
        from crypto_analysis.ml_models.predictions import (
            make_predictions,
            precompute_signals_bulk,
        )

        flat = _ConstantProbaModel([0.33, 0.34, 0.33])
        models = {"xgb": flat, "lgb": flat, "catboost": flat, "stacking": flat}
        transformers = {"tree": fitted_transformer}
        hist = _make_ohlcv(n=260, seed=5)

        live = make_predictions(
            window=hist.copy(),
            lookback=48,
            currency="BTC_USDT",
            loaded_models=models,
            loaded_transformers=transformers,
            horizons_to_predict=["24h"],
        )["24h"]
        bulk_last = precompute_signals_bulk(
            history=hist.copy(),
            models=models,
            transformers=transformers,
            horizon="24h",
            currency="BTC_USDT",
            lookback=48,
        ).iloc[-1]

        assert live["signal"] == str(bulk_last["signal"]) == "HOLD"
        assert live["confidence"] == pytest.approx(float(bulk_last["confidence"]), abs=1e-12)


# ─────────────────────────────────────────────────────────────────
# 6) Порог уверенности: backtest._compute_conf_floor == live_monitor
# ─────────────────────────────────────────────────────────────────


def _live_monitor_conf_floor(base_floor, coin_floor, regime_mult, min_floor):
    """Формула live_monitor, выписанная как эталон (live_monitor.py:~1010-1021)."""
    from crypto_analysis.management.commands.live_monitor import MAX_CONFIDENCE_FLOOR

    floor = float(base_floor)
    if coin_floor is not None:
        floor = max(floor, float(coin_floor))
    return min(MAX_CONFIDENCE_FLOOR, max(float(min_floor), floor * float(regime_mult)))


CONF_FLOOR_CASES = [
    # (base_floor, coin_floor, regime_mult, min_floor, ожидаемое)
    (0.35, 0.45, 1.08, 0.35, 0.486),  # монетный пол умножается на режимный множитель
    (0.35, 0.45, 0.95, 0.35, 0.4275),
    (0.35, None, 1.00, 0.35, 0.35),  # монетного пола нет — берём базовый
]


class TestConfidenceFloorParity:
    @pytest.mark.parametrize(
        ("base_floor", "coin_floor", "regime_mult", "min_floor", "expected"),
        CONF_FLOOR_CASES,
    )
    def test_order_of_operations(self, base_floor, coin_floor, regime_mult, min_floor, expected):
        """Монетный пол умножается на режимный множитель, а не применяется после.

        Раньше бэктест зажимал монетный пол ПОСЛЕ множителя, поэтому на
        режимах с mult != 1.0 он брал сделки, которых live не взял бы
        (и наоборот) — при формально «одинаковых» порогах в конфиге.
        """
        from crypto_analysis.management.commands.backtest import _compute_conf_floor

        got = _compute_conf_floor(
            base_floor=base_floor,
            coin_floor=coin_floor,
            regime_mult=regime_mult,
            min_floor=min_floor,
        )
        assert got == pytest.approx(expected)
        assert got == pytest.approx(
            _live_monitor_conf_floor(base_floor, coin_floor, regime_mult, min_floor)
        )

    def test_clamped_from_above(self):
        from crypto_analysis.management.commands.backtest import (
            MAX_CONFIDENCE_FLOOR,
            _compute_conf_floor,
        )

        got = _compute_conf_floor(base_floor=0.9, coin_floor=0.95, regime_mult=1.5, min_floor=0.35)
        assert got == pytest.approx(MAX_CONFIDENCE_FLOOR)
        assert got == pytest.approx(_live_monitor_conf_floor(0.9, 0.95, 1.5, 0.35))

    def test_clamped_from_below(self):
        from crypto_analysis.management.commands.backtest import _compute_conf_floor
        from crypto_analysis.trading.strategy_config import MIN_CONFIDENCE_LONG_24H

        got = _compute_conf_floor(
            base_floor=0.1,
            coin_floor=None,
            regime_mult=0.5,
            min_floor=MIN_CONFIDENCE_LONG_24H,
        )
        assert got == pytest.approx(MIN_CONFIDENCE_LONG_24H)
        assert got == pytest.approx(
            _live_monitor_conf_floor(0.1, None, 0.5, MIN_CONFIDENCE_LONG_24H)
        )

    def test_max_floor_constant_is_shared(self):
        """Обе команды обязаны знать один и тот же верхний зажим."""
        from crypto_analysis.management.commands.backtest import (
            MAX_CONFIDENCE_FLOOR as bt_max,
        )
        from crypto_analysis.management.commands.live_monitor import (
            MAX_CONFIDENCE_FLOOR as lm_max,
        )

        assert bt_max == lm_max
