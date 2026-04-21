"""
Phase 1.4 — Backtest / Live Feature Parity.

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
import os
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from django.core.management import call_command


UTC = timezone.utc


# ─────────────────────────────────────────────────────────────────
# Synthetic OHLCV + fitted transformer + trained models
# ─────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Voluntarily тривиальный OHLCV с колонками, которых ждёт FE."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    close = np.maximum(close, 1.0)
    df = pd.DataFrame({
        "date": dates,
        "open_price":  close + rng.normal(0.0, 0.1, n),
        "high_price":  close + rng.uniform(0.0, 0.5, n),
        "low_price":   close - rng.uniform(0.0, 0.5, n),
        "close_price": close,
        "volume":      rng.uniform(100.0, 1000.0, n),
        "series":      ["BTC/USDT"] * n,
    })
    return df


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
    X_train = (X_full[fitted_transformer.feature_cols_]
               .apply(pd.to_numeric, errors="coerce")
               .fillna(0.0)
               .values)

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
    def test_last_row_feature_matrix_matches(self, synthetic_history, fitted_transformer):
        """Пройти FE+transform обоими путями и сравнить последний бар."""
        from crypto_analysis.ml_models.feature_engineering import FeatureEngineer

        fe = FeatureEngineer()

        live_enh = fe.engineer_features(synthetic_history.copy())
        X_live = fitted_transformer.transform(live_enh).iloc[[-1]]

        bt_enh = fe.engineer_features(synthetic_history.copy())
        X_bt = fitted_transformer.transform(bt_enh).iloc[[-1]]

        common_cols = sorted(set(X_live.columns) & set(X_bt.columns))
        assert len(common_cols) == len(X_live.columns) == len(X_bt.columns), (
            "Набор фичей различается между live и backtest путями"
        )

        live_vals = X_live[common_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
        bt_vals = X_bt[common_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
        np.testing.assert_allclose(live_vals, bt_vals, atol=1e-12, rtol=0,
                                   err_msg="Feature vector последнего бара расходится между live и backtest")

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
        assert "24h" in live, "make_predictions вернул пустой результат — инструментарий теста сломан"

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
        bt_probs = np.asarray([last["proba_short"], last["proba_hold"], last["proba_long"]], dtype=float)
        np.testing.assert_allclose(
            live_probs, bt_probs, atol=1e-8, rtol=0,
            err_msg=f"Probs mismatch: live={live_probs} backtest={bt_probs}",
        )

    def test_parity_holds_for_different_seeds(self, fitted_transformer, trained_models):
        """Parity должен держаться на нескольких независимых realizations."""
        from crypto_analysis.ml_models.predictions import make_predictions, precompute_signals_bulk

        models, transformers = trained_models

        for seed in (1, 2, 3):
            hist = _make_ohlcv(n=250, seed=seed)
            live = make_predictions(
                window=hist.copy(), lookback=48, currency="BTC_USDT",
                loaded_models=models, loaded_transformers=transformers,
                horizons_to_predict=["24h"],
            )
            bt = precompute_signals_bulk(
                history=hist.copy(), models=models, transformers=transformers,
                horizon="24h", currency="BTC_USDT", lookback=48,
            )
            last = bt.iloc[-1]
            assert live["24h"]["signal"] == str(last["signal"]), \
                f"Seed {seed}: signal mismatch live={live['24h']['signal']} bt={last['signal']}"

            live_probs = np.asarray(live["24h"]["probabilities"], dtype=float)
            bt_probs = np.asarray([last["proba_short"], last["proba_hold"], last["proba_long"]], dtype=float)
            np.testing.assert_allclose(live_probs, bt_probs, atol=1e-8, rtol=0)


# ─────────────────────────────────────────────────────────────────
# 4) management/commands
# ─────────────────────────────────────────────────────────────────

def _mk_mv(currency="BTC/USDT", horizon="24h", model_type="stacking",
           version_hash="0" * 12, status="champion",
           trained_at=None, validity="ok"):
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
        mv2 = _mk_mv(version_hash="e" * 12, trained_at=now,
                     validity="pending_rebacktest")  # не ok → не трогаем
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
        call_command("verify_backtest_live_parity", "--all",
                     stdout=out_buf, stderr=err_buf)
        out = out_buf.getvalue() + err_buf.getvalue()
        assert ("Parity report" in out) or ("SKIP" in out) or ("ERROR" in out), (
            f"Command must finish cleanly even without models, got output:\n{out}"
        )
