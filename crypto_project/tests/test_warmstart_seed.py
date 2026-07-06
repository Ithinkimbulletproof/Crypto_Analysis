"""Warm-start-засев Optuna-студий при bump FEATURE_FREEZE_VERSION (Фаза 3.6).

При создании новой (пустой) студии `…__vНОВАЯ` берём best-params лучшей
предшественницы `…__vСТАРАЯ` того же (currency, horizon, model) → старт от
прошлого оптимума. Тест хелпера на изолированном temp-SQLite (прод-БД не трогаем).
"""
import optuna
import pytest

from crypto_analysis.ml_models.hyperparams_tuner import _warmstart_seed_params

optuna.logging.set_verbosity(optuna.logging.WARNING)

PREFIX = "BTC/USDT__4h__xgb__v"
NEW = "BTC/USDT__4h__xgb__v2026.07.06"


def _make_prior(storage, name, floor=0.0, n=12):
    st = optuna.create_study(study_name=name, storage=storage, direction="minimize")
    st.optimize(lambda t: (t.suggest_float("x", 0.0, 1.0) - 0.3) ** 2 + floor, n_trials=n)
    return st


def _storage(tmp_path):
    return f"sqlite:///{tmp_path / 'w.db'}"


def test_finds_prior_best(tmp_path):
    storage = _storage(tmp_path)
    _make_prior(storage, "BTC/USDT__4h__xgb__v2026.06.17")
    seed = _warmstart_seed_params(NEW, PREFIX, storage)
    assert seed is not None and "x" in seed
    assert 0.0 <= seed["x"] <= 1.0


def test_none_when_no_prior(tmp_path):
    storage = _storage(tmp_path)
    optuna.create_study(study_name=NEW, storage=storage, direction="minimize")
    assert _warmstart_seed_params(NEW, PREFIX, storage) is None


def test_ignores_other_model_and_horizon(tmp_path):
    storage = _storage(tmp_path)
    _make_prior(storage, "BTC/USDT__24h__xgb__v2026.06.17")
    _make_prior(storage, "BTC/USDT__4h__lgb__v2026.06.17")
    assert _warmstart_seed_params(NEW, PREFIX, storage) is None


def test_picks_lower_best_value_across_versions(tmp_path):
    storage = _storage(tmp_path)
    _make_prior(storage, "BTC/USDT__4h__xgb__v2026.05.30", floor=0.5)
    _make_prior(storage, "BTC/USDT__4h__xgb__v2026.06.17", floor=0.0)
    seed = _warmstart_seed_params(NEW, PREFIX, storage)
    assert seed is not None
    assert abs(seed["x"] - 0.3) < 0.25


def test_bad_storage_returns_none():
    assert _warmstart_seed_params(NEW, PREFIX, "sqlite:///nonexistent/x.db") is None
