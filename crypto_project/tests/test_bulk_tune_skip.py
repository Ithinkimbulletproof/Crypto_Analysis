import optuna
import pytest

from crypto_analysis.ml_models import hyperparams_tuner as ht

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_study(storage, currency, horizon, model, n):
    name = ht.build_study_name(currency, horizon, model)
    study = optuna.create_study(
        study_name=name, storage=storage, direction="minimize", load_if_exists=True
    )
    need = n - len(study.trials)
    if need > 0:
        study.optimize(lambda t: t.suggest_float("x", 0.0, 1.0), n_trials=need)
    return study


@pytest.fixture
def storage(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path.as_posix()}/optuna.db"
    monkeypatch.setattr(ht, "OPTUNA_STORAGE_URL", url)
    return url


def test_all_models_complete_returns_true(storage):
    for m in ["xgb", "lgb"]:
        _make_study(storage, "BTC/USDT", "4h", m, 50)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 50) is True


def test_one_model_below_target_returns_false(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50)
    _make_study(storage, "BTC/USDT", "4h", "lgb", 30)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 50) is False


def test_missing_study_returns_false(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 50) is False


def test_higher_target_not_met_returns_false(storage):
    for m in ["xgb", "lgb"]:
        _make_study(storage, "BTC/USDT", "4h", m, 50)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 150) is False


def test_only_target_horizon_counts(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50)
    assert ht.studies_complete("BTC/USDT", "24h", ["xgb"], 50) is False


def test_missing_db_returns_false(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ht, "OPTUNA_STORAGE_URL", f"sqlite:///{tmp_path.as_posix()}/none.db"
    )
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb"], 50) is False
