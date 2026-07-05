import optuna
import pytest

from crypto_analysis.ml_models import hyperparams_tuner as ht

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _increasing(trial):
    trial.suggest_int("x", 0, 1)
    return float(trial.number)


def _decreasing(trial):
    trial.suggest_int("x", 0, 1)
    return -float(trial.number)


def _make_study(storage, currency, horizon, model, n, objective):
    name = ht.build_study_name(currency, horizon, model)
    study = optuna.create_study(
        study_name=name, storage=storage, direction="minimize", load_if_exists=True
    )
    need = n - len(study.trials)
    if need > 0:
        study.optimize(objective, n_trials=need)
    return study


@pytest.fixture
def storage(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path.as_posix()}/optuna.db"
    monkeypatch.setattr(ht, "OPTUNA_STORAGE_URL", url)
    return url


def test_plateaued_pure():
    assert ht._plateaued(40, 5, 30) is True
    assert ht._plateaued(40, 15, 30) is False
    assert ht._plateaued(40, None, 30) is False
    assert ht._plateaued(40, 5, 0) is False


def test_count_complete_true(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50, _decreasing)
    _make_study(storage, "BTC/USDT", "4h", "lgb", 50, _decreasing)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 50, patience=30) is True


def test_below_target_still_improving_false(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50, _decreasing)
    _make_study(storage, "BTC/USDT", "4h", "lgb", 30, _decreasing)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 50, patience=30) is False


def test_below_target_but_plateaued_true(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50, _decreasing)
    _make_study(storage, "BTC/USDT", "4h", "lgb", 40, _increasing)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 50, patience=30) is True


def test_patience_zero_disables_plateau(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 40, _increasing)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb"], 50, patience=0) is False


def test_missing_study_false(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50, _decreasing)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 50, patience=30) is False


def test_higher_target_still_improving_false(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50, _decreasing)
    _make_study(storage, "BTC/USDT", "4h", "lgb", 50, _decreasing)
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb", "lgb"], 150, patience=30) is False


def test_only_target_horizon_counts(storage):
    _make_study(storage, "BTC/USDT", "4h", "xgb", 50, _decreasing)
    assert ht.studies_complete("BTC/USDT", "24h", ["xgb"], 50, patience=30) is False


def test_missing_db_false(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ht, "OPTUNA_STORAGE_URL", f"sqlite:///{tmp_path.as_posix()}/none.db"
    )
    assert ht.studies_complete("BTC/USDT", "4h", ["xgb"], 50, patience=30) is False


def test_early_stop_callback_stops_on_plateau(storage):
    name = ht.build_study_name("BTC/USDT", "4h", "xgb")
    study = optuna.create_study(
        study_name=name, storage=storage, direction="minimize"
    )
    study.optimize(_increasing, n_trials=200, callbacks=[ht._make_early_stop(10)])
    assert len(study.trials) < 200
    assert len(study.trials) <= 15


def test_early_stop_callback_runs_full_when_improving(storage):
    name = ht.build_study_name("BTC/USDT", "24h", "xgb")
    study = optuna.create_study(
        study_name=name, storage=storage, direction="minimize"
    )
    study.optimize(_decreasing, n_trials=40, callbacks=[ht._make_early_stop(10)])
    assert len(study.trials) == 40
