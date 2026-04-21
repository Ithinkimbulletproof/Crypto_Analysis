"""
Глобальные фикстуры для pytest.

* `seed_numpy` — фиксирует numpy RNG на каждую test-function, чтобы
  тесты со сгенерированными OHLCV / labels были детерминированными.
"""
import os
import random
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def seed_numpy():
    np.random.seed(42)
    random.seed(42)
    yield


@pytest.fixture(scope="session")
def models_dir_override(tmp_path_factory):
    """
    Перенаправляем MODEL_DIR из auto_retrain на изолированную папку,
    чтобы тесты не трогали реальные `models/` в workspace.
    """
    tmp = tmp_path_factory.mktemp("models_dir")
    (tmp / "backup").mkdir(exist_ok=True)
    original = os.environ.get("MODEL_DIR_TEST_OVERRIDE")
    os.environ["MODEL_DIR_TEST_OVERRIDE"] = str(tmp)
    yield str(tmp)
    if original is None:
        os.environ.pop("MODEL_DIR_TEST_OVERRIDE", None)
    else:
        os.environ["MODEL_DIR_TEST_OVERRIDE"] = original
