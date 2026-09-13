"""
Глобальные фикстуры для pytest.

`seed_numpy` — страховка от случайного глобального ``np.random`` в тестах:
почти весь набор детерминирован сам по себе (локальный
``np.random.default_rng(seed)``), и эта фикстура нужна только для мест, где
кто-то по инерции взял глобальный генератор. Полагаться на неё как на
источник детерминизма нельзя — глобальный seed ломается при параллельном
прогоне и переупорядочивании тестов.

`isolate_wf_reports` уводит отчёты walk-forward во временный каталог: тесты
реестра моделей гоняют настоящий `retrain_currency`, а он вызывает
`save_wf_report`, и без изоляции каждый прогон оставлял json в рабочем
`crypto_project/models/wf_reports/`.

Общие фабрики синтетических кадров живут в `tests.factories` — они нужны
как обычные функции (внутри parametrize, в модульных хелперах), поэтому
сделаны не фикстурами.
"""

import random

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def seed_numpy():
    np.random.seed(42)
    random.seed(42)
    yield


@pytest.fixture(scope="session", autouse=True)
def isolate_wf_reports(tmp_path_factory):
    """Отчёты walk-forward пишутся во временный каталог, а не в рабочий."""
    from crypto_analysis.ml_models import walk_forward

    target = tmp_path_factory.mktemp("wf_reports")
    patcher = pytest.MonkeyPatch()
    patcher.setattr(walk_forward, "WF_REPORTS_DIR", str(target))
    yield target
    patcher.undo()
