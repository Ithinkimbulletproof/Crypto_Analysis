"""Единые пути к артефактам ML-пайплайна.

Раньше каталог моделей задавался пятью способами: относительным ``"models"``
(train_models, predictions, walk_forward, auto_retrain — то есть ОТ ТЕКУЩЕГО
рабочего каталога) и абсолютным путём от ``__file__`` (hyperparams_tuner).
Из-за этого при запуске не из корня проекта базовые модели и трансформер
одной пары попадали в РАЗНЫЕ каталоги, а инференс тихо пропускал горизонт
(«model not found» → warning → continue). Для автозапуска через .bat/.vbs,
где рабочий каталог задаёт планировщик, это был реальный сценарий.

Здесь все пути считаются от корня Django-проекта (каталог с ``manage.py``),
то есть совпадают с прежним абсолютным вариантом hyperparams_tuner и с
прежним относительным при запуске из корня проекта.
"""

from __future__ import annotations

import os
from pathlib import Path

# .../crypto_project/crypto_analysis/ml_models/paths.py → .../crypto_project
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

MODEL_DIR: str = str(PROJECT_ROOT / "models")
BACKUP_DIR: str = os.path.join(MODEL_DIR, "backup")
WF_REPORTS_DIR: str = os.path.join(MODEL_DIR, "wf_reports")

# Каталоги входных/выходных ДАННЫХ намеренно остаются относительными: их
# подменяют тесты и ops-скрипты через рабочий каталог (`chdir`), а расхождения
# между модулями у них нет — все читают одно и то же относительное имя.
DATA_DIRNAME = "data_exports"
HYPERPARAMS_DIRNAME = "hyperparams"
PREDICTIONS_DIRNAME = "latest_predictions"


def ensure_model_dir() -> str:
    """Создать каталог моделей, если его ещё нет, и вернуть путь."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    return MODEL_DIR
