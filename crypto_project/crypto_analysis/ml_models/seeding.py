"""Единая точка управления random seed для ML-пайплайна.

Раньше `train_models` при импорте молча перенастраивал глобальный RNG и режим
cuDNN всего процесса — включая ту часть, которая к обучению отношения не имеет
(инференс, бэктест, management-команды). Побочный эффект на уровне импорта
делал поведение непредсказуемым: достаточно было импортировать модуль, чтобы
изменить numpy/torch у всего процесса.

Теперь seed выставляется ЯВНО — вызовом `set_global_seed()` в точке входа
обучения, а константа `SEED` импортируется везде, где нужен `random_state`.
"""

from __future__ import annotations

import logging
import random

import numpy as np

logger = logging.getLogger(__name__)

SEED = 42


def set_global_seed(seed: int = SEED, deterministic_cudnn: bool = True) -> None:
    """Выставить seed для random/numpy/torch и (опционально) детерминизм cuDNN.

    Вызывается явно в начале обучения, а не при импорте модуля.
    `deterministic_cudnn=True` повторяет прежнее поведение train_models:
    детерминированные алгоритмы cuDNN ценой части производительности.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # torch не обязателен для части путей (инференс на CPU)
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
        if deterministic_cudnn:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
