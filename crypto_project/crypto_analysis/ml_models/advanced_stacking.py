import logging
from collections.abc import Iterator
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from crypto_analysis.ml_models.barrier_sim import max_holding_for
from crypto_analysis.ml_models.seeding import SEED

logger = logging.getLogger(__name__)

# Purge-зона = окно удержания таргета. Раньше здесь стоял литерал 36 с
# комментарием «соответствует MAX_HOLDING_PERIODS['24h']» — то есть копия
# значения, которая молча разошлась бы при смене конфига.
DEFAULT_PURGE_BARS = max_holding_for("24h")

N_META_CV_SPLITS = 3
META_N_ESTIMATORS = 100
META_MAX_DEPTH = 3
META_LEARNING_RATE = 0.1
MIN_CALIBRATION_SAMPLES = 30


def purged_time_series_split(
    n_samples: int,
    n_splits: int = 3,
    purge: int = DEFAULT_PURGE_BARS,
    min_fold_size: int = 20,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Temporal CV с purge-зоной между train и test.

    В отличие от sklearn.TimeSeriesSplit, между train- и test-фолдом
    вставляется purge из `purge` баров — это критично, когда таргеты
    path-aware (формируются из будущих N баров): без purge последние
    train-bars «заглядывают» в первые test-bars через общее окно label'а
    и мета-модель обучается на leak'нутых фичах.

    Схема (n_splits=3): [FOLD0][PURGE][TEST0]  [FOLD0+FOLD1][PURGE][TEST1]  ...
    Yields tuples (train_idx, test_idx) с гарантированным gap'ом между ними.
    """
    if n_samples <= purge + 2 * min_fold_size:
        return

    fold_size = n_samples // (n_splits + 1)
    if fold_size < min_fold_size:
        return

    for k in range(n_splits):
        train_end = fold_size * (k + 1)
        test_start = train_end + purge
        test_end = min(test_start + fold_size, n_samples)

        if test_start >= n_samples or test_end - test_start < min_fold_size:
            continue
        if train_end < min_fold_size:
            continue

        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        yield train_idx, test_idx


class AverageMetaModel(BaseEstimator, ClassifierMixin):
    """Мета-модель для простого или взвешенного усреднения предсказаний.

    Работает только с base_probs (первые n_models × n_classes столбцов),
    дополнительные фичи (HMM regime и т.д.) игнорируются.
    """

    def __init__(self, n_models=3, n_classes=3, weighted=False):
        self.n_models = n_models
        self.n_classes = n_classes
        self.weighted = weighted
        self.weights = None
        self.classes_ = None
        self._base_cols = n_models * n_classes  # сколько столбцов — base probs

    def _extract_base(self, X):
        """Извлечь только base_probs из X (первые n_models*n_classes столбцов)."""
        return X[:, : self._base_cols]

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        X_base = self._extract_base(X)

        if self.weighted:
            n_samples = X_base.shape[0]
            reshaped = X_base.reshape(n_samples, self.n_models, self.n_classes)

            from sklearn.metrics import accuracy_score

            model_accuracies = []
            for i in range(reshaped.shape[1]):
                model_preds = np.argmax(reshaped[:, i, :], axis=1)
                acc = accuracy_score(y, model_preds)
                model_accuracies.append(acc)

            model_accuracies = np.array(model_accuracies)
            if model_accuracies.sum() > 0:
                self.weights = model_accuracies / model_accuracies.sum()
            else:
                self.weights = np.ones(len(model_accuracies)) / len(model_accuracies)

            logger.info(f"Веса моделей для взвешенного усреднения: {self.weights}")
        return self

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_proba(self, X):
        X_base = self._extract_base(X)
        n_samples = X_base.shape[0]
        reshaped = X_base.reshape(n_samples, self.n_models, self.n_classes)

        if self.weighted and self.weights is not None:
            weights_expanded = self.weights.reshape(1, -1, 1)
            return (reshaped * weights_expanded).sum(axis=1)
        return reshaped.mean(axis=1)

    def get_params(self, deep=True):
        return {"n_models": self.n_models, "n_classes": self.n_classes, "weighted": self.weighted}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


class AdvancedStacking:
    def __init__(self, purge_bars: int = DEFAULT_PURGE_BARS):
        self.n_base_models = 3  # xgb, lgb, catboost
        self.n_classes = 3  # SHORT, HOLD, LONG
        self.purge_bars = int(purge_bars)

        self.best_meta_model = None
        self.best_meta_name = None

    def _candidate_meta_models(self) -> dict[str, Any]:
        """Свежий набор кандидатов в мета-модели.

        Строится ПО ЗАПРОСУ, а не в ``__init__``: раньше словарь из шести
        мета-моделей жил полем объекта и целиком уезжал в ``joblib.dump`` вместе
        со стекингом, причём одна из шести была тем же объектом, что и
        ``best_meta_model`` (алиас, а не копия), — после ``calibrate`` поведение
        становилось неочевидным.
        """
        return {
            "average": AverageMetaModel(
                n_models=self.n_base_models, n_classes=self.n_classes, weighted=False
            ),
            "weighted_average": AverageMetaModel(
                n_models=self.n_base_models, n_classes=self.n_classes, weighted=True
            ),
            "logistic": LogisticRegression(
                solver="lbfgs", random_state=SEED, class_weight="balanced", max_iter=1000
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=META_N_ESTIMATORS,
                max_depth=5,
                random_state=SEED,
                class_weight="balanced",
                n_jobs=-1,
            ),
            "xgboost": XGBClassifier(
                n_estimators=META_N_ESTIMATORS,
                max_depth=META_MAX_DEPTH,
                learning_rate=META_LEARNING_RATE,
                random_state=SEED,
                eval_metric="mlogloss",
                verbosity=0,
            ),
            "lightgbm": LGBMClassifier(
                n_estimators=META_N_ESTIMATORS,
                max_depth=META_MAX_DEPTH,
                learning_rate=META_LEARNING_RATE,
                random_state=SEED,
                verbosity=-1,
                class_weight="balanced",
            ),
        }

    def select_best_meta_model(self, X_stacking: np.ndarray, y_true: np.ndarray) -> tuple[Any, str]:
        """Выбирает лучший мета-алгоритм через purged temporal CV.

        В отличие от старого TimeSeriesSplit(3) без purge, здесь между
        train- и test-фолдом вставляется gap = self.purge_bars, что
        устраняет label-leakage (path-aware таргет на горизонте 24h
        занимает до MAX_HOLDING_PERIODS баров в будущее, поэтому
        соседние bars нельзя использовать для обучения и валидации
        одновременно).
        """
        logger.info("🔍 Выбираем лучший мета-алгоритм (purged CV)...")

        candidates = self._candidate_meta_models()
        n_samples = len(y_true)
        folds = list(
            purged_time_series_split(
                n_samples=n_samples,
                n_splits=N_META_CV_SPLITS,
                purge=self.purge_bars,
            )
        )

        if not folds:
            logger.warning(
                f"⚠️ Недостаточно данных для purged CV "
                f"(n={n_samples}, purge={self.purge_bars}). "
                f"Fallback: выбираем 'average' как безопасный default."
            )
            return candidates["average"], "average"

        best_score = -1.0
        best_model = None
        best_name = None

        for name, model in candidates.items():
            fold_scores = []
            for train_idx, test_idx in folds:
                try:
                    if len(np.unique(y_true[train_idx])) < 2:
                        continue
                    candidate = clone(model)
                    candidate.fit(X_stacking[train_idx], y_true[train_idx])
                    preds = candidate.predict(X_stacking[test_idx])
                    fold_scores.append(
                        f1_score(
                            y_true[test_idx],
                            preds,
                            average="weighted",
                            zero_division=0,
                        )
                    )
                except Exception as fold_err:
                    logger.warning(f"  {name}: ошибка на fold — {fold_err}")
                    continue

            if not fold_scores:
                logger.warning(f"  {name}: все фолды упали, пропускаем.")
                continue

            scores = np.array(fold_scores)
            mean_score = float(scores.mean())
            logger.info(
                f"  {name}: F1 = {mean_score:.4f} (±{scores.std():.4f}, folds={len(scores)})"
            )

            if mean_score > best_score:
                best_score = mean_score
                # clone: возвращаем НЕобученную независимую копию, а не объект из
                # словаря кандидатов — иначе best_meta_model был бы его алиасом.
                best_model = clone(model)
                best_name = name

        if best_model is None:
            logger.warning("⚠️ Ни один мета-алгоритм не прошёл CV. Fallback: 'average'.")
            return candidates["average"], "average"

        logger.info(f"🏆 Выбран лучший мета-алгоритм: {best_name} (F1 = {best_score:.4f})")
        return best_model, best_name

    def fit(self, X_stacking: np.ndarray, y_true: np.ndarray) -> "AdvancedStacking":
        """Выбрать мета-алгоритм purged-CV и обучить его на всём stacking-наборе."""
        # Выбираем лучший мета-алгоритм через purged CV...
        self.best_meta_model, self.best_meta_name = self.select_best_meta_model(X_stacking, y_true)

        # ... и обучаем его на полном stacking-наборе.
        # ВАЖНО: калибровка намеренно вынесена в отдельный метод calibrate(),
        # чтобы проводиться на temporal hold-out set'е ПОСЛЕ stacking training
        # (см. Phase 1.2). Старая схема calibrated(..., cv=TimeSeriesSplit(3))
        # протекала и давала оптимистично-смещённые вероятности.
        if not isinstance(self.best_meta_model, AverageMetaModel):
            self.best_meta_model.fit(X_stacking, y_true)

        return self

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        method: str = "isotonic",
    ) -> "AdvancedStacking":
        """Platt/Isotonic калибровка на ОТДЕЛЬНОМ temporal hold-out'е.

        Вызывать ПОСЛЕ fit(), передавая непересекающийся с train-зоной
        отрезок данных (в нашем пайплайне — хвост stacking-zone или отдельная
        calibration-zone между stacking и validation). AverageMetaModel
        калибровке не подлежит: он и так оперирует вероятностями base-моделей.
        """
        if self.best_meta_model is None:
            raise ValueError("Модель не обучена. Вызовите fit() перед calibrate().")

        if isinstance(self.best_meta_model, AverageMetaModel):
            logger.info(
                f"🔧 Пропускаем калибровку для {self.best_meta_name} "
                f"(AverageMetaModel работает на вероятностях base-моделей)."
            )
            return self

        if len(np.unique(y_calib)) < 2 or len(y_calib) < MIN_CALIBRATION_SAMPLES:
            logger.warning(
                f"⚠️ Слишком мало данных/классов для калибровки "
                f"(n={len(y_calib)}, classes={len(np.unique(y_calib))}). Пропускаем."
            )
            return self

        logger.info(
            f"🔧 Калибровка {self.best_meta_name} на hold-out "
            f"(n={len(y_calib)}, method='{method}')..."
        )
        try:
            calibrated = CalibratedClassifierCV(
                estimator=self.best_meta_model,
                method=method,
                cv="prefit",
            )
            calibrated.fit(X_calib, y_calib)
            self.best_meta_model = calibrated
        except Exception as calib_err:
            logger.warning(f"⚠️ Калибровка не удалась ({calib_err}). Используем raw-модель.")

        return self

    def predict(self, X_stacking: np.ndarray) -> np.ndarray:
        if self.best_meta_model is None:
            raise ValueError("Модель не обучена. Вызовите fit() сначала.")

        return self.best_meta_model.predict(X_stacking)

    def predict_proba(self, X_stacking: np.ndarray) -> np.ndarray:
        if self.best_meta_model is None:
            raise ValueError("Модель не обучена. Вызовите fit() сначала.")

        return self.best_meta_model.predict_proba(X_stacking)
