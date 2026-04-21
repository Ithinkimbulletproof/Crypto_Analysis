import numpy as np
import logging
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from typing import Iterator, List, Tuple, Any

logger = logging.getLogger(__name__)


DEFAULT_PURGE_BARS = 36  # соответствует MAX_HOLDING_PERIODS['24h']


def purged_time_series_split(
    n_samples: int,
    n_splits: int = 3,
    purge: int = DEFAULT_PURGE_BARS,
    min_fold_size: int = 20,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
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
        return X[:, :self._base_cols]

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
            weighted_proba = (reshaped * weights_expanded).sum(axis=1)
            return weighted_proba
        else:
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
        
        self.meta_models = {
            'average': AverageMetaModel(n_models=self.n_base_models, n_classes=self.n_classes, weighted=False),
            'weighted_average': AverageMetaModel(n_models=self.n_base_models, n_classes=self.n_classes, weighted=True),
            'logistic': LogisticRegression(
                solver='lbfgs', 
                random_state=42, 
                class_weight='balanced',
                max_iter=1000
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100, 
                max_depth=5, 
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'xgboost': XGBClassifier(
                n_estimators=100, 
                max_depth=3, 
                learning_rate=0.1,
                random_state=42,
                eval_metric='mlogloss',
                verbosity=0
            ),
            'lightgbm': LGBMClassifier(
                n_estimators=100, 
                max_depth=3, 
                learning_rate=0.1,
                random_state=42,
                verbosity=-1,
                class_weight='balanced'
            )
        }
        self.best_meta_model = None
        self.best_meta_name = None
        self.base_model_weights = None  # Веса для адаптивного взвешивания
        
    def select_best_meta_model(self, X_stacking: np.ndarray, y_true: np.ndarray) -> Tuple[Any, str]:
        """Выбирает лучший мета-алгоритм через purged temporal CV.

        В отличие от старого TimeSeriesSplit(3) без purge, здесь между
        train- и test-фолдом вставляется gap = self.purge_bars, что
        устраняет label-leakage (path-aware таргет на горизонте 24h
        занимает до MAX_HOLDING_PERIODS баров в будущее, поэтому
        соседние bars нельзя использовать для обучения и валидации
        одновременно).
        """
        logger.info("🔍 Выбираем лучший мета-алгоритм (purged CV)...")

        n_samples = len(y_true)
        folds = list(
            purged_time_series_split(
                n_samples=n_samples,
                n_splits=3,
                purge=self.purge_bars,
            )
        )

        if not folds:
            logger.warning(
                f"⚠️ Недостаточно данных для purged CV "
                f"(n={n_samples}, purge={self.purge_bars}). "
                f"Fallback: выбираем 'average' как безопасный default."
            )
            default = self.meta_models['average']
            return default, 'average'

        best_score = -1.0
        best_model = None
        best_name = None

        for name, model in self.meta_models.items():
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
                            average='weighted',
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
                f"  {name}: F1 = {mean_score:.4f} "
                f"(±{scores.std():.4f}, folds={len(scores)})"
            )

            if mean_score > best_score:
                best_score = mean_score
                best_model = model
                best_name = name

        if best_model is None:
            logger.warning("⚠️ Ни один мета-алгоритм не прошёл CV. Fallback: 'average'.")
            return self.meta_models['average'], 'average'

        logger.info(f"🏆 Выбран лучший мета-алгоритм: {best_name} (F1 = {best_score:.4f})")
        return best_model, best_name

    def fit(self, X_stacking: np.ndarray, y_true: np.ndarray) -> 'AdvancedStacking':
        # Вычисляем веса базовых моделей на основе их уверенности и точности
        # Используем только base_probs часть (первые n_base_models * n_classes столбцов)
        n_samples = X_stacking.shape[0]
        base_cols = self.n_base_models * self.n_classes
        X_base = X_stacking[:, :base_cols]
        
        # Извлекаем предсказания каждой базовой модели
        base_predictions = X_base.reshape(n_samples, self.n_base_models, self.n_classes)
        
        # Вычисляем уверенность каждой модели (максимальная вероятность)
        model_confidences = np.max(base_predictions, axis=2).mean(axis=0)
        
        # Вычисляем точность каждой модели
        from sklearn.metrics import accuracy_score
        model_accuracies = []
        for i in range(self.n_base_models):
            model_preds = np.argmax(base_predictions[:, i, :], axis=1)
            acc = accuracy_score(y_true, model_preds)
            model_accuracies.append(acc)
        
        model_accuracies = np.array(model_accuracies)
        
        # Комбинируем уверенность и точность для весов
        # Более точные и уверенные модели получают больший вес
        combined_scores = 0.6 * model_accuracies + 0.4 * model_confidences
        if combined_scores.sum() > 0:
            self.base_model_weights = combined_scores / combined_scores.sum()
        else:
            self.base_model_weights = np.ones(self.n_base_models) / self.n_base_models
        
        logger.info(f"Веса базовых моделей: {self.base_model_weights}")
        
        # Выбираем лучший мета-алгоритм через purged CV...
        self.best_meta_model, self.best_meta_name = self.select_best_meta_model(X_stacking, y_true)

        # ... и обучаем его на полном stacking-наборе.
        # ВАЖНО: калибровка намеренно вынесена в отдельный метод calibrate(),
        # чтобы проводиться на temporal hold-out set'е ПОСЛЕ stacking training
        # (см. Phase 1.2). Старая схема calibrated(..., cv=TimeSeriesSplit(3))
        # протекала и давала оптимистично-смещённые вероятности.
        if not isinstance(self.best_meta_model, AverageMetaModel):
            self.best_meta_model.fit(X_stacking, y_true)

        self._is_calibrated = False
        return self

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        method: str = 'isotonic',
    ) -> 'AdvancedStacking':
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
            self._is_calibrated = True
            return self

        if len(np.unique(y_calib)) < 2 or len(y_calib) < 30:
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
                cv='prefit',
            )
            calibrated.fit(X_calib, y_calib)
            self.best_meta_model = calibrated
            self._is_calibrated = True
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

class MultiLevelStacking:

    def __init__(self, purge_bars: int = DEFAULT_PURGE_BARS):
        self.level1_model = None
        self.level2_model = None
        self.level1_name = None
        self.level2_name = None
        self.purge_bars = int(purge_bars)

    def fit(self, base_predictions: List[np.ndarray], y_true: np.ndarray) -> 'MultiLevelStacking':
        """Двухуровневый stacking с temporal-изоляцией между уровнями.

        Раньше Level-2 обучался на in-sample предсказаниях Level-1 (fit и
        predict на одних и тех же X_level1) — классический leak. Теперь:
        Level-1 fit'ится на первой части stacking-zone, его OOS-предсказания
        на второй части становятся фичами Level-2. Между частями
        выдерживается purge = MAX_HOLDING_PERIODS.
        """
        logger.info("🏗️ Обучаем многоуровневый стекинг (temporal-изоляция между уровнями)...")

        X_level1_full = np.concatenate(base_predictions, axis=1)
        n = len(y_true)

        level2_share = 0.40
        n_level2 = max(int(n * level2_share), 60)
        level1_end = n - n_level2 - self.purge_bars

        if level1_end < 60 or n_level2 < 60:
            logger.warning(
                f"⚠️ Недостаточно данных для purged split между Level-1 и Level-2 "
                f"(n={n}, purge={self.purge_bars}). Fallback: единый AdvancedStacking без Level-2."
            )
            level1_stacking = AdvancedStacking(purge_bars=self.purge_bars)
            level1_stacking.fit(X_level1_full, y_true)
            self.level1_model = level1_stacking.best_meta_model
            self.level1_name = level1_stacking.best_meta_name
            self.level2_model = level1_stacking.best_meta_model
            self.level2_name = level1_stacking.best_meta_name
            return self

        X_l1_fit = X_level1_full[:level1_end]
        y_l1_fit = y_true[:level1_end]
        X_l2_fit = X_level1_full[level1_end + self.purge_bars :]
        y_l2_fit = y_true[level1_end + self.purge_bars :]

        level1_stacking = AdvancedStacking(purge_bars=self.purge_bars)
        level1_stacking.fit(X_l1_fit, y_l1_fit)
        self.level1_model = level1_stacking.best_meta_model
        self.level1_name = level1_stacking.best_meta_name

        level1_oos_preds = level1_stacking.predict_proba(X_l2_fit)
        X_level2 = np.concatenate([X_l2_fit, level1_oos_preds], axis=1)

        level2_stacking = AdvancedStacking(purge_bars=self.purge_bars)
        level2_stacking.fit(X_level2, y_l2_fit)
        self.level2_model = level2_stacking.best_meta_model
        self.level2_name = level2_stacking.best_meta_name

        logger.info(f"✅ Многоуровневый стекинг обучен:")
        logger.info(f"  Уровень 1: {self.level1_name} (n={level1_end})")
        logger.info(f"  Уровень 2: {self.level2_name} (n={n - level1_end - self.purge_bars})")

        return self
    
    def predict(self, base_predictions: List[np.ndarray]) -> np.ndarray:
        if self.level1_model is None or self.level2_model is None:
            raise ValueError("Модель не обучена. Вызовите fit() сначала.")

        X_level1 = np.concatenate(base_predictions, axis=1)
        level1_predictions = self.level1_model.predict_proba(X_level1)

        X_level2 = np.concatenate([X_level1, level1_predictions], axis=1)
        return self.level2_model.predict(X_level2)
    
    def predict_proba(self, base_predictions: List[np.ndarray]) -> np.ndarray:
        if self.level1_model is None or self.level2_model is None:
            raise ValueError("Модель не обучена. Вызовите fit() сначала.")

        X_level1 = np.concatenate(base_predictions, axis=1)
        level1_predictions = self.level1_model.predict_proba(X_level1)

        X_level2 = np.concatenate([X_level1, level1_predictions], axis=1)
        return self.level2_model.predict_proba(X_level2)
