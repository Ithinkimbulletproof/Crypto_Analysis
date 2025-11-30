import numpy as np
import pandas as pd
import logging
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from typing import List, Tuple, Any

logger = logging.getLogger(__name__)

class AverageMetaModel(BaseEstimator, ClassifierMixin):
    """Мета-модель для простого или взвешенного усреднения предсказаний"""
    
    def __init__(self, n_models=3, n_classes=3, weighted=False):
        self.n_models = n_models
        self.n_classes = n_classes
        self.weighted = weighted
        self.weights = None
        self.classes_ = None
        
    def fit(self, X, y):
        # Сохраняем классы для совместимости с sklearn
        self.classes_ = np.unique(y)
        
        if self.weighted:
            # Вычисляем веса на основе точности каждой модели
            n_samples = X.shape[0]
            expected_cols = self.n_models * self.n_classes
            if X.shape[1] != expected_cols:
                actual_models = X.shape[1] // self.n_classes
                reshaped = X.reshape(n_samples, actual_models, self.n_classes)
            else:
                reshaped = X.reshape(n_samples, self.n_models, self.n_classes)
            
            # Вычисляем точность каждой модели через кросс-валидацию
            from sklearn.model_selection import cross_val_predict
            from sklearn.metrics import accuracy_score
            
            model_accuracies = []
            for i in range(reshaped.shape[1]):
                model_preds = np.argmax(reshaped[:, i, :], axis=1)
                acc = accuracy_score(y, model_preds)
                model_accuracies.append(acc)
            
            # Нормализуем веса (более точные модели получают больший вес)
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
        n_samples = X.shape[0]
        expected_cols = self.n_models * self.n_classes
        if X.shape[1] != expected_cols:
            # Пытаемся адаптироваться, если число моделей отличается
            actual_models = X.shape[1] // self.n_classes
            reshaped = X.reshape(n_samples, actual_models, self.n_classes)
        else:
            reshaped = X.reshape(n_samples, self.n_models, self.n_classes)
        
        if self.weighted and self.weights is not None:
            # Взвешенное усреднение
            weights_expanded = self.weights.reshape(1, -1, 1)
            weighted_proba = (reshaped * weights_expanded).sum(axis=1)
            return weighted_proba
        else:
            # Простое усреднение
            return reshaped.mean(axis=1)
    
    def get_params(self, deep=True):
        return {"n_models": self.n_models, "n_classes": self.n_classes, "weighted": self.weighted}
    
    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

class AdvancedStacking:
    
    def __init__(self):
        # Определяем количество моделей и классов динамически
        self.n_base_models = 3  # xgb, lgb, catboost
        self.n_classes = 3  # SHORT, HOLD, LONG
        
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
        """Выбирает лучший мета-алгоритм через кросс-валидацию"""
        logger.info("🔍 Выбираем лучший мета-алгоритм...")
        
        best_score = -1
        best_model = None
        best_name = None
        
        for name, model in self.meta_models.items():
            try:
                scores = cross_val_score(
                    model, X_stacking, y_true, 
                    cv=3, scoring='f1_weighted', n_jobs=-1
                )
                mean_score = scores.mean()
                
                logger.info(f"  {name}: F1 = {mean_score:.4f} (±{scores.std():.4f})")
                
                if mean_score > best_score:
                    best_score = mean_score
                    best_model = model
                    best_name = name
                    
            except Exception as e:
                logger.warning(f"Ошибка при тестировании {name}: {e}")
                continue
        
        logger.info(f"🏆 Выбран лучший мета-алгоритм: {best_name} (F1 = {best_score:.4f})")
        return best_model, best_name
    
    def fit(self, X_stacking: np.ndarray, y_true: np.ndarray) -> 'AdvancedStacking':
        # Вычисляем веса базовых моделей на основе их уверенности и точности
        n_samples = X_stacking.shape[0]
        n_base_models = X_stacking.shape[1] // self.n_classes
        
        # Извлекаем предсказания каждой базовой модели
        base_predictions = X_stacking.reshape(n_samples, n_base_models, self.n_classes)
        
        # Вычисляем уверенность каждой модели (максимальная вероятность)
        model_confidences = np.max(base_predictions, axis=2).mean(axis=0)
        
        # Вычисляем точность каждой модели
        from sklearn.metrics import accuracy_score
        model_accuracies = []
        for i in range(n_base_models):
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
            self.base_model_weights = np.ones(n_base_models) / n_base_models
        
        logger.info(f"Веса базовых моделей: {self.base_model_weights}")
        
        # Выбираем лучший мета-алгоритм
        self.best_meta_model, self.best_meta_name = self.select_best_meta_model(X_stacking, y_true)

        # Калибровка вероятностей (пропускаем для AverageMetaModel, так как это просто усреднение)
        if isinstance(self.best_meta_model, AverageMetaModel):
            logger.info(f"🔧 Пропускаем калибровку для {self.best_meta_name} (это усреднение вероятностей)")
            # AverageMetaModel уже работает с вероятностями, калибровка не нужна
        else:
            # Используем isotonic regression для лучшей калибровки (работает лучше для многоклассовых задач)
            logger.info(f"🔧 Калибровка вероятностей для {self.best_meta_name} (method='isotonic')...")
        calibrated_model = CalibratedClassifierCV(
            estimator=self.best_meta_model,
                method='isotonic',  # Изменено с 'sigmoid' на 'isotonic' для лучшей калибровки
            cv=3
        )
        
        calibrated_model.fit(X_stacking, y_true)
        self.best_meta_model = calibrated_model
        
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
    
    def __init__(self):
        self.level1_model = None
        self.level2_model = None
        self.level1_name = None
        self.level2_name = None
        
    def fit(self, base_predictions: List[np.ndarray], y_true: np.ndarray) -> 'MultiLevelStacking':
        logger.info("🏗️ Обучаем многоуровневый стекинг...")

        X_level1 = np.concatenate(base_predictions, axis=1)

        level1_stacking = AdvancedStacking()
        level1_stacking.fit(X_level1, y_true)
        self.level1_model = level1_stacking.best_meta_model
        self.level1_name = level1_stacking.best_meta_name

        level1_predictions = level1_stacking.predict_proba(X_level1)

        X_level2 = np.concatenate([X_level1, level1_predictions], axis=1)

        level2_stacking = AdvancedStacking()
        level2_stacking.fit(X_level2, y_true)
        self.level2_model = level2_stacking.best_meta_model
        self.level2_name = level2_stacking.best_meta_name
        
        logger.info(f"✅ Многоуровневый стекинг обучен:")
        logger.info(f"  Уровень 1: {self.level1_name}")
        logger.info(f"  Уровень 2: {self.level2_name}")
        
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
