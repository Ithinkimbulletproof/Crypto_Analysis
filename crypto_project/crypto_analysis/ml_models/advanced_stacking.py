import numpy as np
import pandas as pd
import logging
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from typing import List, Tuple, Any

logger = logging.getLogger(__name__)

class AdvancedStacking:
    
    def __init__(self):
        self.meta_models = {
            'logistic': LogisticRegression(
                solver='liblinear', 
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
        self.best_meta_model, self.best_meta_name = self.select_best_meta_model(X_stacking, y_true)

        self.best_meta_model.fit(X_stacking, y_true)
        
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
