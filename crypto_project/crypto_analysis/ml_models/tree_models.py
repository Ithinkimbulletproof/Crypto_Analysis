import logging
import sys
import warnings
from io import StringIO

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from crypto_analysis.ml_models.feature_freeze import NON_FEATURE_COLUMNS
from crypto_analysis.ml_models.seeding import SEED

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")


class DataTransformer:
    def __init__(self, standardize=False, lookback=24, target_horizon="1h"):
        self.standardize = standardize
        self.lookback = lookback
        self.target_horizon = target_horizon
        self.scaler = None
        self.feature_cols_ = None

    def fit(self, df):
        df = self._base_features(df.copy())
        # Тот же список не-фич, что и в train_models/bar_sampling_ab: раньше
        # здесь было своё усечённое перечисление из трёх колонок, и служебные
        # chunk_id/has_gap попадали в набор трансформера.
        excluded = NON_FEATURE_COLUMNS | {self._target_col()}
        self.feature_cols_ = [
            col for col in df.select_dtypes(include=[np.number]).columns if col not in excluded
        ]
        if self.standardize:
            from sklearn import preprocessing

            self.scaler = preprocessing.StandardScaler()
            self.scaler.fit(df[self.feature_cols_])
        return self

    def transform(self, df):
        df = self._base_features(df.copy())
        if self.feature_cols_ is None:
            raise ValueError("Call fit first!")

        missing = []
        fill_map = {}
        for expected_col in self.feature_cols_:
            if expected_col not in df.columns:
                if expected_col == "dayofweek" and "day_of_week" in df.columns:
                    fill_map[expected_col] = df["day_of_week"]
                    continue
                if expected_col == "day_of_week" and "dayofweek" in df.columns:
                    fill_map[expected_col] = df["dayofweek"]
                    continue
                if expected_col == "news_hour_numeric" and "hour" in df.columns:
                    fill_map[expected_col] = df["hour"]
                    continue
                missing.append(expected_col)

        if fill_map:
            df = pd.concat([df, pd.DataFrame(fill_map)], axis=1)
        if missing:
            missing_df = pd.DataFrame(0, index=df.index, columns=missing)
            df = pd.concat([df, missing_df], axis=1)

        if self.standardize and self.scaler is not None:
            df[self.feature_cols_] = self.scaler.transform(df[self.feature_cols_].fillna(0))
        return df

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def _base_features(self, df):
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df[df["date"].notna()]
            df["hour"] = df["date"].dt.hour
            df["day_of_week"] = df["date"].dt.dayofweek
            df["date_numeric"] = df["date"].apply(lambda x: x.timestamp())
            df.drop(columns=["date"], inplace=True)

        df.rename(columns=lambda x: str(x).replace(" ", "_").replace(".", "_"), inplace=True)

        if "close_price" not in df.columns:
            raise KeyError(
                f"Колонка 'close_price' отсутствует в DataFrame. Доступные колонки: {df.columns.tolist()}"
            )

        df["current_price"] = df["close_price"]
        df["lag_1h"] = df["close_price"].shift(1)
        df["lag_24h"] = df["close_price"].shift(24)

        cols_to_drop = ["cryptocurrency", "news_hour"]
        df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

        return df

    def _target_col(self):
        return "close_price_1h" if self.target_horizon == "1h" else "close_price_24h"

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def prepare_features(df, standardize=False):
    transformer = DataTransformer(standardize=standardize)
    return transformer.fit_transform(df)


def train_model_on_fold(X_train, y_train, model_type, params):
    """
    Обучает модель на одном фолде, используя scikit-learn-совместимый API.
    """
    if model_type == "xgb":
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
    elif model_type == "lgb":
        model = LGBMClassifier(**params)
        original_stderr = sys.stderr
        sys.stderr = StringIO()
        try:
            model.fit(X_train, y_train)
        finally:
            sys.stderr = original_stderr
    elif model_type == "catboost":
        cat_params = params.copy()
        if "n_estimators" in cat_params:
            cat_params["iterations"] = cat_params.pop("n_estimators")
        model = CatBoostClassifier(**cat_params, verbose=0)
        try:
            model.fit(X_train, y_train)
        except Exception as e:
            err = str(e).lower()
            cuda_related = ("cuda" in err) or ("gpu" in err)
            if not cuda_related:
                raise
            logging.warning(
                "CatBoost fold training failed on GPU, switching to CPU: %s",
                e,
            )
            cpu_params = cat_params.copy()
            cpu_params["task_type"] = "CPU"
            cpu_params.pop("devices", None)
            model = CatBoostClassifier(**cpu_params, verbose=0)
            model.fit(X_train, y_train)
    elif model_type == "logreg":
        # Логистическая регрессия — лёгкая diversity-модель (Фаза 3.4). Scaler
        # обязателен (масштаб фич разный). predict_proba — как у деревьев.
        # Быстрые солверы вместо saga (не сходился на реале → до max_iter, ~280с):
        #   l2 → lbfgs (multinomial, quasi-Newton, устойчив к коллинеарности);
        #   l1 → liblinear (coord descent, кратно быстрее saga на дублях raw+scaled).
        # liblinear multiclass deprecated (error в sklearn 1.8) → явный OneVsRest
        # (тот же результат, future-proof, n_jobs распараллеливает 3 бинарных фита).
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        penalty = params.get("penalty", "l2")
        common = {
            "C": float(params.get("C", 1.0)),
            "max_iter": int(params.get("max_iter", 300)),
            "tol": 5e-3,
            "class_weight": "balanced",
            "random_state": int(params.get("random_state", SEED)),
        }
        if penalty == "l1":
            clf = OneVsRestClassifier(
                LogisticRegression(penalty="l1", solver="liblinear", **common),
                n_jobs=-1,
            )
        else:
            clf = LogisticRegression(penalty="l2", solver="lbfgs", **common)
        model = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        model.fit(X_train, y_train)
    else:
        raise ValueError(f"Неподдерживаемый тип модели: {model_type}")

    return model
