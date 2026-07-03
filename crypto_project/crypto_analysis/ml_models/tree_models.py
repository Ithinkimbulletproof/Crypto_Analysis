import sys
import joblib
import logging
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from io import StringIO
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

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
        self.feature_cols_ = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col not in [self._target_col(), "close_price_1h", "close_price_24h", "target"]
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
                if expected_col.endswith('_1'):
                    base_name = expected_col[:-2]
                    if base_name in df.columns:
                        fill_map[expected_col] = df[base_name]
                        continue
                if expected_col == 'dayofweek' and 'day_of_week' in df.columns:
                    fill_map[expected_col] = df['day_of_week']
                    continue
                if expected_col == 'day_of_week' and 'dayofweek' in df.columns:
                    fill_map[expected_col] = df['dayofweek']
                    continue
                if expected_col == 'news_hour_numeric' and 'hour' in df.columns:
                    fill_map[expected_col] = df['hour']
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
        if 'n_estimators' in cat_params:
            cat_params['iterations'] = cat_params.pop('n_estimators')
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
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.multiclass import OneVsRestClassifier

        penalty = params.get("penalty", "l2")
        common = {
            "C": float(params.get("C", 1.0)),
            "max_iter": int(params.get("max_iter", 300)),
            "tol": 5e-3,
            "class_weight": "balanced",
            "random_state": int(params.get("random_state", 42)),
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


def train_base_models(df, params_xgb, params_lgb, params_cat, target):
    df_prepared = prepare_features(df, standardize=False)

    if target == "price_1h":
        df_prepared["price_1h"] = df_prepared["close_price"].shift(-1)
    elif target == "price_24h":
        df_prepared["price_24h"] = df_prepared["close_price"].shift(-24)
    else:
        raise ValueError("target должен быть 'price_1h' или 'price_24h'")

    df_prepared = df_prepared.dropna()

    X = df_prepared.drop(
        columns=["close_price", "price_1h", "price_24h"], errors="ignore"
    )
    y = df_prepared[target]

    logging.info("Обучение XGBoost...")
    model_xgb = train_model_on_fold(X, y, model_type="xgb", params=params_xgb)
    logging.info("Обучение LightGBM...")
    model_lgb = train_model_on_fold(X, y, model_type="lgb", params=params_lgb)
    logging.info("Обучение CatBoost...")
    model_cat = train_model_on_fold(X, y, model_type="catboost", params=params_cat)

    return {
        "xgb": model_xgb,
        "lgb": model_lgb,
        "catboost": model_cat,
    }


def predict_base_models(models, X):
    X_prepared = prepare_features(X, standardize=False)

    for col in X_prepared.columns:
        if X_prepared[col].dtype == "object":
            X_prepared[col] = X_prepared[col].astype("category")

    dmatrix = xgb.DMatrix(
        X_prepared, feature_names=X_prepared.columns.tolist(), enable_categorical=True
    )
    pred_xgb = models["xgb"].predict(dmatrix)

    pred_lgb = models["lgb"].predict(X_prepared)
    pred_cat = models["catboost"].predict(X_prepared)

    return {
        "xgb": pred_xgb,
        "lgb": pred_lgb,
        "catboost": pred_cat,
    }


def plot_feature_importance(
    model, feature_names, model_type="xgb", top_n=20, save_path=None
):
    if model_type == "xgb":
        if hasattr(model, "get_score"):
            importance_dict = model.get_score(importance_type="weight")
            importances = np.array([importance_dict.get(f, 0) for f in feature_names])
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            raise ValueError("Неизвестный тип XGBoost модели")
    elif model_type == "lgb":
        importances = model.feature_importance()
    elif model_type == "catboost":
        importances = model.get_feature_importance()
    else:
        raise ValueError("model_type должен быть 'xgb', 'lgb' или 'catboost'")

    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    plt.figure(figsize=(10, max(4, top_n // 2)))
    sns.barplot(x=top_importances, y=top_features, orient="h")
    plt.title(f"Топ-{top_n} важнейших признаков для {model_type.upper()}")
    plt.xlabel("Важность")
    plt.ylabel("Признак")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        logging.info(f"График важности признаков сохранён в {save_path}")
    plt.show()
