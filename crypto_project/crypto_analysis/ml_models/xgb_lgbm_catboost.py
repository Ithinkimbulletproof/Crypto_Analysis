import numpy as np
import pandas as pd
import warnings
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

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
            if col not in [self._target_col(), "close_price_1h", "close_price_24h"]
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
        if self.standardize and self.scaler is not None:
            df[self.feature_cols_] = self.scaler.transform(df[self.feature_cols_])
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

        df.rename(columns=lambda x: x.replace(" ", "_"), inplace=True)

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

    def make_gru_data(self, df):
        df = self.transform(df)
        target_col = self._target_col()
        if target_col not in df.columns:
            raise KeyError(f"Отсутствует необходимая колонка: {target_col}")
        features = df[self.feature_cols_].values
        target = df[target_col].values.reshape(-1, 1)
        X, y = [], []
        for i in range(len(features) - self.lookback):
            X.append(features[i : i + self.lookback])
            y.append(target[i + self.lookback])
        return np.array(X), np.array(y), self.feature_cols_

    def make_nbeats_data(self, df):
        df = self.transform(df)
        target_col = self._target_col()
        if target_col not in df.columns:
            raise KeyError(f"Отсутствует необходимая колонка: {target_col}")
        features = df[self.feature_cols_].values
        target = df[target_col].values.reshape(-1, 1)
        X, y = [], []
        for i in range(len(features) - self.lookback):
            X.append(features[i : i + self.lookback].flatten())
            y.append(target[i + self.lookback])
        return np.array(X), np.array(y), self.feature_cols_

    def make_gru_pred_data(self, df):
        df = self.transform(df)
        features = df[self.feature_cols_].values
        X = [features[i - self.lookback : i] for i in range(self.lookback, len(df))]
        return (
            np.array(X).reshape(-1, self.lookback, len(self.feature_cols_)),
            self.feature_cols_,
        )

    def make_nbeats_pred_data(self, df):
        df = self.transform(df)
        features = df[self.feature_cols_].values
        X = [
            features[i - self.lookback : i].flatten()
            for i in range(self.lookback, len(df))
        ]
        return np.array(X), self.feature_cols_

    def make_single_gru_pred_sequence(self, df):
        df_transformed = self.transform(df.tail(self.lookback))
        features = df_transformed[self.feature_cols_].values
        X_gru = features.reshape(1, self.lookback, len(self.feature_cols_))
        return X_gru, self.feature_cols_

    def make_single_nbeats_pred_sequence(self, df):
        df_transformed = self.transform(df.tail(self.lookback))
        features = df_transformed[self.feature_cols_].values
        X_nbeats = features.flatten().reshape(1, -1)
        return X_nbeats, self.feature_cols_

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def prepare_features(df, standardize=False):
    transformer = DataTransformer(standardize=standardize)
    return transformer.fit_transform(df)


def train_model_on_fold(X, y, model_type, params, fold=None):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    if model_type.lower() == "xgb":
        params_gpu = params.copy()
        params_gpu.update(
            {
                "tree_method": "hist",
                "device": "cuda",
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
            }
        )

        params_gpu.pop("n_estimators", None)

        for col in X_train.columns:
            if X_train[col].dtype == "object":
                X_train[col] = X_train[col].astype("category")
        for col in X_val.columns:
            if X_val[col].dtype == "object":
                X_val[col] = X_val[col].astype("category")

        dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
        dval = xgb.DMatrix(X_val, label=y_val, enable_categorical=True)

        model = xgb.train(
            params=params_gpu,
            dtrain=dtrain,
            num_boost_round=1000,
            evals=[(dval, "validation")],
            early_stopping_rounds=10,
            verbose_eval=False,
        )
        model.dval = dval
        return model

    elif model_type.lower() == "lgb":
        params["device"] = "gpu"
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        params["verbose"] = -1
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=10)],
        )
        return model

    elif model_type.lower() == "catboost":
        params = params.copy()
        for key in ["task_type", "devices", "verbose"]:
            params.pop(key, None)
        model = CatBoostRegressor(**params, task_type="GPU", devices="0", verbose=False)
        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=10,
        )
        return model

    else:
        raise ValueError("model_type должен быть 'xgb', 'lgb' или 'catboost'")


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

    print("Обучение XGBoost...")
    model_xgb = train_model_on_fold(X, y, model_type="xgb", params=params_xgb)
    print("Обучение LightGBM...")
    model_lgb = train_model_on_fold(X, y, model_type="lgb", params=params_lgb)
    print("Обучение CatBoost...")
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
        print(f"График важности признаков сохранён в {save_path}")
    plt.show()
