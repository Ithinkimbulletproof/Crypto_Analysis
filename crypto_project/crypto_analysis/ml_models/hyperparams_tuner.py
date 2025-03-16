import os
from skopt import BayesSearchCV
from crypto_analysis.ml_models.utils import load_best_params, save_best_params

param_grid_xgb = {
    "n_estimators": [300, 350, 400, 450, 500, 550, 600, 650, 700, 750],
    "max_depth": [5, 6, 7, 8, 9, 10, 11, 12],
    "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
    "gamma": [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5],
    "min_child_weight": [1, 2, 3, 4, 5, 6],
    "reg_alpha": [0, 0.001, 0.005, 0.01, 0.05, 0.1],
    "reg_lambda": [0.5, 1, 1.25, 1.5, 1.75, 2],
}

param_grid_lgb = {
    "n_estimators": [300, 350, 400, 450, 500, 550, 600, 650, 700, 750],
    "max_depth": [10, 15, 17, 20, 23, 25, 30],
    "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
    "num_leaves": [100, 150, 170, 190, 210, 230, 250, 300],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "bagging_fraction": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
    "bagging_freq": [0, 5, 10, 15],
    "feature_fraction": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
    "min_child_samples": [10, 20, 25, 30, 35, 40, 50],
    "reg_alpha": [0, 0.001, 0.005, 0.01, 0.05, 0.1],
    "reg_lambda": [0, 0.001, 0.005, 0.01, 0.05, 0.1],
}

param_grid_catboost = {
    "iterations": [300, 350, 400, 450, 500, 550, 600, 650, 700, 750],
    "depth": [4, 5, 6, 7, 8, 9, 10, 11, 12],
    "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 7, 9, 11],
    "border_count": [32, 50, 64, 100],
    "bagging_temperature": [0, 1, 2, 3, 5],
}


def get_param_grid(model_name: str):
    if model_name == "xgb":
        return param_grid_xgb
    elif model_name == "lgb":
        return param_grid_lgb
    elif model_name == "catboost":
        return param_grid_catboost
    else:
        raise ValueError(f"Неизвестное имя модели: {model_name}")


def get_best_params(
    model, param_grid, X, y, params_file, model_desc, cv, n_iter=35, random_state=42
):
    if os.path.exists(params_file):
        best_params = load_best_params(params_file)
        print(f"✅ Загружены оптимальные параметры для {model_desc}")
    else:
        print(
            f"⏳ Начинается байесовская оптимизация гиперпараметров для {model_desc}..."
        )
        bayes_search = BayesSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=1,
            n_iter=n_iter,
            random_state=random_state,
            verbose=2,
        )
        bayes_search.fit(X, y)
        best_params = bayes_search.best_params_
        save_best_params(best_params, params_file)
        print(f"✅ Оптимизация {model_desc} завершена и параметры сохранены")
    return best_params
