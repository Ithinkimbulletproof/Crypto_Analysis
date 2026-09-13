"""Regression: preprocessing_data не должен задваивать scaled-версии фич.

Баг (до 2026.07.06): df_train_std = concat([df_train(сырые), X_train_std(scaled)])
с ОДИНАКОВЫМИ именами → processed CSV содержал каждую масштабируемую фичу дважды
(col + col.1 после CSV round-trip). Optuna/модели видели ~2× коллинеарных колонок.
Фикс: df_train_std = df_train (raw-only); logreg/lstm скейлят вход сами, деревья
масштаб-инвариантны.
"""

import numpy as np
import pandas as pd

from crypto_analysis.preprocess.data_aggregator import preprocessing_data


def _sample(n=120):
    rng = np.random.default_rng(0)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    close = np.maximum(close, 1.0)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {
            "date": dates,
            "series": ["BTC/USDT"] * n,
            "news_hour": dates,
            "open_price": close + rng.normal(0.0, 0.1, n),
            "high_price": close + rng.uniform(0.0, 0.5, n),
            "low_price": close - rng.uniform(0.0, 0.5, n),
            "close_price": close,
            "volume": rng.uniform(100.0, 1000.0, n),
            "rsi": rng.uniform(0.0, 100.0, n),
            "macd": rng.normal(0.0, 1.0, n),
        }
    )


def test_processed_columns_are_unique():
    processed, _ = preprocessing_data(_sample())
    cols = list(processed["df_train_std"].columns)
    dupes = sorted({c for c in cols if cols.count(c) > 1})
    assert not dupes, f"df_train_std содержит задвоенные колонки: {dupes}"


def test_scaled_feature_not_duplicated():
    processed, features_to_scale = preprocessing_data(_sample())
    cols = list(processed["df_train_std"].columns)
    for feat in features_to_scale:
        assert cols.count(feat) <= 1, f"{feat} присутствует в df_train_std более одного раза"
