"""
Phase 3.0 — Fractional Differentiation (FFD = Fixed-Width Window).

Реализация рецепта из AFML Ch. 5 (Marcos López de Prado), адаптированная
под наш chunk-aware pipeline. Ключевые свойства:

* **Memory-preserving stationarity.** Целевая цель — снять unit-root
  (ADF-тест проходит на p < 0.05) при минимально возможном d, чтобы
  сохранить long-term autocorrelation. Стандартный log-return (d = 1)
  убивает почти всю память.
* **FFD (Fixed-Width Window).** Вместо expanding-окна с растущим списком
  весов берём усечённое окно длины K, при которой |w_K| < tau (default
  1e-4). Это даёт constant warm-up и одинаковую обработку всех bar'ов.
* **Chunk-aware.** Если в DataFrame есть колонка ``chunk_id`` (см.
  ``preprocess.dataset_stitching``) — каждый chunk обрабатывается
  независимо. Это критично для нашего non-24/7 окружения: после
  отключения ПК веса не должны "тянуть" старые close_price на новый
  торговый день.
* **Persistence.** Оптимальные d сохраняются в
  ``hyperparams/fracdiff_orders.json`` per (series, feature). При
  отсутствии файла или записи — fallback на дефолт (d = 0.4).

Внешние библиотеки:
* ``statsmodels.tsa.stattools.adfuller`` — для ADF-теста при auto-d.
* ``tsfracdiff`` (опционально) — используется только в cross-check
  тестах, в production не требуется.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --- Дефолты (AFML Ch. 5 + наши practical bounds) ---
DEFAULT_D = 0.4                  # consensus value до тюнинга
DEFAULT_TAU = 1e-4               # weight threshold для FFD window
DEFAULT_MIN_D = 0.05
DEFAULT_MAX_D = 0.95
DEFAULT_ADF_PVALUE = 0.05        # порог "stationary"
DEFAULT_MAX_WINDOW = 2048        # hard cap на window length (защита от d→0)
DEFAULT_MIN_OBS = 200            # минимум non-NaN наблюдений для ADF


# ──────────────────────────────────────────────────────────────────────
# FFD weights
# ──────────────────────────────────────────────────────────────────────

def ffd_weights(d: float, tau: float = DEFAULT_TAU,
                max_window: int = DEFAULT_MAX_WINDOW) -> np.ndarray:
    """
    Вычислить FFD-веса для фракционной дифференциации порядка d.

    Рекурсия: ``w_0 = 1``, ``w_k = -w_{k-1} * (d - k + 1) / k``.
    Усечение: добавляем веса, пока ``|w_k| >= tau`` (или пока не
    достигли ``max_window``). Возвращаются в "историческом" порядке
    ``[w_K, w_{K-1}, ..., w_1, w_0]`` — так, чтобы при свёртке с
    ``x[t-K:t+1]`` (через ``np.dot``) текущий бар получил ``w_0 = 1``.

    Гарантии:
        * Всегда минимум один вес (w_0 = 1).
        * Симметричное поведение для отрицательных d не требуется —
          в практике используется d ∈ (0, 1).
        * При d = 0 → ровно [1.0] (identity).
        * При d = 1 → [-1.0, 1.0] (стандартный диск-diff).
    """
    if tau <= 0:
        raise ValueError(f"tau должно быть > 0, получено {tau}")
    if max_window < 1:
        raise ValueError(f"max_window должно быть >= 1, получено {max_window}")
    if not np.isfinite(d):
        raise ValueError(f"d должно быть конечным, получено {d}")

    weights = [1.0]
    if d == 0.0:
        return np.asarray(weights, dtype=np.float64)

    for k in range(1, max_window + 1):
        w_k = -weights[-1] * (d - k + 1) / k
        if abs(w_k) < tau:
            break
        weights.append(w_k)

    # historical-order: oldest first → newest last
    return np.asarray(weights[::-1], dtype=np.float64)


def ffd_transform_array(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Применить FFD-веса к 1D-массиву ``values``.

    Возвращает ``np.ndarray`` той же длины. Первые ``K - 1`` баров
    (где K = len(weights)) — NaN (warm-up).

    NaN внутри окна делают результат NaN для соответствующего bar'а —
    это соответствует поведению ``rolling().apply()`` без ``min_periods``
    хака и страхует нас от "тихого нуля" в случае пропущенных данных.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    w = np.asarray(weights, dtype=np.float64)
    k = w.shape[0]

    if n == 0:
        return arr.copy()
    if k == 0:
        return np.full(n, np.nan, dtype=np.float64)

    out = np.full(n, np.nan, dtype=np.float64)
    if n < k:
        return out

    # Sliding window dot product через stride tricks → O(n * k) без
    # python-цикла на n. Для n до ~10⁵ и k до ~2048 это секунды.
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(arr, window_shape=k)  # (n-k+1, k)

    # bar i (i >= k-1) → window arr[i-k+1 : i+1]
    valid_mask = ~np.isnan(windows).any(axis=1)
    result = np.full(windows.shape[0], np.nan, dtype=np.float64)
    if valid_mask.any():
        result[valid_mask] = windows[valid_mask] @ w
    out[k - 1:] = result
    return out


# ──────────────────────────────────────────────────────────────────────
# ADF-driven auto-d search
# ──────────────────────────────────────────────────────────────────────

def _adf_pvalue(series: np.ndarray) -> float:
    """
    p-value augmented Dickey-Fuller test. Возвращает 1.0 при ошибке
    (недостаточно данных, всё NaN, constant) — это безопасно: каллер
    тогда увеличит d.
    """
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size < DEFAULT_MIN_OBS:
        return 1.0
    if np.allclose(arr, arr[0]):
        return 1.0
    try:
        from statsmodels.tsa.stattools import adfuller
        result = adfuller(arr, autolag="AIC")
        return float(result[1])
    except Exception as exc:
        logger.warning("ADF test failed: %s — возвращаем p=1.0", exc)
        return 1.0


def find_optimal_d(
    series: np.ndarray,
    min_d: float = DEFAULT_MIN_D,
    max_d: float = DEFAULT_MAX_D,
    tau: float = DEFAULT_TAU,
    pvalue_threshold: float = DEFAULT_ADF_PVALUE,
    precision: float = 0.05,
    max_window: int = DEFAULT_MAX_WINDOW,
) -> float:
    """
    Найти минимальное d ∈ [min_d, max_d], при котором ADF-тест на
    fracdiff-преобразовании ``series`` даёт p < ``pvalue_threshold``.

    Алгоритм: binary search с точностью ``precision``. На каждом шаге
    вычисляем FFD-веса, применяем к series, гоняем ADF.

    Возвращает:
        * Найденное d, если такое существует.
        * ``max_d`` (fallback), если даже на max_d ADF не проходит —
          т.е. series слишком non-stationary даже после агрессивного
          диффа. В логах WARN.
    """
    if min_d >= max_d:
        raise ValueError(f"min_d ({min_d}) должно быть < max_d ({max_d})")
    if precision <= 0:
        raise ValueError(f"precision должно быть > 0, получено {precision}")

    lo, hi = float(min_d), float(max_d)
    best_d = hi  # худший сценарий

    # Сначала проверим max_d — если не проходит, бинарный поиск бесполезен.
    weights_hi = ffd_weights(hi, tau=tau, max_window=max_window)
    diffed_hi = ffd_transform_array(series, weights_hi)
    p_hi = _adf_pvalue(diffed_hi)
    if p_hi >= pvalue_threshold:
        logger.warning(
            "find_optimal_d: даже d=%.3f не делает series stationary "
            "(ADF p=%.4f). Возвращаем max_d.",
            hi, p_hi,
        )
        return hi

    while hi - lo > precision:
        mid = 0.5 * (lo + hi)
        weights = ffd_weights(mid, tau=tau, max_window=max_window)
        diffed = ffd_transform_array(series, weights)
        p_mid = _adf_pvalue(diffed)
        if p_mid < pvalue_threshold:
            best_d = mid
            hi = mid
        else:
            lo = mid

    return float(round(best_d, 3))


# ──────────────────────────────────────────────────────────────────────
# Chunk-aware DataFrame application
# ──────────────────────────────────────────────────────────────────────

@dataclass
class FractionalDifferentiator:
    """
    Высокоуровневый wrapper: знает про ``series`` и ``chunk_id``,
    хранит per-feature оптимальные d, умеет fit / transform.

    Использование:

    >>> fd = FractionalDifferentiator(features=["close_price", "volume"])
    >>> fd.fit(df_unified)           # авто-d через ADF на full history
    >>> df_diffed = fd.transform(df_unified)  # добавляет fracdiff_*

    Persistence:

    >>> fd.save("hyperparams/fracdiff_orders.json")
    >>> fd2 = FractionalDifferentiator.load("hyperparams/fracdiff_orders.json")
    """

    features: list[str]
    series_col: str = "series"
    chunk_col: str = "chunk_id"
    tau: float = DEFAULT_TAU
    min_d: float = DEFAULT_MIN_D
    max_d: float = DEFAULT_MAX_D
    pvalue_threshold: float = DEFAULT_ADF_PVALUE
    precision: float = 0.05
    max_window: int = DEFAULT_MAX_WINDOW
    default_d: float = DEFAULT_D
    output_prefix: str = "fracdiff_"
    # mapping: (series_value | "*"), feature → d
    orders: dict[tuple[str, str], float] = field(default_factory=dict)

    # ───────────── public api ─────────────

    def fit(self, df: pd.DataFrame, per_series: bool = True) -> "FractionalDifferentiator":
        """
        Для каждой (series, feature) найти оптимальное d через ADF.

        Если ``per_series=False`` — один d на feature по всем series.
        Это разумный default только когда у нас одна валюта в DF.
        """
        if df.empty:
            return self

        feats = [f for f in self.features if f in df.columns]
        if not feats:
            logger.warning(
                "FractionalDifferentiator.fit: ни одной из features %s "
                "нет в df.columns — fit пропущен", self.features,
            )
            return self

        if per_series and self.series_col in df.columns:
            for series_val, sub in df.groupby(self.series_col, sort=False):
                for feat in feats:
                    d = self._fit_one(sub[feat].to_numpy(), feat, series_val)
                    self.orders[(str(series_val), feat)] = d
        else:
            for feat in feats:
                d = self._fit_one(df[feat].to_numpy(), feat, "*")
                self.orders[("*", feat)] = d
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Применить fracdiff к каждой feature, chunk-aware. Не мутирует
        входной DF — возвращает копию с добавленными
        ``fracdiff_<feature>`` колонками.
        """
        if df.empty:
            return df.copy()

        out = df.copy()
        feats = [f for f in self.features if f in out.columns]
        if not feats:
            return out

        for feat in feats:
            out_col = f"{self.output_prefix}{feat}"
            out[out_col] = self._transform_one(out, feat)
        return out

    def get_d(self, feature: str, series_value: str | None = None) -> float:
        """
        Вернуть сохранённое d для (series, feature). Fallback цепочка:
        per-series → wildcard "*" → default_d.
        """
        if series_value is not None:
            d = self.orders.get((str(series_value), feature))
            if d is not None:
                return d
        d = self.orders.get(("*", feature))
        if d is not None:
            return d
        return self.default_d

    def save(self, path: str | os.PathLike) -> None:
        """Сохранить orders в JSON. Tuple-ключи → "series|feature"."""
        payload = {
            "default_d": self.default_d,
            "tau": self.tau,
            "min_d": self.min_d,
            "max_d": self.max_d,
            "pvalue_threshold": self.pvalue_threshold,
            "features": list(self.features),
            "orders": {
                f"{series}|{feat}": d
                for (series, feat), d in self.orders.items()
            },
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "FractionalDifferentiator":
        """Загрузить orders из JSON. Если файла нет — instance с пустыми orders."""
        p = Path(path)
        if not p.exists():
            return cls(features=[])
        with p.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        orders_raw = payload.get("orders", {}) or {}
        orders = {}
        for key, d in orders_raw.items():
            if "|" not in key:
                continue
            series, feat = key.split("|", 1)
            orders[(series, feat)] = float(d)

        return cls(
            features=list(payload.get("features", [])),
            tau=float(payload.get("tau", DEFAULT_TAU)),
            min_d=float(payload.get("min_d", DEFAULT_MIN_D)),
            max_d=float(payload.get("max_d", DEFAULT_MAX_D)),
            pvalue_threshold=float(
                payload.get("pvalue_threshold", DEFAULT_ADF_PVALUE)
            ),
            default_d=float(payload.get("default_d", DEFAULT_D)),
            orders=orders,
        )

    # ───────────── internals ─────────────

    def _fit_one(self, raw: np.ndarray, feat: str, series_val: str) -> float:
        try:
            d = find_optimal_d(
                raw,
                min_d=self.min_d,
                max_d=self.max_d,
                tau=self.tau,
                pvalue_threshold=self.pvalue_threshold,
                precision=self.precision,
                max_window=self.max_window,
            )
            logger.info(
                "fracdiff fit: %s|%s → d=%.3f", series_val, feat, d,
            )
            return d
        except Exception as exc:
            logger.warning(
                "fracdiff fit failed for %s|%s: %s — fallback default_d=%.3f",
                series_val, feat, exc, self.default_d,
            )
            return self.default_d

    def _transform_one(self, df: pd.DataFrame, feat: str) -> pd.Series:
        has_chunk = self.chunk_col in df.columns
        has_series = (
            self.series_col in df.columns
            and df[self.series_col].nunique(dropna=True) > 0
        )

        if not has_series and not has_chunk:
            d = self.get_d(feat, None)
            weights = ffd_weights(d, tau=self.tau, max_window=self.max_window)
            return pd.Series(
                ffd_transform_array(df[feat].to_numpy(), weights),
                index=df.index,
            )

        # build groupby keys
        keys: list[str] = []
        if has_series:
            keys.append(self.series_col)
        if has_chunk:
            keys.append(self.chunk_col)

        result = pd.Series(np.nan, index=df.index, dtype=np.float64)

        for group_key, sub in df.groupby(keys, sort=False):
            if isinstance(group_key, tuple):
                series_val = (
                    group_key[0] if has_series else None
                )
            else:
                series_val = group_key if has_series else None

            d = self.get_d(feat, series_val if has_series else None)
            weights = ffd_weights(
                d, tau=self.tau, max_window=self.max_window,
            )
            transformed = ffd_transform_array(
                sub[feat].to_numpy(), weights,
            )
            result.loc[sub.index] = transformed

        return result


# ──────────────────────────────────────────────────────────────────────
# Convenience: high-level helper for FeatureEngineer
# ──────────────────────────────────────────────────────────────────────

# Канонический список non-stationary колонок, которым традиционно нужен
# fracdiff. Используется по умолчанию в `create_fracdiff_features`.
DEFAULT_FRACDIFF_FEATURES: tuple[str, ...] = (
    "close_price",
    "high_price",
    "low_price",
    "volume",
    "funding_rate",
    "open_interest",
    "cross_vix_price",
    "cross_dxy_price",
    "onchain_stablecoin_mcap_total_usd",
)


def apply_fracdiff_to_df(
    df: pd.DataFrame,
    features: Iterable[str] = DEFAULT_FRACDIFF_FEATURES,
    orders_path: str | os.PathLike | None = None,
    default_d: float = DEFAULT_D,
) -> pd.DataFrame:
    """
    Удобная функция для `FeatureEngineer.create_fracdiff_features`:

    * Загружает сохранённые orders из ``orders_path`` (если есть).
    * Все features, для которых d ещё не сохранён, получают
      ``default_d`` — это даёт детерминированный fast-path без
      bootstrap ADF на каждом feature_engineering вызове.
    * Применяет chunk-aware transform.

    Чтобы перезатюнить d (например, после Feature Freeze в Фазе 3.6) —
    нужно отдельно создать ``FractionalDifferentiator``, вызвать ``fit``
    на полном датасете и ``save`` в ``orders_path``.
    """
    feats = [f for f in features if f in df.columns]
    if not feats:
        return df

    fd = FractionalDifferentiator(
        features=feats,
        default_d=default_d,
    )

    if orders_path is not None:
        loaded = FractionalDifferentiator.load(orders_path)
        # merge: только те orders, которые касаются features из текущего
        # DF (избегаем мусора в кеше)
        for (series_val, feat), d in loaded.orders.items():
            if feat in feats:
                fd.orders[(series_val, feat)] = d
        fd.default_d = loaded.default_d or default_d

    return fd.transform(df)


__all__ = [
    "DEFAULT_D",
    "DEFAULT_TAU",
    "DEFAULT_MIN_D",
    "DEFAULT_MAX_D",
    "DEFAULT_ADF_PVALUE",
    "DEFAULT_FRACDIFF_FEATURES",
    "ffd_weights",
    "ffd_transform_array",
    "find_optimal_d",
    "FractionalDifferentiator",
    "apply_fracdiff_to_df",
]
