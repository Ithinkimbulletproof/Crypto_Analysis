"""Path Signature features — depth-2 (Lévy area), Фаза 3.5.3.

Теория грубых путей (Terry Lyons, 1998): сигнатура пути — упорядоченный
набор итерированных интегралов, кодирующий ФОРМУ траектории (а не только
значения в точках). Доказано (Benth/Harang/Straum 2026), что полиномы от
сигнатуры универсально аппроксимируют функционалы от путей Ито — т.е. реальных
ценовых рядов.

Здесь считаем depth-2 сигнатуру руками на numpy (без iisignature/signatory,
чтобы не тянуть C++ компиляцию на Windows). Depth-2 = ровно то, что несёт
основной сигнал:
  * level-1 = приращение канала (направление);
  * level-2 диагональ = квадратичная вариация;
  * **площадь Леви** A_{XY} = ½∮(X dY − Y dX) — знаковая площадь между путём и
    хордой. Детектирует кривизну/вращение: ускорение тренда, опережение объёмом
    цены, ложные пробои (см. Terry Lyons EA, arxiv 2505.05332 segmented sig).

Считаем по trailing-окну (look-ahead-safe) внутри (series, chunk_id) групп.
Все каналы нормируются внутри окна → фичи безразмерны и стационарны.

Зависимости — только numpy/pandas (никаких внешних библиотек).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 24  # 1 день при 1h-барах

SIGNATURE_FEATURE_COLUMNS = (
    "sig_total_return",        # level-1: суммарный лог-возврат за окно
    "sig_levy_price_time",     # площадь Леви (время, цена) → выпуклость пути
    "sig_levy_price_volume",   # площадь Леви (цена, объём) → lead-lag vol↔price
    "sig_path_length",         # полная вариация нормированного пути (активность)
    "sig_curvature_sign",      # sign(levy_price_time): ускорение вверх / вниз
)


def _levy_area(x: np.ndarray, y: np.ndarray) -> float:
    """Знаковая площадь Леви для 2D-пути (x, y) — level-2 антисимметричная
    компонента сигнатуры: ½ Σ (X_k·dY_k − Y_k·dX_k), где X,Y отсчитываются от
    НАЧАЛА пути (X_0=Y_0=0). Это делает площадь translation-invariant: для
    прямой линии = 0, для замкнутой петли = охваченная площадь.
    """
    if x.shape[0] < 2:
        return np.nan
    xc = x - x[0]
    yc = y - y[0]
    dx = np.diff(xc)
    dy = np.diff(yc)
    return 0.5 * float(np.sum(xc[:-1] * dy - yc[:-1] * dx))


def _window_signature(
    logp: np.ndarray,
    vol_norm: np.ndarray,
) -> np.ndarray:
    """[total_return, levy_pt, levy_pv, path_length] для одного окна."""
    w = logp.shape[0]
    if w < 2:
        return np.full(4, np.nan)

    r = np.diff(logp)
    sigma = np.std(r)
    scale = sigma * np.sqrt(w) + 1e-9

    # Канал цены: нормированный кумулятивный лог-возврат (path относительно старта)
    cumret = np.concatenate([[0.0], np.cumsum(r)])
    price_ch = cumret / scale
    # Канал времени: равномерный 0..1
    time_ch = np.linspace(0.0, 1.0, w)
    # Канал объёма: нормированный кумулятивный аномальный объём
    v = vol_norm - np.mean(vol_norm)
    vscale = np.std(vol_norm) * np.sqrt(w) + 1e-9
    vol_ch = np.cumsum(v) / vscale

    total_return = float(cumret[-1])
    levy_pt = _levy_area(time_ch, price_ch)
    levy_pv = _levy_area(price_ch, vol_ch)
    # Длина пути в (time, price)-плоскости
    seg = np.sqrt(np.diff(time_ch) ** 2 + np.diff(price_ch) ** 2)
    path_len = float(np.sum(seg))

    return np.array([total_return, levy_pt, levy_pv, path_len])


def _edge_signatures(
    logp: np.ndarray,
    vol: np.ndarray,
    window: int,
) -> np.ndarray:
    """Для каждого бара — depth-2 сигнатура по trailing-окну. Causal."""
    n = logp.shape[0]
    out = np.full((n, 4), np.nan, dtype="float64")
    if n < window:
        return out
    for i in range(window - 1, n):
        lp = logp[i - window + 1 : i + 1]
        vv = vol[i - window + 1 : i + 1]
        if not np.all(np.isfinite(lp)):
            continue
        out[i] = _window_signature(lp, vv)
    return out


def add_signature_features(
    df: pd.DataFrame,
    *,
    price_col: str = "close_price",
    volume_col: str = "volume",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    window: int = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Добавляет depth-2 path-signature фичи. No-op при отсутствии price_col /
    достаточной истории."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if price_col not in df.columns:
        return df.copy()

    out = df.copy()
    for c in SIGNATURE_FEATURE_COLUMNS:
        out[c] = np.nan

    logp = np.log(out[price_col].clip(lower=1e-12).astype("float64"))
    if volume_col in out.columns:
        vol = out[volume_col].astype("float64").fillna(0.0)
    else:
        vol = pd.Series(0.0, index=out.index)

    group_cols: list[str] = []
    if series_col in out.columns and out[series_col].nunique(dropna=False) > 1:
        group_cols.append(series_col)
    if chunk_col in out.columns:
        group_cols.append(chunk_col)

    base_cols = [
        "sig_total_return", "sig_levy_price_time",
        "sig_levy_price_volume", "sig_path_length",
    ]

    def _apply(idx: pd.Index) -> None:
        sigs = _edge_signatures(
            logp.loc[idx].to_numpy(), vol.loc[idx].to_numpy(), window,
        )
        for j, col in enumerate(base_cols):
            out.loc[idx, col] = sigs[:, j]

    if group_cols:
        for _, g in out.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(out.index)

    out["sig_curvature_sign"] = np.sign(
        out["sig_levy_price_time"].fillna(0.0)
    )

    return out
