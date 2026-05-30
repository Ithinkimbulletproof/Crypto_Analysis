"""Causal Wavelet Multi-Resolution features (Фаза 3.5.2).

Зачем: цена крипты = сумма long-term тренда + mid-scale волатильности +
high-frequency шума. Fracdiff (Фаза 3.0) делает ряд стационарным, но НЕ
разделяет масштабы. Вейвлет-разложение (DWT, Daubechies) раскладывает
trailing-окно на energy по частотным полосам и даёт:
  * долю энергии тренда (low-freq) vs шума (high-freq) → regime-индикатор;
  * вейвлет-энтропию (концентрация энергии = трендовый рынок, размазанная =
    choppy);
  * отклонение цены от денойзенного тренда (overextension / mean-reversion).

⚠️ LOOK-AHEAD SAFETY. Классический DWT/MODWT-MRA на ВСЁМ ряде НЕ causal:
симметричное/периодическое расширение границ затягивает будущие значения в
правый край (Percival & Walden 2000; см. 0zean/MODWT-MARS). Поэтому здесь:
  * на каждом баре разложение считается ТОЛЬКО по trailing-окну [i-W+1 .. i];
  * правый край padding'ится нулями (``mode='zero'``) — будущее НЕ участвует;
  * берётся ОДИН edge-набор коэффициентов, относящийся к моменту i.
Это «trailing proxy с явным прошлым support» из рекомендаций ml4trading.io.

Chunk-aware: разложение считается отдельно внутри каждой (series, chunk_id)
группы — окно не пересекает простои сборщика / выключения ПК.

Зависимость: PyWavelets (``pywt``). При отсутствии библиотеки модуль делает
no-op (backward-compat), пишет один warning.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import pywt  # type: ignore

    _PYWT_AVAILABLE = True
except Exception:  # pragma: no cover - окружение без pywt
    pywt = None  # type: ignore
    _PYWT_AVAILABLE = False

DEFAULT_WAVELET = "db4"
DEFAULT_LEVEL = 3
DEFAULT_WINDOW = 64

WAVELET_FEATURE_COLUMNS = (
    "wav_lf_ratio",          # доля энергии тренда (low-freq, approx)
    "wav_hf_ratio",          # доля энергии шума (high-freq, D1)
    "wav_energy_d2_ratio",   # mid-scale band 2
    "wav_energy_d3_ratio",   # mid-scale band 3
    "wav_entropy",           # нормализованная вейвлет-энтропия (0..1)
    "wav_trend_dev",         # (логцена − денойзенный тренд) / тренд
    "wav_trend_regime",      # флаг: энергия сконцентрирована в тренде
    "wav_noise_regime",      # флаг: доминирует high-freq шум
)


def _edge_wavelet_stats(
    arr: np.ndarray,
    wavelet: str,
    level: int,
    window: int,
) -> np.ndarray:
    """Для каждого бара возвращает [lf_ratio, hf_ratio, d2_ratio, d3_ratio,
    entropy, trend_dev] по trailing-окну. Бары без полного окна → NaN.

    Causal: используется только окно arr[i-window+1 : i+1] с zero-pad справа.
    """
    n = arr.shape[0]
    out = np.full((n, 6), np.nan, dtype="float64")
    if n < window:
        return out

    # Минимальная длина для устойчивого level-L разложения db-N.
    try:
        wobj = pywt.Wavelet(wavelet)
        max_level = pywt.dwt_max_level(window, wobj.dec_len)
    except Exception:  # pragma: no cover
        return out
    use_level = max(1, min(level, max_level))

    for i in range(window - 1, n):
        win = arr[i - window + 1 : i + 1]
        if not np.all(np.isfinite(win)):
            continue
        try:
            coeffs = pywt.wavedec(win, wavelet, level=use_level, mode="zero")
        except Exception:  # pragma: no cover
            continue
        cA = coeffs[0]
        details = coeffs[1:]  # [cD_L, ..., cD_1]
        e_a = float(np.sum(cA ** 2))
        # details идут от грубого (D_L) к тонкому (D_1)
        e_details = [float(np.sum(d ** 2)) for d in details]
        e_details_fine_first = list(reversed(e_details))  # [D1, D2, D3, ...]
        total = e_a + sum(e_details) + 1e-12

        lf_ratio = e_a / total
        d1 = e_details_fine_first[0] if len(e_details_fine_first) > 0 else 0.0
        d2 = e_details_fine_first[1] if len(e_details_fine_first) > 1 else 0.0
        d3 = e_details_fine_first[2] if len(e_details_fine_first) > 2 else 0.0
        hf_ratio = d1 / total
        d2_ratio = d2 / total
        d3_ratio = d3 / total

        bands = np.array([e_a] + e_details, dtype="float64") / total
        bands = bands[bands > 0]
        if bands.size > 1:
            ent = float(-np.sum(bands * np.log(bands)) / np.log(bands.size))
        else:
            ent = 0.0

        # Денойзенный тренд = реконструкция только по approx-коэффициентам.
        try:
            trend = pywt.upcoef("a", cA, wavelet, level=use_level, take=window)
            trend_last = float(trend[-1])
            dev = (win[-1] - trend_last) / (abs(trend_last) + 1e-9)
        except Exception:  # pragma: no cover
            dev = np.nan

        out[i, 0] = lf_ratio
        out[i, 1] = hf_ratio
        out[i, 2] = d2_ratio
        out[i, 3] = d3_ratio
        out[i, 4] = ent
        out[i, 5] = dev

    return out


def add_wavelet_features(
    df: pd.DataFrame,
    *,
    price_col: str = "close_price",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    window: int = DEFAULT_WINDOW,
    trend_threshold: float = 0.85,
    noise_threshold: float = 0.20,
) -> pd.DataFrame:
    """Добавляет causal wavelet multi-resolution фичи. No-op при отсутствии
    pywt / price_col / достаточной истории."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if price_col not in df.columns:
        return df.copy()
    if not _PYWT_AVAILABLE:
        logger.warning(
            "PyWavelets не установлен — wavelet-фичи (Фаза 3.5.2) пропущены"
        )
        return df.copy()

    out = df.copy()
    for c in WAVELET_FEATURE_COLUMNS:
        out[c] = np.nan

    logp = np.log(out[price_col].clip(lower=1e-12).astype("float64"))

    group_cols: list[str] = []
    if series_col in out.columns and out[series_col].nunique(dropna=False) > 1:
        group_cols.append(series_col)
    if chunk_col in out.columns:
        group_cols.append(chunk_col)

    stat_cols = [
        "wav_lf_ratio", "wav_hf_ratio", "wav_energy_d2_ratio",
        "wav_energy_d3_ratio", "wav_entropy", "wav_trend_dev",
    ]

    def _apply(idx: pd.Index) -> None:
        arr = logp.loc[idx].to_numpy()
        stats = _edge_wavelet_stats(arr, wavelet, level, window)
        for j, col in enumerate(stat_cols):
            out.loc[idx, col] = stats[:, j]

    if group_cols:
        for _, g in out.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(out.index)

    out["wav_trend_regime"] = (out["wav_lf_ratio"] > trend_threshold).astype(float)
    out["wav_noise_regime"] = (out["wav_hf_ratio"] > noise_threshold).astype(float)

    return out
