"""Meta-Labeling (López de Prado) — Фаза 3.5.

Разделяет решение на два независимых:
  1. Primary model (существующий stacking): сторона LONG / SHORT / HOLD.
  2. Secondary (meta) model: брать ли сигнал primary'я (take/skip) + размер ставки.

Secondary обучается ТОЛЬКО на барах, где primary выдал LONG/SHORT, на
triple-barrier таргетах (TP раньше SL → 1, иначе 0). Выдаёт калиброванную
вероятность P(take), которая используется для (a) порога skip и (b) Kelly-sizing.

`triple_barrier_labels` — чистая функция (тестируется без модели). `MetaLabeler`
оборачивает LightGBM + опциональную калибровку. Полный тюнинг secondary —
в bulk-tune (Фаза 3.6), врезка в live — Фаза 6.0.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

LONG = "LONG"
SHORT = "SHORT"


def triple_barrier_labels(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    signal_indices,
    sides,
    tp_mult: float,
    sl_mult: float,
    max_hold: int,
    fee_round_trip: float = 0.0,
    sl_min: float = 0.005,
    sl_max: float = 0.05,
    tp_min: float = 0.003,
    tp_max: float = 0.08,
) -> np.ndarray:
    """Triple-barrier разметка для primary-сигналов → бинарные метки (1 = profitable).

    Для каждого сигнала: TP/SL барьеры из ATR×mult (clamp), вертикальный барьер
    max_hold баров. SL проверяется раньше TP в пределах бара (консервативно, как в
    бэктесте). TP первым → 1; SL первым или истёк таймаут → 0.
    """
    close = np.asarray(close, dtype=float)
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    atr = np.asarray(atr, dtype=float)
    n = len(close)

    idxs = list(signal_indices)
    sides = list(sides)
    if len(idxs) != len(sides):
        raise ValueError("signal_indices и sides должны быть одной длины")

    labels = np.zeros(len(idxs), dtype=np.int32)

    for pos, (i, side) in enumerate(zip(idxs, sides, strict=True)):
        if i < 0 or i >= n:
            continue
        entry = close[i]
        cur_atr = atr[i]
        if entry <= 0 or cur_atr <= 0 or np.isnan(cur_atr) or np.isnan(entry):
            continue

        sl_pct = float(np.clip(cur_atr * sl_mult / entry, sl_min, sl_max))
        tp_pct = float(np.clip(cur_atr * tp_mult / entry, tp_min, tp_max))

        side_u = str(side).upper()
        if side_u == LONG:
            sl_price = entry * (1 - sl_pct)
            tp_price = entry * (1 + tp_pct)
        elif side_u == SHORT:
            sl_price = entry * (1 + sl_pct)
            tp_price = entry * (1 - tp_pct)
        else:
            continue

        end_idx = min(i + max_hold, n - 1)
        label = 0
        for k in range(i + 1, end_idx + 1):
            if side_u == LONG:
                if low[k] <= sl_price:  # SL первым (консервативно)
                    label = 0
                    break
                if high[k] >= tp_price:
                    label = 1 if tp_pct > fee_round_trip else 0
                    break
            else:  # SHORT
                if high[k] >= sl_price:
                    label = 0
                    break
                if low[k] <= tp_price:
                    label = 1 if tp_pct > fee_round_trip else 0
                    break
        labels[pos] = label

    return labels


class MetaLabeler:
    """Secondary-модель: P(take) для primary-сигналов (triple-barrier таргеты)."""

    MIN_PRIMARY_SAMPLES_FOR_META = 200
    META_TAKE_THRESHOLD = 0.55

    def __init__(
        self,
        model=None,
        threshold: float = META_TAKE_THRESHOLD,
        min_samples: int = MIN_PRIMARY_SAMPLES_FOR_META,
        fallback_prob: float = 1.0,
        calibrate: bool = True,
        calib_method: str = "sigmoid",
    ):
        self.threshold = float(threshold)
        self.min_samples = int(min_samples)
        self.fallback_prob = float(fallback_prob)
        self.calibrate = calibrate
        self.calib_method = calib_method
        self._model = model
        self.estimator_ = None
        self.fitted_ = False
        self.classes_ = None

    def _default_model(self):
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            num_leaves=15,
            class_weight="balanced",
            verbosity=-1,
            random_state=42,
        )

    def build_meta_targets(
        self,
        close,
        high,
        low,
        atr,
        signal_indices,
        sides,
        tp_mult,
        sl_mult,
        max_hold,
        fee_round_trip=0.0,
    ) -> np.ndarray:
        return triple_barrier_labels(
            close,
            high,
            low,
            atr,
            signal_indices,
            sides,
            tp_mult=tp_mult,
            sl_mult=sl_mult,
            max_hold=max_hold,
            fee_round_trip=fee_round_trip,
        )

    def fit(self, X_meta, y_meta, X_calib=None, y_calib=None) -> MetaLabeler:
        X_meta = np.asarray(X_meta, dtype=float)
        y_meta = np.asarray(y_meta)

        if len(y_meta) < self.min_samples:
            logger.warning(
                "MetaLabeler: мало primary-сигналов (%d < %d) — meta не обучается, "
                "fallback P(take)=%.2f (без фильтрации).",
                len(y_meta),
                self.min_samples,
                self.fallback_prob,
            )
            self.fitted_ = False
            return self

        if len(np.unique(y_meta)) < 2:
            logger.warning("MetaLabeler: один класс в таргете — meta не обучается.")
            self.fitted_ = False
            return self

        base = self._model if self._model is not None else self._default_model()
        base.fit(X_meta, y_meta)
        estimator = base

        if self.calibrate and X_calib is not None and y_calib is not None:
            X_calib = np.asarray(X_calib, dtype=float)
            y_calib = np.asarray(y_calib)
            if len(np.unique(y_calib)) >= 2 and len(y_calib) >= 30:
                try:
                    from sklearn.calibration import CalibratedClassifierCV

                    calibrated = CalibratedClassifierCV(
                        estimator=base,
                        method=self.calib_method,
                        cv="prefit",
                    )
                    calibrated.fit(X_calib, y_calib)
                    estimator = calibrated
                except Exception as exc:  # pragma: no cover
                    logger.warning("MetaLabeler: калибровка не удалась (%s).", exc)

        self.estimator_ = estimator
        self.classes_ = np.asarray(base.classes_)
        self.fitted_ = True
        return self

    def predict_proba_take(self, X_meta) -> np.ndarray:
        """P(сигнал прибыльный) ∈ [0, 1]. Без обучения → fallback (pass-through)."""
        X_meta = np.atleast_2d(np.asarray(X_meta, dtype=float))
        if not self.fitted_:
            return np.full(X_meta.shape[0], self.fallback_prob)
        proba = self.estimator_.predict_proba(X_meta)
        pos_idx = int(np.where(self.classes_ == 1)[0][0])
        return proba[:, pos_idx]

    def should_take(self, X_meta) -> np.ndarray:
        return self.predict_proba_take(X_meta) >= self.threshold
