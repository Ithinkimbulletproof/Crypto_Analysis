from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from crypto_analysis.trading.attempt_log import read_attempts
from crypto_analysis.trading.regime_detector import normalize_regime_key
from crypto_analysis.trading.strategy_config import ATTEMPTS_CSV_PATH

logger = logging.getLogger(__name__)

# Границы масштаба: за их пределами история считается недостаточно
# показательной, чтобы так сильно двигать уверенность.
GLOBAL_SCALE_MIN = 0.80
GLOBAL_SCALE_MAX = 1.20
REGIME_SCALE_MIN = 0.75
REGIME_SCALE_MAX = 1.25


@dataclass
class _CalibRule:
    global_scale: float
    by_regime_scale: dict[str, float]


class ConfidenceCalibrator:
    """
    Эмпирический ПЕРЕСЧЁТ МАСШТАБА уверенности по истории prediction_attempts.

    ВАЖНО, что это НЕ калибровка вероятностей: множитель считается как
    (эмпирический win-rate) / (средняя уверенность) по паре и направлению и
    зажимается в [GLOBAL_SCALE_MIN, GLOBAL_SCALE_MAX]. Такой множитель
    сдвигает СРЕДНЕЕ распределения уверенности, но не меняет его форму и не
    делает значения вероятностями — ни изотонической регрессии, ни Платта,
    ни разбиения по бинам, ни разделения train/validation здесь нет
    (масштаб считается на всей доступной истории и к ней же применяется).
    Настоящая калибровка в проекте — MetaLabeler; переход на isotonic/Platt
    по OOS-части attempts вынесен в отдельную задачу.

    Имя класса сохранено, потому что он импортируется из backtest,
    live_monitor и make_predictions.
    """

    def __init__(self, rules: dict[tuple[str, str], _CalibRule]) -> None:
        self.rules = rules

    @classmethod
    def build_from_csv(
        cls,
        csv_path: str | Path = ATTEMPTS_CSV_PATH,
        min_samples: int = 40,
        regime_min_samples: int = 20,
    ) -> ConfidenceCalibrator:
        path = Path(csv_path)
        if not path.exists():
            logger.warning("[CALIB] attempts не найден: %s — масштаб не применяется", path)
            return cls(rules={})
        # Разбор журнала — общий, из attempt_log (те же типы и даты, что
        # видят гейт и адаптивный контроллер). Нечитаемый файл там же даёт
        # пустой кадр, поэтому свой try/except здесь больше не нужен.
        df = read_attempts(path)
        if df.empty:
            return cls(rules={})

        valid = df[
            df["signal"].isin(["LONG", "SHORT"])
            & df["confidence"].notna()
            & df["virtual_pnl"].notna()
        ].copy()
        if valid.empty:
            return cls(rules={})

        valid["win"] = (valid["virtual_pnl"] > 0).astype(float)
        rules: dict[tuple[str, str], _CalibRule] = {}
        for (currency, signal), g in valid.groupby(["currency", "signal"], dropna=False):
            if len(g) < min_samples:
                continue
            empirical_wr = float(g["win"].mean())
            mean_conf = float(g["confidence"].mean())
            if mean_conf <= 0:
                continue
            scale = empirical_wr / mean_conf
            scale = float(np.clip(scale, GLOBAL_SCALE_MIN, GLOBAL_SCALE_MAX))

            by_regime_scale: dict[str, float] = {}
            for regime, rg in g.groupby("market_regime", dropna=False):
                # Ключ нормализуем ПРИ ЗАПИСИ — так же, как при поиске в calibrate()
                regime_key = normalize_regime_key(regime)
                if not regime_key:
                    # Пустой режим — «режим неизвестен», а не режим: множитель
                    # по такому ключу применился бы при calibrate(regime=None)
                    # вместо глобального. Раньше эти строки уходили в ключ
                    # "nan" (NaN из CSV + .astype(str)), которого поиск не
                    # выдаёт, — то есть тоже не применялись. Поведение то же.
                    continue
                if len(rg) < regime_min_samples:
                    continue
                r_wr = float(rg["win"].mean())
                r_cf = float(rg["confidence"].mean())
                if r_cf <= 0:
                    continue
                r_scale = float(np.clip(r_wr / r_cf, REGIME_SCALE_MIN, REGIME_SCALE_MAX))
                by_regime_scale[regime_key] = r_scale

            rules[(str(currency), str(signal))] = _CalibRule(
                global_scale=scale,
                by_regime_scale=by_regime_scale,
            )

        logger.info("[CALIB] rules=%d", len(rules))
        return cls(rules=rules)

    def calibrate(
        self, currency: str, signal: str, raw_conf: float, regime: str | None = None
    ) -> float:
        if signal not in ("LONG", "SHORT"):
            return float(np.clip(raw_conf, 0.0, 1.0))
        rule = self.rules.get((str(currency), str(signal)))
        if rule is None:
            return float(np.clip(raw_conf, 0.0, 1.0))

        scale = rule.global_scale
        regime_key = normalize_regime_key(regime)
        if regime_key in rule.by_regime_scale:
            scale = rule.by_regime_scale[regime_key]
        adjusted = float(raw_conf) * float(scale)
        return float(np.clip(adjusted, 0.0, 1.0))
