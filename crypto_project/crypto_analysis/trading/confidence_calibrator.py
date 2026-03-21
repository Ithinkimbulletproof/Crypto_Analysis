from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class _CalibRule:
    global_scale: float
    by_regime_scale: dict[str, float]


class ConfidenceCalibrator:
    """
    Lightweight confidence calibration from prediction_attempts history.

    We avoid retraining ML models: derive empirical scaling factors from
    validated live outcomes and apply them online to raw model confidence.
    """

    def __init__(self, rules: dict[tuple[str, str], _CalibRule]) -> None:
        self.rules = rules

    @classmethod
    def build_from_csv(
        cls,
        csv_path: str | Path = "predictions/prediction_attempts.csv",
        min_samples: int = 40,
        regime_min_samples: int = 20,
    ) -> "ConfidenceCalibrator":
        path = Path(csv_path)
        if not path.exists():
            return cls(rules={})
        try:
            df = pd.read_csv(path)
        except Exception as e:
            logger.warning("[CALIB] read csv failed: %s", e)
            return cls(rules={})
        if df.empty:
            return cls(rules={})

        df["signal"] = df.get("signal", "").astype(str)
        df["currency"] = df.get("currency", "").astype(str)
        df["market_regime"] = df.get("market_regime", "unknown").astype(str)
        df["confidence"] = pd.to_numeric(df.get("confidence"), errors="coerce")
        df["virtual_pnl"] = pd.to_numeric(df.get("virtual_pnl"), errors="coerce")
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
            scale = float(np.clip(scale, 0.80, 1.20))

            by_regime_scale: dict[str, float] = {}
            for regime, rg in g.groupby("market_regime", dropna=False):
                if len(rg) < regime_min_samples:
                    continue
                r_wr = float(rg["win"].mean())
                r_cf = float(rg["confidence"].mean())
                if r_cf <= 0:
                    continue
                r_scale = float(np.clip(r_wr / r_cf, 0.75, 1.25))
                by_regime_scale[str(regime)] = r_scale

            rules[(str(currency), str(signal))] = _CalibRule(
                global_scale=scale,
                by_regime_scale=by_regime_scale,
            )

        logger.info("[CALIB] rules=%d", len(rules))
        return cls(rules=rules)

    def calibrate(self, currency: str, signal: str, raw_conf: float, regime: str | None = None) -> float:
        if signal not in ("LONG", "SHORT"):
            return float(np.clip(raw_conf, 0.0, 1.0))
        rule = self.rules.get((str(currency), str(signal)))
        if rule is None:
            return float(np.clip(raw_conf, 0.0, 1.0))

        scale = rule.global_scale
        regime_key = str(regime) if regime is not None else ""
        if regime_key in rule.by_regime_scale:
            scale = rule.by_regime_scale[regime_key]
        adjusted = float(raw_conf) * float(scale)
        return float(np.clip(adjusted, 0.0, 1.0))

