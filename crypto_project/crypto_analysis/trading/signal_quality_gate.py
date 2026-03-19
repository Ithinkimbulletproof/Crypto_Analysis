from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class GateRule:
    n: int
    win_rate: float
    avg_pnl: float
    conf_floor: float
    blocked: bool


class SignalQualityGate:
    """
    Meta-фильтр сигналов на основе истории prediction_attempts.

    Идея:
      - если по паре+направлению статистика стабильно слабая, блокируем вход;
      - confidence требуем не ниже динамического пола (из исторических побед).
    """

    def __init__(
        self,
        rules: dict[tuple[str, str], GateRule],
        base_conf_floor: float = 0.35,
    ) -> None:
        self.rules = rules
        self.base_conf_floor = base_conf_floor

    @classmethod
    def build_from_csv(
        cls,
        csv_path: str | Path = "predictions/prediction_attempts.csv",
        lookback_per_pair: int = 120,
        min_samples: int = 30,
        min_win_rate: float = 0.42,
        min_avg_pnl: float = -0.10,
        conf_quantile: float = 0.35,
        base_conf_floor: float = 0.35,
        max_conf_floor: float = 0.55,
    ) -> "SignalQualityGate":
        path = Path(csv_path)
        if not path.exists():
            logger.info(f"[GATE] attempts не найден: {path} (gate disabled)")
            return cls(rules={}, base_conf_floor=base_conf_floor)

        try:
            df = pd.read_csv(path)
        except Exception as e:
            logger.warning(f"[GATE] не удалось прочитать {path}: {e}")
            return cls(rules={}, base_conf_floor=base_conf_floor)

        if df.empty:
            return cls(rules={}, base_conf_floor=base_conf_floor)

        df["signal"] = df.get("signal", "").astype(str)
        df["currency"] = df.get("currency", "").astype(str)
        df["virtual_pnl"] = pd.to_numeric(df.get("virtual_pnl"), errors="coerce")
        df["confidence"] = pd.to_numeric(df.get("confidence"), errors="coerce")
        df["created_at"] = pd.to_datetime(
            df.get("created_at"),
            utc=True,
            errors="coerce",
            format="mixed",
        )

        valid = df[
            df["signal"].isin(["LONG", "SHORT"])
            & df["currency"].notna()
            & df["virtual_pnl"].notna()
        ].copy()
        if valid.empty:
            return cls(rules={}, base_conf_floor=base_conf_floor)

        valid = valid.sort_values("created_at")
        rules: dict[tuple[str, str], GateRule] = {}

        for (currency, signal), g in valid.groupby(["currency", "signal"], dropna=False):
            g = g.tail(lookback_per_pair)
            n = len(g)
            if n < min_samples:
                continue

            win_rate = float((g["virtual_pnl"] > 0).mean())
            avg_pnl = float(g["virtual_pnl"].mean())

            winners = g[g["virtual_pnl"] > 0]
            conf_floor = base_conf_floor
            if len(winners) >= max(5, min_samples // 4):
                q = winners["confidence"].quantile(conf_quantile)
                if pd.notna(q):
                    conf_floor = max(base_conf_floor, float(q))
            conf_floor = min(conf_floor, max_conf_floor)

            # Блокируем только при одновременно плохом WR и плохом avg PnL.
            blocked = (win_rate < min_win_rate) and (avg_pnl < min_avg_pnl)
            rules[(currency, signal)] = GateRule(
                n=n,
                win_rate=win_rate,
                avg_pnl=avg_pnl,
                conf_floor=conf_floor,
                blocked=blocked,
            )

        gate = cls(rules=rules, base_conf_floor=base_conf_floor)
        logger.info(
            f"[GATE] rules={len(gate.rules)} "
            f"(min_samples={min_samples}, lookback={lookback_per_pair})"
        )
        return gate

    def should_take(self, currency: str, signal: str, confidence: float) -> tuple[bool, str]:
        if signal not in ("LONG", "SHORT"):
            return True, "not_directional"

        rule = self.rules.get((currency, signal))
        if rule is None:
            if confidence < self.base_conf_floor:
                return False, f"conf<{self.base_conf_floor:.2f} (base)"
            return True, "no_rule"

        if rule.blocked:
            return (
                False,
                f"blocked edge n={rule.n} wr={rule.win_rate:.2f} avg={rule.avg_pnl:.2f}",
            )

        if confidence < rule.conf_floor:
            return False, f"conf<{rule.conf_floor:.2f} (dynamic)"

        return True, "ok"
