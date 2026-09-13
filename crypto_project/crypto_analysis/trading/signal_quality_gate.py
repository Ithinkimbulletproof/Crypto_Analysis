from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from crypto_analysis.trading.attempt_log import read_attempts
from crypto_analysis.trading.regime_detector import normalize_regime_key
from crypto_analysis.trading.strategy_config import ATTEMPTS_CSV_PATH, MIN_CONFIDENCE_LONG_24H

logger = logging.getLogger(__name__)

# Режимный блок строже общего: блокируем режим, только если он хуже общих
# порогов ещё на эту величину.
REGIME_BLOCK_WR_MARGIN = 0.02
REGIME_BLOCK_PNL_MARGIN = 0.03


@dataclass
class GateRule:
    n: int
    win_rate: float
    avg_pnl: float
    conf_floor: float
    blocked: bool
    regime_conf_floor: dict[str, float]
    regime_blocked: dict[str, bool]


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
        base_conf_floor: float = MIN_CONFIDENCE_LONG_24H,
    ) -> None:
        self.rules = rules
        self.base_conf_floor = base_conf_floor

    @classmethod
    def build_from_csv(
        cls,
        csv_path: str | Path = ATTEMPTS_CSV_PATH,
        lookback_per_pair: int = 120,
        min_samples: int = 30,
        min_win_rate: float = 0.42,
        min_avg_pnl: float = -0.10,
        conf_quantile: float = 0.35,
        base_conf_floor: float = MIN_CONFIDENCE_LONG_24H,
        max_conf_floor: float = 0.55,
        recency_halflife_days: float = 21.0,
        regime_min_samples: int = 20,
    ) -> SignalQualityGate:
        path = Path(csv_path)
        if not path.exists():
            logger.warning(f"[GATE] attempts не найден: {path} — гейт отключён")
            return cls(rules={}, base_conf_floor=base_conf_floor)

        # Разбор журнала (типы, даты, недостающие колонки) — общий, из
        # attempt_log. Свой набор to_numeric/to_datetime здесь означал, что
        # гейт, калибратор и адаптивный контроллер читают ОДИН файл тремя
        # слегка разными способами; нечитаемый файл там же превращается в
        # пустой кадр, поэтому собственный try/except больше не нужен.
        df = read_attempts(path)
        if df.empty:
            return cls(rules={}, base_conf_floor=base_conf_floor)

        # Проверка currency.notna() убрана как тавтология: и раньше
        # (.astype(str) делал из пропуска "nan"), и теперь строка не бывает NA.
        valid = df[df["signal"].isin(["LONG", "SHORT"]) & df["virtual_pnl"].notna()].copy()
        if valid.empty:
            return cls(rules={}, base_conf_floor=base_conf_floor)

        valid = valid.sort_values("created_at")
        now = pd.Timestamp.now(tz="UTC")
        if recency_halflife_days > 0:
            age_days = (now - valid["created_at"]).dt.total_seconds() / 86400.0
            age_days = age_days.fillna(9999.0)
            decay = math.log(2.0) / recency_halflife_days
            valid["sample_weight"] = age_days.map(lambda d: math.exp(-decay * max(0.0, float(d))))
        else:
            valid["sample_weight"] = 1.0
        rules: dict[tuple[str, str], GateRule] = {}

        for (currency, signal), g in valid.groupby(["currency", "signal"], dropna=False):
            g = g.tail(lookback_per_pair)
            n = len(g)
            if n < min_samples:
                continue

            w = g["sample_weight"].clip(lower=1e-6)
            pnl = g["virtual_pnl"]
            win_mask = (pnl > 0).astype(float)
            win_rate = float((win_mask * w).sum() / w.sum())
            avg_pnl = float((pnl * w).sum() / w.sum())

            winners = g[g["virtual_pnl"] > 0]
            conf_floor = base_conf_floor
            if len(winners) >= max(5, min_samples // 4):
                q = winners["confidence"].quantile(conf_quantile)
                if pd.notna(q):
                    conf_floor = max(base_conf_floor, float(q))
            conf_floor = min(conf_floor, max_conf_floor)

            # Блокируем только при одновременно плохом WR и плохом avg PnL.
            blocked = (win_rate < min_win_rate) and (avg_pnl < min_avg_pnl)
            regime_conf_floor: dict[str, float] = {}
            regime_blocked: dict[str, bool] = {}
            for regime_name, rg in g.groupby("market_regime", dropna=False):
                # Ключ нормализуем ПРИ ЗАПИСИ — так же, как при поиске в should_take()
                regime_key = normalize_regime_key(regime_name)
                if not regime_key:
                    # Пустой режим — «режим неизвестен», а не режим. Правило по
                    # такому ключу нашлось бы при should_take(regime=None) и
                    # подменило бы парный порог. Раньше эти строки попадали в
                    # ключ "nan" (pd.read_csv давал NaN, .astype(str) — строку
                    # "nan"), который normalize_regime_key никогда не выдаёт,
                    # то есть в поиске тоже не участвовали. Поведение то же.
                    continue
                if len(rg) < regime_min_samples:
                    continue
                rw = rg["sample_weight"].clip(lower=1e-6)
                rpnl = rg["virtual_pnl"]
                rwr = float((((rpnl > 0).astype(float)) * rw).sum() / rw.sum())
                ravg = float((rpnl * rw).sum() / rw.sum())
                r_winners = rg[rg["virtual_pnl"] > 0]["confidence"]
                r_floor = conf_floor
                if len(r_winners) >= max(4, regime_min_samples // 4):
                    rq = r_winners.quantile(conf_quantile)
                    if pd.notna(rq):
                        r_floor = min(max_conf_floor, max(conf_floor, float(rq)))
                regime_conf_floor[regime_key] = float(r_floor)
                regime_blocked[regime_key] = bool(
                    (rwr < min_win_rate - REGIME_BLOCK_WR_MARGIN)
                    and (ravg < min_avg_pnl - REGIME_BLOCK_PNL_MARGIN)
                )
            rules[(currency, signal)] = GateRule(
                n=n,
                win_rate=win_rate,
                avg_pnl=avg_pnl,
                conf_floor=conf_floor,
                blocked=blocked,
                regime_conf_floor=regime_conf_floor,
                regime_blocked=regime_blocked,
            )

        gate = cls(rules=rules, base_conf_floor=base_conf_floor)
        logger.info(
            f"[GATE] rules={len(gate.rules)} "
            f"(min_samples={min_samples}, lookback={lookback_per_pair})"
        )
        return gate

    def should_take(
        self,
        currency: str,
        signal: str,
        confidence: float,
        regime: str | None = None,
    ) -> tuple[bool, str]:
        if signal not in ("LONG", "SHORT"):
            return True, "not_directional"

        rule = self.rules.get((currency, signal))
        if rule is None:
            if confidence < self.base_conf_floor:
                return False, f"conf<{self.base_conf_floor:.2f} (base)"
            return True, "no_rule"

        regime_key = normalize_regime_key(regime)
        if rule.blocked:
            return (
                False,
                f"blocked edge n={rule.n} wr={rule.win_rate:.2f} avg={rule.avg_pnl:.2f}",
            )
        if regime_key and rule.regime_blocked.get(regime_key):
            return False, f"blocked regime={regime_key}"

        conf_floor = rule.regime_conf_floor.get(regime_key, rule.conf_floor)
        if confidence < conf_floor:
            if regime_key and regime_key in rule.regime_conf_floor:
                return False, f"conf<{conf_floor:.2f} (regime)"
            return False, f"conf<{conf_floor:.2f} (dynamic)"

        return True, "ok"
