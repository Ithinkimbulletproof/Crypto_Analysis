from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_analysis.trading.attempt_log import read_attempts
from crypto_analysis.trading.strategy_config import (
    ATTEMPTS_CSV_PATH,
    MIN_CONFIDENCE_LONG_24H,
    REGIME_CONF_MULT,
)

logger = logging.getLogger(__name__)

# =====================================================================
# Пороги политики «отключать/включать пару по истории попыток».
# Раньше жили безымянными литералами внутри build_from_csv.
# =====================================================================
PAIR_MIN_SAMPLES = 25  # меньше попыток — решение по паре не принимаем
DISABLE_MAX_AVG_PNL = -0.08  # средний virtual_pnl хуже — кандидат на отключение
DISABLE_MAX_WIN_RATE = 0.43  # и одновременно WR ниже этого
ENABLE_MIN_AVG_PNL = 0.03  # средний PnL лучше — кандидат на включение
ENABLE_MIN_WIN_RATE = 0.49  # либо WR выше этого

# Динамический пол уверенности по направлению
CONF_FLOOR_MIN_SAMPLES = 40  # меньше направленных попыток — берём base_conf
CONF_FLOOR_MIN_WINNERS = 10  # меньше прибыльных попыток — берём base_conf
CONF_FLOOR_QUANTILE = 0.35  # квантиль уверенности прибыльных попыток

# Режимные множители уверенности по среднему PnL в режиме
REGIME_MIN_SAMPLES = 20
REGIME_PNL_VERY_GOOD = 0.20  # avg_pnl выше — множитель REGIME_MULT_VERY_GOOD
REGIME_PNL_GOOD = 0.05
REGIME_PNL_VERY_BAD = -0.20
REGIME_PNL_BAD = -0.05
REGIME_MULT_VERY_GOOD = 0.94  # порог уверенности снижаем
REGIME_MULT_GOOD = 0.98
REGIME_MULT_BAD = 1.05  # порог уверенности повышаем
REGIME_MULT_VERY_BAD = 1.10


class AdaptiveController:
    """
    Сборка рантайм-конфигурации сигналов по истории prediction_attempts.

    Решает три вещи: какие пары временно отключить, какой минимальный порог
    уверенности держать по LONG/SHORT и как корректировать этот порог по
    рыночному режиму. Все пороги — именованные константы модуля выше.
    """

    @staticmethod
    def _clamp_conf_step(previous: float | None, target: float, max_step: float) -> float:
        if previous is None:
            return float(target)
        lo = float(previous) - float(max_step)
        hi = float(previous) + float(max_step)
        return float(min(max(float(target), lo), hi))

    @classmethod
    def build_from_csv(
        cls,
        base_pairs: set[str],
        previous_cfg: dict[str, Any] | None = None,
        attempts_csv: str | Path = ATTEMPTS_CSV_PATH,
        base_conf: float = MIN_CONFIDENCE_LONG_24H,
        max_conf: float = 0.75,
        max_conf_step: float = 0.03,
        disable_streak_need: int = 2,
        enable_streak_need: int = 2,
        reenable_cooldown_starts: int = 2,
        default_regime_conf_mult: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        prev = previous_cfg or {}
        # Дефолт — REGIME_CONF_MULT из strategy_config (единый источник истины;
        # раньше здесь лежала его литеральная копия, и live расходился с бэктестом).
        regime_default = default_regime_conf_mult or {
            side: dict(mult) for side, mult in REGIME_CONF_MULT.items()
        }

        default_cfg = {
            "enabled": True,
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "source": "prediction_attempts.csv",
            "rows_used": 0,
            "active_pairs": sorted(base_pairs),
            "disabled_pairs": [],
            "min_conf_long_24h": float(base_conf),
            "min_conf_short_24h": float(base_conf),
            "regime_conf_mult": regime_default,
            "pair_states": {},
            "reason": "defaults",
        }
        csv_path = Path(attempts_csv)
        if not csv_path.exists():
            logger.warning("[ADAPTIVE] attempts не найден: %s — работаем на дефолтах", csv_path)
            default_cfg["reason"] = "attempts_file_missing"
            return default_cfg

        # Разбор журнала — общий, из attempt_log (те же типы и даты, что видят
        # гейт и калибратор). read_attempts сам возвращает пустой кадр на
        # пустом/нечитаемом файле и сам создаёт недостающие колонки, поэтому
        # прежние проверки required-колонок и try/except свелись к df.empty.
        df = read_attempts(csv_path)
        if df.empty:
            default_cfg["reason"] = "missing_required_columns_or_empty"
            return default_cfg

        directional = df[df["signal"].isin(["LONG", "SHORT"])].copy()
        directional = directional.dropna(subset=["confidence", "virtual_pnl"])
        directional = directional[directional["currency"].isin(base_pairs)]
        if directional.empty:
            default_cfg["reason"] = "no_valid_directional_rows"
            return default_cfg

        pair_stats = directional.groupby("currency").agg(
            samples=("virtual_pnl", "size"),
            avg_pnl=("virtual_pnl", "mean"),
            win_rate=("virtual_pnl", lambda s: float((s > 0).mean())),
        )
        prev_pair_states = prev.get("pair_states", {})
        pair_states: dict[str, dict[str, Any]] = {}
        disabled_pairs: list[str] = []
        active_pairs: list[str] = []

        for cur in sorted(base_pairs):
            prev_state = prev_pair_states.get(cur, {})
            stats = pair_stats.loc[cur] if cur in pair_stats.index else None
            samples = int(stats["samples"]) if stats is not None else 0
            avg_pnl = float(stats["avg_pnl"]) if stats is not None else 0.0
            win_rate = float(stats["win_rate"]) if stats is not None else 0.0
            disable_cond = (
                (samples >= PAIR_MIN_SAMPLES)
                and (avg_pnl < DISABLE_MAX_AVG_PNL)
                and (win_rate < DISABLE_MAX_WIN_RATE)
            )
            enable_cond = (samples >= PAIR_MIN_SAMPLES) and (
                (avg_pnl > ENABLE_MIN_AVG_PNL) or (win_rate > ENABLE_MIN_WIN_RATE)
            )

            disable_streak = int(prev_state.get("disable_streak", 0))
            enable_streak = int(prev_state.get("enable_streak", 0))
            cooldown = int(prev_state.get("cooldown", 0))
            currently_disabled = bool(prev_state.get("disabled", False))

            disable_streak = disable_streak + 1 if disable_cond else 0
            enable_streak = enable_streak + 1 if enable_cond else 0
            if currently_disabled:
                cooldown = max(0, cooldown - 1)
                if enable_streak >= int(enable_streak_need) and cooldown == 0:
                    currently_disabled = False
                    disable_streak = 0
                    logger.info(
                        "[ADAPTIVE] %s включена обратно: n=%d avg_pnl=%.3f wr=%.2f",
                        cur,
                        samples,
                        avg_pnl,
                        win_rate,
                    )
            elif disable_streak >= int(disable_streak_need):
                currently_disabled = True
                enable_streak = 0
                cooldown = int(reenable_cooldown_starts)
                logger.warning(
                    "[ADAPTIVE] %s отключена: n=%d avg_pnl=%.3f (< %.2f) wr=%.2f (< %.2f)",
                    cur,
                    samples,
                    avg_pnl,
                    DISABLE_MAX_AVG_PNL,
                    win_rate,
                    DISABLE_MAX_WIN_RATE,
                )

            pair_states[cur] = {
                "disabled": currently_disabled,
                "disable_streak": disable_streak,
                "enable_streak": enable_streak,
                "cooldown": cooldown,
                "samples": samples,
                "avg_pnl": round(avg_pnl, 5),
                "win_rate": round(win_rate, 5),
            }
            if currently_disabled:
                disabled_pairs.append(cur)
            else:
                active_pairs.append(cur)

        if not active_pairs:
            logger.warning("[ADAPTIVE] отключены ВСЕ пары — политика сброшена на базовый набор")
            active_pairs = sorted(base_pairs)
            disabled_pairs = []
            for cur in pair_states:
                pair_states[cur]["disabled"] = False

        def _direction_conf_floor(direction: str) -> float:
            d = directional[directional["signal"] == direction]
            if len(d) < CONF_FLOOR_MIN_SAMPLES:
                return float(base_conf)
            winners = d[d["virtual_pnl"] > 0]["confidence"]
            if len(winners) < CONF_FLOOR_MIN_WINNERS:
                return float(base_conf)
            q = float(winners.quantile(CONF_FLOOR_QUANTILE))
            return float(max(base_conf, min(max_conf, q)))

        prev_long = prev.get("min_conf_long_24h")
        prev_short = prev.get("min_conf_short_24h")
        conf_long = cls._clamp_conf_step(prev_long, _direction_conf_floor("LONG"), max_conf_step)
        conf_short = cls._clamp_conf_step(prev_short, _direction_conf_floor("SHORT"), max_conf_step)

        regime_conf_mult = {
            "LONG": dict(regime_default.get("LONG", {})),
            "SHORT": dict(regime_default.get("SHORT", {})),
        }
        regime_stats = directional.groupby(["signal", "market_regime"]).agg(
            samples=("virtual_pnl", "size"),
            avg_pnl=("virtual_pnl", "mean"),
        )
        for side in ("LONG", "SHORT"):
            for rg in ("trending_up", "trending_down", "transition"):
                if (side, rg) not in regime_stats.index:
                    continue
                rs = regime_stats.loc[(side, rg)]
                if int(rs["samples"]) < REGIME_MIN_SAMPLES:
                    continue
                avg = float(rs["avg_pnl"])
                if avg > REGIME_PNL_VERY_GOOD:
                    regime_conf_mult[side][rg] = REGIME_MULT_VERY_GOOD
                elif avg > REGIME_PNL_GOOD:
                    regime_conf_mult[side][rg] = REGIME_MULT_GOOD
                elif avg < REGIME_PNL_VERY_BAD:
                    regime_conf_mult[side][rg] = REGIME_MULT_VERY_BAD
                elif avg < REGIME_PNL_BAD:
                    regime_conf_mult[side][rg] = REGIME_MULT_BAD

        logger.info(
            "[ADAPTIVE] rows=%d активных пар=%d отключено=%d conf_long=%.3f conf_short=%.3f",
            len(directional),
            len(active_pairs),
            len(disabled_pairs),
            conf_long,
            conf_short,
        )
        return {
            "enabled": True,
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "source": "prediction_attempts.csv",
            "rows_used": len(directional),
            "active_pairs": active_pairs,
            "disabled_pairs": disabled_pairs,
            "min_conf_long_24h": conf_long,
            "min_conf_short_24h": conf_short,
            "regime_conf_mult": regime_conf_mult,
            "pair_states": pair_states,
            "reason": "adaptive_from_history",
        }
