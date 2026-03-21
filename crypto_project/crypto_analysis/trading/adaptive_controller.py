from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


class AdaptiveController:
    """
    Unified runtime-configuration builder for adaptive signal settings.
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
        attempts_csv: str | Path = "predictions/prediction_attempts.csv",
        base_conf: float = 0.35,
        max_conf: float = 0.75,
        max_conf_step: float = 0.03,
        disable_streak_need: int = 2,
        enable_streak_need: int = 2,
        reenable_cooldown_starts: int = 2,
        default_regime_conf_mult: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        prev = previous_cfg or {}
        regime_default = default_regime_conf_mult or {
            "LONG": {"trending_up": 0.95, "trending_down": 1.08, "transition": 1.03},
            "SHORT": {"trending_up": 1.08, "trending_down": 0.95, "transition": 1.03},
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
            default_cfg["reason"] = "attempts_file_missing"
            return default_cfg

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            default_cfg["reason"] = f"read_error:{e}"
            return default_cfg

        required = {"currency", "signal", "confidence", "virtual_pnl"}
        if df.empty or not required.issubset(df.columns):
            default_cfg["reason"] = "missing_required_columns_or_empty"
            return default_cfg

        directional = df[df["signal"].isin(["LONG", "SHORT"])].copy()
        directional["confidence"] = pd.to_numeric(directional["confidence"], errors="coerce")
        directional["virtual_pnl"] = pd.to_numeric(directional["virtual_pnl"], errors="coerce")
        directional["market_regime"] = directional.get("market_regime", "unknown").astype(str)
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
            disable_cond = (samples >= 25) and (avg_pnl < -0.08) and (win_rate < 0.43)
            enable_cond = (samples >= 25) and ((avg_pnl > 0.03) or (win_rate > 0.49))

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
            else:
                if disable_streak >= int(disable_streak_need):
                    currently_disabled = True
                    enable_streak = 0
                    cooldown = int(reenable_cooldown_starts)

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
            active_pairs = sorted(base_pairs)
            disabled_pairs = []
            for cur in pair_states:
                pair_states[cur]["disabled"] = False

        def _direction_conf_floor(direction: str) -> float:
            d = directional[directional["signal"] == direction]
            if len(d) < 40:
                return float(base_conf)
            winners = d[d["virtual_pnl"] > 0]["confidence"]
            if len(winners) < 10:
                return float(base_conf)
            q = float(winners.quantile(0.35))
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
                if int(rs["samples"]) < 20:
                    continue
                avg = float(rs["avg_pnl"])
                if avg > 0.20:
                    regime_conf_mult[side][rg] = 0.94
                elif avg > 0.05:
                    regime_conf_mult[side][rg] = 0.98
                elif avg < -0.20:
                    regime_conf_mult[side][rg] = 1.10
                elif avg < -0.05:
                    regime_conf_mult[side][rg] = 1.05

        return {
            "enabled": True,
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "source": "prediction_attempts.csv",
            "rows_used": int(len(directional)),
            "active_pairs": active_pairs,
            "disabled_pairs": disabled_pairs,
            "min_conf_long_24h": conf_long,
            "min_conf_short_24h": conf_short,
            "regime_conf_mult": regime_conf_mult,
            "pair_states": pair_states,
            "reason": "adaptive_from_history",
        }

