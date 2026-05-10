"""
Phase 2.3 — Funding Cycle Alignment (AVOIDANCE-only).

Минимальная цель: если ML-сигнал пришёл за < N минут до ближайшего
8h funding cutoff на Bybit (00:00 / 08:00 / 16:00 UTC) И funding на
нашей стороне невыгодный — откладываем вход до +1 мин после cutoff.

🚫 НЕ делаем (явно запрещено при VIP 0):
  * сбор funding payment (capture/farm/collect)
  * вход за -5 мин ради захвата платежа
  * задержку закрытия ради funding
См. блок «Decision: collect/farming-режим УДАЛЁН навсегда» в плане.

Конфигурация:
  * `FUNDING_AVOIDANCE_WINDOW_MIN`        — окно проверки (default 15)
  * `FUNDING_AVOIDANCE_RESUME_DELAY_MIN`  — задержка после cutoff (default 1)
  * `FUNDING_FARMING_ENABLED`             — глобальный rage-quit на любую
                                            попытку capture-логики

Использование:
    from crypto_analysis.trading.funding_timer import FundingCycleManager

    mgr = FundingCycleManager()
    delay, resume_at = mgr.should_delay_entry(
        now_utc=datetime.now(timezone.utc),
        predicted_funding=0.0003,  # decimal pct per 8h
        side="LONG",
    )
    if delay:
        # отложить вход до resume_at
        ...
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from typing import Optional, Tuple

from crypto_analysis.trading.strategy_config import (
    FUNDING_AVOIDANCE_RESUME_DELAY_MIN,
    FUNDING_AVOIDANCE_WINDOW_MIN,
)

UTC = timezone.utc

DEFAULT_CUTOFFS_UTC: tuple[time, ...] = (
    time(0, 0),
    time(8, 0),
    time(16, 0),
)


@dataclass(frozen=True)
class FundingDelayDecision:
    """Подробный результат для логирования / тестов."""
    should_delay: bool
    resume_at: Optional[datetime]
    next_cutoff: datetime
    minutes_to_cutoff: float
    unfavorable: bool
    reason: str


class FundingCycleManager:
    """
    AVOIDANCE-only funding cycle alignment.

    ЗАПРЕЩЕНО:
      * открывать позицию в окне -N мин до cutoff с целью поймать платёж
      * задерживать закрытие позиции ради funding
      * любая функция с именем capture_funding / farm_funding / collect_funding
    """

    CUTOFFS_UTC = DEFAULT_CUTOFFS_UTC
    AVOID_WINDOW_MIN = FUNDING_AVOIDANCE_WINDOW_MIN
    RESUME_DELAY_MIN = FUNDING_AVOIDANCE_RESUME_DELAY_MIN

    def __init__(
        self,
        avoid_window_min: Optional[int] = None,
        resume_delay_min: Optional[int] = None,
        cutoffs_utc: Optional[tuple[time, ...]] = None,
    ) -> None:
        self.avoid_window_min = (
            avoid_window_min
            if avoid_window_min is not None
            else self.AVOID_WINDOW_MIN
        )
        self.resume_delay_min = (
            resume_delay_min
            if resume_delay_min is not None
            else self.RESUME_DELAY_MIN
        )
        if cutoffs_utc is None:
            self.cutoffs_utc = self.CUTOFFS_UTC
        else:
            if not cutoffs_utc:
                raise ValueError("cutoffs_utc must be non-empty")
            self.cutoffs_utc = tuple(sorted(cutoffs_utc))

        if self.avoid_window_min < 0:
            raise ValueError("avoid_window_min must be >= 0")
        if self.resume_delay_min < 0:
            raise ValueError("resume_delay_min must be >= 0")

    # ────────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────────
    def next_cutoff(self, now_utc: datetime) -> datetime:
        """
        Ближайший cutoff в будущем (строго now_utc).

        Если now_utc ровно в момент cutoff (миллисекунд = 0) — мы УЖЕ
        должны считать его прошедшим и возвращать следующий, иначе
        avoidance потеряет смысл (мы стоим ON cutoff, "ждать его" нечего).
        """
        now_utc = self._ensure_utc(now_utc)
        today = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        for cut in self.cutoffs_utc:
            candidate = today.replace(hour=cut.hour, minute=cut.minute)
            if candidate > now_utc:
                return candidate
        # все сегодняшние cutoffs прошли — берём первый завтра
        first_cut = self.cutoffs_utc[0]
        return today.replace(
            hour=first_cut.hour, minute=first_cut.minute,
        ) + timedelta(days=1)

    def should_delay_entry(
        self,
        now_utc: datetime,
        predicted_funding: float,
        side: str,
    ) -> Tuple[bool, Optional[datetime]]:
        """
        Returns (should_delay, resume_at).

        Delay только если ВЫПОЛНЕНЫ ОБА УСЛОВИЯ:
          * до cutoff осталось ≤ avoid_window_min, И
          * funding нам невыгоден:
              - LONG  и predicted_funding > 0 (longs платят shorts)
              - SHORT и predicted_funding < 0 (shorts платят longs)

        Во всех остальных случаях — returns (False, None) и сигнал
        исполняется сразу. Никакого "поймать payment".
        """
        decision = self.evaluate(now_utc, predicted_funding, side)
        return decision.should_delay, decision.resume_at

    def evaluate(
        self,
        now_utc: datetime,
        predicted_funding: float,
        side: str,
    ) -> FundingDelayDecision:
        """
        Подробная версия `should_delay_entry` с reason для логов.
        """
        now_utc = self._ensure_utc(now_utc)
        side_norm = self._normalize_side(side)

        next_cut = self.next_cutoff(now_utc)
        delta_sec = (next_cut - now_utc).total_seconds()
        minutes_to_cut = delta_sec / 60.0

        if predicted_funding is None:
            return FundingDelayDecision(
                should_delay=False,
                resume_at=None,
                next_cutoff=next_cut,
                minutes_to_cutoff=minutes_to_cut,
                unfavorable=False,
                reason="predicted_funding is None — no avoidance applied",
            )

        try:
            fr = float(predicted_funding)
        except (TypeError, ValueError):
            return FundingDelayDecision(
                should_delay=False,
                resume_at=None,
                next_cutoff=next_cut,
                minutes_to_cutoff=minutes_to_cut,
                unfavorable=False,
                reason=f"invalid predicted_funding: {predicted_funding!r}",
            )

        if fr != fr:  # NaN check
            return FundingDelayDecision(
                should_delay=False,
                resume_at=None,
                next_cutoff=next_cut,
                minutes_to_cutoff=minutes_to_cut,
                unfavorable=False,
                reason="predicted_funding is NaN — no avoidance applied",
            )

        unfavorable = (
            (side_norm == "LONG" and fr > 0.0)
            or (side_norm == "SHORT" and fr < 0.0)
        )

        in_window = (
            0 <= minutes_to_cut <= self.avoid_window_min
        )

        if not in_window:
            return FundingDelayDecision(
                should_delay=False,
                resume_at=None,
                next_cutoff=next_cut,
                minutes_to_cutoff=minutes_to_cut,
                unfavorable=unfavorable,
                reason=f"out of avoid window ({minutes_to_cut:.1f} min > "
                       f"{self.avoid_window_min} min)",
            )

        if not unfavorable:
            # Сигнал в окне, но funding не наш проигрыш — НЕ задерживаем.
            # ❌ Заходить специально ради захвата платежа здесь
            #    запрещено (см. FUNDING_FARMING_ENABLED).
            return FundingDelayDecision(
                should_delay=False,
                resume_at=None,
                next_cutoff=next_cut,
                minutes_to_cutoff=minutes_to_cut,
                unfavorable=False,
                reason=(
                    "in window but funding favorable — entering immediately "
                    "(no farming allowed)"
                ),
            )

        resume_at = next_cut + timedelta(minutes=self.resume_delay_min)
        return FundingDelayDecision(
            should_delay=True,
            resume_at=resume_at,
            next_cutoff=next_cut,
            minutes_to_cutoff=minutes_to_cut,
            unfavorable=True,
            reason=(
                f"defer entry: {minutes_to_cut:.1f} min to cutoff, "
                f"funding {fr:.6f} unfavorable for {side_norm}"
            ),
        )

    # ────────────────────────────────────────────────────────────
    # Helpers
    # ────────────────────────────────────────────────────────────
    @staticmethod
    def _ensure_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)

    @staticmethod
    def _normalize_side(side: str) -> str:
        if side is None:
            raise ValueError("side is None")
        token = str(side).strip().upper()
        if token in ("LONG", "BUY", "1", "+1", "BULL"):
            return "LONG"
        if token in ("SHORT", "SELL", "-1", "BEAR"):
            return "SHORT"
        raise ValueError(f"Unknown side: {side!r}")
