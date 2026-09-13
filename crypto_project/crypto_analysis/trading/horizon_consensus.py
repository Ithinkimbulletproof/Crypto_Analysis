"""Cross-Horizon Consensus Engine (Фаза 3.2).

Объединяет сигналы трёх горизонтов (4h / 24h / 7d) в одно торговое решение.

Правила (из плана):
* **Никогда не торгуем против 7d** (daily bias) — если 7d даёт определённую сторону,
  противоположную кандидату, сигнал отбрасывается.
* **4h в одиночку требует very_strong** — если направление поддерживает только 4h
  (24h и 7d = HOLD/нет), нужен very_strong, иначе skip.
* **4h + 24h согласны → достаточно strong**.
* consensus_score = число горизонтов, согласных с кандидатом (0..3):
  3 → буст уверенности ×1.20; 2 → нормально (×1.0); 1 → ×1.0 (после прохождения гейтов).

Чистый модуль без обращения к БД/сети — подключается в predictions/live_monitor
на этапе live-интеграции (Фаза 6.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field

LONG = "LONG"
SHORT = "SHORT"
HOLD = "HOLD"

_DIRECTIONAL = (LONG, SHORT)
_PRIMARY_ORDER = ("24h", "4h", "7d")

CONSENSUS_BOOST = 1.20


def _norm_side(side: str) -> str:
    s = (side or "").upper()
    if s in (LONG, SHORT):
        return s
    return HOLD


@dataclass(frozen=True)
class HorizonSignal:
    side: str = HOLD
    strength: str = "strong"
    confidence: float = 0.5

    @property
    def norm_side(self) -> str:
        return _norm_side(self.side)


@dataclass(frozen=True)
class ConsensusResult:
    decision: str  # "TRADE" | "SKIP"
    side: str  # LONG / SHORT / HOLD
    consensus_score: int  # 0..3
    confidence_multiplier: float
    reason: str
    agree_horizons: tuple = field(default_factory=tuple)


class HorizonConsensus:
    """Принимает dict horizon→HorizonSignal и возвращает ConsensusResult."""

    def __init__(self, boost: float = CONSENSUS_BOOST):
        self.boost = boost

    def _anchor_side(self, signals: dict[str, HorizonSignal]) -> str:
        for h in _PRIMARY_ORDER:
            sig = signals.get(h)
            if sig is not None and sig.norm_side in _DIRECTIONAL:
                return sig.norm_side
        return HOLD

    def evaluate(self, signals: dict[str, HorizonSignal]) -> ConsensusResult:
        signals = {h: s for h, s in (signals or {}).items() if s is not None}

        candidate = self._anchor_side(signals)
        if candidate == HOLD:
            return ConsensusResult(
                decision="SKIP",
                side=HOLD,
                consensus_score=0,
                confidence_multiplier=1.0,
                reason="нет направленного якоря (все горизонты HOLD)",
            )

        # Hard rule: никогда против 7d bias.
        sig_7d = signals.get("7d")
        if (
            sig_7d is not None
            and sig_7d.norm_side in _DIRECTIONAL
            and sig_7d.norm_side != candidate
        ):
            return ConsensusResult(
                decision="SKIP",
                side=candidate,
                consensus_score=0,
                confidence_multiplier=1.0,
                reason="сигнал против 7d daily bias",
            )

        agree = tuple(h for h, s in signals.items() if s.norm_side == candidate)
        score = len(agree)

        # 4h в одиночку (поддерживает только 4h) требует very_strong.
        non_4h_support = any(h != "4h" for h in agree)
        if "4h" in agree and not non_4h_support:
            sig_4h = signals["4h"]
            if sig_4h.strength != "very_strong":
                return ConsensusResult(
                    decision="SKIP",
                    side=candidate,
                    consensus_score=score,
                    confidence_multiplier=1.0,
                    reason="4h в одиночку требует very_strong",
                    agree_horizons=agree,
                )

        multiplier = self.boost if score >= 3 else 1.0
        reason = "full consensus 3/3" if score >= 3 else f"consensus {score}/3"
        return ConsensusResult(
            decision="TRADE",
            side=candidate,
            consensus_score=score,
            confidence_multiplier=multiplier,
            reason=reason,
            agree_horizons=agree,
        )
