"""Multi-layer circuit breaker (Фаза 4.1).

Быстрый аварийный гейт поверх сигнальной/грид-торговли: 6 НЕЗАВИСИМЫХ слоёв,
каждый со своим порогом и градуированным действием. В отличие от медленного
`compute_degradation_score` (взвешенный blend → retrain-триггер), CB даёт
per-layer срабатывание с немедленным действием.

Слои и действие при пробое:
    daily_pnl        — дневной реализованный P&L%      warn→REDUCE, hard→BLOCK_NEW
    drawdown         — глубина просадки equity, %       warn→REDUCE, hard→CLOSE_ALL
    consecutive_loss — серия убыточных сделок           warn→REDUCE, hard→BLOCK_NEW
    vol_spike        — ATR(recent)/ATR(baseline)        warn→REDUCE, hard→BLOCK_NEW
    cascade          — liq_cascade_risk_score 0..1       warn→BLOCK_NEW, hard→CLOSE_ALL
    data_health      — свежесть данных, мин              hard→BLOCK_NEW

Действия по возрастанию жёсткости: ALLOW < REDUCE_SIZE < BLOCK_NEW < CLOSE_ALL.
Итог = максимум по сработавшим слоям. CLOSE_ALL — только острые угрозы капиталу
(глубокая просадка / ликвидационный каскад); у открытых позиций есть биржевой
SL, поэтому прочие слои лишь блокируют НОВЫЕ входы.

Модуль — ЧИСТЫЙ evaluator (numeric-входы → вердикт). Сбор данных (TradeRecord /
ATR / liq / staleness), персист событий и врезка в live_monitor + shutdown-hook
для non-24/7 — отдельный слой (wiring). Пороги и маппинг действий — дефолты
(ENV-override), ПОДТВЕРДИТЬ до live (Фаза 6.0). Активация — ENABLE_CIRCUIT_BREAKER.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from crypto_analysis.trading.strategy_config import env_float

logger = logging.getLogger(__name__)


CB_DAILY_LOSS_LIMIT_PCT = env_float("CB_DAILY_LOSS_LIMIT_PCT", -5.0)
CB_DAILY_LOSS_WARN_PCT = env_float("CB_DAILY_LOSS_WARN_PCT", -3.0)
CB_MAX_DRAWDOWN_PCT = env_float("CB_MAX_DRAWDOWN_PCT", 15.0)
CB_DRAWDOWN_WARN_PCT = env_float("CB_DRAWDOWN_WARN_PCT", 10.0)
CB_CONSEC_LOSS_LIMIT = int(env_float("CB_CONSEC_LOSS_LIMIT", 5))
CB_CONSEC_LOSS_WARN = int(env_float("CB_CONSEC_LOSS_WARN", 3))
CB_VOL_SPIKE_RATIO = env_float("CB_VOL_SPIKE_RATIO", 3.0)
CB_VOL_SPIKE_WARN = env_float("CB_VOL_SPIKE_WARN", 2.0)
CB_CASCADE_CRITICAL = env_float("CB_CASCADE_CRITICAL", 0.75)
CB_CASCADE_WARN = env_float("CB_CASCADE_WARN", 0.50)
CB_MAX_DATA_STALE_MIN = env_float("CB_MAX_DATA_STALE_MIN", 20.0)


class CBAction(str, Enum):
    ALLOW = "allow"
    REDUCE_SIZE = "reduce_size"
    BLOCK_NEW = "block_new"
    CLOSE_ALL = "close_all"


_ACTION_ORDER = {
    CBAction.ALLOW: 0,
    CBAction.REDUCE_SIZE: 1,
    CBAction.BLOCK_NEW: 2,
    CBAction.CLOSE_ALL: 3,
}


def _max_action(a: CBAction, b: CBAction) -> CBAction:
    return a if _ACTION_ORDER[a] >= _ACTION_ORDER[b] else b


@dataclass
class LayerResult:
    layer: str
    action: CBAction
    value: float | None
    threshold: float | None
    reason: str


@dataclass
class CircuitBreakerInputs:
    daily_pnl_pct: float | None = None
    drawdown_pct: float | None = None
    consecutive_losses: int | None = None
    vol_ratio: float | None = None
    cascade_risk: float | None = None
    data_stale_minutes: float | None = None


@dataclass
class CircuitBreakerVerdict:
    action: CBAction
    tripped: list[str] = field(default_factory=list)
    layers: list[LayerResult] = field(default_factory=list)

    @property
    def blocks_new_entries(self) -> bool:
        return _ACTION_ORDER[self.action] >= _ACTION_ORDER[CBAction.BLOCK_NEW]

    @property
    def requires_close_all(self) -> bool:
        return self.action is CBAction.CLOSE_ALL

    @property
    def reduces_size(self) -> bool:
        return self.action is CBAction.REDUCE_SIZE


class CircuitBreaker:
    """Чистый 6-слойный evaluator. Пороги из module-констант, переопределяемы
    в конструкторе (для тестов/тюнинга). evaluate(inputs) → CircuitBreakerVerdict."""

    def __init__(
        self,
        daily_loss_limit: float = CB_DAILY_LOSS_LIMIT_PCT,
        daily_loss_warn: float = CB_DAILY_LOSS_WARN_PCT,
        max_drawdown: float = CB_MAX_DRAWDOWN_PCT,
        drawdown_warn: float = CB_DRAWDOWN_WARN_PCT,
        consec_loss_limit: int = CB_CONSEC_LOSS_LIMIT,
        consec_loss_warn: int = CB_CONSEC_LOSS_WARN,
        vol_spike_ratio: float = CB_VOL_SPIKE_RATIO,
        vol_spike_warn: float = CB_VOL_SPIKE_WARN,
        cascade_critical: float = CB_CASCADE_CRITICAL,
        cascade_warn: float = CB_CASCADE_WARN,
        max_data_stale_min: float = CB_MAX_DATA_STALE_MIN,
    ):
        self.daily_loss_limit = daily_loss_limit
        self.daily_loss_warn = daily_loss_warn
        self.max_drawdown = max_drawdown
        self.drawdown_warn = drawdown_warn
        self.consec_loss_limit = consec_loss_limit
        self.consec_loss_warn = consec_loss_warn
        self.vol_spike_ratio = vol_spike_ratio
        self.vol_spike_warn = vol_spike_warn
        self.cascade_critical = cascade_critical
        self.cascade_warn = cascade_warn
        self.max_data_stale_min = max_data_stale_min

    def evaluate(self, inputs: CircuitBreakerInputs) -> CircuitBreakerVerdict:
        layers = [
            self._daily_pnl(inputs.daily_pnl_pct),
            self._drawdown(inputs.drawdown_pct),
            self._consecutive_loss(inputs.consecutive_losses),
            self._vol_spike(inputs.vol_ratio),
            self._cascade(inputs.cascade_risk),
            self._data_health(inputs.data_stale_minutes),
        ]
        action = CBAction.ALLOW
        for result in layers:
            action = _max_action(action, result.action)
        tripped = [r.layer for r in layers if r.action is not CBAction.ALLOW]
        return CircuitBreakerVerdict(action=action, tripped=tripped, layers=layers)

    def _daily_pnl(self, value):
        if value is None:
            return LayerResult("daily_pnl", CBAction.ALLOW, None, None, "n/a")
        if value <= self.daily_loss_limit:
            return LayerResult(
                "daily_pnl",
                CBAction.BLOCK_NEW,
                value,
                self.daily_loss_limit,
                f"дневной P&L {value:.2f}% ≤ лимит {self.daily_loss_limit}%",
            )
        if value <= self.daily_loss_warn:
            return LayerResult(
                "daily_pnl",
                CBAction.REDUCE_SIZE,
                value,
                self.daily_loss_warn,
                f"дневной P&L {value:.2f}% ≤ warn {self.daily_loss_warn}%",
            )
        return LayerResult("daily_pnl", CBAction.ALLOW, value, None, "ok")

    def _drawdown(self, value):
        if value is None:
            return LayerResult("drawdown", CBAction.ALLOW, None, None, "n/a")
        if value >= self.max_drawdown:
            return LayerResult(
                "drawdown",
                CBAction.CLOSE_ALL,
                value,
                self.max_drawdown,
                f"просадка {value:.2f}% ≥ лимит {self.max_drawdown}%",
            )
        if value >= self.drawdown_warn:
            return LayerResult(
                "drawdown",
                CBAction.REDUCE_SIZE,
                value,
                self.drawdown_warn,
                f"просадка {value:.2f}% ≥ warn {self.drawdown_warn}%",
            )
        return LayerResult("drawdown", CBAction.ALLOW, value, None, "ok")

    def _consecutive_loss(self, value):
        if value is None:
            return LayerResult("consecutive_loss", CBAction.ALLOW, None, None, "n/a")
        if value >= self.consec_loss_limit:
            return LayerResult(
                "consecutive_loss",
                CBAction.BLOCK_NEW,
                value,
                self.consec_loss_limit,
                f"{value} убыточных подряд ≥ лимит {self.consec_loss_limit}",
            )
        if value >= self.consec_loss_warn:
            return LayerResult(
                "consecutive_loss",
                CBAction.REDUCE_SIZE,
                value,
                self.consec_loss_warn,
                f"{value} убыточных подряд ≥ warn {self.consec_loss_warn}",
            )
        return LayerResult("consecutive_loss", CBAction.ALLOW, value, None, "ok")

    def _vol_spike(self, value):
        if value is None:
            return LayerResult("vol_spike", CBAction.ALLOW, None, None, "n/a")
        if value >= self.vol_spike_ratio:
            return LayerResult(
                "vol_spike",
                CBAction.BLOCK_NEW,
                value,
                self.vol_spike_ratio,
                f"скачок волатильности x{value:.2f} ≥ {self.vol_spike_ratio}",
            )
        if value >= self.vol_spike_warn:
            return LayerResult(
                "vol_spike",
                CBAction.REDUCE_SIZE,
                value,
                self.vol_spike_warn,
                f"рост волатильности x{value:.2f} ≥ warn {self.vol_spike_warn}",
            )
        return LayerResult("vol_spike", CBAction.ALLOW, value, None, "ok")

    def _cascade(self, value):
        if value is None:
            return LayerResult("cascade", CBAction.ALLOW, None, None, "n/a")
        if value >= self.cascade_critical:
            return LayerResult(
                "cascade",
                CBAction.CLOSE_ALL,
                value,
                self.cascade_critical,
                f"ликвидационный каскад {value:.2f} ≥ critical {self.cascade_critical}",
            )
        if value >= self.cascade_warn:
            return LayerResult(
                "cascade",
                CBAction.BLOCK_NEW,
                value,
                self.cascade_warn,
                f"риск каскада {value:.2f} ≥ warn {self.cascade_warn}",
            )
        return LayerResult("cascade", CBAction.ALLOW, value, None, "ok")

    def _data_health(self, value):
        if value is None:
            return LayerResult("data_health", CBAction.ALLOW, None, None, "n/a")
        if value >= self.max_data_stale_min:
            return LayerResult(
                "data_health",
                CBAction.BLOCK_NEW,
                value,
                self.max_data_stale_min,
                f"данные устарели {value:.1f}мин ≥ {self.max_data_stale_min}мин",
            )
        return LayerResult("data_health", CBAction.ALLOW, value, None, "ok")
