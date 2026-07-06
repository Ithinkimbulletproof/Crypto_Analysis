"""Separate exit policy (Фаза 4.5).

Отдельная политика ВЫХОДА π(a|s) по бару после входа, поверх Chandelier как
safety-net: RL активно снимает прибыль (81% точность входа, но 60-150% upside
теряется на эвристических выходах). Actions: hold / tighten_trail /
partial_close_25 / partial_close_50 / full_close.

Здесь — **core-scaffold** (обучение PPO ждёт накопления сотен сделок/режим +
стек RL, → 6.0+): (1) `ExitAction`/`ExitState` — интерфейс политики; (2)
`simulate_exit_policy` — ДЕТЕРМИНИРОВАННАЯ среда/симулятор, куда подключается
ЛЮБАЯ policy (эвристика сейчас / обученная PPO позже) с Chandelier safety-net;
(3) `heuristic_exit_policy` — rule-based baseline (работает сразу + бенчмарк для
будущего RL). policy — callable `ExitState → ExitAction`.

Модуль — ЧИСТЫЙ (numeric, без БД/torch). Обучение PPO, сбор сделок, reward-
shaping, врезка в live — отдельно. Активация RL-политики — ENABLE_RL_EXIT.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


EXIT_SAFETY_K = _env_float("EXIT_SAFETY_K", 3.0)
EXIT_TIGHT_K = _env_float("EXIT_TIGHT_K", 1.5)


class ExitAction(str, Enum):
    HOLD = "hold"
    TIGHTEN_TRAIL = "tighten_trail"
    PARTIAL_CLOSE_25 = "partial_close_25"
    PARTIAL_CLOSE_50 = "partial_close_50"
    FULL_CLOSE = "full_close"


@dataclass
class ExitState:
    bar_index: int
    price: float
    entry_price: float
    direction: str
    atr: float
    unrealized_pnl: float
    unrealized_pnl_atr: float
    bars_held: int
    fraction_remaining: float


@dataclass
class ExitResult:
    realized_pnl: float
    bars_held: int
    actions: list = field(default_factory=list)
    stopped_out: bool = False


def _pnl_fraction(direction: str, entry: float, price: float) -> float:
    return (price - entry) / entry if direction == "LONG" else (entry - price) / entry


def simulate_exit_policy(
    prices, entry_price: float, direction: str, atr: float, policy,
    max_bars: int | None = None,
) -> ExitResult:
    """Прогнать exit-политику по барам после входа. Каждый бар: safety-стоп →
    policy → применить действие. Возвращает ExitResult (реализованный PnL —
    доля, взвешенная по частичным закрытиям).

    Chandelier safety-net: стоп на EXIT_SAFETY_K·ATR, TIGHTEN_TRAIL ужимает до
    EXIT_TIGHT_K·ATR (только в плюс). policy — callable ExitState→ExitAction.
    """
    prices = list(prices)
    n = len(prices) if max_bars is None else min(len(prices), max_bars)
    remaining = 1.0
    realized = 0.0
    actions: list = []
    stopped = False
    stop = (entry_price - EXIT_SAFETY_K * atr) if direction == "LONG" else (entry_price + EXIT_SAFETY_K * atr)
    bars_held = 0

    for i in range(n):
        price = prices[i]
        bars_held = i + 1

        if (direction == "LONG" and price <= stop) or (direction == "SHORT" and price >= stop):
            realized += remaining * _pnl_fraction(direction, entry_price, stop)
            remaining = 0.0
            actions.append(ExitAction.FULL_CLOSE)
            stopped = True
            break

        pnl = _pnl_fraction(direction, entry_price, price)
        pnl_atr = (
            ((price - entry_price) if direction == "LONG" else (entry_price - price)) / atr
            if atr > 0 else 0.0
        )
        state = ExitState(i, price, entry_price, direction, atr, pnl, pnl_atr, i, remaining)
        action = policy(state)
        actions.append(action)

        if action == ExitAction.FULL_CLOSE:
            realized += remaining * pnl
            remaining = 0.0
            break
        if action == ExitAction.PARTIAL_CLOSE_50:
            closed = remaining * 0.5
            realized += closed * pnl
            remaining -= closed
        elif action == ExitAction.PARTIAL_CLOSE_25:
            closed = remaining * 0.25
            realized += closed * pnl
            remaining -= closed
        elif action == ExitAction.TIGHTEN_TRAIL:
            cand = (price - EXIT_TIGHT_K * atr) if direction == "LONG" else (price + EXIT_TIGHT_K * atr)
            stop = max(stop, cand) if direction == "LONG" else min(stop, cand)

    if remaining > 1e-12 and n > 0:
        realized += remaining * _pnl_fraction(direction, entry_price, prices[n - 1])

    return ExitResult(realized_pnl=float(realized), bars_held=bars_held, actions=actions, stopped_out=stopped)


def heuristic_exit_policy(state: ExitState) -> ExitAction:
    """Rule-based baseline (работает без обучения; бенчмарк для будущего PPO):
    снимает частичную прибыль на ATR-уровнях, трейлит от +1 ATR."""
    if state.unrealized_pnl_atr >= 3.0 and state.fraction_remaining >= 0.6:
        return ExitAction.PARTIAL_CLOSE_50
    if state.unrealized_pnl_atr >= 1.5 and state.fraction_remaining >= 0.95:
        return ExitAction.PARTIAL_CLOSE_25
    if state.unrealized_pnl_atr >= 1.0:
        return ExitAction.TIGHTEN_TRAIL
    return ExitAction.HOLD
