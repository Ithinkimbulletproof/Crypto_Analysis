"""
Адаптивные SL/TP на основе ATR и обучения на истории сделок.

Логика:
1. Базовый уровень: SL = ATR(14) * sl_multiplier, TP = ATR(14) * tp_multiplier
2. Каждые 24ч (или по запросу) множители оптимизируются на последних N сделках
3. Оптимизация: перебор множителей 0.5x-4.0x ATR, максимизация profit_factor
4. Плавное обновление через EMA-сглаживание (не более 20% изменения за шаг)
5. Жёсткие границы безопасности: SL 0.5%-5%, TP 0.3%-8%
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from django.utils import timezone

from crypto_analysis.models import AdaptiveSLTPConfig, TradeRecord
from crypto_analysis.trading.trade_journal import get_trades_for_sltp_optimization
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MULTIPLIERS,
    ADAPTIVE_TP_MULTIPLIERS,
    ADAPTIVE_SL_MIN as SL_MIN,
    ADAPTIVE_SL_MAX as SL_MAX,
    ADAPTIVE_TP_MIN as TP_MIN,
    ADAPTIVE_TP_MAX as TP_MAX,
    TAKER_FEE,
    HORIZONS,
)

logger = logging.getLogger(__name__)

_DEFAULT_SL_PCT = {"weak": 0.02, "strong": 0.05, "very_strong": 0.075}
_DEFAULT_TP_PCT = {"weak": 0.005, "strong": 0.015, "very_strong": 0.025}

DEFAULT_MULTIPLIERS = {
    strength: {
        "sl_mult": ADAPTIVE_SL_MULTIPLIERS[strength],
        "tp_mult": ADAPTIVE_TP_MULTIPLIERS[strength],
        "sl_pct": _DEFAULT_SL_PCT[strength],
        "tp_pct": _DEFAULT_TP_PCT[strength],
    }
    for strength in ("weak", "strong", "very_strong")
}

# Границы множителей ATR
MULT_MIN = 0.5
MULT_MAX = 4.0
MULT_STEP = 0.25

# Скорость адаптации (EMA)
ADAPTATION_RATE = 0.3  # 30% нового значения, 70% старого
MAX_CHANGE_PER_STEP = 0.20  # Максимум 20% изменения за один шаг

# Минимум сделок для оптимизации
MIN_TRADES_FOR_OPTIMIZATION = 15


def get_or_create_config(
    currency: str, horizon: str, signal_strength: str
) -> AdaptiveSLTPConfig:
    """Получить текущую конфигурацию SL/TP или создать с дефолтами."""
    defaults = DEFAULT_MULTIPLIERS.get(signal_strength, DEFAULT_MULTIPLIERS["weak"])

    config, created = AdaptiveSLTPConfig.objects.get_or_create(
        currency=currency,
        horizon=horizon,
        signal_strength=signal_strength,
        defaults={
            "sl_multiplier": defaults["sl_mult"],
            "tp_multiplier": defaults["tp_mult"],
            "sl_percent": defaults["sl_pct"],
            "tp_percent": defaults["tp_pct"],
            "sl_min": SL_MIN,
            "sl_max": SL_MAX,
            "tp_min": TP_MIN,
            "tp_max": TP_MAX,
        },
    )

    if created:
        logger.info(
            f"[ADAPTIVE] Создана конфигурация SL/TP для {currency}/{horizon}/{signal_strength}: "
            f"SL={defaults['sl_pct']*100:.1f}% TP={defaults['tp_pct']*100:.1f}%"
        )
    return config


def compute_adaptive_sl_tp(
    currency: str,
    horizon: str,
    signal_strength: str,
    current_atr: float,
    current_price: float,
) -> dict:
    """
    Рассчитать адаптивные SL/TP для конкретной сделки.

    Возвращает:
        {
            "sl_percent": float,  # В долях (0.02 = 2%)
            "tp_percent": float,
            "sl_price_offset": float,  # Абсолютное отклонение цены
            "tp_price_offset": float,
            "source": "adaptive" | "default",
        }
    """
    config = get_or_create_config(currency, horizon, signal_strength)

    # SL/TP на основе ATR
    sl_from_atr = (current_atr * config.sl_multiplier) / current_price
    tp_from_atr = (current_atr * config.tp_multiplier) / current_price

    # Применяем границы безопасности
    sl_pct = max(config.sl_min, min(config.sl_max, sl_from_atr))
    tp_pct = max(config.tp_min, min(config.tp_max, tp_from_atr))

    # Blend: 70% ATR-based, 30% из конфигурации (для плавности)
    sl_final = 0.7 * sl_pct + 0.3 * config.sl_percent
    tp_final = 0.7 * tp_pct + 0.3 * config.tp_percent

    # Финальное клиппирование
    sl_final = max(config.sl_min, min(config.sl_max, sl_final))
    tp_final = max(config.tp_min, min(config.tp_max, tp_final))

    return {
        "sl_percent": sl_final,
        "tp_percent": tp_final,
        "sl_price_offset": current_price * sl_final,
        "tp_price_offset": current_price * tp_final,
        "source": "adaptive" if config.trades_used > 0 else "default",
    }


def _simulate_sltp_on_trades(
    trades: list,
    sl_multiplier: float,
    tp_multiplier: float,
) -> dict:
    """
    Смоделировать результат, если бы мы использовали заданные множители SL/TP
    для конкретного набора сделок.

    Для каждой сделки пересчитываем SL/TP через ATR и оцениваем результат.
    """
    if not trades:
        return {"profit_factor": 0, "win_rate": 0, "total_pnl": 0, "sharpe": 0}

    simulated_pnls = []

    for trade in trades:
        if trade.atr_at_entry is None or trade.atr_at_entry <= 0:
            continue

        atr = trade.atr_at_entry
        entry = trade.entry_price

        # Новые SL/TP через множители
        sl_offset = atr * sl_multiplier
        tp_offset = atr * tp_multiplier

        # Клиппируем к безопасным границам
        sl_pct = max(SL_MIN, min(SL_MAX, sl_offset / entry))
        tp_pct = max(TP_MIN, min(TP_MAX, tp_offset / entry))

        if trade.exit_price is None:
            continue

        # Фактическое изменение цены
        if trade.direction == "LONG":
            price_change_pct = (trade.exit_price - entry) / entry
        else:
            price_change_pct = (entry - trade.exit_price) / entry

        # Симуляция: что произошло бы с новыми SL/TP?
        # Если фактический убыток был бы ограничен новым SL
        if price_change_pct < 0:
            # Убыточная сделка — SL ограничивает убыток
            simulated_pnl = max(-sl_pct, price_change_pct)
        else:
            # Прибыльная сделка — TP ограничивает прибыль
            simulated_pnl = min(tp_pct, price_change_pct)

        simulated_pnl -= TAKER_FEE * 2  # вход + выход

        simulated_pnls.append(simulated_pnl * 100)  # В процентах

    if not simulated_pnls:
        return {"profit_factor": 0, "win_rate": 0, "total_pnl": 0, "sharpe": 0}

    pnl_arr = np.array(simulated_pnls)
    winners = pnl_arr[pnl_arr > 0]
    losers = pnl_arr[pnl_arr <= 0]

    gross_profit = float(winners.sum()) if len(winners) > 0 else 0
    gross_loss = float(abs(losers.sum())) if len(losers) > 0 else 0

    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (
        float("inf") if gross_profit > 0 else 0
    )
    win_rate = len(winners) / len(pnl_arr) if len(pnl_arr) > 0 else 0
    total_pnl = float(pnl_arr.sum())
    sharpe = float(pnl_arr.mean() / pnl_arr.std()) if pnl_arr.std() > 0 else 0

    return {
        "profit_factor": profit_factor,
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "sharpe": sharpe,
    }


def optimize_sl_tp(
    currency: str,
    horizon: str,
    signal_strength: str,
    min_trades: int = MIN_TRADES_FOR_OPTIMIZATION,
) -> Optional[dict]:
    """
    Оптимизировать SL/TP множители на основе истории сделок.
    
    Перебирает множители от MULT_MIN до MULT_MAX с шагом MULT_STEP.
    Выбирает комбинацию с максимальным profit_factor (при наличии
    достаточного количества сделок).

    Возвращает dict с результатами или None если недостаточно данных.
    """
    trades = get_trades_for_sltp_optimization(
        currency=currency,
        horizon=horizon,
        signal_strength=signal_strength,
        last_n=50,
    )

    if len(trades) < min_trades:
        logger.info(
            f"[ADAPTIVE] Недостаточно сделок для оптимизации {currency}/{horizon}/{signal_strength}: "
            f"{len(trades)}/{min_trades}"
        )
        return None

    config = get_or_create_config(currency, horizon, signal_strength)

    best_result = None
    best_sl_mult = config.sl_multiplier
    best_tp_mult = config.tp_multiplier

    sl_range = np.arange(MULT_MIN, MULT_MAX + MULT_STEP, MULT_STEP)
    tp_range = np.arange(MULT_MIN, MULT_MAX + MULT_STEP, MULT_STEP)

    for sl_m in sl_range:
        for tp_m in tp_range:
            # TP множитель не должен быть больше SL множителя (иначе risk/reward плохой)
            if tp_m > sl_m * 1.5:
                continue

            result = _simulate_sltp_on_trades(trades, sl_m, tp_m)

            if best_result is None or result["profit_factor"] > best_result["profit_factor"]:
                # Дополнительное условие: win_rate не должен быть слишком низким
                if result["win_rate"] >= 0.30:
                    best_result = result
                    best_sl_mult = float(sl_m)
                    best_tp_mult = float(tp_m)

    if best_result is None:
        logger.warning(
            f"[ADAPTIVE] Не найдено оптимальных параметров для {currency}/{horizon}/{signal_strength}"
        )
        return None

    # Плавное обновление через EMA
    old_sl_mult = config.sl_multiplier
    old_tp_mult = config.tp_multiplier

    new_sl_mult = old_sl_mult * (1 - ADAPTATION_RATE) + best_sl_mult * ADAPTATION_RATE
    new_tp_mult = old_tp_mult * (1 - ADAPTATION_RATE) + best_tp_mult * ADAPTATION_RATE

    # Ограничиваем скорость изменения
    max_sl_change = old_sl_mult * MAX_CHANGE_PER_STEP
    max_tp_change = old_tp_mult * MAX_CHANGE_PER_STEP

    new_sl_mult = max(old_sl_mult - max_sl_change, min(old_sl_mult + max_sl_change, new_sl_mult))
    new_tp_mult = max(old_tp_mult - max_tp_change, min(old_tp_mult + max_tp_change, new_tp_mult))

    # Границы множителей
    new_sl_mult = max(MULT_MIN, min(MULT_MAX, new_sl_mult))
    new_tp_mult = max(MULT_MIN, min(MULT_MAX, new_tp_mult))

    # Пересчитываем средний SL/TP в процентах (на основе среднего ATR)
    avg_atr = np.mean([t.atr_at_entry for t in trades if t.atr_at_entry and t.atr_at_entry > 0])
    avg_price = np.mean([t.entry_price for t in trades if t.entry_price > 0])

    if avg_price > 0:
        new_sl_pct = max(SL_MIN, min(SL_MAX, (avg_atr * new_sl_mult) / avg_price))
        new_tp_pct = max(TP_MIN, min(TP_MAX, (avg_atr * new_tp_mult) / avg_price))
    else:
        new_sl_pct = config.sl_percent
        new_tp_pct = config.tp_percent

    # Обновляем конфигурацию
    config.sl_multiplier = new_sl_mult
    config.tp_multiplier = new_tp_mult
    config.sl_percent = new_sl_pct
    config.tp_percent = new_tp_pct
    config.optimization_metric = "profit_factor"
    config.optimization_value = best_result["profit_factor"]
    config.trades_used = len(trades)
    config.save()

    logger.info(
        f"[ADAPTIVE] Обновлены SL/TP для {currency}/{horizon}/{signal_strength}: "
        f"SL mult {old_sl_mult:.2f} -> {new_sl_mult:.2f} ({new_sl_pct*100:.2f}%) | "
        f"TP mult {old_tp_mult:.2f} -> {new_tp_mult:.2f} ({new_tp_pct*100:.2f}%) | "
        f"PF={best_result['profit_factor']:.2f} WR={best_result['win_rate']:.1%}"
    )

    return {
        "currency": currency,
        "horizon": horizon,
        "signal_strength": signal_strength,
        "sl_multiplier": new_sl_mult,
        "tp_multiplier": new_tp_mult,
        "sl_percent": new_sl_pct,
        "tp_percent": new_tp_pct,
        "profit_factor": best_result["profit_factor"],
        "win_rate": best_result["win_rate"],
        "trades_used": len(trades),
        "old_sl_mult": old_sl_mult,
        "old_tp_mult": old_tp_mult,
    }


def optimize_all(currency: str) -> list[dict]:
    """Запустить оптимизацию SL/TP для всех комбинаций горизонт × сила сигнала."""
    results = []
    for horizon in HORIZONS:
        for strength in ("weak", "strong", "very_strong"):
            result = optimize_sl_tp(currency, horizon, strength)
            if result:
                results.append(result)
    return results
