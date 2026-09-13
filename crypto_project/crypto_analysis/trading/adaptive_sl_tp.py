"""
SL/TP от ATR с жёсткими границами безопасности.

Логика:
1. SL = ATR(14) × sl_multiplier, TP = ATR(14) × tp_multiplier (как в бэктесте)
2. Результат зажимается в границы: SL 0.5%-5%, TP 0.3%-8% (strategy_config)
3. Множители и границы хранятся в AdaptiveSLTPConfig — по паре, горизонту и
   силе сигнала; при первом обращении строка создаётся с дефолтами из
   strategy_config.

Историческая справка: здесь же жил перебор множителей 0.5-4.0 ATR по истории
сделок (optimize_sl_tp / optimize_all / _simulate_sltp_on_trades). Он не
вызывался ни из одной команды, а его модель контрфактического исхода была
неверной: гипотетические SL/TP оценивались по ФАКТИЧЕСКОЙ цене выхода уже
закрытой сделки (max(-sl, change) / min(tp, change)), то есть траектория цены
между входом и выходом игнорировалась. Такая оценка систематически занижает
выигрыш широких стопов и завышает выигрыш узких, поэтому полученный из неё
profit_factor нельзя использовать для выбора множителей. Код удалён; если
адаптация понадобится — её нужно делать симуляцией по барам (OHLC от
entry_time до горизонта), как это уже умеет backtest.
"""

import logging

from crypto_analysis.models import AdaptiveSLTPConfig
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MAX as SL_MAX,
)
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MIN as SL_MIN,
)
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MULTIPLIERS,
    ADAPTIVE_TP_MULTIPLIERS,
)
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_TP_MAX as TP_MAX,
)
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_TP_MIN as TP_MIN,
)

logger = logging.getLogger(__name__)

# Ориентировочные проценты SL/TP, которые пишутся в новую строку конфигурации
# (сами SL/TP считаются от ATR и клампятся; эти значения — только для отчётов).
# Зажаты в те же границы безопасности: раньше very_strong=7.5% превышал
# ADAPTIVE_SL_MAX=5%, и в БД с логом жил SL, который система никогда не выставит.
_RAW_DEFAULT_SL_PCT = {"weak": 0.02, "strong": 0.05, "very_strong": 0.075}
_RAW_DEFAULT_TP_PCT = {"weak": 0.005, "strong": 0.015, "very_strong": 0.025}

SIGNAL_STRENGTHS = ("weak", "strong", "very_strong")

DEFAULT_MULTIPLIERS = {
    strength: {
        "sl_mult": ADAPTIVE_SL_MULTIPLIERS[strength],
        "tp_mult": ADAPTIVE_TP_MULTIPLIERS[strength],
        "sl_pct": min(SL_MAX, max(SL_MIN, _RAW_DEFAULT_SL_PCT[strength])),
        "tp_pct": min(TP_MAX, max(TP_MIN, _RAW_DEFAULT_TP_PCT[strength])),
    }
    for strength in SIGNAL_STRENGTHS
}


def get_or_create_config(currency: str, horizon: str, signal_strength: str) -> AdaptiveSLTPConfig:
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
            f"SL={defaults['sl_pct'] * 100:.1f}% TP={defaults['tp_pct'] * 100:.1f}%"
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
    Рассчитать SL/TP для конкретной сделки: ATR × множитель, зажатый в границы.

    Возвращает:
        {
            "sl_percent": float,  # В долях (0.02 = 2%)
            "tp_percent": float,
            "sl_price_offset": float,  # Абсолютное отклонение цены
            "tp_price_offset": float,
        }
    """
    config = get_or_create_config(currency, horizon, signal_strength)

    # SL/TP на основе ATR (идентично логике бэктеста)
    sl_from_atr = (current_atr * config.sl_multiplier) / current_price
    tp_from_atr = (current_atr * config.tp_multiplier) / current_price

    sl_final = max(config.sl_min, min(config.sl_max, sl_from_atr))
    tp_final = max(config.tp_min, min(config.tp_max, tp_from_atr))

    return {
        "sl_percent": sl_final,
        "tp_percent": tp_final,
        "sl_price_offset": current_price * sl_final,
        "tp_price_offset": current_price * tp_final,
    }
