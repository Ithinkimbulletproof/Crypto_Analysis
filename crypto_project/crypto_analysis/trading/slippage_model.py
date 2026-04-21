"""
Realistic slippage model (Фаза 1.5).

Empirical Talos-style decomposition:

    execution_cost_bps = spread_cost + physical_impact + time_risk

где:

* ``spread_cost``     = SPREAD_COEF * spread_bps
  half-spread, т.к. маркет-ордер пересекает bid/ask: покупатель платит
  ~половину от full bid-ask гэпа над mid, продавец — половину под mid.
* ``physical_impact`` = k_pair * sqrt(order_usd / top5_depth_usd) *
                        ATR_pct * 10_000
  нелинейная зависимость impact от размера (square-root закон,
  Barra/Almgren) плюс чувствительность к волатильности.
* ``time_risk``       = ATR_pct * sqrt(execution_time_s / 86_400) *
                        10_000
  риск "ухода цены" за время исполнения (важно для TWAP).

К финалу применяем session-multiplier (US open — лучшее исполнение,
deadzone 03:00 UTC — худшее).

Модель возвращает `SlippageEstimate` с ``expected_bps``, ``p90_bps`` и
``confidence`` (0..1) — бэктест должен использовать `expected_bps`,
риск-лимиты — `p90_bps`.

Коэффициенты инициализируются из research-паблишейов и могут
перекалибровываться еженедельно из TCA (см. Фазу 5.1):
    python manage.py calibrate_slippage --tca last_7d

Формат калибровочного JSON (при наличии):

```json
{
  "impact_coef_by_pair": {"BTC_USDT": 0.32, "ETH_USDT": 0.41, ...},
  "session_mult":        {"us_open": 0.82, "eu_open": 1.01, ...},
  "spread_coef":         0.5,
  "calibrated_at":       "2026-04-18T10:00:00Z"
}
```

Все методы класса чистые (pure functions), без IO — удобно тестировать.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional


# ──────────────────────────────────────────────────────────────────
# Константы (research defaults; overridable из calibration JSON)
# ──────────────────────────────────────────────────────────────────

SPREAD_COEF_DEFAULT = 0.5                # half-spread

# k-coefficient в physical_impact:
# чем ликвиднее пара — тем меньше impact при той же доле от top-5 depth.
IMPACT_COEF_BY_PAIR_DEFAULT: dict[str, float] = {
    "BTC_USDT": 0.30,
    "ETH_USDT": 0.40,
    "SOL_USDT": 0.80,
    "DEFAULT":  1.20,
}

# session multiplier (UTC time-of-day + weekend):
# лучшее исполнение — US open; dead-zone 02:00-04:00 UTC — худшее.
SESSION_MULT_DEFAULT: dict[str, float] = {
    "us_open":   0.80,
    "eu_open":   1.00,
    "asian":     1.10,
    "weekend":   1.30,
    "deadzone":  1.80,
}

# Fallback-значения, если на входе отсутствуют orderbook / ATR / spread.
# Эквивалентно историческому DEFAULT_SLIPPAGE = 0.0002 = 2 bps.
FALLBACK_SLIPPAGE_BPS = 2.0
FALLBACK_P90_BPS = 5.0

# Разумные границы output'а: отсекаем очевидно нереалистичные оценки
# (неправильные входы, например ATR=0 → impact=0, или ATR=100 → 10 000 bps).
MIN_SLIPPAGE_BPS = 0.25    # 0.25 bps — floor даже для BTC в US open
MAX_SLIPPAGE_BPS = 200.0   # 2% — выше этого что-то пошло сильно не так


# ──────────────────────────────────────────────────────────────────
# Типы
# ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SlippageEstimate:
    """Оценка проскальзывания для одного ордера."""
    expected_bps: float          # среднее проскальзывание (для P&L)
    p90_bps: float               # 90-й перцентиль (для risk-лимитов)
    confidence: float            # 0..1 — доверие к оценке (есть ли все входы)
    spread_component_bps: float
    impact_component_bps: float
    time_risk_component_bps: float
    session_multiplier: float
    session_label: str
    fallback_used: bool

    @property
    def expected_fraction(self) -> float:
        """Slippage в виде доли цены (для умножения `price * (1 ± x)`)."""
        return self.expected_bps / 10_000.0


# ──────────────────────────────────────────────────────────────────
# Helpers (pure)
# ──────────────────────────────────────────────────────────────────

def classify_session(timestamp: datetime) -> str:
    """
    Классификация торговой сессии по UTC времени.

    * weekend  — сб/вс (в крипте ликвидность ниже)
    * deadzone — 02:00..04:00 UTC (Азия ушла, Европа не пришла)
    * us_open  — 13:00..17:00 UTC (NYSE/CME открыты)
    * eu_open  — 07:00..11:00 UTC
    * asian    — всё остальное в будни
    """
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    else:
        timestamp = timestamp.astimezone(timezone.utc)

    if timestamp.weekday() >= 5:
        return "weekend"

    hour = timestamp.hour
    if 2 <= hour < 4:
        return "deadzone"
    if 13 <= hour < 17:
        return "us_open"
    if 7 <= hour < 11:
        return "eu_open"
    return "asian"


def _normalize_pair(symbol: str) -> str:
    """BTC/USDT → BTC_USDT; BTCUSDT → BTC_USDT (эвристика)."""
    if not symbol:
        return "DEFAULT"
    s = symbol.replace("/", "_").replace("-", "_").upper()
    if "_" not in s and s.endswith("USDT"):
        s = s[:-4] + "_USDT"
    return s


# ──────────────────────────────────────────────────────────────────
# Main model
# ──────────────────────────────────────────────────────────────────

class RealisticSlippageModel:
    """
    Empirical slippage model, Talos-style decomposition.

    Использование:

        model = RealisticSlippageModel()
        est = model.estimate(
            symbol="BTC/USDT", side="LONG",
            order_usd=500, atr_pct=0.01,
            ob_depth_top5_usd=250_000, spread_bps=1.2,
            timestamp=datetime.utcnow(),
        )
        new_entry_price = ref_price * (1 + est.expected_fraction)  # LONG buy
    """

    def __init__(
        self,
        *,
        impact_coef_by_pair: Optional[dict[str, float]] = None,
        session_mult: Optional[dict[str, float]] = None,
        spread_coef: float = SPREAD_COEF_DEFAULT,
        calibration_path: Optional[str] = None,
    ):
        self.impact_coef_by_pair = dict(impact_coef_by_pair or IMPACT_COEF_BY_PAIR_DEFAULT)
        self.session_mult = dict(session_mult or SESSION_MULT_DEFAULT)
        self.spread_coef = float(spread_coef)
        self.calibration_loaded_at: Optional[str] = None

        if calibration_path:
            self._load_calibration(calibration_path)

    # ----------------------------------------------------------------
    # Calibration I/O
    # ----------------------------------------------------------------

    def _load_calibration(self, path: str) -> None:
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return

        if "impact_coef_by_pair" in data and isinstance(data["impact_coef_by_pair"], dict):
            self.impact_coef_by_pair.update(
                {k: float(v) for k, v in data["impact_coef_by_pair"].items()}
            )
        if "session_mult" in data and isinstance(data["session_mult"], dict):
            self.session_mult.update(
                {k: float(v) for k, v in data["session_mult"].items()}
            )
        if "spread_coef" in data:
            try:
                self.spread_coef = float(data["spread_coef"])
            except (TypeError, ValueError):
                pass
        self.calibration_loaded_at = data.get("calibrated_at")

    # ----------------------------------------------------------------
    # Internal component math
    # ----------------------------------------------------------------

    def _impact_coef(self, symbol: str) -> float:
        key = _normalize_pair(symbol)
        return float(self.impact_coef_by_pair.get(key,
                                                  self.impact_coef_by_pair.get("DEFAULT",
                                                                                IMPACT_COEF_BY_PAIR_DEFAULT["DEFAULT"])))

    def _session_multiplier(self, session_label: str) -> float:
        return float(self.session_mult.get(session_label,
                                           self.session_mult.get("eu_open", 1.0)))

    def _spread_component_bps(self, spread_bps: Optional[float]) -> float:
        if spread_bps is None or spread_bps < 0 or not math.isfinite(spread_bps):
            return 0.0
        return self.spread_coef * float(spread_bps)

    def _impact_component_bps(
        self,
        symbol: str,
        order_usd: float,
        ob_depth_top5_usd: Optional[float],
        atr_pct: Optional[float],
    ) -> float:
        if (ob_depth_top5_usd is None
                or ob_depth_top5_usd <= 0
                or atr_pct is None
                or atr_pct <= 0
                or order_usd <= 0):
            return 0.0

        k = self._impact_coef(symbol)
        fraction = order_usd / ob_depth_top5_usd
        # square-root impact, atr_pct умножается в сырых единицах ×10 000 → bps
        return k * math.sqrt(fraction) * float(atr_pct) * 10_000.0

    @staticmethod
    def _time_risk_component_bps(atr_pct: Optional[float], execution_time_s: float) -> float:
        if atr_pct is None or atr_pct <= 0 or execution_time_s <= 0:
            return 0.0
        return float(atr_pct) * math.sqrt(execution_time_s / 86_400.0) * 10_000.0

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------

    def estimate(
        self,
        *,
        symbol: str,
        side: str,
        order_usd: float,
        atr_pct: Optional[float],
        ob_depth_top5_usd: Optional[float],
        spread_bps: Optional[float],
        timestamp: datetime,
        execution_time_s: float = 1.0,
    ) -> SlippageEstimate:
        """
        Возвращает `SlippageEstimate`.

        * ``side`` не влияет на величину (для market-ордера это симметрично),
          но сохраняется для логирования в TCA и maker/taker логики в будущем.
        * ``atr_pct`` — волатильность (напр., ATR(14)/close).
        * ``ob_depth_top5_usd`` — USD-глубина top-5 уровней одной стороны.
        * ``spread_bps`` — текущий bid-ask spread в bps (от mid).
        * ``execution_time_s`` — сколько займёт исполнение (market ≈ 1 с, TWAP — минуты).

        При отсутствии ключевых входов (нет depth / нет atr / нет spread) —
        возвращается fallback с `FALLBACK_SLIPPAGE_BPS = 2 bps`
        (равно историческому `DEFAULT_SLIPPAGE = 0.0002`).
        """
        _ = side  # reserved — для maker/taker routing

        session_label = classify_session(timestamp)
        session_mult = self._session_multiplier(session_label)

        spread_bp = self._spread_component_bps(spread_bps)
        impact_bp = self._impact_component_bps(symbol, order_usd, ob_depth_top5_usd, atr_pct)
        time_bp = self._time_risk_component_bps(atr_pct, execution_time_s)

        total_raw_bps = spread_bp + impact_bp + time_bp

        fallback = False
        if total_raw_bps <= 0:
            total_raw_bps = FALLBACK_SLIPPAGE_BPS
            fallback = True
            confidence = 0.25
        else:
            has_spread = spread_bps is not None and spread_bps > 0
            has_depth = ob_depth_top5_usd is not None and ob_depth_top5_usd > 0
            has_vol = atr_pct is not None and atr_pct > 0
            n_inputs = int(has_spread) + int(has_depth) + int(has_vol)
            confidence = 0.33 * n_inputs

        expected = total_raw_bps * session_mult
        # Эмпирика: хвост p90 ≈ ×2.5 от expected (log-normal fit на retail TCA).
        p90 = expected * 2.5 if not fallback else FALLBACK_P90_BPS

        expected = max(MIN_SLIPPAGE_BPS, min(expected, MAX_SLIPPAGE_BPS))
        p90 = max(expected, min(p90, MAX_SLIPPAGE_BPS))

        return SlippageEstimate(
            expected_bps=float(expected),
            p90_bps=float(p90),
            confidence=float(confidence),
            spread_component_bps=float(spread_bp),
            impact_component_bps=float(impact_bp),
            time_risk_component_bps=float(time_bp),
            session_multiplier=float(session_mult),
            session_label=session_label,
            fallback_used=fallback,
        )
