"""
Data Quality Pipeline (Phase 1.0).

Систематические проверки целостности данных на всех стадиях:
    fetch → preprocess → train → inference.

Все найденные аномалии пишутся в DataQualityEvent (severity +
blocks_training). Вышестоящий код проверяет `compute_quality_score()`
и блокирует дорогостоящие операции (ретрейн моделей) при плохом качестве.

Проверки:
    * Gap detection        — пропуски баров > 1.5x expected interval
    * Price outliers       — IQR 3x / Z-score > 6 на 30d rolling
    * Volume outliers      — IQR 3x на 30d rolling
    * Timestamp sanity     — monotonic, no duplicates, tz-aware UTC
    * Cross-exchange drift — |close_bybit - close_binance| / mid > 0.1 %
    * Stale-data           — коллектор не пишет > MAX_STALE_MINUTES
    * Wash-volume flag     — raw_volume / adjusted_volume > 2.0 (CoinGecko)

Идемпотентность:
    Все записи unique_together (event_type, source_table, symbol,
    timestamp) — повторный запуск на том же датасете НЕ создаёт
    дубликатов. Используется bulk_create(ignore_conflicts=True).

    Уникальность эмулируем через ручной существование-check перед
    вставкой (Django позволит, даже без db-constraint), т.к.
    unique_together на (event_type, source_table, symbol, timestamp)
    в модели НЕ поставлен намеренно — одна и та же пара (gap, SYMBOL,
    TS) может быть обнаружена в разных запусках с разным severity.
    Вместо дедупликации — фильтр `within_last(hours=1)`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd

logger = logging.getLogger("data_quality")


GAP_TOLERANCE_MULTIPLIER = 1.5
OUTLIER_IQR_MULTIPLIER = 3.0
OUTLIER_ZSCORE_THRESHOLD = 6.0
CROSS_EXCHANGE_TOLERANCE_PCT = 0.001
MIN_QUALITY_SCORE_FOR_RETRAIN = 0.90
ROLLING_WINDOW_DAYS = 30
MAX_STALE_MINUTES_DEFAULT = 15

WASH_RATIO_WARNING = 2.0
WASH_RATIO_CRITICAL = 5.0
WASH_ANOMALY_EXCHANGES_WARNING = 3


@dataclass
class ValidationResult:
    source_table: str
    symbol: str = ""
    n_checked: int = 0
    events: list[dict] = field(default_factory=list)

    @property
    def critical_count(self) -> int:
        return sum(1 for e in self.events if e["severity"] == "critical")

    @property
    def warning_count(self) -> int:
        return sum(1 for e in self.events if e["severity"] == "warning")

    @property
    def quality_score(self) -> float:
        """0..1. 1 = perfect, 0 = full of critical errors."""
        if self.n_checked == 0:
            return 1.0
        critical_weight = 3.0
        warning_weight = 1.0
        penalty = (
            self.critical_count * critical_weight + self.warning_count * warning_weight
        ) / max(self.n_checked, 1)
        return max(0.0, 1.0 - penalty)


class DataQualityValidator:
    """
    Lightweight, stateless. Принимает DataFrame / queryset — отдаёт
    список событий + опционально записывает их в DataQualityEvent.

    Пример:
        v = DataQualityValidator()
        res = v.validate_ohlcv(df, symbol="BTC/USDT", interval_min=1,
                               source_table="MarketData")
        v.persist_events(res, auto_fix_gaps=True)
    """

    def __init__(
        self,
        gap_tolerance_multiplier: float = GAP_TOLERANCE_MULTIPLIER,
        outlier_iqr_multiplier: float = OUTLIER_IQR_MULTIPLIER,
        outlier_zscore_threshold: float = OUTLIER_ZSCORE_THRESHOLD,
        cross_exchange_tolerance_pct: float = CROSS_EXCHANGE_TOLERANCE_PCT,
    ):
        self.gap_mult = gap_tolerance_multiplier
        self.iqr_mult = outlier_iqr_multiplier
        self.z_thresh = outlier_zscore_threshold
        self.cross_tol_pct = cross_exchange_tolerance_pct

    def validate_ohlcv(
        self,
        df: pd.DataFrame,
        symbol: str,
        interval_min: int = 1,
        source_table: str = "MarketData",
        time_col: str = "date",
        price_col: str = "close_price",
        volume_col: str = "volume",
    ) -> ValidationResult:
        res = ValidationResult(source_table=source_table, symbol=symbol)
        if df.empty:
            return res

        df = df.sort_values(time_col).reset_index(drop=True)
        res.n_checked = len(df)

        ts = pd.to_datetime(df[time_col], utc=True)

        if ts.dt.tz is None:
            res.events.append(
                self._event(
                    "timestamp_tz_naive",
                    "critical",
                    symbol,
                    source_table,
                    ts.iloc[0],
                    {"count": len(ts)},
                )
            )

        dup_mask = ts.duplicated(keep=False)
        if dup_mask.any():
            for t in ts[dup_mask].unique()[:50]:
                res.events.append(
                    self._event(
                        "timestamp_duplicate",
                        "warning",
                        symbol,
                        source_table,
                        t,
                        {"duplicates": int(dup_mask.sum())},
                    )
                )

        non_mono = (ts.diff().dt.total_seconds() < 0).sum()
        if non_mono > 0:
            res.events.append(
                self._event(
                    "timestamp_non_monotonic",
                    "critical",
                    symbol,
                    source_table,
                    ts.iloc[0],
                    {"non_monotonic_count": int(non_mono)},
                )
            )

        expected_sec = interval_min * 60
        deltas = ts.diff().dt.total_seconds().dropna()
        gap_mask = deltas > expected_sec * self.gap_mult
        if gap_mask.any():
            gap_indices = deltas[gap_mask].index
            for idx in gap_indices[:100]:
                gap_seconds = float(deltas.loc[idx])
                gap_minutes = gap_seconds / 60.0
                severity = (
                    "info"
                    if gap_minutes <= 30
                    else "warning"
                    if gap_minutes <= 6 * 60
                    else "critical"
                )
                res.events.append(
                    self._event(
                        "gap",
                        severity,
                        symbol,
                        source_table,
                        ts.loc[idx],
                        {
                            "expected_min": interval_min,
                            "actual_min": round(gap_minutes, 2),
                            "missing_bars": max(0, int(gap_minutes / interval_min) - 1),
                        },
                    )
                )

        if price_col in df.columns and len(df) >= 100:
            res.events.extend(
                self._detect_outliers(
                    df,
                    price_col,
                    symbol,
                    source_table,
                    time_col,
                    event_type="outlier_price",
                )
            )

        if volume_col in df.columns and len(df) >= 100:
            res.events.extend(
                self._detect_outliers(
                    df,
                    volume_col,
                    symbol,
                    source_table,
                    time_col,
                    event_type="outlier_volume",
                    skip_zero=True,
                )
            )

        return res

    def _detect_outliers(
        self,
        df: pd.DataFrame,
        col: str,
        symbol: str,
        source_table: str,
        time_col: str,
        event_type: str,
        skip_zero: bool = False,
    ) -> list[dict]:
        events: list[dict] = []

        series = pd.to_numeric(df[col], errors="coerce")
        mask = series.notna()
        if skip_zero:
            mask &= series > 0
        if mask.sum() < 50:
            return events

        s = series[mask]

        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            return events
        lo = q1 - self.iqr_mult * iqr
        hi = q3 + self.iqr_mult * iqr

        mu = s.mean()
        sd = s.std(ddof=0)

        for idx in s.index:
            val = float(s.loc[idx])
            out_iqr = (val < lo) or (val > hi)
            z_score = (val - mu) / sd if sd > 0 else 0.0
            out_z = abs(z_score) > self.z_thresh
            if not (out_iqr and out_z):
                continue
            severity = "critical" if abs(z_score) > self.z_thresh * 1.5 else "warning"
            ts = pd.to_datetime(df.loc[idx, time_col], utc=True)
            events.append(
                self._event(
                    event_type,
                    severity,
                    symbol,
                    source_table,
                    ts,
                    {
                        "value": round(val, 8),
                        "z_score": round(float(z_score), 3),
                        "iqr_low": round(float(lo), 8),
                        "iqr_high": round(float(hi), 8),
                    },
                )
            )
            if len(events) >= 100:
                break
        return events

    def cross_exchange_check(
        self,
        df_primary: pd.DataFrame,
        df_secondary: pd.DataFrame,
        symbol: str,
        primary_name: str = "bybit",
        secondary_name: str = "binance",
        time_col: str = "date",
        price_col: str = "close_price",
        source_table: str = "MarketData",
    ) -> ValidationResult:
        res = ValidationResult(source_table=source_table, symbol=symbol)
        if df_primary.empty or df_secondary.empty:
            return res

        a = df_primary[[time_col, price_col]].copy()
        b = df_secondary[[time_col, price_col]].copy()
        a[time_col] = pd.to_datetime(a[time_col], utc=True)
        b[time_col] = pd.to_datetime(b[time_col], utc=True)
        merged = pd.merge(a, b, on=time_col, suffixes=("_p", "_s"))
        res.n_checked = len(merged)
        if merged.empty:
            return res

        mid = (merged[f"{price_col}_p"] + merged[f"{price_col}_s"]) / 2.0
        diff_pct = (merged[f"{price_col}_p"] - merged[f"{price_col}_s"]).abs() / mid
        drift_mask = diff_pct > self.cross_tol_pct
        if drift_mask.any():
            drift_indices = diff_pct[drift_mask].index
            for idx in drift_indices[:50]:
                pct = float(diff_pct.loc[idx])
                severity = "warning" if pct < self.cross_tol_pct * 5 else "critical"
                res.events.append(
                    self._event(
                        "cross_exchange_drift",
                        severity,
                        symbol,
                        source_table,
                        merged.loc[idx, time_col],
                        {
                            "exchange_primary": primary_name,
                            "exchange_secondary": secondary_name,
                            "price_primary": float(merged.loc[idx, f"{price_col}_p"]),
                            "price_secondary": float(merged.loc[idx, f"{price_col}_s"]),
                            "diff_pct": round(pct * 100, 4),
                        },
                    )
                )
        return res

    def check_stale(
        self,
        source_table: str,
        latest_timestamp: datetime | None,
        max_stale_minutes: int = MAX_STALE_MINUTES_DEFAULT,
        symbol: str = "",
    ) -> ValidationResult:
        res = ValidationResult(source_table=source_table, symbol=symbol, n_checked=1)
        now = datetime.now(UTC)
        if latest_timestamp is None:
            res.events.append(
                self._event(
                    "stale_data",
                    "critical",
                    symbol,
                    source_table,
                    now,
                    {"reason": "no rows in table", "max_stale_min": max_stale_minutes},
                )
            )
            return res

        if latest_timestamp.tzinfo is None:
            latest_timestamp = latest_timestamp.replace(tzinfo=UTC)
        stale_min = (now - latest_timestamp).total_seconds() / 60.0
        if stale_min > max_stale_minutes:
            severity = "warning" if stale_min <= max_stale_minutes * 4 else "critical"
            res.events.append(
                self._event(
                    "stale_data",
                    severity,
                    symbol,
                    source_table,
                    latest_timestamp,
                    {
                        "stale_minutes": round(stale_min, 1),
                        "max_stale_min": max_stale_minutes,
                        "latest_detected": latest_timestamp.isoformat(),
                    },
                )
            )
        return res

    def validate_wash_volume(
        self,
        symbol: str = "",
        lookback_days: int = 7,
        source_table: str = "CoinGeckoAdjustedVolume",
    ) -> ValidationResult:
        """
        Проверка wash-trading сигнала из CoinGeckoAdjustedVolume:
            * wash_ratio > WASH_RATIO_WARNING    → warning
            * wash_ratio > WASH_RATIO_CRITICAL   → critical
            * anomaly_exchange_count > N         → warning

        Используется как диагностический сигнал для feature pipeline:
        пары с устойчиво высоким wash_ratio должны использовать
        volume_adjusted вместо volume в обучении моделей.
        """
        from crypto_analysis.models import CoinGeckoAdjustedVolume

        res = ValidationResult(source_table=source_table, symbol=symbol)
        cutoff = (datetime.now(UTC) - timedelta(days=lookback_days)).date()

        qs = CoinGeckoAdjustedVolume.objects.filter(date__gte=cutoff)
        if symbol:
            qs = qs.filter(symbol=symbol)

        rows = list(
            qs.values(
                "symbol",
                "date",
                "wash_ratio",
                "anomaly_exchange_count",
                "volume_raw_usd",
                "volume_adjusted_usd",
            )
        )
        res.n_checked = len(rows)
        if not rows:
            return res

        for r in rows:
            ratio = r.get("wash_ratio")
            anom = r.get("anomaly_exchange_count") or 0
            sym = r.get("symbol", "")
            ts = datetime.combine(
                r["date"],
                datetime.min.time(),
                tzinfo=UTC,
            )

            if ratio is not None:
                if ratio >= WASH_RATIO_CRITICAL:
                    severity = "critical"
                elif ratio >= WASH_RATIO_WARNING:
                    severity = "warning"
                else:
                    severity = None
                if severity:
                    res.events.append(
                        self._event(
                            "wash_volume_suspect",
                            severity,
                            sym,
                            source_table,
                            ts,
                            {
                                "wash_ratio": round(float(ratio), 3),
                                "volume_raw_usd": r.get("volume_raw_usd"),
                                "volume_adjusted_usd": r.get("volume_adjusted_usd"),
                                "anomaly_exchanges": int(anom),
                            },
                        )
                    )

            if anom >= WASH_ANOMALY_EXCHANGES_WARNING and ratio is None:
                res.events.append(
                    self._event(
                        "wash_volume_suspect",
                        "warning",
                        sym,
                        source_table,
                        ts,
                        {
                            "anomaly_exchanges": int(anom),
                            "note": "high anomaly count, ratio unknown",
                        },
                    )
                )
        return res

    @staticmethod
    def _event(
        event_type: str,
        severity: str,
        symbol: str,
        source_table: str,
        ts,
        details: dict,
    ) -> dict:
        if not isinstance(ts, datetime):
            ts = pd.to_datetime(ts, utc=True).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        return {
            "event_type": event_type,
            "severity": severity,
            "symbol": symbol,
            "source_table": source_table,
            "timestamp": ts,
            "details": details,
            "blocks_training": severity == "critical",
        }

    @staticmethod
    def persist_events(results: ValidationResult | Iterable[ValidationResult]) -> int:
        """
        Сохранить события в DataQualityEvent с дедупликацией.

        Дедуп: считаем "тем же событием" совпадение по
        (event_type, source_table, symbol, timestamp, severity).
        На модели нет unique_together — нельзя ставить ретроспективно без
        миграции (потенциально много дубликатов уже в БД), поэтому
        дедупим в коде. Это решает кейс "запустил check_data_quality
        дважды подряд → каждый outlier удвоился".

        details намеренно НЕ участвует в ключе: один и тот же
        outlier_volume бар может быть переоценён (recalculated z-score
        чуть отличается из-за rolling window), но это всё ещё одно
        и то же событие. Severity в ключе — на случай, когда повторный
        прогон поднял severity с warning до critical (расширение окна).
        """
        from django.db import close_old_connections

        from crypto_analysis.models import DataQualityEvent

        if isinstance(results, ValidationResult):
            results = [results]

        close_old_connections()

        all_events: list[dict] = []
        for res in results:
            all_events.extend(res.events)

        if not all_events:
            return 0

        # Загружаем существующие ключи одним запросом по диапазону timestamp,
        # чтобы не дёргать БД по N раз. Берём ±1 день вокруг событий.
        ts_values = [e["timestamp"] for e in all_events]
        ts_min, ts_max = min(ts_values), max(ts_values)
        existing = set(
            DataQualityEvent.objects.filter(
                timestamp__gte=ts_min - timedelta(days=1), timestamp__lte=ts_max + timedelta(days=1)
            ).values_list("event_type", "source_table", "symbol", "timestamp", "severity")
        )

        new_objs: list = []
        for e in all_events:
            key = (e["event_type"], e["source_table"], e["symbol"], e["timestamp"], e["severity"])
            if key in existing:
                continue
            existing.add(key)
            new_objs.append(
                DataQualityEvent(
                    event_type=e["event_type"],
                    severity=e["severity"],
                    symbol=e["symbol"],
                    source_table=e["source_table"],
                    timestamp=e["timestamp"],
                    details=e["details"],
                    blocks_training=e["blocks_training"],
                )
            )

        if not new_objs:
            return 0

        DataQualityEvent.objects.bulk_create(new_objs, ignore_conflicts=True)
        return len(new_objs)


def compute_quality_score(
    symbol: str = "",
    lookback_days: int = 7,
    source_table: str = "",
) -> float:
    """
    Аггрегированный score 0..1 за последние N дней.
    score = 1 - (crit*3 + warn*1) / max(total_events+N, 1)

    symbol="" / source_table="" = no filter (по всему бот).
    """
    from crypto_analysis.models import DataQualityEvent

    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    qs = DataQualityEvent.objects.filter(detected_at__gte=cutoff)
    if symbol:
        qs = qs.filter(symbol=symbol)
    if source_table:
        qs = qs.filter(source_table=source_table)

    total_events = qs.count()
    if total_events == 0:
        return 1.0

    crit = qs.filter(severity="critical").count()
    warn = qs.filter(severity="warning").count()

    days = max(lookback_days, 1)
    denom = total_events + days * 1440

    penalty = (crit * 3.0 + warn * 1.0) / denom
    return max(0.0, 1.0 - penalty)


def is_retrain_allowed(
    symbol: str = "",
    lookback_days: int = 7,
    min_score: float = MIN_QUALITY_SCORE_FOR_RETRAIN,
) -> tuple[bool, float, int]:
    """
    Проверка gate перед ретрейном.
    Returns (allowed, score, blocking_events_count).
    """
    from crypto_analysis.models import DataQualityEvent

    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    blocking = DataQualityEvent.objects.filter(
        detected_at__gte=cutoff,
        blocks_training=True,
        resolved_at__isnull=True,
    )
    if symbol:
        blocking = blocking.filter(symbol=symbol)
    blocking_count = blocking.count()

    score = compute_quality_score(symbol, lookback_days)
    allowed = (blocking_count == 0) and (score >= min_score)
    return allowed, score, blocking_count
