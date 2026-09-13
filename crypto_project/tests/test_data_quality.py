"""
Data Quality Pipeline.

Покрываем:

* `ValidationResult.quality_score` — чистая математика пенальти.
* `DataQualityValidator.validate_ohlcv` — gap, duplicate, non-monotonic,
  tz-naive, price/volume outliers.
* `DataQualityValidator.cross_exchange_check` — drift между биржами.
* `DataQualityValidator.check_stale` — свежие / устаревшие / пустые источники.
* `compute_quality_score` и `is_retrain_allowed` — агрегация событий
  из БД (`DataQualityEvent`) и gate перед ретрейном.

Тесты pure-logic идут без Django-БД; БД-зависимые помечены
`@pytest.mark.django_db` и используют SQLite in-memory из `settings_test`.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.preprocess.data_quality import (
    CROSS_EXCHANGE_TOLERANCE_PCT,
    MIN_QUALITY_SCORE_FOR_RETRAIN,
    DataQualityValidator,
    ValidationResult,
    compute_quality_score,
    is_retrain_allowed,
)

UTC = UTC


def _make_ohlcv(
    n: int = 200,
    start: datetime | None = None,
    interval_min: int = 1,
    base_price: float = 100.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Чистая синтетическая OHLCV-серия без аномалий."""
    rng = np.random.default_rng(seed)
    start = start or datetime(2026, 1, 1, tzinfo=UTC)
    ts = [start + timedelta(minutes=interval_min * i) for i in range(n)]
    noise = rng.normal(0, 0.1, n)
    prices = base_price + np.cumsum(noise)
    return pd.DataFrame(
        {
            "date": ts,
            "close_price": prices,
            "volume": rng.uniform(10, 20, n),
        }
    )


class TestValidationResultScore:
    """quality_score = 1 - (crit*3 + warn*1) / n_checked."""

    def test_empty_is_perfect(self):
        r = ValidationResult(source_table="X", n_checked=0)
        assert r.quality_score == 1.0

    def test_no_events_is_perfect(self):
        r = ValidationResult(source_table="X", n_checked=1000)
        assert r.quality_score == 1.0

    def test_critical_weighs_3x_warning(self):
        r_warn = ValidationResult(
            source_table="X",
            n_checked=1000,
            events=[{"severity": "warning"}] * 3,
        )
        r_crit = ValidationResult(
            source_table="X",
            n_checked=1000,
            events=[{"severity": "critical"}],
        )
        assert r_warn.quality_score == pytest.approx(1 - 3 / 1000)
        assert r_crit.quality_score == pytest.approx(1 - 3 / 1000)

    def test_score_clamped_to_zero(self):
        r = ValidationResult(
            source_table="X",
            n_checked=10,
            events=[{"severity": "critical"}] * 100,
        )
        assert r.quality_score == 0.0


class TestValidatorGapDetection:
    def test_no_gaps_in_clean_series(self):
        df = _make_ohlcv(n=200, interval_min=1)
        v = DataQualityValidator()
        res = v.validate_ohlcv(df, symbol="BTC/USDT", interval_min=1)
        gap_events = [e for e in res.events if e["event_type"] == "gap"]
        assert gap_events == []

    def test_detects_gap_above_tolerance(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        ts = (
            [start + timedelta(minutes=i) for i in range(100)]
            + [start + timedelta(minutes=100 + 10)]
            + [start + timedelta(minutes=100 + 10 + i) for i in range(1, 100)]
        )
        df = pd.DataFrame(
            {
                "date": ts,
                "close_price": np.linspace(100, 110, len(ts)),
                "volume": np.ones(len(ts)) * 15,
            }
        )
        res = DataQualityValidator().validate_ohlcv(
            df,
            symbol="BTC/USDT",
            interval_min=1,
        )
        gap_events = [e for e in res.events if e["event_type"] == "gap"]
        assert len(gap_events) >= 1
        assert gap_events[0]["details"]["actual_min"] >= 1.5

    def test_gap_severity_escalates_with_size(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        ts = (
            [start + timedelta(minutes=i) for i in range(50)]
            + [start + timedelta(minutes=50 + 7 * 60)]
            + [start + timedelta(minutes=50 + 7 * 60 + i) for i in range(1, 50)]
        )
        df = pd.DataFrame(
            {
                "date": ts,
                "close_price": np.ones(len(ts)) * 100,
                "volume": np.ones(len(ts)) * 15,
            }
        )
        res = DataQualityValidator().validate_ohlcv(
            df,
            symbol="BTC/USDT",
            interval_min=1,
        )
        crit_gaps = [
            e for e in res.events if e["event_type"] == "gap" and e["severity"] == "critical"
        ]
        assert len(crit_gaps) >= 1


class TestValidatorTimestampSanity:
    def test_duplicate_timestamps_flagged(self):
        df = _make_ohlcv(n=100)
        df.loc[50, "date"] = df.loc[49, "date"]
        res = DataQualityValidator().validate_ohlcv(df, symbol="BTC/USDT")
        dup_events = [e for e in res.events if e["event_type"] == "timestamp_duplicate"]
        assert len(dup_events) >= 1

    def test_tz_aware_df_does_not_raise_naive_flag(self):
        df = _make_ohlcv(n=100)
        res = DataQualityValidator().validate_ohlcv(df, symbol="BTC/USDT")
        naive = [e for e in res.events if e["event_type"] == "timestamp_tz_naive"]
        assert naive == []


class TestValidatorOutliers:
    def test_single_price_spike_flagged(self):
        df = _make_ohlcv(n=300, base_price=100.0)
        df.loc[150, "close_price"] = 10_000.0
        res = DataQualityValidator().validate_ohlcv(
            df,
            symbol="BTC/USDT",
            interval_min=1,
        )
        price_outliers = [e for e in res.events if e["event_type"] == "outlier_price"]
        assert len(price_outliers) >= 1
        spike = price_outliers[0]
        assert abs(spike["details"]["z_score"]) > 6.0

    def test_single_volume_spike_flagged(self):
        df = _make_ohlcv(n=300)
        df.loc[200, "volume"] = 1_000_000.0
        res = DataQualityValidator().validate_ohlcv(
            df,
            symbol="BTC/USDT",
            interval_min=1,
        )
        vol_outliers = [e for e in res.events if e["event_type"] == "outlier_volume"]
        assert len(vol_outliers) >= 1

    def test_constant_series_no_outliers(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        df = pd.DataFrame(
            {
                "date": [start + timedelta(minutes=i) for i in range(200)],
                "close_price": [100.0] * 200,
                "volume": [15.0] * 200,
            }
        )
        res = DataQualityValidator().validate_ohlcv(df, symbol="BTC/USDT")
        outliers = [e for e in res.events if e["event_type"] in ("outlier_price", "outlier_volume")]
        assert outliers == []


class TestCrossExchangeCheck:
    def test_identical_prices_no_drift(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        ts = [start + timedelta(minutes=i) for i in range(100)]
        df = pd.DataFrame({"date": ts, "close_price": np.linspace(100, 110, 100)})
        res = DataQualityValidator().cross_exchange_check(
            df,
            df.copy(),
            symbol="BTC/USDT",
        )
        assert [e for e in res.events if e["event_type"] == "cross_exchange_drift"] == []

    def test_large_drift_flagged_as_critical(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        ts = [start + timedelta(minutes=i) for i in range(50)]
        primary = pd.DataFrame({"date": ts, "close_price": [100.0] * 50})
        secondary = pd.DataFrame({"date": ts, "close_price": [150.0] * 50})
        res = DataQualityValidator().cross_exchange_check(
            primary,
            secondary,
            symbol="BTC/USDT",
        )
        drift = [e for e in res.events if e["event_type"] == "cross_exchange_drift"]
        assert len(drift) >= 1
        assert drift[0]["severity"] == "critical"

    def test_tiny_drift_below_tolerance_ignored(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        ts = [start + timedelta(minutes=i) for i in range(100)]
        primary = pd.DataFrame({"date": ts, "close_price": [100.0] * 100})
        secondary = pd.DataFrame(
            {"date": ts, "close_price": [100.0 * (1 + CROSS_EXCHANGE_TOLERANCE_PCT * 0.5)] * 100}
        )
        res = DataQualityValidator().cross_exchange_check(
            primary,
            secondary,
            symbol="BTC/USDT",
        )
        assert [e for e in res.events if e["event_type"] == "cross_exchange_drift"] == []


class TestCheckStale:
    def test_no_data_is_critical(self):
        res = DataQualityValidator().check_stale(
            source_table="MarketData",
            latest_timestamp=None,
        )
        assert len(res.events) == 1
        assert res.events[0]["severity"] == "critical"
        assert res.events[0]["details"]["reason"] == "no rows in table"

    def test_fresh_latest_no_events(self):
        res = DataQualityValidator().check_stale(
            source_table="MarketData",
            latest_timestamp=datetime.now(UTC) - timedelta(minutes=2),
            max_stale_minutes=15,
        )
        assert res.events == []

    def test_slightly_stale_is_warning(self):
        res = DataQualityValidator().check_stale(
            source_table="MarketData",
            latest_timestamp=datetime.now(UTC) - timedelta(minutes=30),
            max_stale_minutes=15,
        )
        assert len(res.events) == 1
        assert res.events[0]["severity"] == "warning"

    def test_very_stale_is_critical(self):
        res = DataQualityValidator().check_stale(
            source_table="MarketData",
            latest_timestamp=datetime.now(UTC) - timedelta(hours=12),
            max_stale_minutes=15,
        )
        assert res.events[0]["severity"] == "critical"


@pytest.mark.django_db
class TestComputeQualityScoreDB:
    """Интеграция с DataQualityEvent таблицей."""

    def _make_event(self, **kw):
        from crypto_analysis.models import DataQualityEvent

        base = {
            "event_type": "gap",
            "severity": "warning",
            "symbol": "BTC/USDT",
            "source_table": "MarketData",
            "timestamp": datetime.now(UTC),
            "details": {},
            "blocks_training": False,
        }
        base.update(kw)
        return DataQualityEvent.objects.create(**base)

    def test_empty_table_is_perfect(self):
        assert compute_quality_score(lookback_days=7) == 1.0

    def test_score_penalizes_critical(self):
        for _ in range(5):
            self._make_event(severity="critical", blocks_training=True)
        score = compute_quality_score(symbol="BTC/USDT", lookback_days=7)
        assert score < 1.0
        assert score > 0.99  # штраф мягкий благодаря большому знаменателю

    def test_symbol_filter_isolates(self):
        for _ in range(10):
            self._make_event(severity="critical", symbol="DOGE/USDT")
        btc_score = compute_quality_score(symbol="BTC/USDT", lookback_days=7)
        assert btc_score == 1.0

    def test_events_outside_lookback_window_ignored(self):
        old = datetime.now(UTC) - timedelta(days=30)
        from crypto_analysis.models import DataQualityEvent

        ev = self._make_event(severity="critical")
        DataQualityEvent.objects.filter(pk=ev.pk).update(detected_at=old)
        assert compute_quality_score(lookback_days=7) == 1.0


@pytest.mark.django_db
class TestIsRetrainAllowed:
    def _make_event(self, **kw):
        from crypto_analysis.models import DataQualityEvent

        base = {
            "event_type": "gap",
            "severity": "warning",
            "symbol": "BTC/USDT",
            "source_table": "MarketData",
            "timestamp": datetime.now(UTC),
            "details": {},
            "blocks_training": False,
        }
        base.update(kw)
        return DataQualityEvent.objects.create(**base)

    def test_no_events_allowed(self):
        allowed, score, blocking = is_retrain_allowed(symbol="BTC/USDT")
        assert allowed is True
        assert score == 1.0
        assert blocking == 0

    def test_unresolved_blocking_event_blocks_retrain(self):
        self._make_event(severity="critical", blocks_training=True)
        allowed, _score, blocking = is_retrain_allowed(symbol="BTC/USDT")
        assert allowed is False
        assert blocking == 1

    def test_resolved_blocking_event_does_not_block(self):
        ev = self._make_event(severity="critical", blocks_training=True)
        ev.resolved_at = datetime.now(UTC)
        ev.save(update_fields=["resolved_at"])
        allowed, _score, blocking = is_retrain_allowed(symbol="BTC/USDT")
        assert blocking == 0
        assert allowed is True

    def test_non_blocking_events_allowed(self):
        for _ in range(5):
            self._make_event(severity="warning", blocks_training=False)
        allowed, _score, blocking = is_retrain_allowed(symbol="BTC/USDT")
        assert allowed is True
        assert blocking == 0

    def test_min_score_threshold(self):
        allowed, score, _ = is_retrain_allowed(
            symbol="BTC/USDT",
            min_score=MIN_QUALITY_SCORE_FOR_RETRAIN,
        )
        assert allowed is True
        assert score >= MIN_QUALITY_SCORE_FOR_RETRAIN


@pytest.mark.django_db
class TestPersistEvents:
    """DataQualityValidator.persist_events идемпотентность и bulk_create."""

    def test_persist_returns_count(self):
        df = _make_ohlcv(n=300)
        df.loc[150, "close_price"] = 10_000.0
        res = DataQualityValidator().validate_ohlcv(df, symbol="BTC/USDT")
        n = DataQualityValidator.persist_events(res)
        assert n == len(res.events)
        assert n >= 1

        from crypto_analysis.models import DataQualityEvent

        assert DataQualityEvent.objects.count() == n

    def test_persist_empty_is_noop(self):
        res = ValidationResult(source_table="X", n_checked=0)
        n = DataQualityValidator.persist_events(res)
        assert n == 0
