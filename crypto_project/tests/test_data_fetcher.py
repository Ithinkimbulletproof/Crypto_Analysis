"""
Загрузка рыночных данных: `fetching.data_fetcher`.

Правки:

* `store_data_bulk` больше не усредняет OHLCV «между биржами»: источник ровно
  один, и усреднение только маскировало повторы страниц. Повтор свечи внутри
  пачки схлопывается по последнему значению, а выборка существующих идёт
  диапазоном дат — список ``date__in`` на десятки тысяч дат превращал первую
  полную загрузку в многоминутную паузу без единого лога;
* `_normalize_yf_frame` разбирает выгрузку yfinance целиком вместо
  32 строк защитного кода вокруг каждой ячейки: дубликаты колонок, наивные
  даты, строковые числа;
* `_backfill_both_directions` — один алгоритм докачки на funding / OI /
  long-short. Раньше он был трижды переписан вручную, и расхождение в одной
  копии дало бы дыру в истории ровно по одной метрике.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.fetching import data_fetcher as df_mod

SYMBOL = "BTC/USDT"


def _candle(ts_ms: int, close: float = 100.0) -> tuple:
    return (SYMBOL, "bybit", ts_ms, close, close * 1.01, close * 0.99, close, 10.0)


def _store(batch) -> None:
    """Синхронный вызов store_data_bulk (она обёрнута в sync_to_async)."""
    df_mod.store_data_bulk.func(batch)


# ════════════════════════════════════════════════════════════════
# store_data_bulk
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestStoreDataBulk:
    def _ts(self, hours_ago: int) -> int:
        base = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=hours_ago)
        return int(base.timestamp() * 1000)

    def test_duplicate_candle_in_batch_is_collapsed(self):
        from crypto_analysis.models import MarketData

        ts = self._ts(0)
        _store([_candle(ts, 100.0), _candle(ts, 200.0)])

        rows = MarketData.objects.filter(cryptocurrency=SYMBOL)
        assert rows.count() == 1, "повтор страницы создал вторую строку"

        row = rows.get()
        assert float(row.close_price) == pytest.approx(200.0), (
            "значения усреднены: усреднение OHLCV «между биржами» вернулось, "
            "хотя источник ровно один"
        )

    def test_existing_row_is_not_duplicated(self):
        from crypto_analysis.models import MarketData

        ts = self._ts(0)
        _store([_candle(ts, 100.0)])
        _store([_candle(ts, 100.0)])

        assert MarketData.objects.filter(cryptocurrency=SYMBOL).count() == 1

    def test_new_dates_are_appended(self):
        from crypto_analysis.models import MarketData

        _store([_candle(self._ts(0)), _candle(self._ts(1))])
        _store([_candle(self._ts(2))])

        assert MarketData.objects.filter(cryptocurrency=SYMBOL).count() == 3

    def test_empty_batch_is_noop(self):
        from crypto_analysis.models import MarketData

        _store([])
        assert MarketData.objects.count() == 0

    def test_other_symbol_is_not_touched(self):
        from crypto_analysis.models import MarketData

        ts = self._ts(0)
        _store([_candle(ts)])
        eth = ("ETH/USDT", "bybit", ts, 1.0, 1.0, 1.0, 1.0, 1.0)
        _store([eth])

        assert MarketData.objects.count() == 2


# ════════════════════════════════════════════════════════════════
# _normalize_yf_frame
# ════════════════════════════════════════════════════════════════


class TestNormalizeYfFrame:
    def _raw(self) -> pd.DataFrame:
        idx = pd.to_datetime(
            ["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"]
        )  # наивные даты
        return pd.DataFrame(
            {
                "Open": ["100.0", "101.0", "не число"],
                "High": [101.0, 102.0, 103.0],
                "Low": [99.0, 100.0, 101.0],
                "Close": [100.5, 101.5, 102.5],
                "Volume": [10.0, np.nan, 30.0],
            },
            index=idx,
        )

    def test_dates_become_utc_aware(self):
        out = df_mod._normalize_yf_frame(self._raw(), "^GSPC")
        assert out is not None
        assert str(out["dt"].dt.tz) == "UTC"

    def test_string_prices_become_floats(self):
        out = df_mod._normalize_yf_frame(self._raw(), "^GSPC")
        assert pd.api.types.is_float_dtype(out["Open"])

    def test_unparsable_price_row_is_dropped(self):
        out = df_mod._normalize_yf_frame(self._raw(), "^GSPC")
        assert len(out) == 2, "строка с непарсящейся ценой осталась в результате"

    def test_missing_volume_becomes_zero(self):
        out = df_mod._normalize_yf_frame(self._raw(), "^GSPC")
        assert not out["Volume"].isna().any()
        assert float(out["Volume"].iloc[1]) == 0.0

    def test_duplicate_columns_take_the_first(self):
        raw = self._raw()
        dup = pd.concat([raw, raw[["Open"]] * 10], axis=1)
        out = df_mod._normalize_yf_frame(dup, "^GSPC")
        assert out is not None
        assert list(out.columns).count("Open") == 1
        assert float(out["Open"].iloc[0]) == pytest.approx(100.0)

    def test_missing_price_column_returns_none(self):
        raw = self._raw().drop(columns=["Close"])
        assert df_mod._normalize_yf_frame(raw, "^GSPC") is None

    def test_defensive_scalar_helper_is_gone(self):
        assert not hasattr(df_mod, "get_scalar"), (
            "32 строки защитного разбора каждой ячейки заменены разбором кадра целиком"
        )


# ════════════════════════════════════════════════════════════════
# _backfill_both_directions
# ════════════════════════════════════════════════════════════════


HOUR_MS = 3_600_000


@pytest.mark.parametrize(
    ("page_limit", "ts_field", "label"),
    [
        (200, "fundingRateTimestamp", "funding"),
        (200, "timestamp", "open interest"),
        (500, "timestamp", "long/short"),
    ],
)
class TestBackfillBothDirections:
    """Один алгоритм на три метрики: раньше он был трижды переписан вручную."""

    def _run(self, monkeypatch, *, earliest, latest, page_limit, ts_field, label):
        calls: list[tuple[int, int]] = []

        def fake_pages(fetch_page, symbol, safe_pair, *, end_ms, stop_ms, **kw):
            calls.append((end_ms, stop_ms))
            return 0

        monkeypatch.setattr(df_mod, "_backfill_pages", fake_pages)

        df_mod._backfill_both_directions(
            fetch_page=lambda *a, **kw: [],
            save_batch=lambda *a, **kw: None,
            symbol="BTCUSDT",
            safe_pair="BTC_USDT",
            now_ms=1_000_000 * HOUR_MS,
            floor_ms=1_000 * HOUR_MS,
            earliest_ms=earliest,
            latest_ms=latest,
            page_limit=page_limit,
            ts_field=ts_field,
            label=label,
        )
        return calls

    def test_only_latest_means_one_forward_pass(self, monkeypatch, page_limit, ts_field, label):
        calls = self._run(
            monkeypatch,
            earliest=None,
            latest=900_000 * HOUR_MS,
            page_limit=page_limit,
            ts_field=ts_field,
            label=label,
        )
        assert len(calls) == 1
        assert calls[0] == (1_000_000 * HOUR_MS, 900_000 * HOUR_MS)

    def test_earliest_above_floor_adds_backward_pass(
        self, monkeypatch, page_limit, ts_field, label
    ):
        earliest = 5_000 * HOUR_MS
        calls = self._run(
            monkeypatch,
            earliest=earliest,
            latest=900_000 * HOUR_MS,
            page_limit=page_limit,
            ts_field=ts_field,
            label=label,
        )
        assert len(calls) == 2
        assert calls[1] == (earliest - 1, 1_000 * HOUR_MS)

    def test_earliest_at_floor_adds_nothing(self, monkeypatch, page_limit, ts_field, label):
        calls = self._run(
            monkeypatch,
            earliest=1_000 * HOUR_MS,
            latest=900_000 * HOUR_MS,
            page_limit=page_limit,
            ts_field=ts_field,
            label=label,
        )
        assert len(calls) == 1

    def test_empty_db_loads_whole_range(self, monkeypatch, page_limit, ts_field, label):
        calls = self._run(
            monkeypatch,
            earliest=None,
            latest=None,
            page_limit=page_limit,
            ts_field=ts_field,
            label=label,
        )
        assert len(calls) == 1
        assert calls[0] == (1_000_000 * HOUR_MS, 1_000 * HOUR_MS)


class TestModuleHygiene:
    def test_no_import_time_logging_config(self):
        import inspect

        src = inspect.getsource(df_mod)
        assert "logging.basicConfig" not in src, (
            "basicConfig на импорте перехватывает конфигурацию логов всего проекта"
        )
        assert "load_dotenv()" not in src

    def test_module_has_docstring(self):
        assert df_mod.__doc__
