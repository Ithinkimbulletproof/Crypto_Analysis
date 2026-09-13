"""
Чтение публичного архива data.binance.vision: `research/scripts/binance_archive.py`.

Здесь закреплено то, что подтверждено живым перечислением бакета и что
однажды молча ломало сбор данных:

* схем пути ДВЕ — с уровнем интервала (klines и родня) и без него (metrics,
  fundingRate, aggTrades и прочие). Одна схема на всех не давала скачать ни
  фондирование, ни метрики: путь собирался с лишним сегментом и всё отдавало 404;
* месяц из имени файла берётся строгой регуляркой, а не срезом: рядом с
  месячными aggTrades BTCUSDT в бакете лежит мусорный ключ
  part-00000-...-c000.zip, из которого срез возвращал фиктивный месяц '27-c000';
* у metrics и bookDepth месячных файлов не существует, у fundingRate — дневных,
  и запрос такой частоты обязан падать, а не возвращать пустоту;
* futures/um/liquidationSnapshot изъят из архива целиком;
* старые файлы metrics дублируют каждую строку — без дедупликации едут все
  средние;
* spot klines идут без заголовка и в микросекундах, futures klines — с
  заголовком, в миллисекундах и со своими именами колонок.

Сеть здесь не трогается: проверяются разбор путей, имён и содержимого файлов
на фикстурах.
"""

from __future__ import annotations

import io
import re
import zipfile

import pandas as pd
import pytest

from research.scripts import binance_archive as ba

S3_NS = "http://s3.amazonaws.com/doc/2006-03-01/"


# ════════════════════════════════════════════════════════════════
# Фикстуры: бакет и zip-файлы без сети
# ════════════════════════════════════════════════════════════════


def _listing_xml(keys: list[str], prefixes: tuple[str, ...] = ()) -> bytes:
    parts = [f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="{S3_NS}">']
    parts.append("<IsTruncated>false</IsTruncated>")
    parts += [f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes]
    parts += [f"<Contents><Key>{k}</Key></Contents>" for k in keys]
    parts.append("</ListBucketResult>")
    return "".join(parts).encode()


class _Response:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise OSError(f"HTTP {self.status_code}")


class _FakeBucket:
    """Перечисление бакета на фикстуре. Запоминает запрошенный префикс."""

    def __init__(self, keys: list[str], prefixes: tuple[str, ...] = ()):
        self.keys = keys
        self.prefixes = prefixes
        self.asked: list[str] = []

    def get(self, url: str, params: dict | None = None, timeout: int | None = None) -> _Response:
        prefix = (params or {})["prefix"]
        self.asked.append(prefix)
        keys = [k for k in self.keys if k.startswith(prefix)]
        return _Response(_listing_xml(keys, self.prefixes))


class _FakeDownload:
    """Загрузка файлов на фикстуре: url -> содержимое zip, всё прочее 404."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.asked: list[str] = []

    def get(self, url: str, timeout: int | None = None) -> _Response:
        self.asked.append(url)
        payload = self.files.get(url)
        if payload is None:
            return _Response(b"", 404)
        return _Response(payload)


def _zipped(payload: bytes, name: str = "file.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(name, payload)
    return buffer.getvalue()


def _agg_trades_listing() -> list[str]:
    """Копия реального листинга data/futures/um/monthly/aggTrades/BTCUSDT/.

    81 zip-ключ: 80 месяцев 2020-01..2026-08 подряд плюс один мусорный ключ.
    Рядом с каждым месяцем лежит .CHECKSUM — он тоже не должен стать месяцем.
    """
    prefix = "data/futures/um/monthly/aggTrades/BTCUSDT/"
    months = pd.period_range("2020-01", "2026-08", freq="M").astype(str)
    keys = []
    for month in months:
        keys.append(f"{prefix}BTCUSDT-aggTrades-{month}.zip")
        keys.append(f"{prefix}BTCUSDT-aggTrades-{month}.zip.CHECKSUM")
    keys.append(f"{prefix}part-00000-0fae7358-a956-4804-a6d4-1682c07a5127-c000.zip")
    return keys


def _metrics_csv(
    day: str = "2020-09-01", symbol: str = "BTCUSDT", duplicated: bool = True
) -> bytes:
    """Дневной metrics: 288 пятиминуток, каждая строка при duplicated идёт дважды.

    Ровно так устроен реальный файл 2020-09-01 BTCUSDT: 576 строк данных при
    288 уникальных create_time.
    """
    stamps = pd.date_range(f"{day} 00:00:00", periods=288, freq="5min")
    lines = [",".join(ba.METRICS_COLUMNS)]
    for i, stamp in enumerate(stamps):
        row = (
            f"{stamp:%Y-%m-%d %H:%M:%S},{symbol},{39000 + i}.0,"
            f"{456144339.23 + i},1.17547937,1.23012681,1.35731217,0.78373373"
        )
        lines.append(row)
        if duplicated:
            lines.append(row)
    return ("\n".join(lines) + "\n").encode()


# Первая строка реального spot-файла: заголовка нет, время в МИКРОсекундах.
SPOT_KLINES_CSV = (
    b"1748736000000000,104591.88000000,105866.91000000,103752.49000000,105642.93000000,"
    b"9709.70006000,1748822399999999,1016188400.00000000,1234567,4800.0,500000000.0,0\n"
)

# Реальный futures-файл: заголовок есть, время в МИЛЛИсекундах, имена колонок свои.
FUTURES_KLINES_CSV = (
    b"open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    b"taker_buy_volume,taker_buy_quote_volume,ignore\n"
    b"1748736000000,104591.88000000,105866.91000000,103752.49000000,105642.93000000,"
    b"9709.70006000,1748822399999,1016188400.00000000,1234567,4800.0,500000000.0,0\n"
)


# ════════════════════════════════════════════════════════════════
# Две схемы пути
# ════════════════════════════════════════════════════════════════


class TestPathSchemes:
    @pytest.mark.parametrize("dataset", sorted(ba.INTERVAL_DATASETS))
    def test_interval_datasets_keep_the_interval_level(self, dataset):
        prefix = ba.symbol_prefix("BTCUSDT", "um", dataset, "monthly", "1d")
        assert prefix == f"data/futures/um/monthly/{dataset}/BTCUSDT/1d/"

    @pytest.mark.parametrize("dataset", sorted(ba.FLAT_DATASETS - {"liquidationSnapshot"}))
    def test_flat_datasets_have_no_interval_level(self, dataset):
        frequency = ba.resolve_frequency(dataset)
        prefix = ba.symbol_prefix("BTCUSDT", "um", dataset, frequency, "1d")
        assert prefix == f"data/futures/um/{frequency}/{dataset}/BTCUSDT/"
        assert "/1d/" not in prefix, "лишний уровень интервала — ровно это и давало 404"

    def test_spot_and_futures_roots_differ(self):
        assert ba.dataset_prefix("spot", "klines", "monthly") == "data/spot/monthly/klines/"
        assert ba.dataset_prefix("um", "klines", "monthly") == "data/futures/um/monthly/klines/"

    def test_key_names_the_interval_for_klines_and_the_dataset_otherwise(self):
        assert ba.archive_key("BTCUSDT", "2025-06", "spot", "klines", "1d") == (
            "data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2025-06.zip"
        )
        assert ba.archive_key("BTCUSDT", "2025-06", "um", "fundingRate") == (
            "data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2025-06.zip"
        )
        assert ba.archive_key("SOLUSDT", "2021-12-01", "um", "metrics") == (
            "data/futures/um/daily/metrics/SOLUSDT/SOLUSDT-metrics-2021-12-01.zip"
        )

    def test_frequency_follows_the_period(self):
        assert ba.period_frequency("2025-06") == "monthly"
        assert ba.period_frequency("2025-06-01") == "daily"
        with pytest.raises(ba.ArchiveUnavailable):
            ba.period_frequency("27-c000")

    def test_unknown_dataset_and_market_are_refused(self):
        with pytest.raises(ba.ArchiveUnavailable):
            ba.dataset_prefix("um", "openInterest")
        with pytest.raises(ba.ArchiveUnavailable):
            ba.dataset_prefix("perp", "klines")


# ════════════════════════════════════════════════════════════════
# Отсечение мусорного ключа
# ════════════════════════════════════════════════════════════════


class TestPeriodParsing:
    def test_junk_key_does_not_become_a_month(self):
        """part-00000-...-c000.zip давал срезом name[:-4][-7:] месяц '27-c000'."""
        bucket = _FakeBucket(_agg_trades_listing())
        months = ba.list_months("BTCUSDT", market="um", dataset="aggTrades", session=bucket)

        assert "27-c000" not in months
        for month in months:
            assert re.fullmatch(r"\d{4}-\d{2}", month), (
                f"месяц не разбирается как YYYY-MM: {month!r}"
            )

    def test_month_list_is_the_contiguous_real_range(self):
        bucket = _FakeBucket(_agg_trades_listing())
        months = ba.list_months("BTCUSDT", market="um", dataset="aggTrades", session=bucket)

        # 81 zip-ключ в бакете, из них ровно один мусорный: месяцев 80.
        assert len(months) == 80
        assert months[0] == "2020-01"
        assert months[-1] == "2026-08"
        assert months == sorted(months)

    def test_aggtrades_is_asked_without_the_interval_level(self):
        bucket = _FakeBucket(_agg_trades_listing())
        ba.list_months("BTCUSDT", market="um", dataset="aggTrades", session=bucket)
        assert bucket.asked == ["data/futures/um/monthly/aggTrades/BTCUSDT/"]

    def test_checksum_keys_are_ignored(self):
        keys = [
            "data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01.zip",
            "data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01.zip.CHECKSUM",
        ]
        assert ba.parse_periods(keys, "BTCUSDT", "monthly") == ["2024-01"]

    def test_other_symbol_keys_are_ignored(self):
        """Префикс чужого символа не должен протечь в месяцы этого."""
        keys = [
            "data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01.zip",
            "data/spot/monthly/klines/BTCUSDT/1d/ETHUSDT-1d-2024-02.zip",
        ]
        assert ba.parse_periods(keys, "BTCUSDT", "monthly") == ["2024-01"]

    def test_daily_pattern_requires_the_day(self):
        keys = [
            "data/futures/um/daily/metrics/SOLUSDT/SOLUSDT-metrics-2021-12-01.zip",
            "data/futures/um/daily/metrics/SOLUSDT/SOLUSDT-metrics-2021-12.zip",
        ]
        assert ba.parse_periods(keys, "SOLUSDT", "daily") == ["2021-12-01"]

    def test_list_days_parses_days(self):
        prefix = "data/futures/um/daily/metrics/SOLUSDT/"
        bucket = _FakeBucket(
            [
                f"{prefix}SOLUSDT-metrics-2021-12-01.zip",
                f"{prefix}SOLUSDT-metrics-2021-12-02.zip",
                f"{prefix}part-00000-deadbeef-c000.zip",
            ]
        )
        days = ba.list_days("SOLUSDT", market="um", dataset="metrics", session=bucket)
        assert days == ["2021-12-01", "2021-12-02"]


# ════════════════════════════════════════════════════════════════
# Частоты, которых у набора не существует
# ════════════════════════════════════════════════════════════════


class TestFrequencies:
    @pytest.mark.parametrize("dataset", ["metrics", "bookDepth"])
    def test_no_monthly_files(self, dataset):
        assert ba.resolve_frequency(dataset) == "daily"
        with pytest.raises(ba.ArchiveUnavailable, match="только daily"):
            ba.resolve_frequency(dataset, "monthly")

    def test_funding_rate_has_no_daily_files(self):
        assert ba.resolve_frequency("fundingRate") == "monthly"
        with pytest.raises(ba.ArchiveUnavailable, match="только monthly"):
            ba.resolve_frequency("fundingRate", "daily")

    def test_klines_have_both(self):
        assert ba.resolve_frequency("klines") == "monthly"
        assert ba.resolve_frequency("klines", "daily") == "daily"

    def test_list_months_refuses_metrics(self):
        """Пустой список здесь неотличим от «у символа нет данных»."""
        bucket = _FakeBucket([])
        with pytest.raises(ba.ArchiveUnavailable):
            ba.list_months("SOLUSDT", market="um", dataset="metrics", session=bucket)
        assert bucket.asked == [], "запрос ушёл в сеть, хотя такой частоты не существует"

    def test_list_days_refuses_funding_rate(self):
        bucket = _FakeBucket([])
        with pytest.raises(ba.ArchiveUnavailable):
            ba.list_days("BTCUSDT", market="um", dataset="fundingRate", session=bucket)
        assert bucket.asked == []

    def test_fetch_metrics_refuses_a_month(self):
        with pytest.raises(ba.ArchiveUnavailable):
            ba.fetch_metrics("BTCUSDT", "2023-01", use_cache=False)

    def test_fetch_funding_rate_refuses_a_day(self):
        with pytest.raises(ba.ArchiveUnavailable):
            ba.fetch_funding_rate("BTCUSDT", "2023-01-05", use_cache=False)


class TestRemovedDatasets:
    def test_liquidation_snapshot_is_gone_from_the_bucket(self):
        """Сбор остановлен после 2024-03-31, оба префикса пусты, ключи — 404."""
        with pytest.raises(ba.ArchiveUnavailable, match="2024-03-31"):
            ba.dataset_prefix("um", "liquidationSnapshot", "daily")
        with pytest.raises(ba.ArchiveUnavailable):
            ba.dataset_prefix("um", "liquidationSnapshot", "monthly")

    def test_listing_liquidations_raises_instead_of_returning_empty(self):
        bucket = _FakeBucket([])
        with pytest.raises(ba.ArchiveUnavailable):
            ba.list_days("BTCUSDT", market="um", dataset="liquidationSnapshot", session=bucket)
        assert bucket.asked == []

    def test_fetching_liquidations_raises(self):
        download = _FakeDownload({})
        with pytest.raises(ba.ArchiveUnavailable):
            ba.fetch_archive_file(
                "BTCUSDT",
                "2024-03-29",
                market="um",
                dataset="liquidationSnapshot",
                session=download,
                use_cache=False,
            )
        assert download.asked == []


# ════════════════════════════════════════════════════════════════
# metrics: дедупликация и граница бэкфилла
# ════════════════════════════════════════════════════════════════


class TestMetrics:
    def test_raw_file_really_has_every_row_twice(self):
        """Контроль самой фикстуры: 576 строк данных при 288 отметках времени."""
        raw = _metrics_csv()
        naive = ba.read_archive_csv(raw, ba.METRICS_COLUMNS)
        assert len(naive) == 576
        assert naive["create_time"].nunique() == 288

    def test_read_metrics_deduplicates(self):
        frame = ba.read_metrics(_metrics_csv())
        assert len(frame) == 288, "дубли остались — все средние поедут вдвое"
        assert frame["create_time"].is_unique
        assert frame["create_time"].is_monotonic_increasing

    def test_dedup_does_not_touch_a_clean_file(self):
        frame = ba.read_metrics(_metrics_csv(duplicated=False))
        assert len(frame) == 288

    def test_mean_is_unchanged_by_duplication(self):
        """Смысл дедупликации: одна и та же величина не должна зависеть от дублей."""
        dirty = ba.read_metrics(_metrics_csv(duplicated=True))
        clean = ba.read_metrics(_metrics_csv(duplicated=False))
        assert dirty["sum_open_interest"].mean() == pytest.approx(clean["sum_open_interest"].mean())

    def test_fetch_metrics_goes_through_dedup(self):
        url = (
            f"{ba.DOWNLOAD_URL}/data/futures/um/daily/metrics/"
            "BTCUSDT/BTCUSDT-metrics-2020-09-01.zip"
        )
        download = _FakeDownload({url: _zipped(_metrics_csv())})
        frame = ba.fetch_metrics("BTCUSDT", "2020-09-01", session=download, use_cache=False)
        assert download.asked == [url]
        assert len(frame) == 288

    def test_missing_day_is_an_empty_frame(self):
        download = _FakeDownload({})
        frame = ba.fetch_metrics("SOLUSDT", "2022-05-05", session=download, use_cache=False)
        assert frame.empty
        assert list(frame.columns) == ba.METRICS_COLUMNS

    def test_backfill_boundary(self):
        """Живой проверкой: SOLUSDT 2021-11-30 -> 404, 2021-12-01 -> 200."""
        assert ba.metrics_backfill_start("SOLUSDT") == "2021-12-01"
        assert ba.metrics_backfill_start("ETHUSDT") == "2021-12-01"
        assert ba.metrics_backfill_start("BTCUSDT") == "2020-09-01"

    def test_days_before_the_boundary_are_not_requested(self):
        download = _FakeDownload({})
        frame = ba.fetch_metrics("SOLUSDT", "2021-11-30", session=download, use_cache=False)
        assert frame.empty
        assert download.asked == [], "лишние 404 неотличимы в статистике от отказов сети"

    def test_btc_is_allowed_before_the_common_boundary(self):
        url = (
            f"{ba.DOWNLOAD_URL}/data/futures/um/daily/metrics/"
            "BTCUSDT/BTCUSDT-metrics-2020-09-01.zip"
        )
        download = _FakeDownload({url: _zipped(_metrics_csv())})
        frame = ba.fetch_metrics("BTCUSDT", "2020-09-01", session=download, use_cache=False)
        assert not frame.empty


# ════════════════════════════════════════════════════════════════
# klines: спот и фьючерсы читаются одним кодом, но формат у них разный
# ════════════════════════════════════════════════════════════════


class TestKlineFormats:
    def _fetch(self, market: str, csv: bytes) -> pd.DataFrame:
        key = ba.archive_key("BTCUSDT", "2025-06", market, "klines", "1d")
        download = _FakeDownload({f"{ba.DOWNLOAD_URL}/{key}": _zipped(csv)})
        return ba.fetch_klines("BTCUSDT", "2025-06", "1d", market, download, use_cache=False)

    def test_spot_has_no_header_and_microseconds(self):
        frame = self._fetch("spot", SPOT_KLINES_CSV)
        assert len(frame) == 1
        assert frame["open_time"].iloc[0] == pd.Timestamp("2025-06-01", tz="UTC")
        assert frame["close"].iloc[0] == pytest.approx(105642.93)

    def test_futures_have_a_header_and_milliseconds(self):
        frame = self._fetch("um", FUTURES_KLINES_CSV)
        assert len(frame) == 1, "строка заголовка попала в данные"
        assert frame["open_time"].iloc[0] == pd.Timestamp("2025-06-01", tz="UTC")
        assert frame["close"].iloc[0] == pytest.approx(105642.93)

    def test_both_markets_give_the_same_columns(self):
        """У фьючерсов колонки зовутся count и taker_buy_volume — наружу это
        протекать не должно, иначе одна функция отдаёт две разные схемы."""
        spot = self._fetch("spot", SPOT_KLINES_CSV)
        futures = self._fetch("um", FUTURES_KLINES_CSV)
        assert list(spot.columns) == list(futures.columns)
        assert "trades" in futures.columns
        assert "count" not in futures.columns

    def test_missing_month_is_empty(self):
        download = _FakeDownload({})
        frame = ba.fetch_klines("NOPEUSDT", "2025-06", "1d", "spot", download, use_cache=False)
        assert frame.empty

    def test_server_error_is_not_swallowed(self):
        class _Failing:
            def get(self, url, timeout=None):
                return _Response(b"", 503)

        with pytest.raises(OSError):
            ba.fetch_klines("BTCUSDT", "2025-06", "1d", "spot", _Failing(), use_cache=False)


class TestFundingRate:
    def test_monthly_file_is_read(self):
        key = ba.archive_key("BTCUSDT", "2023-01", "um", "fundingRate")
        csv = (
            b"calc_time,funding_interval_hours,last_funding_rate\n"
            b"1672531200000,8,0.00010000\n"
            b"1672560000000,8,0.00005000\n"
        )
        download = _FakeDownload({f"{ba.DOWNLOAD_URL}/{key}": _zipped(csv)})
        frame = ba.fetch_funding_rate("BTCUSDT", "2023-01", session=download, use_cache=False)

        assert len(frame) == 2
        assert frame["symbol"].unique().tolist() == ["BTCUSDT"]
        assert frame["last_funding_rate"].iloc[0] == pytest.approx(0.0001)

    def test_missing_month_is_empty(self):
        download = _FakeDownload({})
        frame = ba.fetch_funding_rate("NOPEUSDT", "2023-01", session=download, use_cache=False)
        assert frame.empty
