"""
Django-обвязка: лаунчер, watchdog, settings, модели, админка, data_status.

Что здесь закреплено:

* `settings_test` действительно отрезает биржу — главный предохранитель
  против набора тестов, ушедшего на боевой счёт;
* `CRYPTOPAIRS`/`SIGNAL_PAIRS` имеют дефолт: раньше отсутствие переменной
  окружения роняло импорт настроек;
* состав фоновых процессов задаёт `_launcher`, а `data_status` его
  импортирует — раньше это были две копии списка из двадцати имён;
* backoff watchdog сбрасывается после стабильного запуска: серия ночных
  сбоев не должна оставлять пятиминутную задержку на весь следующий день;
* `__str__` моделей различает «нет значения» и «значение равно нулю»;
* админка не ходит в полный COUNT и не фильтрует по многомиллионным
  таблицам.
"""

from __future__ import annotations

import importlib
import os
from datetime import UTC, date, datetime, timedelta

import _launcher
import _watchdog
import pytest
from django.conf import settings

# ════════════════════════════════════════════════════════════════
# settings_test: предохранитель против боевого счёта
# ════════════════════════════════════════════════════════════════


class TestTestSettingsIsolateExchange:
    @pytest.mark.parametrize(
        "name",
        ["BYBIT_API_KEY", "BYBIT_API_SECRET", "BYBIT_API_KEY_2", "BYBIT_API_SECRET_2"],
    )
    def test_api_keys_are_empty(self, name):
        assert getattr(settings, name, "") == "", (
            f"{name} не обнулён в settings_test — тестовый прогон может уйти на боевой счёт"
        )

    def test_testnet_is_on(self):
        assert settings.BYBIT_TESTNET is True

    def test_executor_has_no_credentials(self):
        """У исполнителя ордеров нет ни основного, ни резервного ключа."""
        from crypto_analysis.trading import bybit_executor as bx

        assert bx._api_credentials() == ("", "")
        assert bx._api_credentials(use_secondary=True) == ("", "")
        assert bx.is_fallback_configured() is False

    def test_live_trading_flags_are_off(self):
        from crypto_analysis.trading import strategy_config

        assert strategy_config.SIGNAL_ENABLED_LIVE is False
        assert strategy_config.GRID_ENABLED_LIVE is False

    def test_env_is_hard_assigned_not_defaulted(self):
        """Ключи стираются присваиванием, а не setdefault.

        setdefault оставил бы боевые ключи из .env разработчика — то есть
        предохранитель работал бы только на чистой машине.
        """
        for name in ("BYBIT_API_KEY", "BYBIT_API_SECRET"):
            assert os.environ.get(name, "") == ""


class TestPairDefaults:
    def test_pairs_have_defaults_without_env(self, monkeypatch):
        """Отсутствие CRYPTOPAIRS в окружении больше не роняет импорт."""
        monkeypatch.delenv("CRYPTOPAIRS", raising=False)
        monkeypatch.delenv("SIGNAL_PAIRS", raising=False)

        import crypto_project.settings as s

        reloaded = importlib.reload(s)
        try:
            assert reloaded.CRYPTOPAIRS, "список пар пуст без переменной окружения"
            assert isinstance(reloaded.CRYPTOPAIRS, list)
            assert all("/" in p for p in reloaded.CRYPTOPAIRS)

            assert reloaded.SIGNAL_PAIRS_UNDERSCORE
            assert all("/" not in p for p in reloaded.SIGNAL_PAIRS_UNDERSCORE)
        finally:
            importlib.reload(s)

    def test_default_pairs_constant_exists(self):
        import crypto_project.settings as s

        assert getattr(s, "DEFAULT_PAIRS", "")


# ════════════════════════════════════════════════════════════════
# _launcher
# ════════════════════════════════════════════════════════════════


class TestLauncherProcessList:
    def test_live_monitor_off_by_default(self, monkeypatch):
        monkeypatch.delenv("LIVE_MONITOR_ENABLED", raising=False)
        reloaded = importlib.reload(_launcher)
        try:
            names = reloaded.command_names()
            assert len(reloaded.processes()) == 19
            assert "live_monitor" not in names
        finally:
            importlib.reload(_launcher)

    def test_live_monitor_can_be_enabled(self, monkeypatch):
        monkeypatch.setenv("LIVE_MONITOR_ENABLED", "1")
        reloaded = importlib.reload(_launcher)
        try:
            assert len(reloaded.processes()) == 20
            assert reloaded.command_names()[-1] == "live_monitor"
        finally:
            monkeypatch.delenv("LIVE_MONITOR_ENABLED", raising=False)
            importlib.reload(_launcher)

    def test_processes_returns_copies(self):
        first = _launcher.processes()
        first[0].append("--мусор")
        assert "--мусор" not in _launcher.processes()[0], (
            "processes() отдаёт ссылки на внутренний список — вызывающий "
            "код может незаметно испортить конфигурацию запуска"
        )

    def test_no_commented_out_live_monitor(self):
        import inspect

        src = inspect.getsource(_launcher)
        assert '# ["live_monitor"]' not in src
        assert "LIVE_MONITOR_ENABLED" in src

    def test_data_status_shares_the_list(self):
        """Единственный источник истины о составе фонового сбора."""
        import data_status

        assert set(_launcher.command_names()) == data_status.EXPECTED_COLLECTORS


# ════════════════════════════════════════════════════════════════
# _watchdog: backoff
# ════════════════════════════════════════════════════════════════


class _FakeClock:
    """Монотонные часы, которыми управляет тест."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


class _StopWatchdog(BaseException):
    """Прерывает бесконечный цикл watchdog (он ловит только Exception)."""


class TestWatchdogBackoff:
    def _run(self, monkeypatch, uptimes: list[float]) -> list[float]:
        """Прогнать run_forever, подсунув заданные времена жизни процесса."""
        clock = _FakeClock()
        sleeps: list[float] = []
        remaining = list(uptimes)

        def fake_run(cmd, cwd=None):
            if not remaining:
                raise _StopWatchdog
            clock.now += remaining.pop(0)

            class _R:
                returncode = 1

            return _R()

        monkeypatch.setattr(_watchdog.time, "monotonic", clock.monotonic)
        monkeypatch.setattr(_watchdog.time, "sleep", sleeps.append)
        monkeypatch.setattr(_watchdog.subprocess, "run", fake_run)
        monkeypatch.setattr(_watchdog, "_make_logger", lambda name: _SilentLog())

        with pytest.raises(_StopWatchdog):
            _watchdog.run_forever(["collect_trades"])
        return sleeps

    def test_instant_crashes_escalate_and_cap(self, monkeypatch):
        sleeps = self._run(monkeypatch, [0.0] * 6)
        assert sleeps == [30, 60, 120, 240, 300, 300]

    def test_stable_run_resets_backoff(self, monkeypatch):
        # три мгновенных падения, затем стабильный запуск, затем снова падения
        uptimes = [0.0, 0.0, 0.0, _watchdog.STABLE_RUN_SEC + 1, 0.0, 0.0]
        sleeps = self._run(monkeypatch, uptimes)

        assert sleeps[:3] == [30, 60, 120]
        assert sleeps[3] == _watchdog.DELAY_INITIAL, (
            "после стабильного запуска пауза обязана вернуться к 30с: серия "
            "ночных сбоев иначе оставит пятиминутную задержку на весь день"
        )
        assert sleeps[4] == 60

    def test_constants(self):
        assert _watchdog.DELAY_INITIAL == 30
        assert _watchdog.DELAY_MAX == 300
        assert _watchdog.STABLE_RUN_SEC == 600


class _SilentLog:
    def info(self, *a, **kw):
        pass

    def error(self, *a, **kw):
        pass


# ════════════════════════════════════════════════════════════════
# process_log_name
# ════════════════════════════════════════════════════════════════


class TestProcessLogNameFallback:
    def test_empty_argv_is_app(self):
        from crypto_project.log_handlers import process_log_name

        assert process_log_name([]) == "app"

    def test_none_entry_is_app(self):
        from crypto_project.log_handlers import process_log_name

        assert process_log_name([None]) == "app"

    def test_manage_command_wins(self):
        from crypto_project.log_handlers import process_log_name

        assert process_log_name(["manage.py", "collect_trades"]) == "collect_trades"

    def test_plain_script_uses_stem(self):
        from crypto_project.log_handlers import process_log_name

        assert process_log_name(["data_status.py"]) == "data_status"

    def test_manage_without_subcommand_is_app(self):
        from crypto_project.log_handlers import process_log_name

        assert process_log_name(["manage.py"]) == "app"

    def test_option_instead_of_subcommand_is_app(self):
        from crypto_project.log_handlers import process_log_name

        assert process_log_name(["manage.py", "--help"]) == "app"


# ════════════════════════════════════════════════════════════════
# __str__ моделей на НУЛЕВЫХ значениях
# ════════════════════════════════════════════════════════════════


class TestModelStrOnZeroValues:
    """Ноль — это значение, а не отсутствие значения.

    Falsy-проверка печатала «нет данных» там, где метрика честно равна нулю:
    при разборе инцидента это уводит в сторону.
    """

    def test_cross_asset_zero_dominance(self):
        from crypto_analysis.models import CrossAssetData

        s = str(CrossAssetData(timestamp=datetime.now(UTC), btc_dominance=0))
        assert "BTC.D=0.0%" in s
        assert "no BTC.D" not in s

    def test_cross_asset_none_dominance(self):
        from crypto_analysis.models import CrossAssetData

        s = str(CrossAssetData(timestamp=datetime.now(UTC), btc_dominance=None))
        assert "no BTC.D" in s

    def test_retrain_event_zero_duration(self):
        from crypto_analysis.models import RetrainEvent

        s = str(RetrainEvent(duration_sec=0.0, started_at=datetime.now(UTC)))
        assert "0s" in s
        assert "?s" not in s

    def test_retrain_event_none_duration(self):
        from crypto_analysis.models import RetrainEvent

        event = RetrainEvent(duration_sec=None, started_at=datetime.now(UTC))
        assert "?s" in str(event)

    def test_miner_zero_hashrate(self):
        from crypto_analysis.models import MinerData

        s = str(MinerData(timestamp=datetime.now(UTC), hashrate=0))
        assert "H/s" in s
        assert "no hashrate" not in s

    def test_miner_none_hashrate(self):
        from crypto_analysis.models import MinerData

        assert "no hashrate" in str(MinerData(timestamp=datetime.now(UTC), hashrate=None))


# ════════════════════════════════════════════════════════════════
# Админка
# ════════════════════════════════════════════════════════════════


class TestAdminIsSafeOnLargeTables:
    def _admin(self, model_name: str):
        from django.contrib import admin

        from crypto_analysis import models as m

        return admin.site._registry[getattr(m, model_name)]

    @pytest.mark.parametrize("model_name", ["MarketData", "IndicatorData"])
    def test_no_list_filter(self, model_name):
        """list_filter на многомиллионной таблице = DISTINCT по всей таблице."""
        admin_cls = self._admin(model_name)
        assert not getattr(admin_cls, "list_filter", ())

    @pytest.mark.parametrize("model_name", ["MarketData", "IndicatorData"])
    def test_full_result_count_is_off(self, model_name):
        assert self._admin(model_name).show_full_result_count is False

    @pytest.mark.parametrize("model_name", ["MarketData", "IndicatorData"])
    def test_search_fields_are_exact(self, model_name):
        """LIKE '%...%' по неиндексируемому полю кладёт БД."""
        for field in self._admin(model_name).search_fields:
            assert field.startswith("="), f"{model_name}.{field} — не точный поиск"

    def test_predictions_are_not_registered(self):
        from django.contrib import admin

        from crypto_analysis.models import CryptoPrediction

        assert CryptoPrediction not in admin.site._registry


# ════════════════════════════════════════════════════════════════
# data_status
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestDataStatusSections:
    def test_collect_table_rows_on_empty_db(self):
        import data_status

        now = datetime.now(UTC)
        rows = data_status._collect_table_rows(now, now - timedelta(hours=6), date(2026, 12, 31))
        assert rows, "на пустой БД отчёт обязан собираться, а не падать"
        for r in rows:
            assert r["freshness"] in {"EMPTY", "BATCH", "—", "OK", "WARN", "STALE", "skip"}

    def test_future_timestamp_is_fresh_and_printed_as_in(self, capsys):
        import data_status

        from crypto_analysis.models import FundingRatePrecise

        now = datetime.now(UTC)
        FundingRatePrecise.objects.create(
            exchange="bybit",
            symbol="BTCUSDT",
            funding_time=now + timedelta(hours=2),
            funding_rate=1e-4,
        )

        rows = data_status._collect_table_rows(now, now - timedelta(hours=6), date(2026, 12, 31))
        row = next(r for r in rows if r["name"] == "FundingRatePrecise")
        assert row["freshness"] == "OK", (
            "timestamp в будущем (следующий funding-слот) — легитимен, "
            "запись должна считаться свежей"
        )

        data_status._print_tables(rows, 6.0, date(2026, 12, 31))
        printed = capsys.readouterr().out
        assert "in" in printed

    def test_expected_progress_at_start_is_zero(self):
        import data_status

        start = data_status.DEFAULT_COLLECTION_START
        assert data_status._expected_progress_pct(start, date(2026, 12, 31), start) == 0.0

    def test_expected_progress_after_target_is_capped(self):
        import data_status

        start = date(2026, 1, 1)
        target = date(2026, 6, 1)
        assert data_status._expected_progress_pct(date(2026, 12, 31), target, start) == 100.0

    def test_summary_reports_passed_target(self, capsys):
        import data_status

        data_status._print_summary(
            rows=[],
            target_date=date(2020, 1, 1),
            days_to_target=-42,
            immature_features=None,
        )
        printed = capsys.readouterr().out
        assert "прошла 42 дн. назад" in printed

    def test_coverage_uses_actual_pair_count(self, capsys):
        import data_status

        data_status._print_coverage(datetime.now(UTC))
        printed = capsys.readouterr().out
        assert f"{len(settings.CRYPTOPAIRS)} пар" in printed, (
            "число пар в заголовке захардкожено — оно разъедется с настройками"
        )
