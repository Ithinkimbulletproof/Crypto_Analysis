"""
Management-команды: чистые помощники и контракты запуска.

7 275 строк денежного пути (backtest / live_monitor / make_predictions)
до сих пор не имели тестов вообще. Здесь покрыто то, что проверяется без
сети и без реальной БД, и ровно те места, где поведение менялось:

* `make_predictions._simulate_position` — достижение TP взводит трейлинг,
  а не закрывает сделку; `rebuild_prediction_attempts` импортирует ЭТУ ЖЕ
  функцию (раньше там была своя копия с мгновенным закрытием по TP, и
  «исторические» попытки пересобирались по другой модели исполнения);
* `VALIDATED_OUTCOMES` — 'TRAILING' обязан считаться валидированным исходом,
  иначе анализ и alpha-decay молча выбрасывали большинство закрытых сделок;
* `live_monitor._is_data_fresh_enough` — fail-closed при неразборчивом
  таймстампе (раньше возвращал True: не смогли доказать свежесть — торгуем);
* `live_monitor._candidate_sort_key` — NaN в ADX больше не ломает sorted();
* `make_predictions._get_balance_info` — None вместо словаря нулей;
* `prepare_data._run_with_db_retry` — ретраятся только ошибки БД;
* `delete_all_data` — необратимая команда требует подтверждения.
"""

from __future__ import annotations

import io
import os
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from crypto_analysis.management.commands import (
    analyze_prediction_attempts,
    check_alpha_decay,
    live_monitor,
    make_predictions,
    prepare_data,
    rebuild_prediction_attempts,
)


def _bars(highs, lows, closes) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "high_price": np.asarray(highs, dtype=float),
            "low_price": np.asarray(lows, dtype=float),
            "close_price": np.asarray(closes, dtype=float),
        }
    )


# ════════════════════════════════════════════════════════════════
# _simulate_position
# ════════════════════════════════════════════════════════════════


class TestSimulatePosition:
    ENTRY = 100.0
    SL = 95.0
    TP = 105.0

    def test_tp_arms_trailing_instead_of_closing(self):
        """Касание TP не закрывает сделку — исход 'TRAILING', не 'TP'."""
        # бар 0 — достигает TP, бары 1-2 — откат, трейлинг срабатывает
        bars = _bars(
            highs=[106.0, 104.0, 101.0],
            lows=[99.0, 100.0, 95.5],
            closes=[105.5, 102.0, 96.0],
        )
        res = make_predictions._simulate_position("LONG", self.ENTRY, self.SL, self.TP, bars)
        assert res["outcome"] == "TRAILING", (
            "достижение TP закрыло позицию — вернулась модель с мгновенным TP"
        )
        assert res["outcome"] != "TP"

    def test_sl_before_tp_is_sl(self):
        bars = _bars(
            highs=[101.0, 102.0],
            lows=[94.0, 90.0],
            closes=[95.0, 92.0],
        )
        res = make_predictions._simulate_position("LONG", self.ENTRY, self.SL, self.TP, bars)
        assert res["outcome"] == "SL"
        assert res["virtual_pnl"] < 0

    def test_neither_barrier_is_timeout(self):
        n = 5
        bars = _bars(
            highs=[101.0] * n,
            lows=[99.0] * n,
            closes=[100.5] * n,
        )
        res = make_predictions._simulate_position(
            "LONG", self.ENTRY, self.SL, self.TP, bars, max_bars=10
        )
        assert res["outcome"] == "TIMEOUT"
        assert res["bars_held"] == min(10, n)

    def test_timeout_respects_max_bars(self):
        n = 20
        bars = _bars(highs=[101.0] * n, lows=[99.0] * n, closes=[100.5] * n)
        res = make_predictions._simulate_position(
            "LONG", self.ENTRY, self.SL, self.TP, bars, max_bars=6
        )
        assert res["outcome"] == "TIMEOUT"
        assert res["bars_held"] == 6

    def test_short_mirror(self):
        bars = _bars(
            highs=[101.0, 100.5],
            lows=[94.0, 93.0],  # TP для SHORT = 95
            closes=[95.0, 94.5],
        )
        res = make_predictions._simulate_position("SHORT", self.ENTRY, 105.0, 95.0, bars)
        assert res["outcome"] in ("TRAILING", "TIMEOUT")

    def test_empty_bars_return_none(self):
        res = make_predictions._simulate_position(
            "LONG", self.ENTRY, self.SL, self.TP, _bars([], [], [])
        )
        assert res is None

    def test_rebuild_uses_the_same_function_object(self):
        """Не «такая же», а ТА ЖЕ функция — копии успели разойтись."""
        assert rebuild_prediction_attempts._simulate_position is make_predictions._simulate_position


# ════════════════════════════════════════════════════════════════
# VALIDATED_OUTCOMES
# ════════════════════════════════════════════════════════════════


class TestValidatedOutcomes:
    def test_trailing_is_validated_in_analyze(self):
        assert "TRAILING" in analyze_prediction_attempts.VALIDATED_OUTCOMES

    def test_trailing_is_validated_in_alpha_decay(self):
        assert "TRAILING" in check_alpha_decay.VALIDATED_OUTCOMES

    def test_both_modules_agree(self):
        assert set(analyze_prediction_attempts.VALIDATED_OUTCOMES) == set(
            check_alpha_decay.VALIDATED_OUTCOMES
        )

    def test_full_outcome_set(self):
        assert set(analyze_prediction_attempts.VALIDATED_OUTCOMES) == {
            "SL",
            "TP",
            "TRAILING",
            "TIMEOUT",
        }

    def test_analyze_sees_trailing_only_csv(self, tmp_path):
        """CSV, где ВСЕ строки TRAILING, больше не выглядит пустым.

        Раньше фильтр исходов не включал TRAILING, а это подавляющее
        большинство реально закрытых сделок — команда честно печатала
        «провалидированных записей пока нет» на полном файле.
        """
        now = datetime.now(UTC)
        rows = [
            {
                "created_at": (now - timedelta(hours=i)).isoformat(),
                "currency": "BTC_USDT",
                "signal": "LONG" if i % 2 else "SHORT",
                "confidence": 0.5 + i * 0.01,
                "outcome": "TRAILING",
                "virtual_pnl": 1.0 if i % 3 else -0.5,
                "horizon": "24h",
                "market_regime": "trending_up",
                "signal_strength": "strong",
            }
            for i in range(20)
        ]
        csv_path = tmp_path / "attempts.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        out = io.StringIO()
        call_command(
            "analyze_prediction_attempts",
            "--csv-path",
            str(csv_path),
            stdout=out,
            stderr=out,
        )
        text = out.getvalue()
        assert "Провалидированных directional-записей пока нет" not in text, text[:400]


# ════════════════════════════════════════════════════════════════
# live_monitor: свежесть данных и сортировка кандидатов
# ════════════════════════════════════════════════════════════════


class TestDataFreshnessGate:
    def _window(self, ts) -> pd.DataFrame:
        return pd.DataFrame({"date": [ts], "close_price": [100.0]})

    def test_fresh_bar_passes(self):
        ts = pd.Timestamp(datetime.now(UTC))
        assert live_monitor._is_data_fresh_enough(self._window(ts), "BTC_USDT") is True

    def test_stale_bar_blocks(self):
        stale = pd.Timestamp(
            datetime.now(UTC) - timedelta(minutes=live_monitor.MAX_DATA_STALE_MINUTES + 5)
        )
        assert live_monitor._is_data_fresh_enough(self._window(stale), "BTC_USDT") is False

    def test_unparsable_timestamp_is_fail_closed(self):
        """Не смогли доказать свежесть → не торгуем.

        Раньше except возвращал True: любой сбой разбора даты означал
        «данные свежие», то есть гейт выключался ровно тогда, когда
        с данными что-то не так.
        """
        window = self._window("не дата")
        assert live_monitor._is_data_fresh_enough(window, "BTC_USDT") is False

    def test_empty_window_blocks(self):
        assert live_monitor._is_data_fresh_enough(pd.DataFrame(), "BTC_USDT") is False
        assert live_monitor._is_data_fresh_enough(None, "BTC_USDT") is False

    def test_window_without_date_blocks(self):
        window = pd.DataFrame({"close_price": [100.0]})
        assert live_monitor._is_data_fresh_enough(window, "BTC_USDT") is False


class TestCandidateSortKey:
    def _c(self, **kw) -> dict:
        base = {
            "currency": "ETH_USDT",
            "signal_strength": "weak",
            "confidence": 0.5,
            "adx_value": 25.0,
        }
        base.update(kw)
        return base

    def test_nan_adx_becomes_zero(self):
        key = live_monitor._candidate_sort_key(self._c(adx_value=float("nan")))
        assert key[2] == 0.0
        assert not np.isnan(key[2])

    def test_none_adx_becomes_zero(self):
        assert live_monitor._candidate_sort_key(self._c(adx_value=None))[2] == 0.0

    def test_sorted_does_not_break_on_nan(self):
        candidates = [
            self._c(adx_value=float("nan"), currency="A_USDT"),
            self._c(adx_value=30.0, currency="B_USDT"),
            self._c(adx_value=10.0, currency="C_USDT"),
        ]
        ordered = sorted(candidates, key=live_monitor._candidate_sort_key, reverse=True)
        assert [c["currency"] for c in ordered] == ["B_USDT", "C_USDT", "A_USDT"]

    def test_strength_dominates_confidence(self):
        strong = self._c(signal_strength="strong", confidence=0.4)
        weak = self._c(signal_strength="weak", confidence=0.99)
        assert live_monitor._candidate_sort_key(strong) > live_monitor._candidate_sort_key(weak)

    def test_very_strong_dominates_strong(self):
        vs = self._c(signal_strength="very_strong", confidence=0.1)
        s = self._c(signal_strength="strong", confidence=0.9)
        assert live_monitor._candidate_sort_key(vs) > live_monitor._candidate_sort_key(s)

    def test_confidence_breaks_strength_tie(self):
        hi = self._c(signal_strength="strong", confidence=0.8)
        lo = self._c(signal_strength="strong", confidence=0.7)
        assert live_monitor._candidate_sort_key(hi) > live_monitor._candidate_sort_key(lo)

    def test_adx_breaks_confidence_tie(self):
        hi = self._c(adx_value=40.0)
        lo = self._c(adx_value=20.0)
        assert live_monitor._candidate_sort_key(hi) > live_monitor._candidate_sort_key(lo)

    def test_btc_wins_full_tie(self):
        btc = self._c(currency="BTC_USDT")
        alt = self._c(currency="SOL_USDT")
        assert live_monitor._candidate_sort_key(btc) > live_monitor._candidate_sort_key(alt)


# ════════════════════════════════════════════════════════════════
# make_predictions._get_balance_info
# ════════════════════════════════════════════════════════════════


class TestGetBalanceInfo:
    def test_exception_returns_none(self, monkeypatch):
        import crypto_analysis.trading.bybit_executor as bx

        def boom():
            raise RuntimeError("exchange down")

        monkeypatch.setattr(bx, "check_balance", boom)
        assert make_predictions._get_balance_info() is None

    def test_empty_response_returns_none(self, monkeypatch):
        import crypto_analysis.trading.bybit_executor as bx

        monkeypatch.setattr(bx, "check_balance", dict)
        assert make_predictions._get_balance_info() is None, (
            "пустой ответ биржи не должен превращаться в словарь нулей: "
            "сайзинг тихо схлопывался в минимальный ордер"
        )

    def test_valid_response_is_returned(self, monkeypatch):
        import crypto_analysis.trading.bybit_executor as bx

        payload = {"available_balance": 1234.5}
        monkeypatch.setattr(bx, "check_balance", lambda: payload)
        assert make_predictions._get_balance_info() == payload


# ════════════════════════════════════════════════════════════════
# Мягкая остановка монитора
# ════════════════════════════════════════════════════════════════


class TestStopFlag:
    def test_stop_requested_consumes_flag(self, tmp_path):
        cmd = live_monitor.Command()
        cmd._stop_file = str(tmp_path / "live_monitor.stop")
        cmd._running = True

        with open(cmd._stop_file, "w", encoding="utf-8") as f:
            f.write("stop")

        assert cmd._stop_requested() is True
        assert not os.path.exists(cmd._stop_file), (
            "флаг не удалён — следующий запуск монитора остановится на нём же"
        )
        assert cmd._running is False
        assert cmd._stop_requested() is False

    def test_no_flag_is_false(self, tmp_path):
        cmd = live_monitor.Command()
        cmd._stop_file = str(tmp_path / "нет-такого.stop")
        assert cmd._stop_requested() is False

    def test_stop_command_creates_flag(self, tmp_path):
        from crypto_analysis.trading.strategy_config import DATA_DIR

        out = io.StringIO()
        call_command("stop_live_monitor", "--cwd", str(tmp_path), stdout=out)

        expected = tmp_path / DATA_DIR / live_monitor.STOP_FILE_NAME
        assert expected.exists(), out.getvalue()

    def test_stop_file_name_is_shared(self):
        """Команда и монитор обязаны знать одно и то же имя файла."""
        from crypto_analysis.management.commands import stop_live_monitor

        assert stop_live_monitor.STOP_FILE_NAME is live_monitor.STOP_FILE_NAME


# ════════════════════════════════════════════════════════════════
# prepare_data
# ════════════════════════════════════════════════════════════════


class TestDbRetry:
    def test_operational_error_is_retried_then_reraised(self, monkeypatch):
        from django.db import OperationalError

        monkeypatch.setattr(prepare_data, "close_old_connections", lambda: None)
        monkeypatch.setattr(prepare_data.time, "sleep", lambda s: None)

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            raise OperationalError("server closed the connection unexpectedly")

        with pytest.raises(OperationalError):
            prepare_data._run_with_db_retry(flaky, "тест")

        assert calls["n"] == prepare_data.DB_RETRY_ATTEMPTS

    def test_interface_error_is_retried(self, monkeypatch):
        from django.db import InterfaceError

        monkeypatch.setattr(prepare_data, "close_old_connections", lambda: None)
        monkeypatch.setattr(prepare_data.time, "sleep", lambda s: None)

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise InterfaceError("connection already closed")
            return "ok"

        assert prepare_data._run_with_db_retry(flaky, "тест") == "ok"
        assert calls["n"] == 2

    def test_value_error_is_not_retried(self, monkeypatch):
        """Раньше тип определялся по подстроке 'connection' в тексте ошибки."""
        monkeypatch.setattr(prepare_data, "close_old_connections", lambda: None)
        monkeypatch.setattr(prepare_data.time, "sleep", lambda s: None)

        calls = {"n": 0}

        def boom():
            calls["n"] += 1
            raise ValueError("connection reset while talking to the exchange")

        with pytest.raises(ValueError):
            prepare_data._run_with_db_retry(boom, "тест")

        assert calls["n"] == 1, "не-БД ошибка ретраилась по подстроке в тексте"

    def test_success_is_not_retried(self):
        calls = {"n": 0}

        def ok():
            calls["n"] += 1
            return 42

        assert prepare_data._run_with_db_retry(ok, "тест") == 42
        assert calls["n"] == 1


@pytest.mark.django_db
class TestPrepareDataCommandFailsLoudly:
    def test_exception_raises_command_error(self, monkeypatch):
        """Раньше блок except логировал ошибку и завершался кодом 0.

        Планировщик считал шаг успешным, а данных не появлялось — следующий
        шаг обучался на вчерашней истории.
        """

        async def boom(*a, **kw):
            raise RuntimeError("fetch exploded")

        monkeypatch.setattr(prepare_data, "run_complete_data_fetch", boom)

        with pytest.raises(CommandError):
            call_command("prepare_data")


# ════════════════════════════════════════════════════════════════
# delete_all_data
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestDeleteAllData:
    def _seed(self):
        from crypto_analysis.models import MarketData

        MarketData.objects.create(
            cryptocurrency="BTC/USDT",
            date=datetime.now(UTC),
            open_price=1.0,
            high_price=2.0,
            low_price=0.5,
            close_price=1.5,
            volume=10.0,
        )
        return MarketData

    def test_dry_run_deletes_nothing(self):
        model = self._seed()
        call_command("delete_all_data", "--dry-run", stdout=io.StringIO())
        assert model.objects.count() == 1

    def test_refused_confirmation_raises_and_keeps_data(self, monkeypatch):
        model = self._seed()
        monkeypatch.setattr("builtins.input", lambda *a, **kw: "нет")

        with pytest.raises(CommandError):
            call_command("delete_all_data", stdout=io.StringIO())

        assert model.objects.count() == 1

    def test_noinput_deletes(self):
        model = self._seed()
        call_command("delete_all_data", "--noinput", stdout=io.StringIO())
        assert model.objects.count() == 0

    def test_correct_confirmation_deletes(self, monkeypatch):
        model = self._seed()
        from crypto_analysis.management.commands.delete_all_data import CONFIRM_WORD

        monkeypatch.setattr("builtins.input", lambda *a, **kw: CONFIRM_WORD)
        call_command("delete_all_data", stdout=io.StringIO())
        assert model.objects.count() == 0


# ════════════════════════════════════════════════════════════════
# verify_backtest_live_parity: константы из общего конфига
# ════════════════════════════════════════════════════════════════


class TestVerifyParityUsesSharedConstants:
    def test_lookback_and_data_dir_are_shared(self):
        """Своя копия константы делала чек зелёным при разъехавшемся конфиге."""
        from crypto_analysis.management.commands import verify_backtest_live_parity as mod
        from crypto_analysis.trading import strategy_config

        assert mod.DEFAULT_LOOKBACK is strategy_config.DEFAULT_LOOKBACK
        assert mod.DATA_DIR is strategy_config.DATA_DIR


# ════════════════════════════════════════════════════════════════
# backtest._prepare_currency_backtest_data
# ════════════════════════════════════════════════════════════════


@pytest.fixture
def backtest_data_dir(tmp_path, monkeypatch):
    """CSV-история одной пары в подменённом DATA_DIR + фейковые модели."""
    from crypto_analysis.management.commands import backtest as bt

    data_dir = tmp_path / "data_exports"
    data_dir.mkdir()
    monkeypatch.setattr(bt, "DATA_DIR", str(data_dir))

    n = 1200
    rng = np.random.default_rng(31)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    close = np.maximum(close, 1.0)
    # Половина баров ДО отсечки BACKTEST_START_DATE, половина после
    start = pd.Timestamp(bt.BACKTEST_START_DATE) - pd.Timedelta(hours=n // 2)
    df = pd.DataFrame(
        {
            "date": pd.date_range(start, periods=n, freq="h"),
            "open_price": close,
            "high_price": close * 1.003,
            "low_price": close * 0.997,
            "close_price": close,
            "volume": np.full(n, 1000.0),
            "series": ["BTC/USDT"] * n,
        }
    )
    df.to_csv(data_dir / "unified_data_BTC_USDT.csv", index=False)

    class _Flat:
        def predict_proba(self, X):
            return np.tile([0.33, 0.34, 0.33], (len(X), 1))

    flat = _Flat()

    from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
    from crypto_analysis.ml_models.tree_models import DataTransformer

    enh = FeatureEngineer().engineer_features(df.copy())
    transformer = DataTransformer(standardize=False, lookback=24, target_horizon="24h")
    transformer.fit(enh)

    monkeypatch.setattr(
        bt,
        "load_model_and_transformer",
        lambda currency, horizon="24h": (
            {"xgb": flat, "lgb": flat, "catboost": flat, "stacking": flat},
            {"tree": transformer},
        ),
    )
    return bt


class TestPrepareCurrencyBacktestData:
    def test_history_is_cut_at_backtest_start(self, backtest_data_dir):
        bt = backtest_data_dir
        res = bt._prepare_currency_backtest_data(
            "BTC_USDT", "24h", lookback=48, max_holding_period=36
        )

        assert res is not None
        dates = res["history"]["date"]
        assert (dates.dt.date >= bt.BACKTEST_START_DATE).all(), (
            "в окно бэктеста попали бары раньше BACKTEST_START_DATE — "
            "одиночный и портфельный режимы считали метрики на разных окнах"
        )

    def test_returns_all_expected_blocks(self, backtest_data_dir):
        bt = backtest_data_dir
        res = bt._prepare_currency_backtest_data(
            "BTC_USDT", "24h", lookback=48, max_holding_period=36
        )
        assert set(res) == {
            "history",
            "signals",
            "regimes",
            "atr",
            "adx",
            "rolling_vol",
            "expanding_vol",
            "date_to_idx",
        }
        assert len(res["signals"]) == len(res["history"])
        assert len(res["regimes"]) == len(res["history"])

    def test_missing_file_returns_none(self, backtest_data_dir):
        bt = backtest_data_dir
        assert (
            bt._prepare_currency_backtest_data(
                "NOPE_USDT", "24h", lookback=48, max_holding_period=36
            )
            is None
        )

    def test_adx_failure_gives_nan_not_thirty(self, backtest_data_dir, monkeypatch):
        """Отказ `ta` обязан давать NaN, а не константу 30.0.

        30.0 проходит порог ADX >= 25, то есть падение библиотеки бесшумно
        ОТКЛЮЧАЛО все ADX-фильтры и бэктест начинал торговать везде.
        """
        bt = backtest_data_dir

        import ta

        def boom(*a, **kw):
            raise RuntimeError("ta broken")

        # Фичи и режимы в этом тесте не участвуют — иначе падение `ta`
        # сломало бы весь FeatureEngineer, а проверяем мы только фолбэк ADX.
        monkeypatch.setattr(
            bt,
            "precompute_signals_bulk",
            lambda history, *a, **kw: pd.DataFrame(
                {"signal": ["HOLD"] * len(history), "hmm_state": [-1] * len(history)},
                index=history.index,
            ),
        )
        monkeypatch.setattr(
            bt,
            "detect_regimes",
            lambda history: pd.Series(["transition"] * len(history), index=history.index),
        )
        monkeypatch.setattr(ta.trend, "ADXIndicator", boom)

        res = bt._prepare_currency_backtest_data(
            "BTC_USDT", "24h", lookback=48, max_holding_period=36
        )
        assert res is not None
        adx = res["adx"]
        assert adx.isna().all(), (
            "фолбэк ADX снова не NaN: константа 30.0 проходит порог ADX>=25 и "
            "бесшумно отключает все ADX-фильтры бэктеста"
        )


# ════════════════════════════════════════════════════════════════
# walk_forward_backtest: разметка таргета — продовая
# ════════════════════════════════════════════════════════════════


class TestWalkForwardTargetIsProductionCode:
    def test_no_local_simulator_copy(self):
        """Пятая копия барьерной симуляции удалена.

        Она содержала недостижимую ветку `if end_idx < n` с `return 0.0`,
        свой ADX на SMA вместо сглаживания Уайлдера и свои RSI/BB — то есть
        walk-forward валидировал модели на ДРУГИХ метках, чем те, на которых
        они обучались.
        """
        import inspect

        from crypto_analysis.management.commands import walk_forward_backtest as wfb

        src = inspect.getsource(wfb)
        assert "_sim_dir" not in src
        assert "TRAILING_LOCK_200" not in src
        assert "build_path_aware_target" in src

    @pytest.mark.parametrize("name", ["ADX_RANGING_THRESHOLD", "RSI_OVERSOLD", "RSI_OVERBOUGHT"])
    def test_duplicated_markup_constants_are_gone(self, name):
        from crypto_analysis.management.commands import walk_forward_backtest as wfb

        assert not hasattr(wfb, name)
