"""
Исследовательский пайплайн кросс-секционной альфы: `research/scripts`.

Здесь закреплены инварианты, каждый из которых однажды тихо ломался и
сдвигал ВЫВОД исследования, а не просто цифру в отчёте:

* цена выхода берётся строго внутри окна удержания, а флаг `delisted` не
  срабатывает на хвосте выборки (дефект стоил 202 ложных делистинга);
* окно фондирования КАЛЕНДАРНОЕ: окно по строкам растягивалось на дыры
  в архиве и захватывало больше недели;
* `leg_costs` требует колонку `delisted` (раньше `.get` молча обнулял
  целую статью издержек);
* `rev_7` и `size_proxy` исключены из перебора, потому что они —
  детерминированные копии `mom_7` и `adv_30` после ранжирования;
* квинтили не назначаются на датах, где различных значений меньше корзин;
* вырожденные входы DSR дают честный «не определён», а не молчаливый nan
  с вердиктом «неотличим от перебора».
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.scripts import build_universe as bu
from research.scripts import common
from research.scripts import deflated_and_walkforward as dw
from research.scripts import evaluate_net_alpha as ev
from research.scripts import factors as fx

HOLD_DAYS = bu.HOLD_DAYS


# ════════════════════════════════════════════════════════════════
# build_universe.build
# ════════════════════════════════════════════════════════════════


def _panel(symbols_last_day: dict[str, int], n_days: int = 120) -> pd.DataFrame:
    """Синтетическая дневная панель: symbol → номер последнего торгового дня."""
    start = pd.Timestamp("2024-01-01", tz="UTC")
    rows = []
    for sym, last_day in symbols_last_day.items():
        for d in range(last_day + 1):
            # дыра в торговле: каждый 13-й день бара нет
            if d and d % 13 == 0:
                continue
            rows.append(
                {
                    "symbol": sym,
                    "date": start + pd.Timedelta(days=d),
                    "close": 100.0 + d,
                    "adv": 10_000_000.0,
                    "history_days": 400,
                }
            )
    return pd.DataFrame(rows)


class TestBuildUniverse:
    def test_exit_close_is_last_close_inside_window(self):
        panel = _panel({"AAAUSDT": 119, "BBBUSDT": 119})
        uni = bu.build(panel, min_volume=1.0, survivorship_free=True)
        assert not uni.empty

        close = panel.pivot_table(index="date", columns="symbol", values="close")
        for _, row in uni.iterrows():
            t = row["date"]
            window = close.loc[
                (close.index > t) & (close.index <= t + pd.Timedelta(days=HOLD_DAYS)),
                row["symbol"],
            ]
            expected = window.ffill().iloc[-1]
            assert row["exit_close"] == pytest.approx(expected), (
                "цена выхода не совпала с последним закрытием внутри окна (t, t+7]"
            )

    def test_entry_price_never_leaks_into_exit(self):
        """ffill идёт только по окну — цена входа в выход просочиться не может."""
        panel = _panel({"AAAUSDT": 119})
        uni = bu.build(panel, min_volume=1.0, survivorship_free=True)

        # В синтетике цена строго растёт, поэтому выход обязан быть выше входа.
        assert (uni["exit_close"] > uni["close"]).all()

    def test_no_delistings_at_the_tail_of_the_sample(self):
        """Хвост выборки, где t+7 выходит за край панели, — НЕ делистинг.

        Именно этот дефект давал 202 ложных делистинга: флаг ловил все
        последние ребалансы живых пар.
        """
        panel = _panel({"AAAUSDT": 119, "BBBUSDT": 119})
        uni = bu.build(panel, min_volume=1.0, survivorship_free=True)

        assert not uni["delisted"].any(), (
            "живые до конца выборки пары помечены делистингом: "
            f"{uni[uni['delisted']][['date', 'symbol']].head().to_dict('records')}"
        )

    def test_delisted_flag_matches_last_bar_rule(self):
        panel = _panel({"AAAUSDT": 119, "DEADUSDT": 60})
        uni = bu.build(panel, min_volume=1.0, survivorship_free=True)

        last_bar = panel.groupby("symbol")["date"].max()
        for _, row in uni.iterrows():
            exit_date = row["date"] + pd.Timedelta(days=HOLD_DAYS)
            assert bool(row["delisted"]) == bool(last_bar[row["symbol"]] < exit_date)

        dead = uni[uni["symbol"] == "DEADUSDT"]
        assert dead["delisted"].any(), "умершая внутри выборки пара не помечена"

    def test_gap_in_trading_is_not_a_delisting(self):
        """Отсутствие бара ровно на дату выхода при живой паре — дырка, не смерть."""
        panel = _panel({"AAAUSDT": 119})
        uni = bu.build(panel, min_volume=1.0, survivorship_free=True)
        assert not uni["delisted"].any()

    def test_output_columns_are_fixed(self):
        panel = _panel({"AAAUSDT": 119})
        uni = bu.build(panel, min_volume=1.0, survivorship_free=True)
        assert list(uni.columns) == [*bu.UNIVERSE_COLUMNS, "fwd_ret_7d"]

    def test_empty_input_gives_empty_frame(self):
        empty = pd.DataFrame(columns=["symbol", "date", "close", "adv", "history_days"])
        empty["date"] = pd.to_datetime(empty["date"], utc=True)
        out = bu.build(empty, min_volume=1.0, survivorship_free=True)
        assert out.empty


# ════════════════════════════════════════════════════════════════
# evaluate_net_alpha: фондирование и издержки
# ════════════════════════════════════════════════════════════════


class TestWeeklyFunding:
    def _series_with_gap(self, symbol: str, rate: float = 0.001) -> pd.DataFrame:
        """Дни 1-5, пропуск 6-10, дни 11-20 — по `rate` в день."""
        start = pd.Timestamp("2024-01-01", tz="UTC")
        days = list(range(1, 6)) + list(range(11, 21))
        return pd.DataFrame(
            {
                "symbol": symbol,
                "date": [start + pd.Timedelta(days=d - 1) for d in days],
                "funding_daily": rate,
            }
        )

    def test_window_is_calendar_not_row_based(self):
        funding = self._series_with_gap("AAAUSDT")
        weekly = ev.weekly_funding(funding)

        first_day = funding["date"].min()
        got = float(weekly.loc[weekly["date"] == first_day, "week"].iloc[0])
        assert got == pytest.approx(0.005), (
            "окно растянулось на дыру: по строкам получилось бы 0.007 "
            f"(семь начислений), календарно — 0.005 (пять дней внутри недели), got={got}"
        )

    def test_matches_resample_reference_per_symbol(self):
        funding = pd.concat(
            [
                self._series_with_gap("AAAUSDT", rate=0.001),
                self._series_with_gap("BBBUSDT", rate=0.002),
            ],
            ignore_index=True,
        )
        weekly = ev.weekly_funding(funding)

        for symbol, group in funding.groupby("symbol"):
            daily = group.set_index("date")["funding_daily"].resample("1D").sum()
            for d in daily.index:
                expected = float(daily.loc[d : d + pd.Timedelta(days=6)].sum())
                row = weekly[(weekly["symbol"] == symbol) & (weekly["date"] == d)]
                assert not row.empty
                assert float(row["week"].iloc[0]) == pytest.approx(expected), (
                    f"{symbol} @ {d}: перепутаны символы или сдвинулось окно"
                )

    def test_symbols_do_not_bleed_into_each_other(self):
        funding = pd.concat(
            [
                self._series_with_gap("AAAUSDT", rate=0.001),
                self._series_with_gap("BBBUSDT", rate=0.002),
            ],
            ignore_index=True,
        )
        weekly = ev.weekly_funding(funding)
        a = weekly[weekly["symbol"] == "AAAUSDT"]["week"]
        b = weekly[weekly["symbol"] == "BBBUSDT"]["week"]
        assert float(b.max()) == pytest.approx(float(a.max()) * 2), (
            "переворот ряда перемешал символы"
        )

    def test_week_constant(self):
        assert ev.FUNDING_WEEK_DAYS == 7


class TestForwardFunding:
    def _calendar(self, tmp_path, duplicate: bool) -> pd.DataFrame:
        start = pd.Timestamp("2024-01-01", tz="UTC")
        rows = [
            {"symbol": "AAAUSDT", "date": start + pd.Timedelta(days=d), "funding_daily": 0.001}
            for d in range(10)
        ]
        if duplicate:
            rows.append(dict(rows[0]))
        return pd.DataFrame(rows)

    def _install(self, tmp_path, monkeypatch, frame: pd.DataFrame):
        pytest.importorskip("pyarrow", reason="parquet-движок не установлен")
        path = tmp_path / "funding.parquet"
        frame.to_parquet(path)
        monkeypatch.setattr(ev, "FUNDING", path)

    def test_duplicate_pair_raises(self, tmp_path, monkeypatch):
        self._install(tmp_path, monkeypatch, self._calendar(tmp_path, duplicate=True))

        start = pd.Timestamp("2024-01-01", tz="UTC")
        data = pd.DataFrame({"symbol": ["AAAUSDT"], "date": [start]})

        with pytest.raises(ValueError, match="размножил строки"):
            ev.forward_funding(data)

    def test_returns_series_aligned_with_input_index(self, tmp_path, monkeypatch):
        self._install(tmp_path, monkeypatch, self._calendar(tmp_path, duplicate=False))

        start = pd.Timestamp("2024-01-01", tz="UTC")
        data = pd.DataFrame(
            {"symbol": ["AAAUSDT", "AAAUSDT"], "date": [start, start + pd.Timedelta(days=1)]},
            index=[17, 42],
        )
        got = ev.forward_funding(data)

        assert isinstance(got, pd.Series), "возвращён numpy-массив — индекс потерян"
        assert list(got.index) == [17, 42]

    def test_missing_file_fails_loudly(self, tmp_path, monkeypatch):
        """Отсутствие календаря — это отказ, а не нулевое фондирование.

        Прежняя версия возвращала здесь нулевой ряд. На пустом каталоге это
        давало правдоподобную таблицу, где строка funding равна нулю, —
        неотличимую от честно нейтрализованной. А фондирование в закрывающем
        прогоне составило 58% всех издержек, то есть молчаливое обнуление
        переворачивало вывод исследования.
        """
        monkeypatch.setattr(ev, "FUNDING", tmp_path / "нет.parquet")
        data = pd.DataFrame({"symbol": ["A"], "date": [pd.Timestamp("2024-01-01", tz="UTC")]})

        with pytest.raises(FileNotFoundError, match="fetch_funding"):
            ev.forward_funding(data)


class TestLegCosts:
    def _rows(self, **over) -> pd.DataFrame:
        base = {
            "spread": [0.001],
            "adv_raw": [1e12],  # участие ≈ 0 → проскальзывания нет
            "rvol_raw": [0.0],
            "delisted": [False],
        }
        base.update({k: [v] for k, v in over.items()})
        return pd.DataFrame(base)

    def test_missing_delisted_column_raises(self):
        """Раньше `.get('delisted', False)` молча обнулял целую статью издержек."""
        rows = self._rows().drop(columns=["delisted"])
        with pytest.raises(KeyError):
            ev.leg_costs(rows, capital_per_coin=1000.0, turnover_rate=1.0)

    def test_spread_cost_is_exactly_one_spread_at_full_turnover(self):
        """Половина спреда на каждую из двух сделок = ровно один спред."""
        spread = 0.001
        rows = self._rows(spread=spread)
        cost = float(ev.leg_costs(rows, capital_per_coin=1.0, turnover_rate=1.0).iloc[0])
        fee = ev.TRADES_PER_REBALANCE * common.TAKER_FEE
        assert cost - fee == pytest.approx(spread), (
            "переименование half_spread/TRADES_PER_REBALANCE изменило число"
        )

    def test_delisting_uses_named_multiplier(self):
        spread = 0.002
        alive = float(
            ev.leg_costs(self._rows(spread=spread), capital_per_coin=1.0, turnover_rate=1.0).iloc[0]
        )
        dead = float(
            ev.leg_costs(
                self._rows(spread=spread, delisted=True), capital_per_coin=1.0, turnover_rate=1.0
            ).iloc[0]
        )
        assert dead - alive == pytest.approx(spread * ev.DELISTING_SPREAD_MULTIPLIER)
        assert pytest.approx(3.0) == ev.DELISTING_SPREAD_MULTIPLIER

    def test_participation_is_capped(self):
        rows = self._rows(adv_raw=1.0, rvol_raw=0.05)
        cost = float(ev.leg_costs(rows, capital_per_coin=1e9, turnover_rate=1.0).iloc[0])
        capped = (
            ev.SLIPPAGE_K * 0.05 * np.sqrt(ev.MAX_PARTICIPATION) * ev.TRADES_PER_REBALANCE * 1.0
        )
        fee = ev.TRADES_PER_REBALANCE * common.TAKER_FEE
        spread_cost = 0.001
        assert cost == pytest.approx(fee + spread_cost + capped)


# ════════════════════════════════════════════════════════════════
# factors: почему rev_7 и size_proxy исключены
# ════════════════════════════════════════════════════════════════


class TestIndependentFactors:
    def test_dependent_factors_are_excluded(self):
        assert "rev_7" not in fx.INDEPENDENT_FACTORS
        assert "size_proxy" not in fx.INDEPENDENT_FACTORS
        assert len(fx.INDEPENDENT_FACTORS) == len(fx.FACTOR_COLUMNS) - 2

    def _ranked_panel(self, seed: int = 3) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n_dates, n_syms = 8, 60
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="7D", tz="UTC")
        rows = []
        for d in dates:
            for i in range(n_syms):
                mom_7 = rng.normal(0.0, 0.1)
                adv_30 = float(np.exp(rng.uniform(10.0, 20.0)))
                rows.append(
                    {
                        "symbol": f"S{i}USDT",
                        "date": d,
                        "mom_7": mom_7,
                        "rev_7": -mom_7,
                        "adv_30": adv_30,
                        "size_proxy": float(np.log(adv_30)),
                    }
                )
        frame = pd.DataFrame(rows)
        return fx.cross_sectional_rank(frame, ["mom_7", "rev_7", "adv_30", "size_proxy"])

    def test_rev7_quintile_is_the_mirror_of_mom7(self):
        """Инвариант, ради которого фактор и исключён из перебора."""
        panel = self._ranked_panel()
        mom = common.quintile_buckets(panel, "mom_7").dropna()
        rev = common.quintile_buckets(panel, "rev_7").dropna()
        mirrored = common.N_BUCKETS - 1 - mom
        assert (rev == mirrored.loc[rev.index]).all(), (
            "rev_7 перестал быть знаковой копией mom_7 — исключение из перебора "
            "больше не обосновано"
        )

    def test_size_proxy_quintile_equals_adv30_quintile(self):
        panel = self._ranked_panel()
        a = common.quintile_buckets(panel, "size_proxy").dropna()
        b = common.quintile_buckets(panel, "adv_30").dropna()
        assert (a == b.loc[a.index]).all(), (
            "size_proxy перестал быть монотонным преобразованием adv_30"
        )


# ════════════════════════════════════════════════════════════════
# common: квинтили и Sharpe
# ════════════════════════════════════════════════════════════════


class TestQuintileBuckets:
    def _frame(self, values_per_date: dict) -> pd.DataFrame:
        rows = []
        for d, values in values_per_date.items():
            for i, v in enumerate(values):
                rows.append({"date": pd.Timestamp(d, tz="UTC"), "symbol": f"S{i}", "x": v})
        return pd.DataFrame(rows)

    def test_too_few_distinct_values_gives_nan(self):
        frame = self._frame({"2024-01-01": [1.0, 1.0, 2.0, 2.0]})  # 2 < N_BUCKETS
        assert common.quintile_buckets(frame, "x").isna().all()

    def test_dropped_by_assign_buckets(self):
        frame = self._frame({"2024-01-01": [1.0, 1.0, 2.0, 2.0]})
        assert common.assign_buckets(frame, "x").empty

    def test_matches_qcut_within_date(self):
        rng = np.random.default_rng(1)
        values = np.round(rng.normal(0.0, 1.0, 50), 2)
        frame = self._frame({"2024-01-01": list(values)})

        got = common.quintile_buckets(frame, "x")
        expected = pd.qcut(frame["x"], common.N_BUCKETS, labels=False, duplicates="drop")
        assert (got == expected).all()

    def test_index_is_preserved(self):
        rng = np.random.default_rng(2)
        frame = self._frame({"2024-01-01": list(rng.normal(0, 1, 40))})
        frame.index = pd.RangeIndex(start=500, stop=540)
        got = common.quintile_buckets(frame, "x")
        assert got.index.equals(frame.index), (
            "позиционная сборка вернулась — корзины разъедутся со строками"
        )

    def test_independent_dates(self):
        rng = np.random.default_rng(3)
        frame = self._frame(
            {
                "2024-01-01": list(rng.normal(0, 1, 30)),
                "2024-01-08": list(rng.normal(100, 1, 30)),  # другой масштаб
            }
        )
        buckets = common.quintile_buckets(frame, "x")
        for _, group in frame.assign(b=buckets).groupby("date"):
            assert set(group["b"].dropna()) == set(range(common.N_BUCKETS))


class TestSharpeAndTstat:
    def test_short_series_is_nan(self):
        s = pd.Series(np.ones(common.MIN_SHARPE_OBS - 1))
        assert np.isnan(common.annualized_sharpe(s))

    def test_zero_std_is_nan(self):
        s = pd.Series(np.ones(50))
        assert np.isnan(common.annualized_sharpe(s))

    def test_nan_std_is_nan(self):
        s = pd.Series([np.nan] * 50)
        assert np.isnan(common.annualized_sharpe(s))

    def test_exact_formula(self):
        rng = np.random.default_rng(5)
        s = pd.Series(rng.normal(0.01, 0.05, 200))
        expected = s.mean() / s.std(ddof=1) * np.sqrt(common.WEEKS_PER_YEAR)
        assert common.annualized_sharpe(s) == pytest.approx(expected)

    def test_min_obs_zero_allows_three_points(self):
        """Совместимость с прежним поведением portfolio_sorts."""
        s = pd.Series([0.01, 0.02, -0.005])
        got = common.annualized_sharpe(s, min_obs=0)
        assert np.isfinite(got)

    def test_tstat_formula(self):
        rng = np.random.default_rng(6)
        s = pd.Series(rng.normal(0.01, 0.05, 100))
        expected = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
        assert common.tstat(s) == pytest.approx(expected)

    def test_tstat_needs_two_points(self):
        assert np.isnan(common.tstat(pd.Series([0.01])))


class TestMonthsForAndTolerance:
    def test_missing_symbol_is_success_with_empty_list(self, monkeypatch):
        monkeypatch.setattr(common, "list_months", lambda *a, **kw: [])
        symbol, months, ok = common.months_for("NOPEUSDT", "1d", "spot")
        assert (symbol, months, ok) == ("NOPEUSDT", [], True)

    def test_archive_failure_is_reported(self, monkeypatch):
        def boom(*a, **kw):
            raise OSError("архив не ответил")

        monkeypatch.setattr(common, "list_months", boom)
        _symbol, months, ok = common.months_for("BTCUSDT", "1d", "spot")
        assert ok is False, "отказ архива неотличим от «перпа не было» — календарь молча урежется"
        assert months == []

    @pytest.mark.parametrize(
        ("failed", "total", "expected"),
        [
            (0, 1000, True),
            (5, 1000, True),  # ровно на границе 0.5%
            (6, 1000, False),
        ],
    )
    def test_failures_within_tolerance(self, failed, total, expected, capsys):
        assert common.failures_within_tolerance("тест", failed, total) is expected
        capsys.readouterr()

    def test_tolerance_constant(self):
        assert pytest.approx(0.005) == common.MAX_FAILURE_SHARE


class TestFetchOneFlags:
    """404 («такого месяца нет») отличается от отказа сети.

    Молча съеденное исключение давало урезанную панель с дырами, которые
    дальше по пайплайну неотличимы от делистинга — то есть сетевой сбой
    смещал результат в сторону отрицательного вывода.
    """

    def test_empty_answer_is_success(self, monkeypatch):
        from research.scripts import build_daily_panel as bdp

        monkeypatch.setattr(bdp, "get_session", lambda: None)
        monkeypatch.setattr(bdp, "fetch_klines", lambda *a, **kw: pd.DataFrame())

        df, ok = bdp.fetch_one(("NOPEUSDT", "2024-01"))
        assert df.empty
        assert ok is True

    def test_exception_is_failure(self, monkeypatch):
        from research.scripts import build_daily_panel as bdp

        def boom(*a, **kw):
            raise OSError("сеть отвалилась")

        monkeypatch.setattr(bdp, "get_session", lambda: None)
        monkeypatch.setattr(bdp, "fetch_klines", boom)

        df, ok = bdp.fetch_one(("BTCUSDT", "2024-01"))
        assert df.empty
        assert ok is False


# ════════════════════════════════════════════════════════════════
# deflated_sharpe: вырожденные входы
# ════════════════════════════════════════════════════════════════


class TestDeflatedSharpe:
    def _series(self, seed: int = 7, n: int = 120) -> pd.Series:
        rng = np.random.default_rng(seed)
        return pd.Series(rng.normal(0.005, 0.03, n))

    def test_single_trial_does_not_give_minus_inf(self):
        res = dw.deflated_sharpe(self._series(), all_sharpes=[1.0])
        assert np.isfinite(res["SR* порог случайности"]), (
            "norm.ppf(1 - 1/1) = -inf: одна попытка ломала формулу"
        )
        assert res["SR* порог случайности"] == pytest.approx(0.0)

    def test_zero_spread_of_trials_does_not_give_nan(self):
        res = dw.deflated_sharpe(self._series(), all_sharpes=[1.0, 1.0, 1.0])
        assert np.isfinite(res["SR* порог случайности"])
        assert not np.isnan(res["DSR"])

    def test_undefined_dsr_is_nan_not_silent_zero(self):
        """Ряд из одного наблюдения: DSR не определён."""
        res = dw.deflated_sharpe(pd.Series([0.01, np.nan]), all_sharpes=[0.5, 1.0, 1.5])
        assert np.isnan(res["DSR"])
        assert "не определ" in dw.verdict(res["DSR"]).lower()

    def test_verdict_reports_undefined_separately(self):
        verdict = dw.verdict(float("nan"))
        assert "не определ" in verdict.lower(), (
            f"вердикт при nan обязан говорить «не определён», получено: {verdict!r}"
        )

    def test_verdict_thresholds(self):
        assert dw.verdict(dw.DSR_REQUIRED + 0.01) == "выше случайного максимума"
        assert dw.verdict((dw.DSR_REQUIRED + dw.DSR_BORDERLINE) / 2) == "на грани"
        assert dw.verdict(0.0) == "НЕ отличим от перебора"

    def test_matches_ml_implementation(self):
        """Две реализации DSR в репозитории не должны разойтись."""
        from crypto_analysis.ml_models.deflated_sharpe import deflated_sharpe_ratio

        series = self._series()
        trials = [0.4, 0.8, 1.2, 1.6]
        mine = dw.deflated_sharpe(series, all_sharpes=trials)

        sr = float(series.mean() / series.std(ddof=1))
        theirs = deflated_sharpe_ratio(
            sr_hat=sr,
            trial_sharpes=[t / np.sqrt(common.WEEKS_PER_YEAR) for t in trials],
            n_obs=len(series),
            skew=float(mine["асимметрия"]),
            kurtosis=float(mine["эксцесс"]),
        )
        assert mine["DSR"] == pytest.approx(theirs, abs=1e-6), (
            "две реализации DSR в репозитории разошлись"
        )

    def test_constants(self):
        assert pytest.approx(0.95) == dw.DSR_REQUIRED
        assert pytest.approx(0.90) == dw.DSR_BORDERLINE
        assert pytest.approx(0.3) == dw.MIN_OOS_SHARPE

    def test_independent_factors_drive_the_search(self):
        import inspect

        src = inspect.getsource(dw)
        assert "INDEPENDENT_FACTORS" in src
        assert "FACTOR_COLUMNS[0]" not in src


# ════════════════════════════════════════════════════════════════
# Стоп-краны: коды возврата main()
# ════════════════════════════════════════════════════════════════


class TestStopValves:
    def test_shortability_thresholds_exist(self):
        from research.scripts import check_shortability as cs

        assert pytest.approx(0.5) == cs.SHORTABLE_MIN_SHARE
        # Допуск по отказам — общий (common.failures_within_tolerance),
        # собственной копии порога в модуле быть не должно.
        assert cs.failures_within_tolerance is common.failures_within_tolerance

    def test_quintile_thresholds_exist(self):
        from research.scripts import shortability_by_quintile as sq

        assert pytest.approx(0.5) == sq.SHORTABLE_MIN_SHARE
        assert pytest.approx(0.3) == sq.MIN_REALISTIC_SHARPE
        assert sq.PRIMARY_SIGNAL

    def test_sanity_return_threshold(self):
        assert pytest.approx(5.0) == bu.SANITY_RETURN

    @pytest.mark.parametrize(
        "module_name",
        [
            "build_universe",
            "check_shortability",
            "shortability_by_quintile",
            "deflated_and_walkforward",
            "build_daily_panel",
            "build_listing_calendar",
            "fetch_funding",
        ],
    )
    def test_main_returns_int(self, module_name):
        """Стоп-кран возможен только если main() возвращает код, а не None."""
        import importlib
        import inspect

        module = importlib.import_module(f"research.scripts.{module_name}")
        assert inspect.signature(module.main).return_annotation is int, (
            f"{module_name}.main не объявляет код возврата — стоп-кран останется декларацией"
        )
        src = inspect.getsource(module.main)
        assert "return 1" in src, f"{module_name}.main никогда не возвращает 1"
