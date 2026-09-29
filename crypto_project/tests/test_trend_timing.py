"""
Попытка 35: `research/scripts/trend_timing.py`.

Спецификация — research/README.md, раздел «Попытка 35: предрегистрация».
Тесты написаны ДО первого прогона на данных и закрепляют правила, на которых
держится вывод:

* счётчик 35 и порог 2.1362; счётчики 31 и 34 не тронуты;
* правила — ровно T2 (паритет с trend_oos._raw_pos), не заглядывают вперёд,
  не проходят через разрыв номинала, без 200 баров — NaN;
* состав — топ-20 по обороту, без привязанных активов и коротких историй,
  меньше 5 допущенных — позиции нет;
* D = Σ v (w − 0.5) r − издержки: эталон — константа, издержки по весам с
  дрейфом, делистинг и закрытие в конце выборки оплачиваются;
* выборки и таблица исходов — как записано, строгие пороги, NaN → 5;
* шаг 1 не видит доходностей; на мартингале t около нуля, на сильном тренде
  выше порога.

Сети и данных здесь нет: всё считается на синтетических кадрах.
"""

from __future__ import annotations

import inspect
import itertools

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.management.commands import trend_oos
from research.scripts import build_universe as bu
from research.scripts import experiment_common as ec
from research.scripts import funding_neutral_sorts as fn
from research.scripts import trend_timing as tt


def _days(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


def _panel(prices: dict[str, np.ndarray], start: str = "2020-01-01") -> pd.DataFrame:
    frames = []
    for symbol, close in prices.items():
        frames.append(
            pd.DataFrame({"symbol": symbol, "date": _days(start, len(close)), "close": close})
        )
    return pd.concat(frames, ignore_index=True)


def _walk(n: int, seed: int, sigma: float = 0.03) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(-0.5 * sigma**2, sigma, n)))


# ════════════════════════════════════════════════════════════════
# Счётчик и порог
# ════════════════════════════════════════════════════════════════


class TestCounter:
    def test_attempt_number(self):
        assert tt.TRIALS_35 == 35

    def test_threshold(self):
        assert tt.trial_threshold() == pytest.approx(2.1362, abs=1e-4)
        assert tt.trial_threshold() == fn.trial_threshold_sigma(35)

    def test_other_counters_untouched(self):
        assert ec.TRIALS_AB == 34
        assert fn.TRIALS_TOTAL == 31

    def test_django_era_diagnostic_threshold(self):
        assert fn.trial_threshold_sigma(tt.TRIALS_WITH_DJANGO) == pytest.approx(2.345, abs=1e-3)


# ════════════════════════════════════════════════════════════════
# Правила
# ════════════════════════════════════════════════════════════════


class TestRules:
    def test_parity_with_t2(self):
        """Каждое правило на дату t — то же, что trend_oos._raw_pos на t+1 (там shift(1))."""
        close = _walk(500, seed=1)
        rules = tt.trend_rules(_panel({"XUSDT": close})).set_index("date")
        daily = pd.Series(close, index=_days("2020-01-01", len(close)))
        for kind, window in trend_oos.CONFIGS:
            ours = rules[f"ts_{window}" if kind == "tsmom" else f"ma_{window}"]
            theirs = trend_oos._raw_pos(daily, kind, window).shift(-1)
            defined = ours.notna() & theirs.notna()
            assert defined.sum() > 250
            assert (ours[defined] == theirs[defined]).all(), (kind, window)

    def test_rule_set_is_t2(self):
        assert [(k, w) for k, w in trend_oos.CONFIGS] == [("tsmom", w) for w in tt.TS_WINDOWS] + [
            ("ma", w) for w in tt.MA_WINDOWS
        ]

    def test_exposure_is_mean_of_eight(self):
        rules = tt.trend_rules(_panel({"XUSDT": _walk(400, seed=2)}))
        full = rules.dropna(subset=["w"])
        assert np.allclose(full["w"], full[list(tt.RULES)].mean(axis=1))
        assert set(np.round(full["w"] * 8).unique()) <= set(range(9))

    def test_nan_until_200_bars(self):
        rules = tt.trend_rules(_panel({"XUSDT": _walk(260, seed=3)}))
        assert rules["w"].iloc[:199].isna().all()
        assert rules["w"].iloc[199:].notna().all()

    def test_ma_window_includes_close_t(self):
        close = _walk(300, seed=4)
        rules = tt.trend_rules(_panel({"XUSDT": close}))
        t = 250
        mean = close[t - 49 : t + 1].mean()
        assert rules["ma_50"].iloc[t] == float(close[t] > mean)

    def test_no_look_ahead(self):
        close = _walk(400, seed=5)
        changed = close.copy()
        changed[301:] *= 3.0
        a = tt.trend_rules(_panel({"XUSDT": close}))
        b = tt.trend_rules(_panel({"XUSDT": changed}))
        cols = [*tt.RULES, "w", "w_lag1"]
        pd.testing.assert_frame_equal(a.loc[:300, cols], b.loc[:300, cols])

    def test_windows_do_not_cross_redenomination(self):
        """После И1 история до разрыва — другой инструмент: окна начинаются заново."""
        old = pd.DataFrame(
            {"symbol": "XUSDT~0", "date": _days("2020-01-01", 300), "close": _walk(300, 6)}
        )
        new = pd.DataFrame(
            {"symbol": "XUSDT", "date": _days("2020-11-01", 150), "close": _walk(150, 7)}
        )
        rules = tt.trend_rules(pd.concat([old, new], ignore_index=True))
        assert rules.loc[rules.symbol == "XUSDT", "w"].isna().all()
        assert rules.loc[rules.symbol == "XUSDT", "ts_20"].iloc[:20].isna().all()

    def test_lag_is_one_bar(self):
        rules = tt.trend_rules(_panel({"XUSDT": _walk(400, seed=8)}))
        assert rules["w_lag1"].iloc[1:].equals(rules["w"].iloc[:-1].set_axis(rules.index[1:]))


# ════════════════════════════════════════════════════════════════
# Состав и веса рукавов
# ════════════════════════════════════════════════════════════════


def _rows(date, n, **overrides):
    base = {
        "date": pd.Timestamp(date, tz="UTC"),
        "history_days": 500,
        "pegged": False,
        "w": 0.5,
        "rvol_30": 0.025,
        "delisted": False,
    }
    rows = []
    for i in range(n):
        row = {**base, "symbol": f"C{i:02d}USDT", "adv_30": float(1000 - i)}
        rows.append(row)
    frame = pd.DataFrame(rows)
    for key, value in overrides.items():
        frame[key] = value
    return frame


class TestMembership:
    def test_top_n_by_turnover(self):
        members, count = tt.select_members(_rows("2024-01-01", 30))
        assert len(members) == tt.TOP_N == 20
        assert list(members["symbol"]) == [f"C{i:02d}USDT" for i in range(20)]
        assert count.iloc[0] == 30

    def test_tie_broken_by_symbol(self):
        rows = _rows("2024-01-01", 25).assign(adv_30=1.0)
        members, _ = tt.select_members(rows)
        assert list(members["symbol"]) == sorted(rows["symbol"])[:20]

    def test_pegged_and_short_history_not_admitted(self):
        rows = _rows("2024-01-01", 25)
        rows.loc[0, "pegged"] = True
        rows.loc[1, "history_days"] = tt.MIN_BARS - 2  # 199 баров
        rows.loc[2, "history_days"] = tt.MIN_BARS - 1  # ровно 200 — допускается
        rows.loc[3, "w"] = np.nan
        members, count = tt.select_members(rows)
        assert "C00USDT" not in set(members.symbol)
        assert "C01USDT" not in set(members.symbol)
        assert "C02USDT" in set(members.symbol)
        assert "C03USDT" not in set(members.symbol)
        assert count.iloc[0] == 22

    def test_fewer_than_five_admitted_no_position(self):
        rows = pd.concat([_rows("2024-01-01", 4), _rows("2024-01-08", 5)], ignore_index=True)
        members, count = tt.select_members(rows)
        assert set(members["date"]) == {pd.Timestamp("2024-01-08", tz="UTC")}
        assert list(count) == [4, 5]

    @pytest.mark.parametrize(
        "symbol",
        [
            "USDCUSDT",
            "PAXGUSDT",
            "XAUTUSDT",
            "RLUSDUSDT",
            "USDEUSDT",
            "BFUSDUSDT",
            "UUSDT",
            "EURIUSDT",
            "GBPUSDT",
            "AUDUSDT",
            "USTUSDT",
            "WBETHUSDT",
            "BETHUSDT",
            "WBTCUSDT",
            "BNSOLUSDT",
            "USDSBUSDT",
            "BKRWUSDT",
            "KGSTUSDT",
            "BULLUSDT",
            "BEARUSDT",
        ],
    )
    def test_pegged_list(self, symbol):
        assert tt.is_pegged(symbol)

    @pytest.mark.parametrize("symbol", ["BTCUSDT", "USTCUSDT", "LUNAUSDT", "UNIUSDT", "SUIUSDT"])
    def test_not_pegged(self, symbol):
        assert not tt.is_pegged(symbol)

    def test_stable_bases_included(self):
        assert bu.STABLE_BASES <= tt.PEGGED_BASES


class TestSleeveWeights:
    def test_inverse_vol_with_cap(self):
        rows = _rows("2024-01-01", 4)
        rows["rvol_30"] = [0.0125, 0.025, 0.05, np.nan]
        v = tt.sleeve_weights(rows)
        expected = np.array([1.0, 1.0, 0.5, tt.SIGMA_REF / tt.DEFAULT_RVOL]) / 4
        assert np.allclose(v, expected)

    def test_equal_weight(self):
        v = tt.sleeve_weights(_rows("2024-01-01", 5), equal_weight=True)
        assert np.allclose(v, 0.2)


# ════════════════════════════════════════════════════════════════
# Портфель
# ════════════════════════════════════════════════════════════════


def _members(dates, w, r, **extra):
    """Состав: dates × монеты; w и r — массивы (даты, монеты)."""
    rows = [
        {
            "date": pd.Timestamp(date, tz="UTC"),
            "symbol": f"C{j}USDT",
            "w": w[i][j],
            "r": r[i][j],
            "rvol_30": 0.025,
            "rvol_raw": 0.025,
            "adv_raw": 1e12,
            "spread": 0.0,
            "delisted": False,
            **extra,
        }
        for i, date in enumerate(dates)
        for j in range(len(w[i]))
    ]
    return pd.DataFrame(rows)


def _cal(dates):
    return pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d in dates])


class TestRunSeries:
    def test_gross_by_hand(self):
        dates = ["2024-01-01"]
        m = _members(dates, [[1.0, 0.0]], [[0.10, -0.20]])
        weekly = tt.run_series(m, m, _cal(dates))
        # v = 0.5 у обеих: 0.5·(1−0.5)·0.10 + 0.5·(0−0.5)·(−0.20) = 0.025 + 0.05
        assert weekly["gross"].iloc[0] == pytest.approx(0.075)
        assert weekly["strategy_gross"].iloc[0] == pytest.approx(0.05)
        assert weekly["benchmark"].iloc[0] == pytest.approx(0.5 * 0.5 * (0.10 - 0.20))

    def test_benchmark_is_constant(self):
        """D на дате t не зависит от экспозиции на других датах: эталон не оценивается."""
        dates = ["2024-01-01", "2024-01-08", "2024-01-15"]
        r = [[0.05, -0.02], [0.03, 0.01], [-0.04, 0.02]]
        a = tt.run_series(m := _members(dates, [[1, 0], [0.5, 0.5], [0, 1]], r), m, _cal(dates))
        b = tt.run_series(m2 := _members(dates, [[1, 0], [0.5, 0.5], [1, 1]], r), m2, _cal(dates))
        assert a["gross"].iloc[:2].equals(b["gross"].iloc[:2])
        assert "mean(" not in inspect.getsource(tt.run_series).split("gross +=")[1].split("\n")[0]

    def test_fee_on_volume_with_drift(self):
        dates = ["2024-01-01", "2024-01-08"]
        m = _members(dates, [[1.0, 1.0], [1.0, 1.0]], [[0.10, 0.0], [0.0, 0.0]])
        weekly = tt.run_series(m, m, _cal(dates), capital=100.0)
        # неделя 1: вход 2 × 50 = 100; неделя 2: C0 дрейфует до 55, цель 50 → продать 5;
        # в конце выборки закрываются 100.
        assert weekly["fee"].iloc[0] == pytest.approx(tt.FEE_SPOT * 100 / 100)
        assert weekly["fee"].iloc[1] == pytest.approx(tt.FEE_SPOT * (5 + 100) / 100)

    def test_exit_from_membership_sells_drifted_value(self):
        dates = ["2024-01-01", "2024-01-08"]
        m = _members(dates, [[1.0, 1.0], [1.0, 1.0]], [[0.10, 0.0], [0.0, 0.0]])
        m = m[~((m.date == pd.Timestamp("2024-01-08", tz="UTC")) & (m.symbol == "C0USDT"))]
        weekly = tt.run_series(
            m, _members(dates, [[1, 1], [1, 1]], [[0.1, 0], [0, 0]]), _cal(dates), capital=100.0
        )
        # C0 выбыл: продаётся 55; C1 — одна в составе, v = 1, цель 100 при дрейфе 50 → +50
        assert weekly["turnover"].iloc[1] == pytest.approx((55 + 50 + 100) / 100)

    def test_delisting_charged_and_closed(self):
        dates = ["2024-01-01", "2024-01-08"]
        m = _members(dates, [[1.0, 1.0], [1.0, 1.0]], [[-0.5, 0.0], [0.0, 0.0]])
        m["spread"] = 0.01
        m.loc[0, "delisted"] = True
        weekly = tt.run_series(m, m, _cal(dates), capital=100.0)
        expected = tt.DELISTING_SPREAD_MULTIPLIER * tt.SPOT_SPREAD_MULTIPLIER * 0.01 * 50
        assert weekly["delisting"].iloc[0] == pytest.approx(expected / 100)
        # закрыта в неделе делистинга по 25 — ребаланс недели 2 покупает C0 заново на 50
        assert weekly["turnover"].iloc[0] == pytest.approx((100 + 25) / 100)

    def test_last_week_closes_everything(self):
        dates = ["2024-01-01"]
        m = _members(dates, [[1.0, 1.0]], [[0.0, 0.0]])
        weekly = tt.run_series(m, m, _cal(dates), capital=100.0)
        assert weekly["turnover"].iloc[0] == pytest.approx(2.0)

    def test_zero_exposure_no_position(self):
        dates = ["2024-01-01"]
        m = _members(dates, [[0.0, 0.0]], [[0.3, -0.3]])
        weekly = tt.run_series(m, m, _cal(dates))
        assert weekly["turnover"].iloc[0] == 0.0
        assert weekly["net"].iloc[0] == pytest.approx(0.5 * -0.5 * 0.3 + 0.5 * -0.5 * -0.3)

    def test_empty_date_is_zero(self):
        dates = ["2024-01-01", "2024-01-08"]
        m = _members(dates[:1], [[0.5, 0.5]], [[0.0, 0.0]])
        weekly = tt.run_series(m, m, _cal(dates))
        assert weekly["gross"].iloc[1] == 0.0
        assert weekly["n"].iloc[1] == 0


# ════════════════════════════════════════════════════════════════
# Выборки и исходы
# ════════════════════════════════════════════════════════════════


def _mondays(start="2018-06-11", end="2026-08-24"):
    return pd.date_range(start, end, freq="7D", tz="UTC")


class TestSamples:
    def test_registered_lengths(self):
        cal = _mondays()
        cuts = tt.samples(cal, cal[0])
        assert {k: len(v) for k, v in cuts.items() if k != "R"} == tt.EXPECTED_WEEKS
        assert cuts["P"][0] == tt.P_START and cuts["P"][-1] == tt.SAMPLE_END
        assert cuts["R"][-1] == tt.R_END
        assert cuts["P_post"][0] == tt.POST_TROUGH_START
        assert cuts["B"][0] == tt.BEAR_START and cuts["B"][-1] == tt.BEAR_END

    def test_short_calendar_is_breakage(self):
        cal = _mondays(end="2026-08-17")
        with pytest.raises(RuntimeError, match="поломка"):
            tt.samples(cal, cal[0])

    def test_short_r_is_breakage(self):
        cal = _mondays()
        with pytest.raises(RuntimeError, match="R"):
            tt.samples(cal, pd.Timestamp("2019-06-03", tz="UTC"))

    def test_r_start_rule(self):
        idx = _mondays("2017-12-25", "2018-03-05")
        count = pd.Series([9, 3, 4, 5, 6, 5, 7, 8, 9, 9, 9], index=idx)
        assert tt.r_start(count) == pd.Timestamp("2018-01-15", tz="UTC")


class TestClassify35:
    thr = 2.0

    @pytest.mark.parametrize(
        ("t_net", "t_gross", "c2", "c3", "expected"),
        [
            (3.0, 3.0, True, True, "1"),
            (3.0, 3.0, False, True, "2а"),
            (3.0, 3.0, False, False, "2а"),
            (3.0, 3.0, True, False, "2б"),
            (1.5, 3.0, True, True, "3"),
            (0.5, 3.0, True, True, "3"),
            (1.5, 1.5, True, True, "4"),
            (1.0, 1.5, True, True, "5"),  # порог 1 строгий
            (2.0, 2.0, True, True, "4"),  # t ровно на пороге — не значим
            (float("nan"), float("nan"), True, True, "5"),
            (-2.0, -2.0, True, True, "5"),
        ],
    )
    def test_table(self, t_net, t_gross, c2, c3, expected):
        assert tt.classify35(t_net, t_gross, c2, c3, threshold=self.thr)[0] == expected

    def test_exhaustive(self):
        grid = [-1.0, 0.5, 1.0, 1.5, 2.0, 2.5, float("nan")]
        seen = set()
        for tn, tg, c2, c3 in itertools.product(grid, grid, (True, False), (True, False)):
            outcome, label = tt.classify35(tn, tg, c2, c3, threshold=self.thr)
            assert outcome in {"1", "2а", "2б", "3", "4", "5"} and label
            seen.add(outcome)
        assert seen == {"1", "2а", "2б", "3", "4", "5"}

    def test_default_threshold_is_35(self):
        assert tt.classify35(2.13, 2.13, True, True)[0] == "4"
        assert tt.classify35(2.14, 2.14, True, True)[0] == "1"

    def test_strict_conditions_in_verdict(self):
        src = inspect.getsource(tt.verdict)
        assert "t_post > ec.T_WEAK" in src
        assert "mean_r > 0" in src

    def test_exit_code(self):
        assert tt.exit_code("1") == 0
        for outcome in ("2а", "2б", "3", "4", "5"):
            assert tt.exit_code(outcome) == 1


class TestStepOneGuard:
    def test_sanity_refuses_returns(self):
        data = pd.DataFrame({"fwd_ret_7d": [0.1]})
        with pytest.raises(RuntimeError, match="доходности"):
            tt.sanity(data, None, pd.DataFrame(), pd.Series(dtype=float), None, {})


# ════════════════════════════════════════════════════════════════
# Статистика на синтетике (фиксированные сиды)
# ════════════════════════════════════════════════════════════════


def _gross_t(prices: dict[str, np.ndarray]) -> float:
    """t обычная gross D по понедельникам на синтетических ценах."""
    panel = _panel(prices)
    rules = tt.trend_rules(panel)
    panel = panel.merge(rules[["symbol", "date", "w"]], on=["symbol", "date"])
    panel["lr"] = np.log(panel["close"] / panel.groupby("symbol")["close"].shift())
    panel["rvol_30"] = panel.groupby("symbol")["lr"].transform(lambda s: s.rolling(30).std())
    panel["r"] = panel.groupby("symbol")["close"].shift(-7) / panel["close"] - 1.0
    weekly = panel[(panel["date"].dt.weekday == 0)].dropna(subset=["w", "r", "rvol_30"])
    weekly = weekly.assign(v=tt.sleeve_weights(weekly))
    d = (weekly["v"] * (weekly["w"] - tt.BENCHMARK) * weekly["r"]).groupby(weekly["date"]).sum()
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


class TestStatistics:
    def test_martingale_centered(self):
        """Под мартингалом E[(w − 0.5) r] = 0: w известна на t. Заглядывание вперёд
        сдвинуло бы t на единицы; порог — 3.5 стандартные ошибки среднего."""
        sims = 60
        ts = []
        for seed in range(sims):
            rng = np.random.default_rng(1000 + seed)
            prices = {}
            for j in range(6):
                simple = rng.normal(0.0, 0.04, 1800)
                prices[f"C{j}USDT"] = 100.0 * np.cumprod(1.0 + simple)
            ts.append(_gross_t(prices))
        assert abs(np.mean(ts)) < 3.5 / np.sqrt(sims)

    def test_strong_trend_detected(self):
        rng = np.random.default_rng(35)
        days = 1800
        regime = np.where((np.arange(days) // 150) % 2 == 0, 1.0, -1.0)
        prices = {}
        for j in range(6):
            simple = 0.012 * regime + rng.normal(0.0, 0.03, days)
            prices[f"C{j}USDT"] = 100.0 * np.cumprod(1.0 + simple)
        assert _gross_t(prices) > tt.trial_threshold()


class TestPowerScript:
    """Таблицы мощности считаются векторными копиями правила t — они совпадают с ec."""

    def test_vector_t_matches_rule(self):
        from research.scripts import power_trend_timing as pw

        x = np.random.default_rng(9).normal(0.01, 1.0, (3, 286))
        for row in x:
            s = pd.Series(row)
            assert pw.t_plain(row) == pytest.approx(ec.tstat(s), rel=1e-9)
            assert pw.t_hac(row) == pytest.approx(ec.hac_tstat(s), rel=1e-9)
            assert pw.t_rule(row) == pytest.approx(ec.verdict_t(s), rel=1e-9)

    def test_calendar_matches_module(self):
        from research.scripts import power_trend_timing as pw

        assert len(pw.P_DATES) == tt.EXPECTED_WEEKS["P"]
        assert pw.P_DATES[pw.POST_TROUGH].tz_localize("UTC") == tt.POST_TROUGH_START
        assert len(pw.P_DATES) - pw.POST_TROUGH == tt.EXPECTED_WEEKS["P_post"]
        assert pw.P_DATES[pw.BEAR[0]].tz_localize("UTC") == tt.BEAR_START
        assert pw.P_DATES[pw.BEAR[1]].tz_localize("UTC") == tt.BEAR_END


class TestDiagnosticsAfterReview:
    """Дефекты диагностики, найденные ревью после шага 2; вердикт они не меняют.
    Тесты написаны до исправления и падают на старом коде (там функций не было,
    а вклад LUNA искался по символу LUNAUSDT~1, которого нет: инструмент до
    разрыва называется LUNAUSDT~0)."""

    def test_event_contribution_finds_pre_break_instrument(self):
        members = pd.DataFrame(
            {
                "date": [pd.Timestamp("2022-05-09", tz="UTC")] * 2,
                "symbol": ["LUNAUSDT~0", "BTCUSDT"],
                "base": ["LUNAUSDT", "BTCUSDT"],
                "w": [0.0, 1.0],
                "r": [-1.0, 0.0],
                "rvol_30": [0.05, 0.025],
            }
        )
        out = dict(
            tt.event_contributions(members, (("LUNAUSDT", "2022-05-09"), ("FTTUSDT", "2022-11-07")))
        )
        v = min(tt.SIGMA_REF / 0.05, 1.0) / 2
        assert out["LUNAUSDT 2022-05-09"] == pytest.approx(v * (0.0 - 0.5) * -1.0)
        assert out["FTTUSDT 2022-11-07"] is None  # не в составе — печатается явно

    def test_top_weeks_reported_when_sum_negative(self):
        s = pd.Series([0.03, -0.05, 0.01, -0.02, 0.005])
        top = tt.top_weeks(s, ks=(1, 2))
        assert top[1] == pytest.approx(0.03)
        assert top[2] == pytest.approx(0.04)
