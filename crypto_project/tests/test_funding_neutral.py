"""
Эксперимент о нейтральности по фондированию: `research/scripts/funding_neutral_sorts.py`.

Проверяется не «функция что-то вернула», а ровно те свойства, на которых
держится ВЫВОД эксперимента:

* подход А обязан отдавать ноль там, где доходность по построению и есть
  наклон по фондированию, и обязан находить настоящий спред, если его туда
  положили; иначе атрибуция подтвердит любую гипотезу;
* веса подхода Б обязаны уравнивать фондирование ног точно и суммироваться в
  единицу — приблизительная нейтрализация оставила бы ту самую статью
  издержек, ради которой всё и затевалось;
* невыполнимое ограничение обязано давать ПРОПУСК даты, а не молчаливую
  подгонку: конструкция, которая всегда что-то возвращает, не отвечает на
  вопрос, бывает ли нейтрализация невозможной;
* порог на множественное тестирование обязан расти с числом попыток — это
  31-я попытка, и порог 26-й здесь неуместен.

Сети и данных здесь нет: всё считается на синтетических кадрах.
"""

from __future__ import annotations

import inspect
import itertools
import sys

import numpy as np
import pandas as pd
import pytest

from research.scripts import deflated_and_walkforward as dw
from research.scripts import evaluate_net_alpha as ev
from research.scripts import factors as fx
from research.scripts import funding_neutral_sorts as fn

# ════════════════════════════════════════════════════════════════
# Синтетические кадры
# ════════════════════════════════════════════════════════════════

# Ставки фондирования: ноги пересекаются по диапазону, значит общая ставка
# достижима. Лонг — монеты 0 и 1 (нижний квинтиль), шорт — 8 и 9 (верхний).
FEASIBLE = [0.0040, 0.0010, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.0030, 0.0005]

# Тот самый структурный наклон в предельном виде: весь лонг-квинтиль платит
# больше, чем весь шорт-квинтиль получает, и общей ставки не существует.
INFEASIBLE = [0.0010, 0.0012, 0.003, 0.003, 0.003, 0.003, 0.003, 0.003, 0.0090, 0.0100]


def _frame(funding_rows: list[list[float]]) -> pd.DataFrame:
    """Вселенная из десяти монет: строка на дату, значение на монету.

    Колонки ровно те, которых требует модель издержек evaluate_net_alpha, —
    иначе тест проверял бы упрощённую копию пайплайна, а не сам пайплайн.
    """
    dates = pd.date_range("2024-01-01", periods=len(funding_rows), freq="7D", tz="UTC")
    rows = [
        {
            "date": date,
            "symbol": f"C{i:02d}USDT",
            "signal": float(i),
            "ret": 0.010 - 0.002 * i,
            "funding_week": funding,
            "shortable": True,
            "spread": 0.001,
            "adv_raw": 5_000_000.0,
            "rvol_raw": 0.03,
            "delisted": False,
        }
        for date, row in zip(dates, funding_rows, strict=True)
        for i, funding in enumerate(row)
    ]
    return pd.DataFrame(rows)


def _legs(funding: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Две ноги одной даты из общего ряда ставок: монеты 0-1 и 8-9."""
    frame = _frame([funding])
    return frame.iloc[:2].copy(), frame.iloc[8:].copy()


def _synthetic_universe(n_dates: int = 120, n_symbols: int = 12, seed: int = 5) -> pd.DataFrame:
    """Вселенная на несколько лет: слабый наклон по фондированию плюс шум.

    Наклон нарочно слабее шума, иначе квинтили не пересекались бы по ставкам
    ни на одной дате и прогон упёрся бы в пропуски, не дойдя до walk-forward.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_dates, freq="7D", tz="UTC")
    rows = [
        {
            "date": date,
            "symbol": f"C{i:02d}USDT",
            "upside_vol": float(i),
            "ret": float(rng.normal(0.0, 0.05)),
            "funding_week": float(0.002 + 0.0003 * i + rng.normal(0.0, 0.002)),
            "shortable": True,
            "spread": 0.001,
            "adv_raw": 5_000_000.0,
            "rvol_raw": 0.03,
            "delisted": False,
        }
        for date in dates
        for i in range(n_symbols)
    ]
    return pd.DataFrame(rows)


def _weekly_series(n: int = 200, seed: int = 7) -> tuple[pd.Series, pd.Series]:
    """Недельный ряд ставок фондирования и шума к нему."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2021-01-04", periods=n, freq="7D", tz="UTC")
    spread = pd.Series(rng.normal(0.003, 0.0015, n), index=index)
    noise = pd.Series(rng.normal(0.0, 0.005, n), index=index)
    return spread, noise


# ════════════════════════════════════════════════════════════════
# Подход А: апостериорная атрибуция
# ════════════════════════════════════════════════════════════════


class TestNeweyWest:
    def test_coefficients_match_plain_ols(self):
        """HAC меняет ошибки, а не оценки: коэффициенты обязаны совпасть с МНК."""
        rng = np.random.default_rng(3)
        x = rng.normal(0, 1, 120)
        y = 0.5 + 2.0 * x + rng.normal(0, 0.3, 120)
        fit = fn.ols_newey_west(y, x)
        slope, intercept = np.polyfit(x, y, 1)
        assert fit["alpha"] == pytest.approx(intercept)
        assert fit["beta"] == pytest.approx(slope)

    def test_r2_matches_squared_correlation(self):
        rng = np.random.default_rng(4)
        x = rng.normal(0, 1, 150)
        y = 1.0 * x + rng.normal(0, 1, 150)
        fit = fn.ols_newey_west(y, x)
        assert fit["r2"] == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)

    @pytest.mark.parametrize(("n_obs", "lags"), [(1, 0), (50, 3), (200, 4), (1000, 6)])
    def test_lag_rule(self, n_obs, lags):
        """Правило Newey & West (1994): L = 4 * (T/100)^(2/9)."""
        assert fn.newey_west_lags(n_obs) == lags

    def test_degenerate_input_is_nan_not_crash(self):
        fit = fn.ols_newey_west(np.array([0.1, 0.2]), np.array([1.0, 2.0]))
        assert np.isnan(fit["alpha"])
        assert np.isnan(fit["t_alpha"])


class TestFundingAttribution:
    def test_pure_tilt_gives_statistically_zero_alpha(self):
        """Доходность ПО ПОСТРОЕНИЮ равна наклону: очищать нечего."""
        spread, noise = _weekly_series()
        gross = 1.6 * spread + noise
        fit = fn.funding_attribution(gross, spread)

        assert fit["alpha"] == pytest.approx(0.0, abs=0.0015)
        assert abs(fit["t_alpha"]) < 2.0, "альфа нашлась там, где её нет по построению"
        assert fit["beta"] == pytest.approx(1.6, abs=0.3)
        assert fit["среднее gross"] == pytest.approx(fit["alpha"] + fit["вклад наклона"])

    def test_real_spread_on_top_of_the_tilt_is_recovered(self):
        """Поверх наклона положен настоящий спред — alpha обязана его вернуть."""
        spread, noise = _weekly_series()
        tilt_only = 1.6 * spread + noise
        with_alpha = 0.004 + tilt_only

        base = fn.funding_attribution(tilt_only, spread)
        found = fn.funding_attribution(with_alpha, spread)

        assert found["alpha"] == pytest.approx(0.004, abs=0.0015)
        assert found["t_alpha"] > 2.0
        # Сдвиг ряда на константу двигает ровно свободный член и ничего больше.
        assert found["alpha"] - base["alpha"] == pytest.approx(0.004)
        assert found["beta"] == pytest.approx(base["beta"])

    def test_variance_share_is_the_r_squared(self):
        """Доля дисперсии, объяснённая фондированием, — это и есть R-квадрат."""
        spread, noise = _weekly_series()
        fit = fn.funding_attribution(1.6 * spread + noise, spread)
        assert 0.0 < fit["r2"] < 1.0
        assert fit["r2"] == pytest.approx(np.corrcoef(1.6 * spread + noise, spread)[0, 1] ** 2)

    def test_short_sample_is_refused(self):
        spread, noise = _weekly_series(n=fn.MIN_REGRESSION_OBS - 1)
        fit = fn.funding_attribution(spread + noise, spread)
        assert np.isnan(fit["alpha"])
        assert fit["недель"] == fn.MIN_REGRESSION_OBS - 1


# ════════════════════════════════════════════════════════════════
# Подход Б: веса, уравнивающие фондирование
# ════════════════════════════════════════════════════════════════


class TestNeutralWeights:
    @pytest.mark.parametrize("seed", range(8))
    def test_constraints_hold_exactly(self, seed):
        rng = np.random.default_rng(seed)
        size = int(rng.integers(3, 40))
        funding = rng.normal(0.002, 0.0015, size)
        low, high = funding.min(), funding.max()
        target = low + (high - low) * float(rng.uniform(0.05, 0.95))

        weights = fn.neutral_weights(funding, target)
        assert weights is not None
        assert weights.sum() == pytest.approx(1.0)
        assert weights.min() >= -fn.WEIGHT_TOL
        assert float(weights @ funding) == pytest.approx(target, abs=1e-12)

    def test_target_at_the_equal_weighted_rate_keeps_equal_weights(self):
        """Если цель уже достигнута равными весами, двигать их незачем."""
        funding = np.array([0.001, 0.002, 0.004, 0.005])
        weights = fn.neutral_weights(funding, funding.mean())
        assert weights == pytest.approx(np.full(4, 0.25))

    def test_weights_stay_as_close_to_equal_as_the_constraint_allows(self):
        """Решение обязано быть не хуже любой другой допустимой точки."""
        rng = np.random.default_rng(11)
        funding = rng.normal(0.002, 0.001, 12)
        target = float(np.quantile(funding, 0.7))
        weights = fn.neutral_weights(funding, target)
        assert weights is not None
        objective = float(((weights - 1 / 12) ** 2).sum())

        for _ in range(200):
            other = rng.random(12)
            other /= other.sum()
            # Допустимую точку строим смешиванием со случайным решением той же
            # системы: произвольный вектор ограничению по фондированию не удовлетворяет.
            shift = target - float(other @ funding)
            direction = funding - funding.mean()
            scale = shift / float(direction @ direction)
            candidate = other + scale * direction
            if candidate.min() < 0:
                continue
            assert objective <= float(((candidate - 1 / 12) ** 2).sum()) + 1e-12

    def test_impossible_target_returns_none(self):
        """Неотрицательные веса не выведут среднее за пределы [min f, max f]."""
        funding = np.array([0.001, 0.002, 0.003])
        assert fn.neutral_weights(funding, 0.010) is None
        assert fn.neutral_weights(funding, -0.001) is None

    def test_identical_rates_allow_only_that_rate(self):
        funding = np.array([0.002, 0.002, 0.002])
        assert fn.neutral_weights(funding, 0.002) == pytest.approx(np.full(3, 1 / 3))
        assert fn.neutral_weights(funding, 0.003) is None

    def test_target_at_the_boundary_concentrates_on_one_name(self):
        funding = np.array([0.001, 0.002, 0.003])
        weights = fn.neutral_weights(funding, 0.003)
        assert weights == pytest.approx(np.array([0.0, 0.0, 1.0]), abs=1e-12)

    def test_nan_rates_are_refused(self):
        assert fn.neutral_weights(np.array([0.001, np.nan]), 0.001) is None
        assert fn.neutral_weights(np.array([0.001, 0.002]), np.nan) is None


class TestCommonTarget:
    def test_anchor_is_inside_both_ranges(self):
        long_f = np.array([0.001, 0.004])
        short_f = np.array([0.0005, 0.003])
        target = fn.common_funding_target(long_f, short_f)
        assert target is not None
        assert long_f.min() <= target <= long_f.max()
        assert short_f.min() <= target <= short_f.max()

    def test_disjoint_ranges_have_no_target(self):
        assert fn.common_funding_target(np.array([0.005, 0.006]), np.array([0.001, 0.002])) is None

    def test_touching_ranges_give_the_single_common_point(self):
        target = fn.common_funding_target(np.array([0.002, 0.004]), np.array([0.001, 0.002]))
        assert target == pytest.approx(0.002)

    def test_empty_leg_has_no_target(self):
        assert fn.common_funding_target(np.array([]), np.array([0.001])) is None


class TestNeutralLegs:
    def test_legs_are_equalized_and_weights_sum_to_one(self):
        long_rows, short_rows = _legs(FEASIBLE)
        legs = fn.neutral_legs(long_rows, short_rows)

        assert legs.reason is None
        assert legs.long_w.sum() == pytest.approx(1.0)
        assert legs.short_w.sum() == pytest.approx(1.0)
        assert legs.long_w.min() >= -fn.WEIGHT_TOL
        assert legs.short_w.min() >= -fn.WEIGHT_TOL

        long_rate = float((legs.long_w * long_rows.set_index("symbol")["funding_week"]).sum())
        short_rate = float((legs.short_w * short_rows.set_index("symbol")["funding_week"]).sum())
        assert long_rate == pytest.approx(short_rate, abs=1e-12)

    def test_impossible_constraint_is_a_skip_not_a_fit(self):
        long_rows, short_rows = _legs(INFEASIBLE)
        legs = fn.neutral_legs(long_rows, short_rows)

        assert legs.reason == fn.SKIP_NO_OVERLAP
        assert legs.long_w is None
        assert legs.short_w is None

    def test_empty_leg_is_its_own_reason(self):
        long_rows, short_rows = _legs(FEASIBLE)
        legs = fn.neutral_legs(long_rows.iloc[:0], short_rows)
        assert legs.reason == fn.SKIP_EMPTY_LEG


class TestWeightTurnover:
    def test_first_rebalance_is_a_full_entry(self):
        dates = list(pd.date_range("2024-01-01", periods=1, freq="7D", tz="UTC"))
        weights = {dates[0]: pd.Series({"A": 0.5, "B": 0.5})}
        assert fn.weight_turnover(weights, dates).iloc[0] == pytest.approx(1.0)

    def test_unchanged_weights_cost_nothing(self):
        dates = list(pd.date_range("2024-01-01", periods=2, freq="7D", tz="UTC"))
        held = pd.Series({"A": 0.5, "B": 0.5})
        rates = fn.weight_turnover({dates[0]: held, dates[1]: held.copy()}, dates)
        assert rates.iloc[1] == pytest.approx(0.0)

    def test_matches_the_set_based_measure_on_equal_weights(self):
        """Обобщение ev.turnover обязано совпадать с ним там, где тот применим."""
        dates = list(pd.date_range("2024-01-01", periods=2, freq="7D", tz="UTC"))
        first = pd.Series({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
        second = pd.Series({"A": 0.25, "B": 0.25, "E": 0.25, "F": 0.25})
        rates = fn.weight_turnover({dates[0]: first, dates[1]: second}, dates)
        sets = ev.turnover({dates[0]: set(first.index), dates[1]: set(second.index)})
        assert rates.iloc[1] == pytest.approx(sets.iloc[1])

    def test_skipped_week_makes_the_next_entry_full(self):
        """Пропуск — это выход в кэш, и следующий вход платится целиком."""
        dates = list(pd.date_range("2024-01-01", periods=3, freq="7D", tz="UTC"))
        held = pd.Series({"A": 0.5, "B": 0.5})
        rates = fn.weight_turnover({dates[0]: held, dates[2]: held.copy()}, dates)
        assert dates[1] not in rates.index
        assert rates.loc[dates[2]] == pytest.approx(1.0)


class TestNeutralWeekly:
    def test_funding_leg_difference_is_zeroed(self):
        weekly, skipped = fn.neutral_weekly(_frame([FEASIBLE, FEASIBLE]), "signal")
        assert not skipped
        assert len(weekly) == 2
        assert weekly["funding"].abs().max() == pytest.approx(0.0, abs=1e-12)

    def test_skipped_date_is_counted_and_dropped(self):
        frame = _frame([FEASIBLE, INFEASIBLE])
        weekly, skipped = fn.neutral_weekly(frame, "signal")

        assert len(weekly) == 1
        assert skipped[fn.SKIP_NO_OVERLAP] == 1
        assert sum(skipped.values()) == 1
        # Дата не просто отсутствует в отчёте — она не подогнана втихую.
        assert weekly.index[0] == frame["date"].min()

    def test_costs_are_charged_on_entry_and_net_follows_from_them(self):
        """Первая неделя — полный вход, вторая без перекладки: платить не за что."""
        weekly, _ = fn.neutral_weekly(_frame([FEASIBLE, FEASIBLE]), "signal")
        assert weekly["fee"].iloc[0] > 0
        assert weekly["spread"].iloc[0] > 0
        assert weekly["cost"].iloc[0] > 0
        assert weekly["turnover"].iloc[1] == pytest.approx(0.0)
        assert weekly["fee"].iloc[1] == pytest.approx(0.0)
        assert weekly["net"].equals(weekly["gross"] - weekly["cost"])

    def test_report_is_readable_by_the_base_measure(self):
        """Колонки те же, что у ev.run, поэтому ev.describe читает результат как есть."""
        weekly, _ = fn.neutral_weekly(_frame([FEASIBLE, FEASIBLE]), "signal")
        described = ev.describe("нейтральная", weekly)
        assert described["вариант"] == "нейтральная"
        assert described["недель"] == 2
        assert described["фондирование"].endswith("%")

    def test_sign_flips_the_legs(self):
        frame = _frame([FEASIBLE, FEASIBLE])
        straight, _ = fn.neutral_weekly(frame, "signal", sign=1)
        flipped, _ = fn.neutral_weekly(frame, "signal", sign=-1)
        assert straight["gross"].mean() == pytest.approx(-flipped["gross"].mean())

    def test_all_dates_skipped_gives_an_empty_report(self):
        weekly, skipped = fn.neutral_weekly(_frame([INFEASIBLE, INFEASIBLE]), "signal")
        assert weekly.empty
        assert skipped[fn.SKIP_NO_OVERLAP] == 2
        assert "net" in weekly.columns

    def test_effective_names_never_exceed_the_nominal_count(self):
        weekly, _ = fn.neutral_weekly(_frame([FEASIBLE, FEASIBLE]), "signal")
        assert (weekly["eff_n"] <= weekly["n"] + 1e-9).all()


# ════════════════════════════════════════════════════════════════
# Множественное тестирование и заранее объявленный вердикт
# ════════════════════════════════════════════════════════════════


class TestTrialThreshold:
    def test_thirty_one_trials_demand_more_than_twenty_six(self):
        """Это 31-я попытка: порог 26-й здесь уже не годится."""
        assert fn.trial_threshold_sigma(31) > fn.trial_threshold_sigma(26)

    def test_published_threshold_for_twenty_six_trials(self):
        """Опубликованное значение прошлого этапа: 2.01 сигмы при 26 попытках."""
        assert fn.trial_threshold_sigma(26) == pytest.approx(2.01, abs=0.01)

    def test_threshold_for_the_declared_trial_count(self):
        assert fn.trial_threshold_sigma(fn.TRIALS_TOTAL) == pytest.approx(2.09, abs=0.01)
        assert fn.TRIALS_TOTAL > fn.TRIALS_REFERENCE

    def test_monotone_in_the_number_of_trials(self):
        values = [fn.trial_threshold_sigma(n) for n in range(2, 200)]
        assert all(b > a for a, b in itertools.pairwise(values))

    def test_single_trial_has_no_selection_penalty(self):
        assert fn.trial_threshold_sigma(1) == 0.0

    def test_formula_matches_the_dsr_benchmark(self):
        """Та же формула, что в deflated_and_walkforward, без домножения на разброс."""
        series = pd.Series(np.linspace(-0.01, 0.02, 120))
        sharpes = list(np.linspace(0.1, 1.5, 26))
        result = dw.deflated_sharpe(series, sharpes)
        scale = float(np.std(np.array(sharpes) / np.sqrt(52), ddof=1))
        expected = fn.trial_threshold_sigma(26) * scale * np.sqrt(52)
        assert result["SR* порог случайности"] == pytest.approx(expected)


class TestVerdict:
    def test_t_below_the_threshold_does_not_pass(self):
        assert fn.passes_multiple_testing(2.0, 31) is False
        assert fn.passes_multiple_testing(2.5, 31) is True
        assert fn.passes_multiple_testing(float("nan"), 31) is False

    def test_spread_survives_only_with_size_and_significance(self):
        assert fn.spread_survived(0.0076, 0.0070, 3.0) is True
        # Величина сохранилась, значимости нет.
        assert fn.spread_survived(0.0076, 0.0070, 1.0) is False
        # Значимость есть, величина растворилась.
        assert fn.spread_survived(0.0076, 0.0010, 3.0) is False

    def test_nothing_survives_a_non_positive_base(self):
        assert fn.spread_survived(-0.001, 0.005, 5.0) is False

    def test_all_three_outcomes_are_distinguished(self):
        """Исходов три, а не два: провал по величине и по значимости — разное.

        Первая версия печатала одно сообщение на оба провала и на реальных
        данных заявила «спред исчез, он и есть премия за шорт карри» при
        сохранившихся 81% величины. Из провала по значимости такой вывод
        не следует: он говорит лишь о нехватке истории на цену перебора.
        """
        survived = fn.verdict_text(0.0087, 0.0071, 5.0)
        assert "ВЫЖИЛ" in survived
        assert "открывается заново" in survived

        # Величина растворилась — содержательный исход про премию за карри.
        gone = fn.verdict_text(0.0087, 0.0010, 5.0)
        assert "ИСЧЕЗ" in gone
        assert "карри" in gone

        # Величина сохранилась, значимости не хватает — исход про мощность.
        weak = fn.verdict_text(0.0087, 0.0071, 1.99)
        assert "ЗНАЧИМОСТИ НЕ ХВАТАЕТ" in weak
        assert "недоказуем" in weak
        assert "ИСЧЕЗ" not in weak, (
            "нельзя объявлять спред премией за карри, когда провалилась только значимость"
        )

    def test_real_run_numbers_do_not_claim_carry(self):
        """Числа реального прогона: 0.873% -> 0.711% при t 1.99 и пороге 2.09."""
        text = fn.verdict_text(0.00873, 0.00711, 1.99)
        assert "ЗНАЧИМОСТИ НЕ ХВАТАЕТ" in text
        assert "81%" in text

    def test_survival_share_is_declared_up_front(self):
        assert pytest.approx(0.5) == fn.SURVIVAL_SHARE


class TestStopValve:
    def test_main_returns_a_code(self):
        assert inspect.signature(fn.main).return_annotation is int
        assert "return 1" in inspect.getsource(fn.main)

    def test_oos_threshold_is_shared_with_the_main_stop_valve(self):
        """Порог не копируется: две ветки исследования судятся одной меркой."""
        assert "dw.MIN_OOS_SHARPE" in inspect.getsource(fn.main)
        assert pytest.approx(0.3) == dw.MIN_OOS_SHARPE

    def test_walk_forward_constants_are_imported_not_redefined(self):
        source = inspect.getsource(fn)
        assert "dw.MIN_TRAIN_WEEKS" in source
        assert "dw.PURGE_WEEKS" in source
        assert "dw.N_FOLDS" in source


class TestEndToEnd:
    """Прогон main() целиком на синтетике: ни сети, ни файлов вселенной."""

    def test_main_prints_both_approaches_and_pulls_the_stop_valve(
        self, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.setattr(ev, "prepare", lambda: (_synthetic_universe(), pd.DataFrame()))
        monkeypatch.setattr(fx, "INDEPENDENT_FACTORS", ("upside_vol",))
        monkeypatch.setattr(dw, "MIN_TRAIN_WEEKS", 40)
        monkeypatch.setattr(dw, "N_FOLDS", 3)
        monkeypatch.setattr(fn, "OUT", tmp_path)
        monkeypatch.setattr(sys, "argv", ["funding_neutral_sorts"])

        # Доходности в синтетике нулевые, издержки положительные: net заведомо
        # отрицателен, и стоп-кран обязан сработать.
        assert fn.main() == 1

        printed = capsys.readouterr().out
        assert "подход А" in printed
        assert "подход Б" in printed
        assert "пропущено дат" in printed
        assert "порог Bailey-Lopez de Prado" in printed
        assert "СТОП-КРАН СРАБОТАЛ" in printed
        assert (tmp_path / "funding_neutral_weekly.csv").exists()
        assert (tmp_path / "funding_neutral_oos.csv").exists()
