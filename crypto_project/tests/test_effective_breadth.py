"""
Эффективная ширина кросс-секции: `research/scripts/effective_breadth.py`.

B_eff — число, от которого зависит весь план: оно задаёт требуемый IC, а
значит и то, запускается ли кросс-секционная программа вообще. Ошибка здесь
не выглядит ошибкой — она выглядит открытием, поэтому формула закреплена в
трёх точках (rho = 0 даёт N, rho = 1 даёт 1, монотонное убывание по rho) и
в объявленной заранее контрольной точке rho = 0.12, N = 250 -> B_eff ~ 8.

Отдельно закреплено вырождение: после вычитания равновзвешенного среднего по
ТОЙ ЖЕ выборке средняя внедиагональная корреляция уходит к -1/(N-1), и
знаменатель формулы обращается в ноль. Честный ответ там nan, а не гигантская
ширина — именно такое «открытие» и ловит предупреждение о правдоподобии.

Сеть здесь не трогается: всё считается на синтетике.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from research.scripts import effective_breadth as eb

# ════════════════════════════════════════════════════════════════
# Формула ширины
# ════════════════════════════════════════════════════════════════


class TestEffectiveBreadth:
    @pytest.mark.parametrize("n_coins", [2, 10, 50, 250])
    def test_zero_correlation_gives_n(self, n_coins):
        assert eb.effective_breadth(n_coins, 0.0) == pytest.approx(float(n_coins))

    @pytest.mark.parametrize("n_coins", [2, 10, 50, 250])
    def test_unit_correlation_gives_one(self, n_coins):
        assert eb.effective_breadth(n_coins, 1.0) == pytest.approx(1.0)

    def test_monotone_decreasing_in_rho(self):
        grid = np.linspace(0.0, 1.0, 41)
        values = [eb.effective_breadth(250, rho) for rho in grid]
        diffs = np.diff(values)
        assert (diffs < 0).all(), "ширина обязана убывать с ростом корреляции"

    def test_control_point(self):
        """Объявленная заранее сверка: rho = 0.12, N = 250 -> около 8."""
        got = eb.effective_breadth(eb.CONTROL_N, eb.CONTROL_RHO)
        assert got == pytest.approx(eb.CONTROL_B_EFF, abs=eb.CONTROL_TOLERANCE)
        assert got == pytest.approx(250.0 / (1.0 + 249.0 * 0.12))

    def test_control_check_runs_and_passes(self, capsys):
        assert eb.control_check_passed() is True
        assert "контроль формулы" in capsys.readouterr().out

    def test_degenerate_denominator_is_nan(self):
        """rho = -1/(N-1) обнуляет знаменатель: это не бесконечная ширина."""
        assert np.isnan(eb.effective_breadth(50, -1.0 / 49.0))
        assert np.isnan(eb.effective_breadth(50, -0.5))

    @pytest.mark.parametrize(
        ("n_coins", "rho"),
        [(float("nan"), 0.1), (250, float("nan")), (0, 0.1), (0.5, 0.1)],
    )
    def test_bad_inputs_are_nan(self, n_coins, rho):
        assert np.isnan(eb.effective_breadth(n_coins, rho))

    def test_single_coin_is_one_bet(self):
        assert eb.effective_breadth(1, 0.3) == pytest.approx(1.0)


class TestVerdict:
    def test_thresholds(self):
        assert "имеет смысл" in eb.verdict(eb.B_EFF_PROGRAM)
        assert "имеет смысл" in eb.verdict(eb.B_EFF_PROGRAM + 5)
        assert "на грани" in eb.verdict(eb.B_EFF_BORDERLINE)
        assert "на грани" in eb.verdict((eb.B_EFF_BORDERLINE + eb.B_EFF_PROGRAM) / 2)
        assert "закрыть" in eb.verdict(eb.B_EFF_BORDERLINE - 0.01)

    def test_required_ic_is_printed_in_the_verdict(self):
        assert f"{eb.IC_AT_PROGRAM:.3f}" in eb.verdict(10.0)
        assert f"{eb.IC_BELOW_BORDERLINE:.2f}" in eb.verdict(1.0)

    def test_undefined_is_reported_separately(self):
        assert "не определ" in eb.verdict(float("nan"))

    def test_declared_thresholds(self):
        assert pytest.approx(8.0) == eb.B_EFF_PROGRAM
        assert pytest.approx(4.0) == eb.B_EFF_BORDERLINE
        assert pytest.approx(0.060) == eb.IC_AT_PROGRAM
        assert pytest.approx(0.09) == eb.IC_BELOW_BORDERLINE


class TestPlausibility:
    @pytest.mark.parametrize("b_eff", [50.0, 1.2, float("nan")])
    def test_implausible_values_are_flagged(self, b_eff):
        assert eb.implausible(b_eff) is True

    @pytest.mark.parametrize("b_eff", [2.0, 8.1, 20.0])
    def test_plausible_values_pass(self, b_eff):
        assert eb.implausible(b_eff) is False


# ════════════════════════════════════════════════════════════════
# Корреляция остатков
# ════════════════════════════════════════════════════════════════


class TestMeanOffdiagonalCorrelation:
    def test_recovers_a_known_one_factor_correlation(self):
        rng = np.random.default_rng(0)
        rho, days, n_coins = 0.30, 4000, 25
        factor = rng.normal(0, 1, days)
        data = {
            f"C{i:02d}": np.sqrt(rho) * factor + np.sqrt(1 - rho) * rng.normal(0, 1, days)
            for i in range(n_coins)
        }
        got, n_complete = eb.mean_offdiagonal_correlation(pd.DataFrame(data))

        assert n_complete == n_coins
        assert got == pytest.approx(rho, abs=0.03)

    def test_identical_columns_give_one(self):
        rng = np.random.default_rng(1)
        column = rng.normal(0, 1, 200)
        frame = pd.DataFrame({f"C{i}": column for i in range(6)})
        got, _ = eb.mean_offdiagonal_correlation(frame)
        assert got == pytest.approx(1.0)

    def test_independent_columns_give_about_zero(self):
        rng = np.random.default_rng(2)
        frame = pd.DataFrame(rng.normal(0, 1, (3000, 20)))
        got, _ = eb.mean_offdiagonal_correlation(frame)
        assert got == pytest.approx(0.0, abs=0.02)

    def test_incomplete_columns_are_dropped(self):
        rng = np.random.default_rng(3)
        frame = pd.DataFrame(rng.normal(0, 1, (200, 10)))
        frame.iloc[5, 0] = np.nan
        frame.iloc[7, 1] = np.nan
        _, n_complete = eb.mean_offdiagonal_correlation(frame)
        assert n_complete == 8, "монета с дыркой в окне попала в матрицу корреляций"

    def test_too_few_complete_coins_is_nan(self):
        rng = np.random.default_rng(4)
        frame = pd.DataFrame(rng.normal(0, 1, (200, eb.MIN_COINS_IN_WINDOW - 1)))
        got, _ = eb.mean_offdiagonal_correlation(frame)
        assert np.isnan(got)

    def test_constant_columns_do_not_poison_the_average(self):
        """Корреляция с константой не определена; она не должна съесть среднее."""
        rng = np.random.default_rng(5)
        frame = pd.DataFrame(rng.normal(0, 1, (300, 8)))
        frame[0] = 1.0
        got, _ = eb.mean_offdiagonal_correlation(frame)
        assert np.isfinite(got)
        assert got == pytest.approx(0.0, abs=0.1)


# ════════════════════════════════════════════════════════════════
# Снятие рыночного фактора
# ════════════════════════════════════════════════════════════════


class TestResidualReturns:
    def test_every_date_sums_to_zero(self):
        rng = np.random.default_rng(6)
        returns = pd.DataFrame(rng.normal(0, 0.05, (50, 30)))
        residuals = eb.residual_returns(returns)
        assert residuals.mean(axis=1).abs().max() == pytest.approx(0.0, abs=1e-12)

    def test_common_factor_is_removed(self):
        rng = np.random.default_rng(7)
        days, n_coins = 500, 40
        market = rng.normal(0, 0.04, days)
        returns = pd.DataFrame(
            {f"C{i:02d}": market + rng.normal(0, 0.01, days) for i in range(n_coins)}
        )
        raw_rho, _ = eb.mean_offdiagonal_correlation(returns)
        residual_rho, _ = eb.mean_offdiagonal_correlation(eb.residual_returns(returns))

        assert raw_rho > 0.9, "рыночный фактор не доминирует — синтетика собрана неверно"
        assert residual_rho == pytest.approx(-1.0 / (n_coins - 1), abs=0.02)

    def test_demeaning_over_the_same_set_degenerates_the_formula(self):
        """Почему это и есть ловушка: rho ~ -1/(N-1) обнуляет знаменатель.

        Отсюда правило: среднее вычитается по ВСЕЙ вселенной дня, а корреляции
        считаются по подвыборке монет с полным окном. Совпади эти множества —
        и ширина «улетит» к бесконечности, что выглядит как открытие.
        """
        n_coins = 40
        assert np.isnan(eb.effective_breadth(n_coins, -1.0 / (n_coins - 1)))
        assert eb.implausible(eb.effective_breadth(n_coins, -1.0 / (n_coins - 1)))

    def test_nan_cells_survive_demeaning(self):
        returns = pd.DataFrame({"A": [0.01, np.nan], "B": [0.02, 0.03]})
        residuals = eb.residual_returns(returns)
        assert np.isnan(residuals.loc[1, "A"])
        assert residuals.loc[1, "B"] == pytest.approx(0.0)


# ════════════════════════════════════════════════════════════════
# Панель -> доходности -> вселенная
# ════════════════════════════════════════════════════════════════


def _panel(n_days: int = 5) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D", tz="UTC")
    rows = []
    for symbol, base, adv in [("AAAUSDT", 100.0, 5e6), ("BBBUSDT", 10.0, 1e5)]:
        for i, date in enumerate(dates):
            rows.append(
                {
                    "symbol": symbol,
                    "date": date,
                    "close": base * (1.1**i),
                    "adv": adv,
                    "history_days": 400,
                }
            )
    return pd.DataFrame(rows)


class TestPanelToReturns:
    def test_log_returns_match_the_definition(self):
        returns = eb.daily_log_returns(_panel())
        assert np.isnan(returns.iloc[0]).all(), "первый день не может иметь доходности"
        assert returns["AAAUSDT"].iloc[1] == pytest.approx(np.log(1.1))
        assert returns["BBBUSDT"].iloc[-1] == pytest.approx(np.log(1.1))

    def test_gap_kills_two_returns(self):
        """Пропущенный бар оставляет NaN и в свой день, и в следующий."""
        panel = _panel(6)
        panel = panel[~((panel["symbol"] == "AAAUSDT") & (panel["date"].dt.day == 3))]
        returns = eb.daily_log_returns(panel)
        assert np.isnan(returns["AAAUSDT"].iloc[2])
        assert np.isnan(returns["AAAUSDT"].iloc[3])
        assert np.isfinite(returns["AAAUSDT"].iloc[4])

    def test_universe_mask_cuts_by_volume(self):
        panel = _panel()
        returns = eb.daily_log_returns(panel)
        mask = eb.universe_mask(panel, 1e6, returns)
        assert mask["AAAUSDT"].all()
        assert not mask["BBBUSDT"].any(), "монета ниже порога оборота осталась во вселенной"

    def test_universe_mask_cuts_by_history(self):
        panel = _panel()
        panel.loc[panel["symbol"] == "AAAUSDT", "history_days"] = eb.MIN_HISTORY_DAYS - 1
        returns = eb.daily_log_returns(panel)
        mask = eb.universe_mask(panel, 0.0, returns)
        assert not mask["AAAUSDT"].any()
        assert mask["BBBUSDT"].all()

    def test_mask_covers_the_whole_grid(self):
        panel = _panel()
        returns = eb.daily_log_returns(panel)
        mask = eb.universe_mask(panel, 1e6, returns)
        assert mask.shape == returns.shape
        assert mask.index.equals(returns.index)
        assert list(mask.columns) == list(returns.columns)

    def test_empty_universe_is_all_false(self):
        panel = _panel()
        returns = eb.daily_log_returns(panel)
        mask = eb.universe_mask(panel, 1e12, returns)
        assert mask.shape == returns.shape
        assert not mask.to_numpy().any()


# ════════════════════════════════════════════════════════════════
# Скользящие окна
# ════════════════════════════════════════════════════════════════


def _residuals_with_a_sector(days: int = 300, seed: int = 11) -> pd.DataFrame:
    """Доходности, где часть монет несёт общий секторный фактор.

    Дырявые монеты попадают в рыночное среднее, но не в матрицу корреляций —
    ровно так устроен и реальный счёт, и только поэтому остаточная корреляция
    остаётся положительной.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days, freq="D", tz="UTC")
    market = rng.normal(0, 0.03, days)
    sector = rng.normal(0, 0.03, days)

    columns = {}
    for i in range(20):
        columns[f"CORE{i:02d}USDT"] = market + 0.8 * sector + rng.normal(0, 0.02, days)
    for i in range(60):
        columns[f"NOIS{i:02d}USDT"] = market + rng.normal(0, 0.05, days)

    returns = pd.DataFrame(columns, index=dates)
    # Дырки расставлены с шагом 100 дней, то есть чаще окна: шумовая монета
    # выпадает из КАЖДОГО окна, а не только из первого.
    for i, name in enumerate(c for c in returns.columns if c.startswith("NOIS")):
        returns.loc[dates[i % 100 :: 100], name] = np.nan
    return returns


class TestRollingBreadth:
    def _report(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        returns = _residuals_with_a_sector()
        counts = returns.notna().sum(axis=1)
        residuals = eb.residual_returns(returns)
        return returns, eb.rolling_breadth(residuals, counts, window=180, step=30)

    def test_window_count_and_columns(self):
        _returns, report = self._report()
        assert list(report.columns) == eb.REPORT_COLUMNS
        # 300 дней, окно 180, шаг 30 -> старты 0, 30, 60, 90, 120.
        assert len(report) == 5

    def test_windows_have_the_declared_length(self):
        returns, report = self._report()
        for row in report.to_dict("records"):
            span = returns.loc[row["окно с"] : row["окно по"]]
            assert len(span) == 180

    def test_b_eff_is_consistent_with_its_own_inputs(self):
        """Колонка B_eff обязана быть ровно формулой от соседних колонок."""
        _returns, report = self._report()
        for row in report.to_dict("records"):
            assert row["B_eff"] == pytest.approx(
                eb.effective_breadth(row["монет/день"], row["rho"])
            )

    def test_sector_leaves_positive_residual_correlation(self):
        _returns, report = self._report()
        assert (report["rho"] > 0.05).all(), (
            "секторный фактор не пережил снятие рынка — синтетика или счёт сломаны"
        )
        assert (report["B_eff"] > 1).all()
        assert (report["B_eff"] < report["монет/день"]).all()

    def test_complete_coins_are_only_the_core(self):
        """В матрицу корреляций входят ровно 20 монет без дырок из 80 во вселенной."""
        _returns, report = self._report()
        assert (report["полных"] == 20).all()
        assert (report["полных"] < report["монет/день"]).all()

    def test_short_sample_gives_no_windows(self):
        returns = _residuals_with_a_sector(days=100)
        report = eb.rolling_breadth(
            eb.residual_returns(returns), returns.notna().sum(axis=1), window=180, step=30
        )
        assert report.empty
        assert list(report.columns) == eb.REPORT_COLUMNS


class TestStopValve:
    def test_main_returns_int(self):
        assert inspect.signature(eb.main).return_annotation is int
        assert "return 1" in inspect.getsource(eb.main)

    def test_window_defaults(self):
        assert eb.WINDOW_DAYS == 180
        assert eb.WINDOW_STEP_DAYS > 0
