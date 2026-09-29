"""
Эксперименты A и B: `research/scripts/{experiment_common,carry_experiment,
taker_flow,fetch_perp_data}.py`.

Спецификация — README, раздел «Эксперименты A и B: предрегистрация». Тесты
закрепляют ровно те правила, на которых держится вывод, и написаны ДО первого
прогона на данных:

* И1 — история до разрыва номинала становится отдельным инструментом, а не
  удаляется: удаление вырезало крах Terra;
* И2 — наблюдение с последним баром в день входа исключается, а флаг
  делистинга ставится и тогда, когда последний бар ровно t+7;
* И3–И5 — явная таблица перпов, живость по trades, окно t+1..t+7;
* правило t — меньшая из обычной и HAC; таблица исходов проверяется сверху
  вниз и исчерпывающая;
* A — знак фондирования (доход шорта), ликвидация, досрочный выход, разрыв
  единиц, объём сделок по весам;
* B — направление: в длинной ноге верхний TI7, фильтр шортабельности — на
  нижнем; TI7 не заглядывает вперёд.

Сети и данных здесь нет: всё считается на синтетических кадрах.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from research.scripts import carry_experiment as ce
from research.scripts import deflated_and_walkforward as dw
from research.scripts import evaluate_net_alpha as ev
from research.scripts import experiment_common as ec
from research.scripts import factors as fx
from research.scripts import fetch_perp_data as fp
from research.scripts import funding_neutral_sorts as fn
from research.scripts import taker_flow as tf


def _days(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


# ════════════════════════════════════════════════════════════════
# Счётчик попыток и правило t
# ════════════════════════════════════════════════════════════════


class TestTrialsAndThreshold:
    def test_trials_counter_is_34(self):
        assert ec.TRIALS_AB == 34

    def test_threshold_value(self):
        assert ec.verdict_threshold() == pytest.approx(2.1245, abs=1e-3)

    def test_closed_study_counter_untouched(self):
        """Попытка 31 судилась при 31; её счётчик не поднимается задним числом."""
        assert fn.TRIALS_TOTAL == 31

    def test_subperiod_start_is_walkforward_test_start(self):
        mondays = pd.date_range("2021-03-08", periods=286, freq="7D", tz="UTC")
        assert mondays[dw.MIN_TRAIN_WEEKS + dw.PURGE_WEEKS] == ec.SUBPERIOD_START
        assert (mondays >= ec.SUBPERIOD_START).sum() == 207

    def test_subperiod_threshold_imported(self):
        assert "dw.MIN_OOS_SHARPE" in inspect.getsource(ec.subperiod_passes)
        assert ec.subperiod_passes(0.31) and not ec.subperiod_passes(0.30)
        assert not ec.subperiod_passes(float("nan"))


class TestVerdictT:
    def test_hac_equals_plain_without_lags_on_iid(self):
        x = pd.Series(np.random.default_rng(1).normal(0.01, 0.05, 400))
        plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
        assert ec.hac_tstat(x, lags=0) == pytest.approx(plain, rel=1e-9)

    def test_hac_shrinks_t_under_positive_autocorrelation(self):
        rng = np.random.default_rng(2)
        e = rng.normal(0, 1, 600)
        x = np.empty_like(e)
        x[0] = e[0]
        for i in range(1, len(e)):
            x[i] = 0.7 * x[i - 1] + e[i]
        series = pd.Series(x + 0.3)
        assert ec.hac_tstat(series) < ev.tstat(series)
        assert ec.verdict_t(series) == pytest.approx(min(ec.hac_tstat(series), ev.tstat(series)))

    def test_verdict_t_is_min(self):
        x = pd.Series(np.random.default_rng(3).normal(0.02, 0.05, 300))
        assert ec.verdict_t(x) <= ev.tstat(x) + 1e-12
        assert ec.verdict_t(x) <= ec.hac_tstat(x) + 1e-12

    def test_nan_propagates(self):
        assert np.isnan(ec.verdict_t(pd.Series([0.1])))


class TestClassify:
    thr = 2.0

    @pytest.mark.parametrize(
        ("t_net", "t_gross", "sub", "tail", "expected"),
        [
            (3.0, 3.0, True, True, "1"),
            (3.0, 3.0, False, True, "2а"),
            (3.0, 3.0, True, False, "2а"),
            (3.0, 0.5, True, True, "1"),  # net может быть выше gross: фондирование шорта
            (1.5, 3.0, True, True, "2б"),
            (0.5, 3.0, True, True, "2в"),
            (-1.0, 3.0, True, True, "2в"),
            (0.5, 1.5, True, True, "3"),
            (0.5, 2.0, True, True, "3"),  # порог строгий
            (0.5, 1.0, True, True, "4"),
            (float("nan"), float("nan"), True, True, "4"),
            (2.0, 2.5, True, True, "2б"),  # t(net) ровно на пороге — не значим
        ],
    )
    def test_table(self, t_net, t_gross, sub, tail, expected):
        outcome, _ = ec.classify(t_net, t_gross, sub, tail, threshold=self.thr)
        assert outcome == expected

    def test_exhaustive_on_grid(self):
        grid = np.linspace(-3, 4, 29)
        for t_net in grid:
            for t_gross in grid:
                for sub in (True, False):
                    outcome, _ = ec.classify(t_net, t_gross, sub, True, threshold=self.thr)
                    assert outcome in {"1", "2а", "2б", "2в", "3", "4"}


class TestTail:
    def test_drawdown_of_sum(self):
        net = pd.Series([0.01, -0.03, 0.005, -0.01, 0.04])
        assert ec.max_drawdown_of_sum(net) == pytest.approx(0.035)

    def test_drawdown_from_zero(self):
        assert ec.max_drawdown_of_sum(pd.Series([-0.02, 0.01])) == pytest.approx(0.02)

    def test_tail_rule(self):
        good = pd.Series([0.01] * 100 + [-0.2] + [0.01] * 100)
        bad = pd.Series([0.01] * 100 + [-0.9] + [0.01] * 100)
        assert ec.tail_ok(good)
        assert not ec.tail_ok(bad)
        assert not ec.tail_ok(pd.Series([-0.01, 0.005]))

    def test_calendar_fills_zero(self):
        cal = pd.DatetimeIndex(["2024-01-01", "2024-01-08", "2024-01-15"], tz="UTC")
        weekly = pd.DataFrame({"net": [0.01]}, index=cal[:1])
        assert ec.on_calendar(weekly, cal)["net"].tolist() == [0.01, 0.0, 0.0]


# ════════════════════════════════════════════════════════════════
# И1, И2
# ════════════════════════════════════════════════════════════════


def _panel(symbol: str, days: pd.DatetimeIndex, close: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"symbol": symbol, "date": days, "close": close})


class TestSplitPreBreak:
    def test_pre_break_becomes_separate_instrument(self):
        days = _days("2022-01-01", 10)
        panel = _panel("LUNAUSDT", days, [float(i + 1) for i in range(10)])
        breaks = pd.DataFrame({"symbol": ["LUNAUSDT"], "date": [days[6]]})
        out = ec.split_pre_break_history(panel, breaks)
        assert (out.loc[out.date < days[6], "symbol"] == "LUNAUSDT~0").all()
        assert (out.loc[out.date >= days[6], "symbol"] == "LUNAUSDT").all()
        assert (out["base"] == "LUNAUSDT").all()
        assert len(out) == len(panel), "история до разрыва не должна удаляться"

    def test_two_breaks(self):
        days = _days("2022-01-01", 9)
        panel = _panel("XUSDT", days, [1.0] * 9)
        breaks = pd.DataFrame({"symbol": ["XUSDT", "XUSDT"], "date": [days[3], days[6]]})
        out = ec.split_pre_break_history(panel, breaks)
        assert out["symbol"].tolist() == ["XUSDT~0"] * 3 + ["XUSDT~1"] * 3 + ["XUSDT"] * 3

    def test_no_breaks(self):
        panel = _panel("XUSDT", _days("2022-01-01", 3), [1.0, 1.0, 1.0])
        out = ec.split_pre_break_history(panel, pd.DataFrame(columns=["symbol", "date"]))
        assert out["symbol"].eq("XUSDT").all() and out["base"].eq("XUSDT").all()


class TestDelistingRule:
    def _setup(self, last_offset: int):
        """Пара торгуется с 2024-01-01 по 2024-01-01 + last_offset; панель длиннее."""
        days = _days("2024-01-01", 60)
        panel = pd.concat(
            [
                _panel("DEADUSDT", days[: last_offset + 1], [1.0] * (last_offset + 1)),
                _panel("LIVEUSDT", days, [1.0] * 60),
            ]
        )
        t = days[last_offset - (last_offset % 7)] if last_offset % 7 else days[last_offset]
        uni = pd.DataFrame(
            {
                "date": [t, t],
                "symbol": ["DEADUSDT", "LIVEUSDT"],
                "fwd_ret_7d": [np.nan if t == days[last_offset] else -0.1, 0.0],
                "delisted": [False, False],
            }
        )
        return panel, uni, t, days

    def test_last_bar_on_entry_day_is_excluded(self):
        panel, uni, _t, _all_days = self._setup(last_offset=14)  # последний бар — сам t
        kept, dropped = ec.apply_delisting_rule(uni, panel)
        assert dropped == 1
        assert kept["symbol"].tolist() == ["LIVEUSDT"]

    def test_last_bar_exactly_t_plus_7_is_flagged(self):
        days = _days("2024-01-01", 60)
        panel = pd.concat(
            [_panel("DEADUSDT", days[:15], [1.0] * 15), _panel("LIVEUSDT", days, [1.0] * 60)]
        )
        t = days[7]  # последний бар DEAD — days[14] = t + 7
        uni = pd.DataFrame(
            {
                "date": [t, t],
                "symbol": ["DEADUSDT", "LIVEUSDT"],
                "fwd_ret_7d": [-0.2, 0.0],
                "delisted": [False, False],
            }
        )
        kept, _ = ec.apply_delisting_rule(uni, panel)
        flags = dict(zip(kept["symbol"], kept["delisted"], strict=True))
        assert flags == {"DEADUSDT": True, "LIVEUSDT": False}

    def test_panel_end_is_not_a_delisting(self):
        days = _days("2024-01-01", 15)
        panel = _panel("LIVEUSDT", days, [1.0] * 15)
        uni = pd.DataFrame(
            {"date": [days[7]], "symbol": ["LIVEUSDT"], "fwd_ret_7d": [0.0], "delisted": [False]}
        )
        kept, _ = ec.apply_delisting_rule(uni, panel)
        assert not kept["delisted"].any()

    def test_remaining_nan_is_breakage(self):
        days = _days("2024-01-01", 30)
        panel = _panel("XUSDT", days, [1.0] * 30)
        uni = pd.DataFrame(
            {"date": [days[7]], "symbol": ["XUSDT"], "fwd_ret_7d": [np.nan], "delisted": [False]}
        )
        with pytest.raises(ValueError, match="поломка"):
            ec.apply_delisting_rule(uni, panel)


# ════════════════════════════════════════════════════════════════
# И3–И5
# ════════════════════════════════════════════════════════════════


class TestPerpMap:
    def test_aliases_and_exact(self):
        perps = {"1000PEPEUSDT", "LUNAUSDT", "LUNA2USDT", "BTCUSDT", "1000SATSUSDT", "1000XUSDT"}
        spots = ["PEPEUSDT", "LUNAUSDT", "BTCUSDT", "1000SATSUSDT", "XUSDT"]
        m = fp.perp_map(spots, perps)
        rows = {(r.spot, r.perp): r for r in m.itertuples(index=False)}
        assert rows[("PEPEUSDT", "1000PEPEUSDT")].multiplier == 1000.0
        assert rows[("BTCUSDT", "BTCUSDT")].multiplier == 1.0
        assert rows[("1000SATSUSDT", "1000SATSUSDT")].multiplier == 1.0
        assert rows[("LUNAUSDT", "LUNAUSDT")].end == "2022-05-31"
        assert rows[("LUNAUSDT", "LUNA2USDT")].start == "2022-05-31"
        # 1000XUSDT — отдельный токен, а не X × 1000: правила «приставь 1000» нет.
        assert "XUSDT" not in set(m["spot"])

    def test_prices_in_spot_units_and_date_ranges(self):
        mapping = fp.perp_map(["PEPEUSDT", "LUNAUSDT"], {"1000PEPEUSDT", "LUNAUSDT", "LUNA2USDT"})
        days = pd.DatetimeIndex(["2022-05-30", "2022-05-31"], tz="UTC")
        bars = pd.DataFrame(
            {
                "symbol": [
                    "1000PEPEUSDT",
                    "1000PEPEUSDT",
                    "LUNAUSDT",
                    "LUNAUSDT",
                    "LUNA2USDT",
                    "LUNA2USDT",
                ],
                "date": list(days) * 3,
                "close": [0.012, 0.013, 1.0, 1.1, 5.0, 5.5],
                "high": [0.014, 0.015, 1.2, 1.3, 6.0, 6.5],
                "volume": [1.0] * 6,
                "quote_volume": [1.0] * 6,
                "trades": [1] * 6,
            }
        )
        out = fp.to_spot_units(bars, mapping).set_index(["symbol", "date"])
        assert out.loc[("PEPEUSDT", days[0]), "close"] == pytest.approx(0.000012)
        assert out.loc[("LUNAUSDT", days[0]), "perp"] == "LUNAUSDT"
        assert out.loc[("LUNAUSDT", days[1]), "perp"] == "LUNA2USDT"
        assert len(out) == 4

    def test_funding_under_spot_symbol(self):
        mapping = fp.perp_map(["PEPEUSDT", "BTCUSDT"], {"1000PEPEUSDT", "BTCUSDT"})
        day = pd.Timestamp("2024-01-01", tz="UTC")
        exact = pd.DataFrame({"symbol": ["BTCUSDT"], "date": [day], "funding_daily": [0.0003]})
        extra = pd.DataFrame({"symbol": ["1000PEPEUSDT"], "date": [day], "funding_daily": [0.001]})
        out = fp.funding_by_spot(exact, extra, mapping).set_index("symbol")["funding_daily"]
        assert out.to_dict() == {"BTCUSDT": 0.0003, "PEPEUSDT": 0.001}


class TestFundingWindow:
    def test_shifted_window_is_t_plus_1_to_t_plus_7(self):
        days = _days("2024-01-01", 30)
        funding = pd.DataFrame({"symbol": "XUSDT", "date": days, "funding_daily": np.arange(30.0)})
        data = pd.DataFrame({"base": ["XUSDT"], "date": [days[7]]})
        got = ec.forward_funding_shifted(data, funding).iloc[0]
        assert got == pytest.approx(sum(range(8, 15)))  # дни t+1..t+7

    def test_closed_window_is_t_to_t_plus_6(self):
        days = _days("2024-01-01", 30)
        funding = pd.DataFrame({"symbol": "XUSDT", "date": days, "funding_daily": np.arange(30.0)})
        data = pd.DataFrame({"base": ["XUSDT"], "date": [days[7]]})
        assert ec.forward_funding_closed_window(data, funding).iloc[0] == pytest.approx(
            sum(range(7, 14))
        )

    def test_attach_alive_uses_trades(self):
        day = pd.Timestamp("2024-01-01", tz="UTC")
        perp = pd.DataFrame(
            {"symbol": ["AUSDT", "BUSDT"], "date": [day, day], "alive": [True, False]}
        )
        data = pd.DataFrame({"base": ["AUSDT", "BUSDT", "CUSDT"], "date": [day] * 3})
        assert ec.attach_alive(data, perp).tolist() == [True, False, False]

    def test_missing_funding_on_alive_day(self):
        days = _days("2024-01-01", 20)
        perp = pd.DataFrame({"symbol": "XUSDT", "date": days, "alive": True})
        funding = pd.DataFrame(
            {"symbol": "XUSDT", "date": days.delete(10), "funding_daily": 0.0003}
        )
        data = pd.DataFrame({"base": ["XUSDT", "XUSDT"], "date": [days[5], days[12]]})
        # день 10 входит в t+1..t+7 для t = 5, но не для t = 12
        assert ec.missing_funding_weeks(data, perp, funding).tolist() == [True, False]


# ════════════════════════════════════════════════════════════════
# Эксперимент A: одна пара
# ════════════════════════════════════════════════════════════════


def _pair(
    spot=None,
    perp=None,
    high=None,
    alive=None,
    rate=None,
    spot_end=7,
    perp_end=7,
    spot_dies=False,
    perp_dies=False,
):
    spot = np.array(spot if spot is not None else [100.0] * 8)
    perp = np.array(perp if perp is not None else [100.0] * 8)
    high = np.array(high if high is not None else perp)
    alive = np.array(alive if alive is not None else [True] * 8)
    rate = np.array(rate if rate is not None else [0.0] * 8)
    return ce.simulate_pair(spot, perp, high, alive, rate, spot_end, perp_end, spot_dies, perp_dies)


class TestCarryPair:
    def test_positive_funding_is_income(self):
        week = _pair(rate=[0.0] + [0.001] * 7)
        assert week.funding == pytest.approx(0.007)
        assert week.total == pytest.approx(0.007)

    def test_day_t_funding_is_not_income(self):
        week = _pair(rate=[0.05] + [0.0] * 7)
        assert week.funding == 0.0, "начисление дня t случилось до входа"

    def test_funding_on_current_notional(self):
        perp = [100.0, 150.0] + [150.0] * 6
        week = _pair(spot=perp, perp=perp, high=perp, rate=[0, 0.001, 0.001, 0, 0, 0, 0, 0])
        # день 1 — с номинала входа, день 2 — с номинала после роста в 1.5 раза
        assert week.funding == pytest.approx(0.001 + 0.0015)

    def test_hedged_price_move_cancels(self):
        path = [100, 110, 120, 90, 95, 100, 130, 140.0]
        week = _pair(spot=path, perp=path, high=path)
        assert week.basis == pytest.approx(0.0)
        assert week.r_spot == pytest.approx(0.4)

    def test_liquidation(self):
        perp = [100.0, 120, 150, 200, 210, 210, 210, 210]
        high = [100.0, 125, 160, 185, 215, 215, 215, 215]
        spot = perp
        rate = [0.0, 0.01, 0.01, -0.02, 0.05, 0.05, 0.05, 0.05]
        week = _pair(spot=spot, perp=perp, high=high, rate=rate)
        # порог (2 + Φ)/1.1: день 3 — Φ = 0.01 + 0.012 = 0.022, порог 183.8 → 185 ликвидирует
        assert week.liquidated
        # до дня 3: 0.01 × 1 + 0.01 × 1.2; день 3 — только отрицательная часть −0.02 × 1.5
        assert week.funding == pytest.approx(0.01 + 0.012 - 0.03)
        assert week.r_spot == pytest.approx(1.1), "спот держится до t+7 без хеджа"
        # счёт перпа обнуляется целиком, вместе с фондированием на нём
        assert week.total == pytest.approx(1.1 - 1.0)
        assert week.perp_leg == pytest.approx(-1.0 - week.funding)

    def test_no_liquidation_just_below_threshold(self):
        high = [100.0, 181.0, 100, 100, 100, 100, 100, 100]
        assert not _pair(high=high).liquidated

    def test_spot_death_closes_both_legs(self):
        spot = [100.0, 90, 80, np.nan, np.nan, np.nan, np.nan, np.nan]
        perp = [100.0, 91, 79, 60, 60, 60, 60, 60]
        week = _pair(
            spot=spot, perp=perp, high=perp, spot_end=2, spot_dies=True, rate=[0] + [0.001] * 7
        )
        assert week.d_star == 2 and week.spot_died and not week.perp_died
        assert week.spot_closed and week.perp_closed
        assert week.r_spot == pytest.approx(-0.2)
        assert week.r_perp == pytest.approx(-0.21)
        assert week.funding == pytest.approx(0.001 + 0.001 * 0.91)

    def test_perp_death(self):
        week = _pair(perp_end=3, perp_dies=True)
        assert week.d_star == 3 and week.perp_died and not week.spot_died

    def test_death_exactly_at_t_plus_7_closes_in_week(self):
        """И2: окно (t, t+7] включает t+7 — утроенный спред и закрытие в эту неделю."""
        week = _pair(spot_end=7, spot_dies=True)
        assert week.spot_died and week.spot_closed and week.perp_closed
        assert week.d_star == 7

    def test_unit_break_needs_a_pause(self):
        perp = [100.0, 100, 100, np.nan, 1_000, 1_000, 1_000, 1_000]
        alive = [True, True, True, False, True, True, True, True]
        assert _pair(perp=perp, high=perp, alive=alive).broken == "разрыв единиц"

    def test_basis_blowout_without_pause_is_not_a_unit_break(self):
        """Крах Terra: перп 0.0080 при споте 0.00032 — настоящий базис, а не смена единиц."""
        spot = [30.0, 10, 1, 0.00032, 0.0003, 0.0003, 0.0003, 0.0003]
        perp = [30.0, 10, 1, 0.0080, 0.007, 0.007, 0.007, 0.007]
        week = _pair(spot=spot, perp=perp, high=perp)
        assert not week.broken
        assert week.basis == pytest.approx((0.0003 / 30 - 1) - (0.007 / 30 - 1))

    def test_stale_perp_close_is_breakage(self):
        """Нельзя закрывать перп по «последней известной» цене при свежем споте."""
        perp = [100.0, 100, 100, 100, 100, np.nan, np.nan, np.nan]
        alive = [True] * 5 + [False] * 3
        week = _pair(perp=perp, high=perp, alive=alive)
        assert week.broken == "нет цены на выходе"

    def test_missing_price_day(self):
        perp = [100.0, np.nan, 100, 100, 100, 100, 100, 100]
        alive = [True, False] + [True] * 6
        week = _pair(perp=perp, high=perp, alive=alive, rate=[0, 0.5] + [0.001] * 6)
        assert week.missing_price_days == 1
        assert week.funding == pytest.approx(0.006), "в день без живого перпа начисления нет"


# ════════════════════════════════════════════════════════════════
# Эксперимент A: портфель и издержки
# ════════════════════════════════════════════════════════════════


def _market(prices: dict[str, list[float]], rates: dict[str, list[float]], start="2024-01-01"):
    n = len(next(iter(prices.values())))
    days = _days(start, n)
    frame = pd.DataFrame(prices, index=days)
    rate = pd.DataFrame(rates, index=days)
    market = ce.Market(
        days=days,
        spot=frame,
        perp=frame.copy(),
        perp_high=frame.copy(),
        alive=frame.notna(),
        rate=rate,
        spot_last=pd.Series(dict.fromkeys(prices, days[-1])),
        perp_last=pd.DataFrame({s: [days[-1]] * n for s in prices}, index=days),
        panel_end=days[-1],
    )
    market.day_pos = {d: i for i, d in enumerate(days)}
    return market


def _row(date, symbol="XUSDT"):
    return {
        "date": date,
        "symbol": symbol,
        "base": symbol,
        "F": 0.001,
        "spread": 0.001,
        "adv_raw": 1e12,
        "rvol_raw": 0.0,
    }


class TestCarryPortfolio:
    def test_entry_and_continuation_costs(self):
        prices = {"XUSDT": [100.0] * 7 + [110.0] * 15}
        market = _market(prices, {"XUSDT": [0.0] * 22})
        cal = pd.DatetimeIndex([market.days[0], market.days[7]])
        rows = pd.DataFrame([_row(cal[0]), _row(cal[1])])
        weekly, counters = ce.run_portfolio(rows, rows, market, cal)
        spot_rate = ce.FEE_SPOT + ce.SPOT_SPREAD_MULTIPLIER * 0.001 / 2
        perp_rate = ce.FEE_PERP + 0.001 / 2
        # неделя 1: вход обеих ног на весь капитал ноги
        assert weekly.iloc[0]["fee"] + weekly.iloc[0]["spread"] == pytest.approx(
            (spot_rate + perp_rate) * ce.CAPITAL / (2 * ce.CAPITAL)
        )
        # неделя 2: возврат к 1:1:1 после +10% — объём 10% на каждой ноге; неделя
        # последняя, поэтому позиции ещё и закрываются в ней же
        assert weekly.iloc[1]["fee"] + weekly.iloc[1]["spread"] == pytest.approx(
            (spot_rate + perp_rate) * (0.1 + 1.0) * ce.CAPITAL / (2 * ce.CAPITAL)
        )
        assert weekly["gross"].tolist() == pytest.approx([0.0, 0.0])
        assert counters["пар-недель"] == 2

    def test_gross_is_half_of_pair_income(self):
        prices = {"XUSDT": [100.0] * 10}
        market = _market(prices, {"XUSDT": [0.0] + [0.001] * 9})
        cal = pd.DatetimeIndex([market.days[0]])
        rows = pd.DataFrame([_row(cal[0])])
        weekly, _ = ce.run_portfolio(rows, rows, market, cal)
        assert weekly.iloc[0]["gross"] == pytest.approx(0.007 / 2)
        assert weekly.iloc[0]["funding"] == pytest.approx(0.007 / 2)

    def test_empty_date_exits_positions(self):
        prices = {"XUSDT": [100.0] * 20}
        market = _market(prices, {"XUSDT": [0.0] * 20})
        cal = pd.DatetimeIndex([market.days[0], market.days[7]])
        rows = pd.DataFrame([_row(cal[0])])
        weekly, _ = ce.run_portfolio(rows, rows, market, cal)
        assert weekly.iloc[1]["n"] == 0
        assert weekly.iloc[1]["fee"] == pytest.approx(
            (ce.FEE_SPOT + ce.FEE_PERP) * ce.CAPITAL / (2 * ce.CAPITAL)
        )


class TestCarrySelection:
    def _rows(self):
        date = pd.Timestamp("2024-01-01", tz="UTC")
        return pd.DataFrame(
            {
                "date": date,
                "symbol": [f"C{i}USDT" for i in range(10)],
                "F": [-0.002, -0.001, 0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.001, 0.002],
            }
        )

    def test_top_quintile(self):
        assert set(ce.select(self._rows(), "top")["symbol"]) == {"C8USDT", "C9USDT"}

    def test_top_is_highest_bucket_when_ties_collapse_bins(self):
        """58 из 221 монеты на ставке по умолчанию схлопывали корзину 4 (2024-02-05)."""
        date = pd.Timestamp("2024-02-05", tz="UTC")
        values = [0.0003] * 6 + [0.0001, 0.0002, 0.0004, 0.0005]
        rows = pd.DataFrame({"date": date, "symbol": [f"C{i}USDT" for i in range(10)], "F": values})
        top = ce.select(rows, "top")
        assert len(top) > 0
        assert top["F"].min() >= 0.0003

    def test_sign_not_filtered_in_verdict(self):
        rows = self._rows().assign(F=lambda f: f["F"] - 0.01)  # все F < 0
        assert len(ce.select(rows, "top")) == 2
        assert len(ce.select(rows, "top_positive")) == 0


# ════════════════════════════════════════════════════════════════
# Эксперимент B
# ════════════════════════════════════════════════════════════════


class TestTakerImbalance:
    def _panel(self, buys: list[float]) -> pd.DataFrame:
        days = _days("2024-01-01", len(buys))
        return pd.DataFrame(
            {
                "symbol": "XUSDT",
                "date": days,
                "taker_buy_quote_volume": buys,
                "quote_volume": [10.0] * len(buys),
            }
        )

    def test_formula(self):
        ti = tf.taker_imbalance(self._panel([1, 2, 3, 4, 5, 6, 7, 8.0]))["ti7"]
        assert np.isnan(ti.iloc[5])
        assert ti.iloc[6] == pytest.approx(28 / 70)
        assert ti.iloc[7] == pytest.approx(35 / 70)

    def test_no_look_ahead(self):
        base = tf.taker_imbalance(self._panel([5.0] * 10))["ti7"]
        shocked = tf.taker_imbalance(self._panel([5.0] * 8 + [10.0, 10.0]))["ti7"]
        np.testing.assert_allclose(base.iloc[:8], shocked.iloc[:8], equal_nan=True)

    def test_window_does_not_cross_break(self):
        panel = self._panel([5.0] * 10)
        panel.loc[:4, "symbol"] = "XUSDT~0"
        ti = tf.taker_imbalance(panel).set_index(["symbol", "date"])["ti7"]
        assert ti.loc["XUSDT"].isna().all(), "5 баров нового инструмента — окна ещё нет"


def _b_frame(n_dates: int = 60, n_coins: int = 20, seed: int = 11, edge: float = 0.01):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_dates, freq="7D", tz="UTC")
    rows = []
    for d in dates:
        ti = rng.uniform(0.4, 0.6, n_coins)
        rows.extend(
            {
                "date": d,
                "symbol": f"C{i:02d}USDT",
                "ti7": ti[i],
                "mom_7": rng.normal(),
                "ret": edge * (ti[i] - 0.5) * 10 + rng.normal(0, 0.001),
                "funding_week": 0.0,
                "shortable": i % 2 == 0,
                "spread": 0.0,
                "adv_raw": 1e12,
                "rvol_raw": 0.0,
                "delisted": False,
            }
            for i in range(n_coins)
        )
    frame = pd.DataFrame(rows)
    frame[tf.SIGNAL] = -frame["ti7"]
    return fx.cross_sectional_rank(frame, [tf.SIGNAL])


class TestTakerDirection:
    def test_long_leg_is_top_ti7(self):
        frame = _b_frame()
        table = ev.assign_buckets(frame, tf.SIGNAL)
        for _, g in table.groupby("date"):
            long_leg = g[g["bucket"] == 0]
            assert long_leg["ti7"].min() >= g["ti7"].quantile(0.75)

    def test_shortable_filter_on_bottom_ti7(self):
        frame = _b_frame()
        table = ev.assign_buckets(frame, tf.SIGNAL)
        short_rows = table[(table["bucket"] == 4) & table["shortable"]]
        for d, g in short_rows.groupby("date"):
            day = table[table["date"] == d]
            assert g["ti7"].max() <= day["ti7"].quantile(0.25)

    def test_continuation_gives_positive_net(self):
        weekly = ev.run(_b_frame(), tf.SIGNAL, 100_000.0)
        assert weekly["gross"].mean() > 0 and weekly["net"].mean() > 0

    def test_reversal_gives_negative_net(self):
        weekly = ev.run(_b_frame(edge=-0.01), tf.SIGNAL, 100_000.0)
        assert weekly["gross"].mean() < 0

    def test_momentum_rho(self):
        frame = _b_frame()
        frame["mom_7"] = frame["ti7"] * 3 + 1
        assert tf.momentum_rho(frame) == pytest.approx(1.0)


class TestPerpLife:
    def _perp(self, alive_days: list[int], dead_days: list[int]) -> pd.DataFrame:
        days = _days("2024-01-01", 60)
        rows = [
            {"symbol": "XUSDT", "perp": "XUSDT", "date": days[d], "alive": True} for d in alive_days
        ] + [
            {"symbol": "XUSDT", "perp": "XUSDT", "date": days[d], "alive": False} for d in dead_days
        ]
        return pd.DataFrame(rows)

    def test_relisted_contract_dies_at_first_life_end(self):
        perp = self._perp(list(range(3)) + list(range(30, 40)), list(range(3, 30)))
        ends = ce.alive_run_end(perp)
        living = perp[perp["alive"]].sort_values(["perp", "date"])
        by_date = dict(zip(living["date"], ends.loc[living.index], strict=True))
        assert by_date[pd.Timestamp("2024-01-01", tz="UTC")] == pd.Timestamp("2024-01-03", tz="UTC")
        assert by_date[pd.Timestamp("2024-02-05", tz="UTC")] == pd.Timestamp("2024-02-09", tz="UTC")

    def test_short_hole_stays_inside_life(self):
        perp = self._perp([d for d in range(20) if d not in (5, 6, 7)], [])
        ends = ce.alive_run_end(perp)
        assert ends.nunique() == 1


class TestCalendarGuard:
    def test_registered_calendar_passes(self):
        ec.check_calendar(pd.date_range("2021-03-08", "2026-08-24", freq="7D", tz="UTC"))

    def test_longer_sample_is_breakage(self):
        with pytest.raises(RuntimeError, match="календарь"):
            ec.check_calendar(pd.date_range("2021-03-08", "2026-09-21", freq="7D", tz="UTC"))

    def test_subperiod_has_upper_bound(self):
        idx = pd.date_range("2026-08-17", periods=4, freq="7D", tz="UTC")
        net = pd.Series([0.01, -0.01, 5.0, 5.0], index=idx)
        # после SAMPLE_END — только две недели; Sharpe по ним не считается (мало)
        assert np.isnan(ec.subperiod_sharpe(net))

    def test_nan_inside_computed_week_is_breakage(self):
        cal = pd.DatetimeIndex(["2024-01-01", "2024-01-08"], tz="UTC")
        weekly = pd.DataFrame({"net": [np.nan]}, index=cal[:1])
        with pytest.raises(RuntimeError, match="NaN"):
            ec.on_calendar(weekly, cal)


class TestPerpGaps:
    def _bars(self, days: list[str], trades: list[int]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "symbol": "GRTUSDT",
                "date": pd.to_datetime(days, utc=True),
                "trades": trades,
            }
        )

    def test_interior_gaps(self):
        bars = self._bars(["2022-02-24", "2022-02-25", "2022-03-01"], [1, 1, 1])
        assert fp.interior_gaps(bars) == [
            ("GRTUSDT", "2022-02-26"),
            ("GRTUSDT", "2022-02-27"),
            ("GRTUSDT", "2022-02-28"),
        ]

    def test_funded_gap_between_live_bars_is_breakage(self):
        bars = self._bars(["2022-02-25", "2022-03-01"], [1, 1])
        gaps = fp.interior_gaps(bars)
        funding = pd.DataFrame(
            {"symbol": "GRTUSDT", "date": pd.to_datetime(["2022-02-26"], utc=True)}
        )
        assert fp.unfilled_funded_days(bars, gaps, funding) == [("GRTUSDT", "2022-02-26")]

    def test_gap_inside_dead_period_is_not_breakage(self):
        """ICPUSDT 2022-09: плоские бары до дыры, повторный листинг после."""
        bars = self._bars(["2022-09-21", "2022-09-27"], [0, 5])
        gaps = fp.interior_gaps(bars)
        funding = pd.DataFrame(
            {"symbol": "GRTUSDT", "date": pd.to_datetime(["2022-09-23"], utc=True)}
        )
        assert fp.unfilled_funded_days(bars, gaps, funding) == []


# ════════════════════════════════════════════════════════════════
# Стоп-краны
# ════════════════════════════════════════════════════════════════


class TestStopValve:
    @pytest.mark.parametrize("module", [ce, tf])
    def test_main_returns_int_with_valve(self, module):
        assert inspect.signature(module.main).return_annotation is int
        assert "return 1" in inspect.getsource(module.main)

    def test_rho_threshold(self):
        assert tf.MAX_MOMENTUM_RHO == 0.7

    def test_broken_share_threshold(self):
        assert ec.MAX_BROKEN_SHARE == 0.02
