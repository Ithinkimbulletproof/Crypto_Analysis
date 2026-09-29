"""
Попытка 36: `research/scripts/dated_carry.py` и `fetch_dated_futures.py`.

Спецификация — research/README.md, раздел «Попытка 36: календарный карри на
квартальном базисе — предрегистрация». Тесты написаны ДО первого прогона на
данных и закрепляют:

* счётчик 36 и порог 2.1475; прежние счётчики не тронуты;
* механику инверсного рукава: закрытая формула, хедж без поддержки,
  отношение баланса к марже поддержания 1/mmr, то есть ликвидации нет;
* календарь: 286 недель, 251 после пика, блоки [51, 50, 50, 50, 50],
  22 перекладки в понедельник недели экспирации;
* ставку: облигационный эквивалент и фиксацию на цикл;
* учёт рукава: без издержек доход цикла равен базису на входе, комиссии —
  на номинал, спот — только на входе и выходе, mark-цена на мёртвом баре,
  досрочное завершение с ожиданием следующей перекладки;
* статистику Ibragimov–Müller, просадку по точкам перекладки, таблицу
  исходов сверху вниз, отказ шага 1 видеть цены спота и фьючерса вместе.

Сети и данных здесь нет: всё считается на синтетических кадрах.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from research.scripts import dated_carry as dc
from research.scripts import experiment_common as ec
from research.scripts import fetch_dated_futures as fd
from research.scripts import funding_neutral_sorts as fn
from research.scripts import trend_timing as tt

UTC = "UTC"


def _last_friday(y: int, m: int) -> pd.Timestamp:
    d = pd.Timestamp(y, m, 1, tz=UTC) + pd.offsets.MonthEnd(0)
    while d.weekday() != 4:
        d -= pd.Timedelta(days=1)
    return d + pd.Timedelta(hours=8)


QUARTERLY = [_last_friday(y, m) for y in range(2021, 2027) for m in (3, 6, 9, 12)]


# ════════════════════════════════════════════════════════════════
# Счётчик, порог, ставка
# ════════════════════════════════════════════════════════════════


class TestCounter:
    def test_threshold(self):
        assert dc.TRIALS == 36
        assert dc.threshold() == pytest.approx(2.1475, abs=1e-4)

    def test_other_counters_untouched(self):
        assert ec.TRIALS_AB == 34
        assert fn.TRIALS_TOTAL == 31
        assert tt.TRIALS_35 == 35

    def test_t4_critical_value(self):
        t_crit = stats.t.ppf(stats.norm.cdf(dc.threshold()), dc.N_BLOCKS - 1)
        assert t_crit == pytest.approx(3.237, abs=1e-3)


class TestHurdle:
    def test_bond_equivalent(self):
        assert dc.bey(5.0) == pytest.approx(365 * 0.05 / (360 - 91 * 0.05))
        assert dc.bey(5.0) > 0.05  # облигационный эквивалент строже дисконтной ставки

    def test_rate_locked_per_cycle(self):
        cal = dc.calendar()
        rolls = dc.roll_flags(cal, QUARTERLY)
        h = dc.weekly_hurdle(cal, rolls)
        entry = dc.cycle_entry_dates(cal, rolls)
        # внутри цикла ставка одна и та же, хотя квартал календаря сменился
        for d, g in h.groupby(entry):
            assert g.nunique() == 1
            assert g.iloc[0] == pytest.approx(dc.tbill_rate(d) * 7 / 365.25)

    def test_table_covers_sample(self):
        for d in dc.calendar():
            assert np.isfinite(dc.tbill_rate(d))


# ════════════════════════════════════════════════════════════════
# Календарь
# ════════════════════════════════════════════════════════════════


class TestCalendar:
    def test_registered_samples(self):
        cal = dc.calendar()
        rolls = dc.roll_flags(cal, QUARTERLY)
        cuts = dc.samples(cal, rolls)
        assert len(cal) == 286 and len(cuts["P_pk"]) == 251
        assert cuts["blocks"] == [51, 50, 50, 50, 50]
        assert int(rolls.sum()) == 22
        assert int(rolls[cal >= dc.PK_START].sum()) == 19

    def test_roll_on_monday_of_expiry_week(self):
        cal = dc.calendar()
        rolls = dc.roll_flags(cal, QUARTERLY)
        for t in cal[rolls]:
            assert t.weekday() == 0
            expiring = min(e for e in QUARTERLY if e > t)
            assert (expiring - t) < pd.Timedelta(days=5)

    def test_held_contract_rule(self):
        t = pd.Timestamp("2024-06-24", tz=UTC)  # понедельник недели экспирации 2024-06-28
        assert dc.held_contract(t, QUARTERLY) == _last_friday(2024, 9)
        assert dc.held_contract(t - pd.Timedelta(days=7), QUARTERLY) == _last_friday(2024, 6)

    def test_wrong_roll_count_is_breakage(self):
        cal = dc.calendar()
        rolls = dc.roll_flags(cal, QUARTERLY[:-4])  # нет контрактов 2026 года
        with pytest.raises(RuntimeError, match="поломка"):
            dc.samples(cal, rolls)


# ════════════════════════════════════════════════════════════════
# Механика инверсного рукава
# ════════════════════════════════════════════════════════════════


class TestInverseMechanics:
    def test_closed_form_and_self_maintaining_hedge(self):
        rng = np.random.default_rng(36)
        s = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.06, 60)))
        f = s * (1 + rng.normal(0.01, 0.01, 60))
        coins = 1.0
        notional = coins * f[0]
        for w in range(1, 60):
            v = dc.sleeve_value(coins, notional, f[w], f[0], s[w])
            closed = coins * s[0] * (s[w] / s[0]) * (f[0] / f[w])
            assert v == pytest.approx(closed, rel=1e-12)
            balance = coins + notional * (1 / f[w] - 1 / f[0])
            assert balance * f[w] == pytest.approx(notional, rel=1e-12)  # c'·F' = H

    def test_no_liquidation_on_x10_rally(self):
        mmr = 0.05
        path = np.linspace(20_000, 200_000, 500)
        ratios = [dc.margin_ratio(1.0, 20_000.0, f, 20_000.0, mmr) for f in path]
        assert min(ratios) == pytest.approx(1 / mmr, rel=1e-9)


# ════════════════════════════════════════════════════════════════
# Учёт рукава на синтетическом рынке
# ════════════════════════════════════════════════════════════════


def _market(basis=0.02, days=None, dead=(), die_after=None, coin="BTC", spread=0.0):
    """Спот — случайное блуждание; фьючерс k — S·(1 + basis·τ), τ — лет до экспирации."""
    cal = dc.calendar()
    days = days or pd.date_range(cal[0] - pd.Timedelta(days=60), dc.BOOK_END, freq="D")
    rng = np.random.default_rng(1)
    s = pd.Series(30_000 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days)))), index=days)
    contracts, fut = {}, {}
    for e in QUARTERLY:
        sym = f"{coin}USD_{e:%y%m%d}"
        contracts[e] = sym
        for d in days:
            if d > e or d < e - pd.Timedelta(days=200):
                continue
            tau = max((e - d).total_seconds() / (365.25 * 86400), 0.0)
            price = s[d] * (1 + basis * tau)
            alive = (sym, d) not in dead and (
                die_after is None or sym != die_after[0] or d <= die_after[1]
            )
            fut[(sym, d)] = {
                "close": price,
                "mark": price,
                "alive": alive,
                "high": price,
                "adv": 1e12,
            }
    last_alive = {}
    for (sym, d), row in fut.items():
        if row["alive"]:
            last_alive[sym] = max(last_alive.get(sym, d), d)
    spot = pd.DataFrame({"close": s, "adv_30": 1e12, "rvol_30": 0.03, "spread": 0.0})
    return dc.Market(coin, contracts, fut, last_alive, spot, spread)


class TestRunSleeve:
    def test_zero_costs_earns_locked_basis(self):
        """Без издержек доход рукава за неделю — изменение F/S; за всю жизнь до
        перекладки сходится к зафиксированному базису."""
        m = _market(basis=0.08)
        cal = dc.calendar()
        sl = dc.run_sleeve(m, cal, 50_000.0, dc.Costs(enabled=False))
        r = dc.weekly_returns({"BTC": sl}, cal)["book"]
        # годовая доходность ≈ базис 8%, спот-направление не входит
        years = len(cal) / 52.0
        total = (1 + r).prod() ** (1 / years) - 1
        assert total == pytest.approx(0.08, abs=0.006)

    def test_spot_traded_only_at_entry_and_exit(self):
        m = _market(basis=0.05)
        cal = dc.calendar()
        cfg = dc.Costs(fee_fut=0.0, slip_k=0.0)
        sl = dc.run_sleeve(m, cal, 50_000.0, cfg)
        fees = sl["fee"]
        assert fees.iloc[0] == pytest.approx(dc.FEE_SPOT * 50_000.0)
        assert (fees.iloc[1:-1] == 0).all()
        assert fees.iloc[-1] > 0

    def test_futures_fee_on_notional_at_rolls(self):
        m = _market(basis=0.0)
        cal = dc.calendar()
        cfg = dc.Costs(fee_spot=0.0, slip_k=0.0)
        sl = dc.run_sleeve(m, cal, 50_000.0, cfg)
        rolls = sl["roll"].to_numpy()[:-1]
        assert int(rolls.sum()) == 22
        roll_fees = sl["fee"].to_numpy()[:-1][rolls]
        # закрыть старый + открыть новый ≈ 2 × номинал × комиссия
        value = sl["value"].to_numpy()[:-1][rolls]
        assert np.allclose(roll_fees / value, 2 * dc.FEE_FUT, rtol=0.02)
        non_roll = sl["fee"].to_numpy()[1:-1][~rolls[1:]]
        assert (non_roll == 0).all()

    def test_mark_used_on_dead_bar(self):
        cal = dc.calendar()
        t = cal[10]
        m0 = _market()
        sym = m0.contracts[dc.held_contract(t, sorted(m0.contracts))]
        m = _market(dead={(sym, t)})
        sl = dc.run_sleeve(m, cal, 50_000.0, dc.Costs(enabled=False))
        assert sl.attrs["counters"]["mark"] == 1

    def test_early_termination_waits_for_next_roll(self):
        cal = dc.calendar()
        t = cal[5]
        m0 = _market()
        e = dc.held_contract(t, sorted(m0.contracts))
        sym = m0.contracts[e]
        m = _market(die_after=(sym, t - pd.Timedelta(days=1)))
        sl = dc.run_sleeve(m, cal, 50_000.0, dc.Costs(enabled=False))
        assert sl.attrs["counters"]["early"] == 1
        held = sl["contract"]
        assert held.loc[t] is None  # в USDT до перекладки
        next_roll = next(d for d in cal[cal > t] if dc.held_contract(d, sorted(m.contracts)) != e)
        assert held.loc[next_roll - pd.Timedelta(days=7)] is None
        assert held.loc[next_roll] is not None

    def test_missing_next_contract_is_breakage(self):
        cal = dc.calendar()
        roll = cal[dc.roll_flags(cal, QUARTERLY)][3]
        m0 = _market()
        nxt = m0.contracts[dc.held_contract(roll, sorted(m0.contracts))]
        m = _market(dead={(nxt, roll)})
        with pytest.raises(RuntimeError, match="поломка"):
            dc.run_sleeve(m, cal, 50_000.0)


# ════════════════════════════════════════════════════════════════
# Статистика и исходы
# ════════════════════════════════════════════════════════════════


class TestStatistics:
    def test_im_z_matches_definition(self):
        x = np.r_[
            np.full(51, 0.001),
            np.full(50, 0.002),
            np.full(50, 0.0),
            np.full(50, 0.003),
            np.full(50, 0.001),
        ]
        z, t, means = dc.im_z(x)
        m = np.array([0.001, 0.002, 0.0, 0.003, 0.001])
        assert means == pytest.approx(list(m))
        assert t == pytest.approx(m.mean() / (m.std(ddof=1) / np.sqrt(5)))
        assert z == pytest.approx(stats.norm.ppf(stats.t.cdf(t, 4)))

    def test_im_z_nan(self):
        assert np.isnan(dc.im_z([0.1, np.nan, 0.2, 0.3, 0.4, 0.5])[0])

    def test_roll_sampled_drawdown(self):
        x = np.array([0.01, -0.03, 0.01, 0.01, 0.02])
        flags = np.array([False, False, True, False, False])
        # точки: 0, после 2 недель (-0.02), конец (0.02) → просадка 0.02 от пика 0
        assert dc.roll_sampled_drawdown(x, flags) == pytest.approx(0.02)

    def test_c3_fails_on_nonpositive_mean(self):
        assert not dc.c3_passes(np.array([0.0, 0.0]), np.array([False, True]))


class TestClassify36:
    thr = 2.0

    @pytest.mark.parametrize(
        ("z", "zg", "c2", "c3", "mean", "expected"),
        [
            (3.0, 3.0, True, True, 0.01, "1"),
            (3.0, 3.0, True, False, 0.01, "2а"),
            (3.0, 3.0, False, False, 0.01, "2а"),
            (3.0, 3.0, False, True, 0.01, "2б"),
            (1.5, 3.0, True, True, 0.01, "3"),
            (1.5, 1.5, True, True, 0.01, "4"),
            (2.0, 2.0, True, True, 0.01, "4"),  # на пороге — не значим
            (1.0, 1.0, True, True, 0.01, "5"),  # порог 1 строгий
            (0.5, 0.5, True, True, -0.01, "6"),
            (float("nan"), float("nan"), True, True, float("nan"), "6"),
        ],
    )
    def test_table(self, z, zg, c2, c3, mean, expected):
        assert dc.classify36(z, zg, c2, c3, mean, thr=self.thr)[0] == expected

    def test_exhaustive(self):
        grid = [-1.0, 0.5, 1.0, 1.5, 2.0, 2.5, float("nan")]
        seen = set()
        for z, zg, c2, c3, mean in itertools.product(
            grid, grid, (True, False), (True, False), (-0.01, 0.01)
        ):
            seen.add(dc.classify36(z, zg, c2, c3, mean, thr=self.thr)[0])
        assert seen == {"1", "2а", "2б", "3", "4", "5", "6"}

    def test_exit_code(self):
        assert dc.exit_code("1") == 0
        assert all(dc.exit_code(o) == 1 for o in ("2а", "2б", "3", "4", "5", "6"))


# ════════════════════════════════════════════════════════════════
# Шаг 1 и данные
# ════════════════════════════════════════════════════════════════


class TestStepOne:
    def test_refuses_spot_and_futures_prices_together(self):
        fut = pd.DataFrame({"close": [1.0], "volume": [1.0]})
        spot = pd.DataFrame({"close": [1.0]})
        with pytest.raises(RuntimeError, match="цены спота и фьючерса"):
            dc.sanity(fut, spot, {"lines": []})

    def test_strip_prices(self):
        df = pd.DataFrame({"close": [1.0], "mark_close": [1.0], "volume": [2.0], "symbol": ["x"]})
        assert list(dc.strip_prices(df).columns) == ["volume", "symbol"]

    def test_unit_break_count_returns_int_only(self):
        n = dc.unit_break_count(pd.Series([100.0, 250.0, 40.0]), pd.Series([100.0, 100.0, 100.0]))
        assert n == 2 and isinstance(n, int)

    def test_multiplier_check_futures_only(self):
        fut = pd.DataFrame(
            {
                "symbol": ["BTCUSD_240628"] * 2,
                "close": [50_000.0, 60_000.0],
                "volume": [1_000.0, 600.0],  # контракты
                "quote_volume": [2.0, 1.0],  # монеты
                "trades": [10, 10],
            }
        )
        m = dc.multiplier_check(fut)
        assert m["BTCUSD_240628"] == pytest.approx(100.0)

    def test_parse_dated(self):
        coin, expiry = fd.parse_dated("BTCUSD_240628")
        assert coin == "BTC" and expiry == pd.Timestamp("2024-06-28 08:00", tz=UTC)
        assert fd.parse_dated("ETHUSDT_261225")[0] == "ETH"
        assert fd.parse_dated("BTCUSD_PERP") is None


# ════════════════════════════════════════════════════════════════
# Ревью кода после шага 2: тесты, падающие на прежней логике
# ════════════════════════════════════════════════════════════════


class TestReviewAfterStepTwo:
    def test_rate_shift_moves_premium_against_rate(self):
        """Ставка выше на 0.5 п.п. — премия ниже. Прежняя диагностика прибавляла
        сдвиг к премии и подписывала его как сдвиг ставки: подписи менялись местами."""
        e = pd.Series(np.full(10, 0.001))
        up = dc.rate_shifted_excess(e, +0.005)
        down = dc.rate_shifted_excess(e, -0.005)
        assert (up < e).all() and (down > e).all()
        assert float((e - up).iloc[0]) == pytest.approx(0.005 * 7 / 365.25)

    def test_interval_centred_on_block_means(self):
        """Интервал IM — вокруг среднего средних блоков, как t_IM. При неравных
        блоках недельное среднее с ним не совпадает; ноль вне 95% интервала тогда
        и только тогда, когда |t_IM| > t₀.₉₇₅."""
        rng = np.random.default_rng(7)
        t95 = float(stats.t.ppf(0.975, dc.N_BLOCKS - 1))
        checked = 0
        for _ in range(400):
            x = rng.normal(0.0, 1.0, 251) + rng.normal(0.0, 0.3)
            _z, t_im, means = dc.im_z(x)
            lo, hi = dc.im_interval(means, t95)
            assert (lo + hi) / 2 == pytest.approx(np.mean(means))
            assert (lo > 0 or hi < 0) == (abs(t_im) > t95)
            checked += 1
        assert checked == 400
        x = np.r_[np.full(51, 1.0), np.zeros(200)] + np.linspace(0, 0.1, 251)
        _z, _t, means = dc.im_z(x)
        lo, hi = dc.im_interval(means, t95)
        assert (lo + hi) / 2 != pytest.approx(float(np.mean(x)))

    def test_usdm_costs_enter_the_return(self):
        """F = S: без издержек рукав USD-M стоит на месте. С издержками итог ниже
        ровно на заплаченное. Прежняя версия вычитала издержки из стоимости и
        мерила доходность от уже уменьшенной — издержки не входили никуда."""
        m = _market(basis=0.0, spread=0.0004)
        cal = dc.calendar()
        gross, liq_g, cost_g = dc.usdm_sleeve(m, cal, 100_000.0, dc.Costs(enabled=False))
        assert liq_g == [] and cost_g == 0.0
        assert np.allclose(gross.to_numpy(), 0.0, atol=1e-12)
        net, liq, cost = dc.usdm_sleeve(m, cal, 100_000.0, dc.Costs(slip_k=0.0))
        assert liq == []
        growth = float((1.0 + net).prod())
        assert growth < 1.0
        assert 100_000.0 * (1.0 - growth) == pytest.approx(cost, rel=1e-9)
        # вход, 22 перекладки и выход: каждая неделя со сделками дешевле нуля
        assert int((net < -1e-12).sum()) == 24

    def test_usdm_fees_on_traded_volume(self):
        """Комиссии — на объём сделок: при неподвижных ценах спот торгуется только
        на входе и выходе, шорт — на входе, на выходе и дважды на перекладке.
        Прежняя версия брала обе комиссии со всей стоимости на каждой перекладке."""
        m = _market(basis=0.0)
        for key, row in m.fut.items():
            m.fut[key] = {**row, "close": 30_000.0, "mark": 30_000.0, "high": 30_000.0}
        m.spot["close"] = 30_000.0
        cal = dc.calendar()
        _n, _l, spot_cost = dc.usdm_sleeve(m, cal, 100_000.0, dc.Costs(fee_fut=0.0, slip_k=0.0))
        assert spot_cost == pytest.approx(dc.FEE_SPOT * 50_000.0 * 2, rel=0.01)
        _n, _l, fut_cost = dc.usdm_sleeve(m, cal, 100_000.0, dc.Costs(fee_spot=0.0, slip_k=0.0))
        assert fut_cost == pytest.approx(dc.FEE_FUT * 50_000.0 * (1 + 2 * 22 + 1), rel=0.01)

    def test_usdm_liquidation_loses_collateral(self):
        cal = dc.calendar()
        m = _market(basis=0.0)
        t = cal[20]
        sym = m.contracts[dc.held_contract(t, sorted(m.contracts))]
        d = t + pd.Timedelta(days=3)
        m.fut[(sym, d)] = {**m.fut[(sym, d)], "high": m.fut[(sym, d)]["close"] * 5}
        net, liq, _ = dc.usdm_sleeve(m, cal, 100_000.0, dc.Costs(enabled=False))
        assert liq == [t]
        assert net.loc[t] < -0.2

    def test_value_after_is_marked_value_between_rolls(self):
        """value_after — стоимость после сделок; в неделю без сделок она равна value."""
        m = _market(basis=0.05)
        cal = dc.calendar()
        sl = dc.run_sleeve(m, cal, 50_000.0, dc.Costs(slip_k=0.0))
        paid = sl[["fee", "spread", "slippage", "delisting"]].sum(axis=1)
        body = sl.iloc[:-1]
        assert np.allclose(body["value_after"], body["value"] - paid.iloc[:-1], rtol=1e-12)

    def test_weekly_returns_does_not_touch_input(self):
        m = _market(basis=0.05)
        cal = dc.calendar()
        sl = dc.run_sleeve(m, cal, 50_000.0, dc.Costs(slip_k=0.0))
        before = sl["value"].copy()
        assert sl["value_after"].iloc[-1] != before.iloc[-1]  # на выходе платятся издержки
        dc.weekly_returns({"BTC": sl}, cal)
        pd.testing.assert_series_equal(sl["value"], before)

    def test_rounding_error_to_whole_contracts(self):
        n = pd.Series([56_650.0, 50_000.0, 50_049.0])
        err = dc.rounding_error(n, 100.0)
        assert err.tolist() == pytest.approx([50.0, 0.0, 49.0])

    def test_closing_contract_turnover_in_step_one(self):
        """Шаг 1 печатает оборот и закрываемого контракта на каждой перекладке."""
        m = _market()
        cal = dc.calendar()
        rolls = dc.roll_flags(cal, QUARTERLY)
        closing, opening = dc.roll_turnover(m, cal, rolls)
        assert len(closing) == int(rolls.sum()) and len(opening) == int(rolls.sum()) + 1
        held = [dc.held_contract(t, sorted(m.contracts)) for t in cal]
        first = int(np.flatnonzero(rolls)[0])
        assert held[first - 1] != held[first]

    def test_mark_dedupe_keeps_complete_bar(self):
        """Дневной файл mark-цен бывает обрезан (2022-11-15): берётся бар с
        большим числом сделок, а не последний прочитанный."""
        day = pd.Timestamp("2022-11-15", tz=UTC)
        base = {
            "market": "cm",
            "symbol": "BTCUSD_221230",
            "date": day,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "volume": 1.0,
            "quote_volume": 1.0,
        }
        frames = [
            pd.DataFrame([{**base, "close": 100.0, "trades": 10, "dataset": "klines"}]),
            pd.DataFrame(
                [{**base, "close": 16798.95, "trades": 86399, "dataset": "markPriceKlines"}]
            ),
            pd.DataFrame(
                [{**base, "close": 16455.46, "trades": 3849, "dataset": "markPriceKlines"}]
            ),
        ]
        out = fd.assemble(frames)
        assert out["mark_close"].iloc[0] == pytest.approx(16798.95)
