"""
Realistic Slippage & Execution Cost Model.

Покрываем:

* ``RealisticSlippageModel`` (Talos TMI decomposition):
  - session classification по UTC времени (us_open / eu_open / asian /
    deadzone / weekend);
  - spread cost ≈ ½ × spread_bps;
  - sqrt impact растёт с долей ордера от top-5 depth;
  - time risk растёт как √T;
  - session multiplier корректно меняет итог (US open < weekend);
  - отсутствие входов → fallback = 2 bps (ровно DEFAULT_SLIPPAGE);
  - clamp: output никогда не уходит за [MIN, MAX];
  - calibration JSON: impact_coef_by_pair/spread_coef/session_mult
    перезаписываются из файла.
* ``execution_cost``:
  - `compute_funding_cost` — LONG платит при +rate, SHORT получает,
    tz-naive → UTC, только события внутри окна;
  - `synthesize_funding_events` — строит список по интервалу;
  - `simulate_partial_fills` — геометрически убывающая книга,
    VWAP ≥ ref для LONG, полный fill если order ≤ sum(depths);
  - `compute_realistic_pnl` — net = gross − fees − slippage −
    funding − borrow; SHORT считается корректно; zero-guard.
* ``slippage_adapter``:
  - при ``REALISTIC_SLIPPAGE_ENABLED=False`` → возвращает ровно
    DEFAULT_SLIPPAGE (backward-compat);
  - при ``REALISTIC_SLIPPAGE_ENABLED=True`` → идёт в модель;
  - ``apply_entry_slippage`` / ``apply_exit_slippage`` двигают цену в
    правильную сторону (LONG покупает дороже, продаёт дешевле).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from crypto_analysis.trading import slippage_adapter
from crypto_analysis.trading.execution_cost import (
    FundingEvent,
    compute_funding_cost,
    compute_realistic_pnl,
    simulate_partial_fills,
    synthesize_funding_events,
)
from crypto_analysis.trading.slippage_model import (
    FALLBACK_SLIPPAGE_BPS,
    IMPACT_COEF_BY_PAIR_DEFAULT,
    MAX_SLIPPAGE_BPS,
    MIN_SLIPPAGE_BPS,
    RealisticSlippageModel,
    classify_session,
)
from crypto_analysis.trading.strategy_config import TAKER_FEE

UTC = UTC


# ─────────────────────────────────────────────────────────────────
# session classification
# ─────────────────────────────────────────────────────────────────


class TestClassifySession:
    @pytest.mark.parametrize(
        "hour,expected",
        [
            (0, "asian"),
            (2, "deadzone"),
            (3, "deadzone"),
            (4, "asian"),
            (7, "eu_open"),
            (10, "eu_open"),
            (11, "asian"),
            (13, "us_open"),
            (16, "us_open"),
            (17, "asian"),
            (22, "asian"),
        ],
    )
    def test_weekday_sessions(self, hour, expected):
        monday = datetime(2026, 4, 20, hour, 0, tzinfo=UTC)  # Monday
        assert classify_session(monday) == expected

    def test_weekend_overrides_hour(self):
        saturday = datetime(2026, 4, 18, 14, 0, tzinfo=UTC)  # was us_open hour, but sat
        assert classify_session(saturday) == "weekend"
        sunday = datetime(2026, 4, 19, 3, 0, tzinfo=UTC)
        assert classify_session(sunday) == "weekend"

    def test_naive_timestamp_assumed_utc(self):
        naive = datetime(2026, 4, 20, 14, 0)  # Monday, tz-naive
        assert classify_session(naive) == "us_open"


# ─────────────────────────────────────────────────────────────────
# RealisticSlippageModel — components
# ─────────────────────────────────────────────────────────────────


class TestRealisticSlippageModelComponents:
    def test_spread_component_half_of_spread(self):
        model = RealisticSlippageModel()
        ts = datetime(2026, 4, 20, 14, 0, tzinfo=UTC)  # us_open → mult 0.8
        # Только spread подаём — остальное None → impact + time = 0.
        est = model.estimate(
            symbol="BTC/USDT",
            side="LONG",
            order_usd=1000.0,
            atr_pct=None,
            ob_depth_top5_usd=None,
            spread_bps=2.0,
            timestamp=ts,
        )
        # raw = 0.5 * 2.0 = 1.0 bps, session mult us_open=0.8
        assert est.spread_component_bps == pytest.approx(1.0)
        assert est.impact_component_bps == 0.0
        assert est.time_risk_component_bps == 0.0
        assert est.expected_bps == pytest.approx(1.0 * 0.8)
        assert not est.fallback_used

    def test_impact_component_sqrt_law(self):
        """Удвоение order_usd при той же depth → impact × sqrt(2)."""
        model = RealisticSlippageModel()
        ts = datetime(2026, 4, 20, 10, 0, tzinfo=UTC)  # eu_open mult=1.0
        common = {
            "symbol": "BTC/USDT",
            "side": "LONG",
            "atr_pct": 0.01,
            "ob_depth_top5_usd": 100_000.0,
            "spread_bps": None,
            "timestamp": ts,
        }
        e1 = model.estimate(order_usd=1_000, **common)
        e2 = model.estimate(order_usd=4_000, **common)
        ratio = e2.impact_component_bps / e1.impact_component_bps
        assert ratio == pytest.approx(2.0, rel=1e-6), (
            f"sqrt law: 4× order → 2× impact, got ratio={ratio}"
        )

    def test_impact_coef_pair_specific(self):
        """BTC ликвиднее чем DEFAULT-alt → impact меньше при той же формуле."""
        model = RealisticSlippageModel()
        ts = datetime(2026, 4, 20, 10, 0, tzinfo=UTC)
        btc = model.estimate(
            symbol="BTC/USDT",
            side="LONG",
            order_usd=1_000.0,
            atr_pct=0.01,
            ob_depth_top5_usd=100_000.0,
            spread_bps=None,
            timestamp=ts,
        )
        unknown = model.estimate(
            symbol="DOGEXYZ",
            side="LONG",
            order_usd=1_000.0,
            atr_pct=0.01,
            ob_depth_top5_usd=100_000.0,
            spread_bps=None,
            timestamp=ts,
        )
        btc_k = IMPACT_COEF_BY_PAIR_DEFAULT["BTC_USDT"]
        alt_k = IMPACT_COEF_BY_PAIR_DEFAULT["DEFAULT"]
        assert unknown.impact_component_bps == pytest.approx(
            btc.impact_component_bps * (alt_k / btc_k), rel=1e-6
        )

    def test_time_risk_grows_as_sqrt_time(self):
        model = RealisticSlippageModel()
        ts = datetime(2026, 4, 20, 10, 0, tzinfo=UTC)
        common = {
            "symbol": "BTC/USDT",
            "side": "LONG",
            "order_usd": 1_000.0,
            "atr_pct": 0.01,
            "ob_depth_top5_usd": None,
            "spread_bps": None,
            "timestamp": ts,
        }
        e1 = model.estimate(execution_time_s=60.0, **common)
        e9 = model.estimate(execution_time_s=540.0, **common)
        ratio = e9.time_risk_component_bps / e1.time_risk_component_bps
        assert ratio == pytest.approx(3.0, rel=1e-6), f"sqrt(9)=3, got ratio={ratio}"

    def test_session_multiplier_orders_us_open_lt_weekend(self):
        model = RealisticSlippageModel()
        common = {
            "symbol": "BTC/USDT",
            "side": "LONG",
            "order_usd": 1_000.0,
            "atr_pct": 0.01,
            "ob_depth_top5_usd": 100_000.0,
            "spread_bps": 2.0,
        }
        us = model.estimate(timestamp=datetime(2026, 4, 20, 14, 0, tzinfo=UTC), **common)
        dead = model.estimate(timestamp=datetime(2026, 4, 20, 3, 0, tzinfo=UTC), **common)
        weekend = model.estimate(timestamp=datetime(2026, 4, 18, 14, 0, tzinfo=UTC), **common)
        assert us.expected_bps < weekend.expected_bps < dead.expected_bps
        assert us.session_label == "us_open"
        assert dead.session_label == "deadzone"
        assert weekend.session_label == "weekend"

    def test_fallback_when_no_inputs(self):
        """Без spread/depth/atr → fallback = FALLBACK_SLIPPAGE_BPS * session mult."""
        model = RealisticSlippageModel()
        ts = datetime(2026, 4, 20, 10, 0, tzinfo=UTC)  # eu_open mult=1.0
        est = model.estimate(
            symbol="BTC/USDT",
            side="LONG",
            order_usd=1_000.0,
            atr_pct=None,
            ob_depth_top5_usd=None,
            spread_bps=None,
            timestamp=ts,
        )
        assert est.fallback_used
        assert est.expected_bps == pytest.approx(FALLBACK_SLIPPAGE_BPS)
        assert est.confidence < 0.5

    def test_clamp_to_minmax(self):
        """Экстремальный ATR/order → clamp на MAX."""
        model = RealisticSlippageModel()
        ts = datetime(2026, 4, 20, 10, 0, tzinfo=UTC)
        est = model.estimate(
            symbol="WEIRD/USDT",
            side="LONG",
            order_usd=10_000_000.0,
            atr_pct=0.5,  # 50% ATR, order ≫ depth
            ob_depth_top5_usd=1_000.0,
            spread_bps=100.0,
            timestamp=ts,
        )
        assert est.expected_bps <= MAX_SLIPPAGE_BPS
        # И с floor:
        assert est.expected_bps >= MIN_SLIPPAGE_BPS

    def test_expected_fraction_equivalence(self):
        model = RealisticSlippageModel()
        ts = datetime(2026, 4, 20, 10, 0, tzinfo=UTC)
        est = model.estimate(
            symbol="BTC/USDT",
            side="LONG",
            order_usd=1_000.0,
            atr_pct=0.01,
            ob_depth_top5_usd=100_000.0,
            spread_bps=2.0,
            timestamp=ts,
        )
        assert est.expected_fraction == pytest.approx(est.expected_bps / 10_000.0)


# ─────────────────────────────────────────────────────────────────
# Calibration JSON
# ─────────────────────────────────────────────────────────────────


class TestSlippageCalibration:
    def test_calibration_overrides_defaults(self, tmp_path):
        calib = {
            "impact_coef_by_pair": {"BTC_USDT": 999.0},
            "session_mult": {"us_open": 0.1},
            "spread_coef": 2.0,
            "calibrated_at": "2026-04-18T10:00:00Z",
        }
        path = tmp_path / "calib.json"
        path.write_text(json.dumps(calib), encoding="utf-8")

        model = RealisticSlippageModel(calibration_path=str(path))
        assert model.impact_coef_by_pair["BTC_USDT"] == 999.0
        assert model.session_mult["us_open"] == 0.1
        assert model.spread_coef == 2.0
        assert model.calibration_loaded_at == "2026-04-18T10:00:00Z"

    def test_missing_calibration_path_is_noop(self):
        """Отсутствующий файл не ломает инициализацию."""
        model = RealisticSlippageModel(calibration_path="/nonexistent/path/xx.json")
        assert model.impact_coef_by_pair["BTC_USDT"] == IMPACT_COEF_BY_PAIR_DEFAULT["BTC_USDT"]

    def test_malformed_calibration_is_noop(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("not-a-json{{{", encoding="utf-8")
        model = RealisticSlippageModel(calibration_path=str(path))
        # Defaults сохранились
        assert model.spread_coef == 0.5


# ─────────────────────────────────────────────────────────────────
# Funding cost
# ─────────────────────────────────────────────────────────────────


class TestFundingCost:
    def test_long_pays_when_rate_positive(self):
        events = [
            FundingEvent(timestamp=datetime(2026, 4, 20, 0, 0, tzinfo=UTC), rate=0.0002),
            FundingEvent(timestamp=datetime(2026, 4, 20, 8, 0, tzinfo=UTC), rate=0.0001),
        ]
        result = compute_funding_cost(
            side="LONG",
            size_usd=1000.0,
            open_time=datetime(2026, 4, 19, 23, 0, tzinfo=UTC),
            close_time=datetime(2026, 4, 20, 10, 0, tzinfo=UTC),
            funding_events=events,
        )
        assert result.events_applied == 2
        assert result.total_rate == pytest.approx(0.0003)
        assert result.total_usd == pytest.approx(0.30)  # positive = deduct

    def test_short_receives_when_rate_positive(self):
        events = [FundingEvent(datetime(2026, 4, 20, 0, 0, tzinfo=UTC), 0.0002)]
        res = compute_funding_cost(
            side="SHORT",
            size_usd=1000.0,
            open_time=datetime(2026, 4, 19, 23, 0, tzinfo=UTC),
            close_time=datetime(2026, 4, 20, 1, 0, tzinfo=UTC),
            funding_events=events,
        )
        # SHORT при +rate получает → total_usd < 0 (bonus)
        assert res.total_usd == pytest.approx(-0.20)

    def test_events_outside_window_ignored(self):
        events = [
            FundingEvent(datetime(2026, 4, 19, 23, 0, tzinfo=UTC), 1.0),  # до open
            FundingEvent(datetime(2026, 4, 20, 5, 0, tzinfo=UTC), 0.001),  # in
            FundingEvent(datetime(2026, 4, 20, 12, 0, tzinfo=UTC), 1.0),  # после close
        ]
        res = compute_funding_cost(
            side="LONG",
            size_usd=100.0,
            open_time=datetime(2026, 4, 20, 0, 0, tzinfo=UTC),
            close_time=datetime(2026, 4, 20, 11, 0, tzinfo=UTC),
            funding_events=events,
        )
        assert res.events_applied == 1
        assert res.total_rate == pytest.approx(0.001)

    def test_tz_naive_inputs_assumed_utc(self):
        events = [FundingEvent(datetime(2026, 4, 20, 5, 0), 0.001)]
        res = compute_funding_cost(
            side="LONG",
            size_usd=100.0,
            open_time=datetime(2026, 4, 20, 0, 0),
            close_time=datetime(2026, 4, 20, 11, 0),
            funding_events=events,
        )
        assert res.events_applied == 1

    def test_empty_inputs_zero(self):
        res = compute_funding_cost(
            side="LONG",
            size_usd=100.0,
            open_time=datetime(2026, 4, 20, 0, 0, tzinfo=UTC),
            close_time=datetime(2026, 4, 20, 11, 0, tzinfo=UTC),
            funding_events=[],
        )
        assert res.total_usd == 0.0
        assert res.events_applied == 0

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError):
            compute_funding_cost(
                side="WRONG",
                size_usd=1.0,
                open_time=datetime(2026, 4, 20, 0, 0, tzinfo=UTC),
                close_time=datetime(2026, 4, 20, 1, 0, tzinfo=UTC),
                funding_events=[FundingEvent(datetime(2026, 4, 20, 0, 30, tzinfo=UTC), 0.0)],
            )


class TestSynthesizeFundingEvents:
    def test_generates_correct_count_and_spacing(self):
        start = datetime(2026, 4, 20, 0, 0, tzinfo=UTC)
        events = synthesize_funding_events(
            start=start,
            end=datetime(2026, 4, 20, 17, 0, tzinfo=UTC),
            rate_series=[0.0001, 0.0002, 0.0003, 0.0004],
            interval_hours=8,
        )
        # 8h steps: 0h, 8h, 16h, (24h > end) → 3 events
        assert len(events) == 3
        assert events[0].timestamp == start
        assert events[1].timestamp == start + timedelta(hours=8)
        assert events[2].timestamp == start + timedelta(hours=16)
        assert [e.rate for e in events] == [0.0001, 0.0002, 0.0003]

    def test_zero_interval_raises(self):
        with pytest.raises(ValueError):
            synthesize_funding_events(
                start=datetime(2026, 4, 20, 0, 0, tzinfo=UTC),
                end=datetime(2026, 4, 20, 1, 0, tzinfo=UTC),
                rate_series=[0.0],
                interval_hours=0,
            )


# ─────────────────────────────────────────────────────────────────
# Partial fills
# ─────────────────────────────────────────────────────────────────


class TestPartialFills:
    def test_small_order_fills_at_top(self):
        res = simulate_partial_fills(
            order_usd=100.0,
            ref_price=100.0,
            top_level_depth_usd=10_000.0,
            side="LONG",
        )
        assert res.fully_filled
        assert res.avg_fill_price == pytest.approx(100.0, rel=1e-6)
        assert res.slippage_bps_extra == pytest.approx(0.0, abs=1e-6)

    def test_large_order_walks_book(self):
        res = simulate_partial_fills(
            order_usd=25_000.0,
            ref_price=100.0,
            top_level_depth_usd=10_000.0,
            side="LONG",
            level_spacing_bps=1.0,
        )
        # First level (10k) at +0 bps, then decreasing levels at +1, +2 bps.
        # VWAP must be > ref.
        assert res.avg_fill_price > 100.0
        assert res.slippage_bps_extra > 0.0

    def test_short_walks_down(self):
        res = simulate_partial_fills(
            order_usd=25_000.0,
            ref_price=100.0,
            top_level_depth_usd=10_000.0,
            side="SHORT",
        )
        assert res.avg_fill_price < 100.0
        assert res.slippage_bps_extra > 0.0  # проскальзывание положительное для trader тоже

    def test_explicit_levels(self):
        res = simulate_partial_fills(
            order_usd=300.0,
            ref_price=100.0,
            top_level_depth_usd=100.0,
            levels_depth_usd=[100.0, 100.0, 100.0, 100.0],
            level_spacing_bps=10.0,
            side="LONG",
        )
        # Потребляет ровно 3 уровня, VWAP = avg of 0, 10, 20 bps above ref
        expected_vwap = 100.0 * (1.0 + 10.0 / 10_000.0)  # среднее 0+10+20 = 10 bps
        assert res.avg_fill_price == pytest.approx(expected_vwap, rel=1e-6)
        assert res.fully_filled

    def test_insufficient_depth_reports_not_fully_filled(self):
        res = simulate_partial_fills(
            order_usd=100_000.0,
            ref_price=100.0,
            top_level_depth_usd=100.0,
            levels_depth_usd=[100.0, 100.0],  # всего 200 USD depth < 100_000 order
            side="LONG",
        )
        assert not res.fully_filled

    def test_zero_order_guard(self):
        res = simulate_partial_fills(
            order_usd=0.0,
            ref_price=100.0,
            top_level_depth_usd=10_000.0,
            side="LONG",
        )
        assert res.slippage_bps_extra == 0.0


# ─────────────────────────────────────────────────────────────────
# compute_realistic_pnl
# ─────────────────────────────────────────────────────────────────


class TestRealisticPnL:
    def test_long_winning_trade(self):
        r = compute_realistic_pnl(
            side="LONG",
            size_usd=1000.0,
            entry_price=100.0,
            exit_price=102.0,
            entry_fee_rate=TAKER_FEE,
            exit_fee_rate=TAKER_FEE,
            entry_slippage_bps=0.0,
            exit_slippage_bps=0.0,
        )
        assert r.gross_usd == pytest.approx(20.0)
        expected_fee = 1000.0 * TAKER_FEE * 2  # вход + выход по одной ставке
        assert r.fee_usd == pytest.approx(expected_fee)
        assert r.net_usd == pytest.approx(20.0 - expected_fee)

    def test_short_winning_trade(self):
        r = compute_realistic_pnl(
            side="SHORT",
            size_usd=1000.0,
            entry_price=100.0,
            exit_price=98.0,
            entry_fee_rate=TAKER_FEE,
            exit_fee_rate=TAKER_FEE,
            entry_slippage_bps=0.0,
            exit_slippage_bps=0.0,
        )
        assert r.gross_usd == pytest.approx(20.0)

    def test_slippage_bps_deducted(self):
        r = compute_realistic_pnl(
            side="LONG",
            size_usd=1000.0,
            entry_price=100.0,
            exit_price=100.0,  # flat price
            entry_fee_rate=0.0,
            exit_fee_rate=0.0,
            entry_slippage_bps=2.0,
            exit_slippage_bps=2.0,
        )
        # 4 bps * 1000 = 0.4
        assert r.slippage_usd == pytest.approx(0.4)
        assert r.net_usd == pytest.approx(-0.4)

    def test_funding_and_borrow_deducted(self):
        r = compute_realistic_pnl(
            side="LONG",
            size_usd=1000.0,
            entry_price=100.0,
            exit_price=100.0,
            entry_fee_rate=0.0,
            exit_fee_rate=0.0,
            entry_slippage_bps=0.0,
            exit_slippage_bps=0.0,
            funding_cost_usd=0.5,
            borrow_cost_usd=0.1,
        )
        assert r.net_usd == pytest.approx(-0.6)

    def test_zero_size_guard(self):
        r = compute_realistic_pnl(
            side="LONG",
            size_usd=0.0,
            entry_price=100.0,
            exit_price=120.0,
            entry_fee_rate=0.001,
            exit_fee_rate=0.001,
            entry_slippage_bps=5.0,
            exit_slippage_bps=5.0,
        )
        assert r.net_usd == 0.0

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError):
            compute_realistic_pnl(
                side="OOPS",
                size_usd=1.0,
                entry_price=1.0,
                exit_price=1.1,
                entry_fee_rate=0.0,
                exit_fee_rate=0.0,
                entry_slippage_bps=0.0,
                exit_slippage_bps=0.0,
            )


# ─────────────────────────────────────────────────────────────────
# slippage_adapter — backward-compat + opt-in
# ─────────────────────────────────────────────────────────────────


class TestSlippageAdapterBackwardCompat:
    """
    REALISTIC_SLIPPAGE_ENABLED=False → adapter обязан возвращать ровно
    DEFAULT_SLIPPAGE для любых входов. Без этого Фаза 1.5 ломает все
    существующие бэктесты.
    """

    def setup_method(self):
        slippage_adapter.reset_cached_model()

    def test_fraction_equals_default_slippage(self, monkeypatch):
        from crypto_analysis.trading import strategy_config as cfg

        monkeypatch.setattr(cfg, "REALISTIC_SLIPPAGE_ENABLED", False)
        frac = slippage_adapter.get_slippage_fraction(
            symbol="BTC/USDT",
            side="LONG",
            order_usd=1000.0,
            atr_pct=0.01,
            ob_depth_top5_usd=100_000.0,
            spread_bps=2.0,
            timestamp=datetime(2026, 4, 20, 14, 0, tzinfo=UTC),
        )
        assert frac == pytest.approx(cfg.DEFAULT_SLIPPAGE)

    def test_fraction_different_when_enabled(self, monkeypatch):
        from crypto_analysis.trading import strategy_config as cfg

        monkeypatch.setattr(cfg, "REALISTIC_SLIPPAGE_ENABLED", True)
        slippage_adapter.reset_cached_model()
        frac = slippage_adapter.get_slippage_fraction(
            symbol="BTC/USDT",
            side="LONG",
            order_usd=1000.0,
            atr_pct=0.01,
            ob_depth_top5_usd=100_000.0,
            spread_bps=2.0,
            timestamp=datetime(2026, 4, 20, 14, 0, tzinfo=UTC),  # us_open
        )
        # Должно отличаться от DEFAULT_SLIPPAGE (другая математика).
        assert frac != pytest.approx(cfg.DEFAULT_SLIPPAGE)
        assert 0 < frac < 0.02  # < 2% sanity

    def test_apply_entry_slippage_moves_long_up_short_down(self, monkeypatch):
        from crypto_analysis.trading import strategy_config as cfg

        monkeypatch.setattr(cfg, "REALISTIC_SLIPPAGE_ENABLED", False)
        slippage_adapter.reset_cached_model()

        long_price, bps_long = slippage_adapter.apply_entry_slippage(
            price=100.0,
            side="LONG",
            symbol="BTC/USDT",
            order_usd=1000.0,
        )
        short_price, bps_short = slippage_adapter.apply_entry_slippage(
            price=100.0,
            side="SHORT",
            symbol="BTC/USDT",
            order_usd=1000.0,
        )
        assert long_price > 100.0
        assert short_price < 100.0
        assert bps_long == pytest.approx(bps_short)
        assert bps_long == pytest.approx(cfg.DEFAULT_SLIPPAGE * 10_000.0)

    def test_apply_exit_slippage_moves_long_down_short_up(self, monkeypatch):
        from crypto_analysis.trading import strategy_config as cfg

        monkeypatch.setattr(cfg, "REALISTIC_SLIPPAGE_ENABLED", False)
        slippage_adapter.reset_cached_model()

        long_exit, _ = slippage_adapter.apply_exit_slippage(
            price=100.0,
            side="LONG",
            symbol="BTC/USDT",
            order_usd=1000.0,
        )
        short_exit, _ = slippage_adapter.apply_exit_slippage(
            price=100.0,
            side="SHORT",
            symbol="BTC/USDT",
            order_usd=1000.0,
        )
        assert long_exit < 100.0
        assert short_exit > 100.0

    def test_cached_model_reset(self, monkeypatch):
        """
        После reset_cached_model calibration_path подхватывается заново —
        иначе calibration не будет работать в long-running processes.
        """
        from crypto_analysis.trading import strategy_config as cfg

        slippage_adapter.reset_cached_model()
        monkeypatch.setattr(cfg, "SLIPPAGE_CALIBRATION_PATH", "")

        m1 = slippage_adapter.get_realistic_model()
        assert m1.calibration_loaded_at is None
        slippage_adapter.reset_cached_model()
        m2 = slippage_adapter.get_realistic_model()
        assert m2 is not m1
