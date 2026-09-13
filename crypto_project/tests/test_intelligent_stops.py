"""Тесты intelligent stop placement (Фаза 4.2b) — чистый evaluator."""

from crypto_analysis.trading.intelligent_stops import (
    apply_jitter,
    avoid_liquidation_clusters,
    avoid_round_number,
    place_below_structure,
    place_intelligent_stop,
)


class TestJitter:
    def test_deterministic(self):
        a = apply_jitter(100.0, atr=2.0, seed="trade-1")
        b = apply_jitter(100.0, atr=2.0, seed="trade-1")
        assert a == b

    def test_within_bounds(self):
        for seed in range(50):
            j = apply_jitter(100.0, atr=2.0, seed=f"s{seed}")
            assert abs(j - 100.0) <= 0.10 * 2.0 + 1e-9

    def test_varies_by_seed(self):
        vals = {apply_jitter(100.0, 2.0, seed=f"s{i}") for i in range(20)}
        assert len(vals) > 1

    def test_zero_atr_noop(self):
        assert apply_jitter(100.0, atr=0.0, seed="x") == 100.0


class TestRoundNumber:
    def test_nudges_below_round_long(self):
        out = avoid_round_number(50010.0, "LONG", atr=100.0)
        assert out < 50000.0

    def test_nudges_above_round_short(self):
        out = avoid_round_number(49990.0, "SHORT", atr=100.0)
        assert out > 50000.0

    def test_far_from_round_unchanged(self):
        assert avoid_round_number(50400.0, "LONG", atr=100.0) == 50400.0


class TestLiqClusters:
    def test_moves_beyond_cluster_long(self):
        out = avoid_liquidation_clusters(99.0, "LONG", clusters=[99.2], atr=2.0)
        assert out < 99.2

    def test_moves_beyond_cluster_short(self):
        out = avoid_liquidation_clusters(101.0, "SHORT", clusters=[100.8], atr=2.0)
        assert out > 100.8

    def test_far_cluster_unchanged(self):
        assert avoid_liquidation_clusters(99.0, "LONG", clusters=[80.0], atr=2.0) == 99.0

    def test_empty_unchanged(self):
        assert avoid_liquidation_clusters(99.0, "LONG", clusters=[], atr=2.0) == 99.0


class TestStructure:
    def test_places_below_support_long(self):
        out = place_below_structure(
            "LONG", structure_levels=[95.0, 90.0], atr=2.0, fallback_stop=96.0
        )
        assert out < 95.0

    def test_places_above_resistance_short(self):
        out = place_below_structure(
            "SHORT", structure_levels=[105.0, 110.0], atr=2.0, fallback_stop=104.0
        )
        assert out > 105.0

    def test_no_levels_fallback(self):
        assert (
            place_below_structure("LONG", structure_levels=None, atr=2.0, fallback_stop=96.0)
            == 96.0
        )


class TestComposite:
    def test_deterministic_and_below_price_long(self):
        kw = {
            "intended_stop": 98.0,
            "direction": "LONG",
            "atr": 2.0,
            "seed": "t42",
            "structure_levels": [97.0],
            "liq_clusters": [96.0],
        }
        a = place_intelligent_stop(**kw)
        b = place_intelligent_stop(**kw)
        assert a == b
        assert a < 98.5

    def test_runs_without_optional_inputs(self):
        out = place_intelligent_stop(98.0, "LONG", atr=2.0, seed="t1")
        assert isinstance(out, float)
