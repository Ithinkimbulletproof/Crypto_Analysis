"""Тесты seed-стабильности: агрегатор вердикта + augment_params."""
from crypto_analysis.ml_models.seed_stability import (
    augment_params,
    summarize_seed_stability,
)


class TestSummarize:
    def test_empty(self):
        assert summarize_seed_stability([])["verdict"] == "empty"

    def test_single_config(self):
        res = summarize_seed_stability([[0.9, 0.91, 0.89]])
        assert res["verdict"] == "single"
        assert res["best_id"] == "cfg0"

    def test_robust_clear_winner(self):
        # cfg0 стабильно ниже (tight), cfg1 заметно выше → разрыв > seed-std.
        loss = [
            [0.80, 0.81, 0.80, 0.79],   # cfg0: mean~0.80, std~0.008
            [0.95, 0.96, 0.94, 0.95],   # cfg1: mean~0.95
        ]
        res = summarize_seed_stability(loss)
        assert res["verdict"] == "robust"
        assert res["best_id"] == "cfg0"
        assert res["gap"] > res["best_std"]

    def test_seed_sensitive_overlap(self):
        # Конфиги перекрываются, seed-разброс лучшего > крошечного разрыва.
        loss = [
            [0.80, 0.95, 0.82, 0.93],   # cfg0: mean~0.875, большой std
            [0.88, 0.89, 0.87, 0.90],   # cfg1: mean~0.885
        ]
        res = summarize_seed_stability(loss)
        assert res["verdict"] == "seed_sensitive"
        assert res["best_std"] > res["gap"]

    def test_ranking_by_mean(self):
        loss = [[0.9, 0.9], [0.5, 0.5], [0.7, 0.7]]
        res = summarize_seed_stability(loss, labels=["a", "b", "c"])
        assert [c["id"] for c in res["configs"]] == ["b", "c", "a"]
        assert res["best_id"] == "b"

    def test_nan_losses_ignored(self):
        loss = [[0.8, float("nan"), 0.82], [0.9, 0.9, 0.9]]
        res = summarize_seed_stability(loss)
        assert res["best_id"] == "cfg0"
        # cfg0 mean по валидным (0.8, 0.82) = 0.81
        assert abs(res["configs"][0]["mean"] - 0.81) < 1e-6


class TestAugmentParams:
    def test_seed_injected(self):
        assert augment_params("xgb", {"max_depth": 5}, 7)["random_state"] == 7

    def test_xgb_gpu_fixed_params(self):
        p = augment_params("xgb", {"max_depth": 5}, 42)
        assert p["device"] == "cuda"
        assert p["num_class"] == 3
        assert p["max_depth"] == 5  # исходный сохранён

    def test_lgb_and_catboost(self):
        assert augment_params("lgb", {}, 1)["objective"] == "multiclass"
        assert augment_params("catboost", {}, 1)["task_type"] == "GPU"

    def test_track_suffix_stripped(self):
        # 'lstm_seq' / 'xgb_x' → базовый тип для настроек
        assert augment_params("xgb_track", {}, 1)["device"] == "cuda"

    def test_does_not_mutate_input(self):
        original = {"max_depth": 5}
        augment_params("xgb", original, 3)
        assert original == {"max_depth": 5}
