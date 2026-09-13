"""
A/B harness for bar sampling.

Тесты pure-logic (без реального WalkForward XGBoost):

* `BranchResult` / `PairComparison.pick_winner` — primary/tie-breaker.
* `evaluate_branch`: success path, empty bars, FE exception, trainer
  exception (никогда не падает).
* `run_ab_comparison`: per-currency, per-branch isolation.
* `to_json_payload` / `to_markdown` / `save_report`: структура отчёта,
  валидный JSON, наличие нужных строк в markdown.
* `default_feature_pipeline`: smoke на синтетике + с/без fracdiff —
  без вызова реальных моделей, только проверка что pipeline
  возвращает (X, y) непустые и без NaN.
* Management command smoke (через call_command + mock unified loader)
  — продукт идёт без падений и кладёт отчёт.
"""

from __future__ import annotations

import json
from datetime import UTC
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.bar_sampling_ab import (
    BranchResult,
    PairComparison,
    default_feature_pipeline,
    evaluate_branch,
    run_ab_comparison,
    save_report,
    to_json_payload,
    to_markdown,
)

UTC = UTC


def _synth_ohlcv(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 30_000 + rng.normal(0, 100, n).cumsum()
    return pd.DataFrame(
        {
            "cryptocurrency": ["BTC/USDT"] * n,
            "series": ["BTC/USDT"] * n,
            "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
            "open_price": prices,
            "high_price": prices * 1.005,
            "low_price": prices * 0.995,
            "close_price": prices,
            "volume": rng.uniform(100, 1000, n),
        }
    )


# ──────────────────────────────────────────────────────────────────────
# PairComparison
# ──────────────────────────────────────────────────────────────────────


class TestPickWinner:
    def test_higher_primary_wins(self):
        comp = PairComparison(
            currency="BTC/USDT",
            branches=[
                BranchResult(
                    branch="a", currency="BTC/USDT", n_bars=100, n_features=20, f1_weighted=0.5
                ),
                BranchResult(
                    branch="b", currency="BTC/USDT", n_bars=100, n_features=20, f1_weighted=0.7
                ),
            ],
        )
        comp.pick_winner(primary="f1_weighted")
        assert comp.winner == "b"

    def test_tie_breaker_by_cscv(self):
        """Одинаковый F1 → меньший cscv overfit prob выигрывает."""
        comp = PairComparison(
            currency="BTC/USDT",
            branches=[
                BranchResult(
                    branch="a",
                    currency="BTC/USDT",
                    n_bars=100,
                    n_features=20,
                    f1_weighted=0.6,
                    cscv_overfit_probability=0.8,
                ),
                BranchResult(
                    branch="b",
                    currency="BTC/USDT",
                    n_bars=100,
                    n_features=20,
                    f1_weighted=0.6,
                    cscv_overfit_probability=0.2,
                ),
            ],
        )
        comp.pick_winner(primary="f1_weighted")
        assert comp.winner == "b"

    def test_error_branches_ignored(self):
        comp = PairComparison(
            currency="BTC/USDT",
            branches=[
                BranchResult(
                    branch="a", currency="BTC/USDT", n_bars=100, n_features=20, error="boom"
                ),
                BranchResult(
                    branch="b", currency="BTC/USDT", n_bars=100, n_features=20, f1_weighted=0.4
                ),
            ],
        )
        comp.pick_winner()
        assert comp.winner == "b"

    def test_all_failed(self):
        comp = PairComparison(
            currency="BTC/USDT",
            branches=[
                BranchResult(branch="a", currency="BTC/USDT", n_bars=0, n_features=0, error="x"),
                BranchResult(branch="b", currency="BTC/USDT", n_bars=0, n_features=0, error="y"),
            ],
        )
        comp.pick_winner()
        assert comp.winner is None
        assert "all branches failed" in (comp.winner_reason or "")


# ──────────────────────────────────────────────────────────────────────
# evaluate_branch
# ──────────────────────────────────────────────────────────────────────


class TestEvaluateBranch:
    def test_empty_bars_returns_error(self):
        res = evaluate_branch(
            branch="time",
            currency="BTC/USDT",
            bars_df=pd.DataFrame(),
            feature_pipeline=lambda df, *, with_fracdiff: (df, pd.Series()),
            wf_trainer=lambda X, y, currency, horizon: {},
        )
        assert res.error == "empty bars_df"
        assert res.n_bars == 0

    def test_feature_pipeline_exception_captured(self):
        def fp(df, *, with_fracdiff):
            raise RuntimeError("FE failure")

        res = evaluate_branch(
            branch="time",
            currency="BTC/USDT",
            bars_df=_synth_ohlcv(n=50),
            feature_pipeline=fp,
            wf_trainer=lambda X, y, currency, horizon: {},
        )
        assert res.error and "feature_pipeline failed" in res.error
        assert res.f1_weighted is None

    def test_trainer_exception_captured(self):
        def fp(df, *, with_fracdiff):
            return pd.DataFrame({"f1": [1, 2, 3]}), pd.Series([0, 1, 2])

        def trainer(X, y, currency, horizon):
            raise RuntimeError("trainer bang")

        res = evaluate_branch(
            branch="time",
            currency="BTC/USDT",
            bars_df=_synth_ohlcv(n=50),
            feature_pipeline=fp,
            wf_trainer=trainer,
        )
        assert res.error and "wf_trainer failed" in res.error

    def test_empty_X_after_pipeline(self):
        def fp(df, *, with_fracdiff):
            return pd.DataFrame(), pd.Series([], dtype=int)

        res = evaluate_branch(
            branch="time",
            currency="BTC/USDT",
            bars_df=_synth_ohlcv(n=20),
            feature_pipeline=fp,
            wf_trainer=lambda X, y, currency, horizon: {},
        )
        assert res.error and "empty X" in res.error

    def test_happy_path_collects_metrics(self):
        def fp(df, *, with_fracdiff):
            return pd.DataFrame({"f1": np.arange(10)}), pd.Series([0] * 5 + [1] * 5)

        def trainer(X, y, currency, horizon):
            return {
                "f1_weighted": 0.65,
                "accuracy": 0.7,
                "information_coefficient": 0.04,
                "sharpe_oos": 1.23,
                "cscv_overfit_probability": 0.3,
                "gate_passed": True,
            }

        res = evaluate_branch(
            branch="dollar",
            currency="ETH/USDT",
            bars_df=_synth_ohlcv(n=30),
            feature_pipeline=fp,
            wf_trainer=trainer,
            with_fracdiff=False,
        )
        assert res.error is None
        assert res.f1_weighted == pytest.approx(0.65)
        assert res.accuracy == pytest.approx(0.7)
        assert res.information_coefficient == pytest.approx(0.04)
        assert res.sharpe_oos == pytest.approx(1.23)
        assert res.cscv_overfit_probability == pytest.approx(0.3)
        assert res.gate_passed is True
        assert res.n_bars == 30
        assert res.n_features == 1


# ──────────────────────────────────────────────────────────────────────
# run_ab_comparison
# ──────────────────────────────────────────────────────────────────────


class TestRunAbComparison:
    def _mk_loader(self, per_branch_rows: dict[str, int]):
        def loader(currency, branch):
            n = per_branch_rows.get(branch, 0)
            if n == 0:
                return pd.DataFrame()
            return _synth_ohlcv(n=n)

        return loader

    def _mk_fp(self):
        def fp(df, *, with_fracdiff):
            n = len(df)
            return pd.DataFrame({"f": np.arange(n)}), pd.Series([0] * (n // 2) + [1] * (n - n // 2))

        return fp

    def _mk_trainer(self, per_branch_f1: dict[str, float]):
        # У нас pass nothing про branch — храним state через closure
        # Сам branch не доходит до trainer (он трогает только X/y).
        # Чтобы различить ветки, вшиваем зависимость от len(X) — каждой
        # ветке отдаём разный n.
        def trainer(X, y, currency, horizon):
            return {
                "f1_weighted": per_branch_f1.get(len(X), 0.5),
                "accuracy": 0.6,
                "cscv_overfit_probability": 0.4,
                "gate_passed": True,
            }

        return trainer

    def test_per_branch_isolation_one_fails(self):
        loader = self._mk_loader({"time": 100, "dollar": 0, "time_fracdiff": 80})
        results = run_ab_comparison(
            currencies=["BTC/USDT"],
            bars_loader=loader,
            feature_pipeline=self._mk_fp(),
            wf_trainer=self._mk_trainer({100: 0.5, 80: 0.65}),
        )
        assert len(results) == 1
        comp = results[0]
        branches = {b.branch: b for b in comp.branches}
        assert branches["dollar"].error == "empty bars_df"
        assert branches["time"].error is None
        assert branches["time_fracdiff"].error is None
        # winner — time_fracdiff (f1=0.65 > 0.5)
        assert comp.winner == "time_fracdiff"

    def test_loader_exception_handled(self):
        def loader(currency, branch):
            if branch == "dollar":
                raise RuntimeError("DB down")
            return _synth_ohlcv(n=50)

        results = run_ab_comparison(
            currencies=["BTC/USDT"],
            bars_loader=loader,
            feature_pipeline=self._mk_fp(),
            wf_trainer=self._mk_trainer({50: 0.6}),
        )
        comp = results[0]
        branches = {b.branch: b for b in comp.branches}
        assert "bars_loader failed" in branches["dollar"].error


# ──────────────────────────────────────────────────────────────────────
# Report formatters
# ──────────────────────────────────────────────────────────────────────


class TestReportFormatters:
    def _sample_results(self) -> list[PairComparison]:
        comp = PairComparison(
            currency="BTC/USDT",
            branches=[
                BranchResult(
                    branch="time",
                    currency="BTC/USDT",
                    n_bars=100,
                    n_features=20,
                    f1_weighted=0.5,
                    accuracy=0.6,
                    cscv_overfit_probability=0.3,
                    gate_passed=True,
                ),
                BranchResult(
                    branch="time_fracdiff",
                    currency="BTC/USDT",
                    n_bars=100,
                    n_features=21,
                    f1_weighted=0.55,
                    cscv_overfit_probability=0.25,
                    gate_passed=True,
                ),
            ],
        )
        comp.pick_winner()
        return [comp]

    def test_to_json_payload_structure(self):
        payload = to_json_payload(self._sample_results(), extras={"horizon": "24h"})
        assert payload["phase"] == "3.0.C"
        assert "generated_at" in payload
        assert payload["extras"] == {"horizon": "24h"}
        assert len(payload["pairs"]) == 1
        p = payload["pairs"][0]
        assert p["currency"] == "BTC/USDT"
        assert p["winner"] == "time_fracdiff"
        assert len(p["branches"]) == 2
        # должен сериализоваться валидно
        as_str = json.dumps(payload, ensure_ascii=False)
        round_trip = json.loads(as_str)
        assert round_trip["pairs"][0]["winner"] == "time_fracdiff"

    def test_to_markdown_contains_expected_sections(self):
        md = to_markdown(self._sample_results(), extras={"horizon": "24h"})
        assert "Phase 3.0" in md
        assert "BTC/USDT" in md
        assert "time_fracdiff" in md
        assert "Winner:" in md
        # markdown-таблица с обоими branch'ами
        assert "| time |" in md or "| time | " in md
        assert "| time_fracdiff |" in md or "| time_fracdiff | " in md

    def test_save_report_roundtrip(self, tmp_path: Path):
        results = self._sample_results()
        json_path, md_path = save_report(
            results,
            tmp_path,
            filename_stem="test_run",
            extras={"horizon": "24h"},
        )
        assert json_path.exists()
        assert md_path.exists()
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["pairs"][0]["winner"] == "time_fracdiff"
        md = md_path.read_text(encoding="utf-8")
        assert "BTC/USDT" in md


# ──────────────────────────────────────────────────────────────────────
# default_feature_pipeline (light smoke, без реального обучения)
# ──────────────────────────────────────────────────────────────────────


class TestDefaultFeaturePipeline:
    def test_without_fracdiff_returns_xy(self):
        df = _synth_ohlcv(n=400)
        X, y = default_feature_pipeline(df, with_fracdiff=False)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)
        assert len(X) > 0
        # numeric only
        for col in X.columns:
            assert pd.api.types.is_numeric_dtype(X[col]), col
        # target в [0, 1, 2]
        assert set(y.unique()) <= {0, 1, 2}

    def test_with_fracdiff_adds_columns(self):
        df = _synth_ohlcv(n=400)
        X_no, _ = default_feature_pipeline(df, with_fracdiff=False)
        X_yes, _ = default_feature_pipeline(df, with_fracdiff=True)
        # ENABLE_FRACTIONAL_DIFF=1 → должны появиться fracdiff_* колонки
        assert any(c.startswith("fracdiff_") for c in X_yes.columns)
        assert not any(c.startswith("fracdiff_") for c in X_no.columns)
        assert X_yes.shape[1] > X_no.shape[1]

    def test_excludes_meta_columns(self):
        df = _synth_ohlcv(n=400)
        X, _ = default_feature_pipeline(df, with_fracdiff=False)
        # date/series/cryptocurrency не должны попасть в X
        assert "date" not in X.columns
        assert "series" not in X.columns
        assert "cryptocurrency" not in X.columns


# ──────────────────────────────────────────────────────────────────────
# Management command smoke
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.django_db
class TestCompareBarSamplingCommand:
    def test_command_smoke_with_mocked_loaders(self, tmp_path: Path, monkeypatch):
        """
        End-to-end smoke: подменяем тяжёлые loader'ы и trainer на mocks,
        проверяем что команда запускается и кладёт отчёт.
        """
        from django.core.management import call_command

        from crypto_analysis.ml_models import bar_sampling_ab as ab

        # Подменяем bars_loader на простой synthetic
        # Подменяем wf_trainer на мгновенный mock
        def fake_bars_loader(*args, **kwargs):
            def loader(currency, branch):
                return _synth_ohlcv(n=200, seed=hash(branch) % 1000)

            return loader

        def fake_wf_trainer(*args, **kwargs):
            def trainer(X, y, currency, horizon):
                return {
                    "f1_weighted": 0.5 + 0.01 * len(X) % 0.1,
                    "accuracy": 0.55,
                    "cscv_overfit_probability": 0.2,
                    "gate_passed": True,
                }

            return trainer

        from crypto_analysis.management.commands import compare_bar_sampling as cmd_mod

        monkeypatch.setattr(cmd_mod, "_make_bars_loader", fake_bars_loader)
        monkeypatch.setattr(cmd_mod, "_make_wf_trainer", fake_wf_trainer)

        # Подменяем default_feature_pipeline на ULTRA-fast mock — иначе
        # smoke станет полноценным интеграционным тестом.
        def fake_pipeline(df, *, with_fracdiff, horizon="24h"):
            n = len(df)
            return (
                pd.DataFrame({"f1": np.arange(n), "f2": np.arange(n) * 2}),
                pd.Series([i % 3 for i in range(n)]),
            )

        monkeypatch.setattr(ab, "default_feature_pipeline", fake_pipeline)

        out_dir = tmp_path / "ab_out"
        stdout = StringIO()
        call_command(
            "compare_bar_sampling",
            "--currency",
            "BTC/USDT",
            "--horizon",
            "24h",
            "--folds",
            "3",
            "--purge",
            "12",
            "--min-train",
            "50",
            "--branches",
            "time,time_fracdiff,dollar",
            "--output-dir",
            str(out_dir),
            stdout=stdout,
        )
        # отчёт лежит
        files = list(out_dir.glob("*.json"))
        assert len(files) == 1
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        assert payload["pairs"][0]["currency"] == "BTC/USDT"
        branches = {b["branch"] for b in payload["pairs"][0]["branches"]}
        assert {"time", "time_fracdiff", "dollar"} <= branches

    def test_invalid_branch_errors_out(self, monkeypatch):
        from django.core.management import call_command

        stderr = StringIO()
        call_command(
            "compare_bar_sampling",
            "--currency",
            "BTC/USDT",
            "--branches",
            "time,bogus",
            stderr=stderr,
        )
        out = stderr.getvalue()
        assert "Unknown branches" in out

    def test_empty_currencies_errors_out(self, monkeypatch):
        # подменяем SIGNAL_PAIRS на пустой
        from django.conf import settings
        from django.core.management import call_command

        monkeypatch.setattr(settings, "SIGNAL_PAIRS", [])
        stderr = StringIO()
        call_command("compare_bar_sampling", stderr=stderr)
        assert "SIGNAL_PAIRS" in stderr.getvalue()
