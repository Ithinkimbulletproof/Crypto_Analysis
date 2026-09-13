"""
Feature Freeze Gate.

Покрываем:
* schema_hash детерминирован и чувствителен к изменению набора колонок
* reference_feature_columns содержит mandatory-фичи и не содержит target/служебных
* save → load round-trip; assert_feature_freeze проходит на свежем snapshot
* tampered snapshot (другой hash) → FeatureFreezeError с диффом
* autocreate=False без snapshot → FeatureFreezeError
* bulk_tune_all --dry-run печатает очередь и не падает
"""

from __future__ import annotations

import io
import json

import pytest
from django.core.management import call_command

from crypto_analysis.ml_models import feature_freeze as ff
from crypto_analysis.ml_models.feature_freeze import (
    FeatureFreezeError,
    reference_feature_columns,
    schema_hash,
)


@pytest.fixture(scope="module")
def ref_cols():
    return reference_feature_columns(rows=24 * 60)


class TestSchemaHash:
    def test_deterministic(self):
        cols = ["a", "b", "c"]
        assert schema_hash(cols) == schema_hash(["c", "b", "a"])

    def test_sensitive_to_change(self):
        assert schema_hash(["a", "b"]) != schema_hash(["a", "b", "c"])


class TestReferenceColumns:
    def test_contains_mandatory(self, ref_cols):
        from crypto_analysis.ml_models.feature_registry import mandatory_features

        cols = set(ref_cols)
        missing = [m for m in mandatory_features() if m not in cols]
        assert missing == [], f"mandatory не в reference: {missing}"

    def test_excludes_service_columns(self, ref_cols):
        for bad in ("target", "date", "series", "market_regime", "trend_strength"):
            assert bad not in ref_cols

    def test_nonempty(self, ref_cols):
        assert len(ref_cols) > 100


class TestSnapshotRoundTrip:
    def test_save_then_assert_ok(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ff, "SNAPSHOT_DIR", tmp_path)
        snap = ff.save_feature_snapshot(version="testv1", rows=24 * 40)
        assert (tmp_path / "features_snapshot_testv1.json").exists()
        result = ff.assert_feature_freeze(version="testv1", autocreate=False, rows=24 * 40)
        assert result["status"] == "ok"
        assert result["n_features"] == snap["n_features"]

    def test_tampered_snapshot_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ff, "SNAPSHOT_DIR", tmp_path)
        ff.save_feature_snapshot(version="testv2", rows=24 * 40)
        path = tmp_path / "features_snapshot_testv2.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["hash"] = "deadbeef"
        data["columns"] = [*data["columns"][:-3], "phantom_a", "phantom_b"]
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(FeatureFreezeError) as exc:
            ff.assert_feature_freeze(version="testv2", autocreate=False, rows=24 * 40)
        assert "phantom_a" in str(exc.value) or "phantom_b" in str(exc.value)

    def test_missing_snapshot_no_autocreate_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ff, "SNAPSHOT_DIR", tmp_path)
        with pytest.raises(FeatureFreezeError):
            ff.assert_feature_freeze(version="never_created", autocreate=False, rows=24 * 40)

    def test_autocreate_creates(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ff, "SNAPSHOT_DIR", tmp_path)
        result = ff.assert_feature_freeze(version="autov", autocreate=True, rows=24 * 40)
        assert result["version"] == "autov"
        assert (tmp_path / "features_snapshot_autov.json").exists()


class TestBulkTuneDryRun:
    def test_dry_run_lists_queue(self):
        out = io.StringIO()
        call_command(
            "bulk_tune_all",
            "--dry-run",
            "--pairs",
            "BTC/USDT,ETH/USDT",
            "--horizons",
            "24h",
            "--models",
            "xgb,lgb",
            stdout=out,
        )
        text = out.getvalue()
        assert "DRY-RUN" in text
        assert "4 studies" in text
        assert "BTC/USDT | 24h | xgb" in text
