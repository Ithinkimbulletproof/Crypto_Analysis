"""
Phase 3.5.1 — Feature Coverage Audit.

Гарантия перед bulk-tune (Фаза 3.6): каждый mandatory-блок фич реально доходит
до обучающей матрицы и до live-пути. Покрываем:

* registry синхронизирован с реальным выходом engineer_features (0 CRITICAL)
* каждая mandatory-фича переживает DataTransformer.fit
* схема стабильна (не зависит от длины окна — live-парити на уровне колонок)
* fault-injection: фантомная mandatory-фича → CRITICAL
* build_audit_sample содержит все source-колонки registry
* management command отрабатывает без падений
"""
from __future__ import annotations

import io

import pytest
from django.core.management import call_command

from crypto_analysis.ml_models import feature_registry as reg
from crypto_analysis.ml_models.feature_registry import (
    BLOCK_SOURCE_COLUMNS,
    FeatureSpec,
    mandatory_features,
)
from crypto_analysis.management.commands.audit_feature_coverage import (
    build_audit_sample,
    run_audit,
)


@pytest.fixture(scope="module")
def audit_result():
    # Меньшее окно для скорости (30d достаточно для большинства блоков).
    return run_audit(n=24 * 90)


class TestRegistrySync:
    def test_status_not_critical(self, audit_result):
        assert audit_result["status"] in ("OK", "WARN")
        assert audit_result["exit_code"] in (0, 1)

    def test_no_missing_engineering(self, audit_result):
        assert audit_result["missing_engineering"] == []

    def test_no_missing_transformer(self, audit_result):
        assert audit_result["missing_transformer"] == []

    def test_schema_stable(self, audit_result):
        assert audit_result["schema_drift"] == []

    def test_all_blocks_full_coverage(self, audit_result):
        for block, b in audit_result["blocks"].items():
            assert b["present"] == b["total"], f"{block}: {b['missing']}"

    def test_registry_nontrivial(self):
        assert len(mandatory_features()) >= 50


class TestSourceSample:
    def test_sample_has_all_source_columns(self):
        sample = build_audit_sample(n=24 * 10)
        cols = set(sample.columns)
        for block, src in BLOCK_SOURCE_COLUMNS.items():
            for c in src:
                assert c in cols, f"{block}: source-колонка {c} отсутствует в sample"

    def test_sample_deterministic(self):
        a = build_audit_sample(n=240, seed=1)
        b = build_audit_sample(n=240, seed=1)
        assert a["close_price"].equals(b["close_price"])


class TestFaultInjection:
    def test_phantom_mandatory_feature_is_critical(self, monkeypatch):
        phantom = "liq_does_not_exist_xyz"
        monkeypatch.setitem(
            reg.FEATURE_REGISTRY, phantom,
            FeatureSpec(name=phantom, block="liquidation", phase="2.1a",
                        mandatory=True),
        )
        result = run_audit(n=24 * 40)
        assert result["status"] == "CRITICAL"
        assert phantom in result["missing_engineering"]
        assert result["exit_code"] == 2


class TestManagementCommand:
    def test_command_runs(self):
        out = io.StringIO()
        # rows поменьше для скорости; не --strict, чтобы не кинуть SystemExit
        call_command("audit_feature_coverage", "--rows", str(24 * 40), stdout=out)
        text = out.getvalue()
        assert "Feature Coverage Audit" in text
        assert "Покрытие по блокам" in text
