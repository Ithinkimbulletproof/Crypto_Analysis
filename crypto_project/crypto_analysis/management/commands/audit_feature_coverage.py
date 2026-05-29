"""manage.py audit_feature_coverage — чекпоинт ПЕРЕД Feature Freeze (Фаза 3.5.1).

Проверяет, что все mandatory-фичи из `feature_registry` реально:
  A. создаются `FeatureEngineer.engineer_features` (с инжектом source-колонок);
  B. переживают `DataTransformer.fit` (попадают в feature_cols_);
  C. имеют стабильную схему (live-парити: набор колонок не зависит от длины окна);
  D. не вырождаются в NaN на тренировочном окне (warm-up warn).

Exit codes: 0 — OK, 1 — WARN, 2 — CRITICAL. `--strict` встраивается в pre-tune
gate (bulk_tune_all): при CRITICAL Optuna не должна стартовать.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.feature_registry import (
    BLOCK_SOURCE_COLUMNS,
    FEATURE_REGISTRY,
    mandatory_features,
)

EXIT_OK = 0
EXIT_WARN = 1
EXIT_CRITICAL = 2


def build_audit_sample(n: int = 24 * 120, seed: int = 42) -> pd.DataFrame:
    """Синтетический unified-DataFrame со ВСЕМИ source-колонками всех блоков.

    Эмулирует то, что `build_unified_dataframe` отдаёт при
    ENABLE_INTEGRATED_FEATURES=True. Если блок здесь не получит source-колонок —
    его фичи не создадутся, и аудит это поймает (как и в реальном пайплайне).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    close = np.maximum(100.0 + np.cumsum(rng.normal(0, 0.5, n)), 1.0)
    df = pd.DataFrame({
        "date": dates,
        "open_price": close + rng.normal(0, 0.1, n),
        "high_price": close + rng.uniform(0, 0.5, n),
        "low_price": close - rng.uniform(0, 0.5, n),
        "close_price": close,
        "volume": rng.uniform(100, 1000, n),
        "series": ["BTC/USDT"] * n,
        "chunk_id": 0,
        "funding_rate": rng.normal(0.0001, 0.0005, n),
        "open_interest": rng.uniform(1e6, 2e6, n),
        "long_ratio": rng.uniform(0.4, 0.6, n),
        "short_ratio": rng.uniform(0.4, 0.6, n),
        "liq_volume_usd_1h": rng.uniform(0, 1e5, n),
        "liq_count_1h": rng.integers(0, 50, n),
        "liq_long_volume_usd_1h": rng.uniform(0, 5e4, n),
        "liq_short_volume_usd_1h": rng.uniform(0, 5e4, n),
        "liq_imbalance_1h": rng.uniform(-1, 1, n),
        "liq_max_single_usd_1h": rng.uniform(0, 2e6, n),
        "ob_spread_bps": rng.uniform(1, 10, n),
        "ob_imbalance_top1": rng.uniform(-0.5, 0.5, n),
        "ob_imbalance_top5": rng.uniform(-0.5, 0.5, n),
        "ob_imbalance_top10": rng.uniform(-0.5, 0.5, n),
        "ob_microprice_bias": rng.uniform(-0.01, 0.01, n),
        "onchain_FlowInExNtv": rng.uniform(0, 1000, n),
        "onchain_FlowOutExNtv": rng.uniform(0, 1000, n),
        "onchain_CapMVRVCur": rng.uniform(0.5, 4, n),
        "onchain_NUPL": rng.uniform(-0.5, 0.8, n),
        "onchain_AdrActCnt": rng.uniform(1e5, 1e6, n),
        "sentiment_finbert_score": rng.uniform(-1, 1, n),
        "sentiment_news_score": rng.uniform(-1, 1, n),
        "sentiment_lunarcrush_score": rng.uniform(-1, 1, n),
        "news_count_1h": rng.integers(0, 10, n),
        "cross_btc_dominance": rng.uniform(40, 60, n),
        "cross_eth_btc_ratio": rng.uniform(0.04, 0.07, n),
        "cross_vix_price": rng.uniform(10, 30, n),
        "fear_greed_index": rng.uniform(10, 90, n),
    })
    return df


def run_audit(n: int = 24 * 120, nan_warn_threshold: float = 0.20) -> dict:
    """Полный прогон аудита → структурированный результат (без печати)."""
    from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
    from crypto_analysis.ml_models.tree_models import DataTransformer

    sample = build_audit_sample(n=n)
    fe = FeatureEngineer()
    engineered = fe.engineer_features(sample.copy())
    produced = set(engineered.columns)
    mandatory = mandatory_features()

    # A. Engineering coverage
    missing_engineering = sorted(m for m in mandatory if m not in produced)

    # B. Transformer survival
    transformer = DataTransformer(standardize=False)
    transformer.fit(engineered.copy())
    feature_cols = set(transformer.feature_cols_ or [])
    present = [m for m in mandatory if m in produced]
    missing_transformer = sorted(m for m in present if m not in feature_cols)

    # C. Schema stability (live-парити на уровне набора колонок):
    # схема engineer_features не должна зависеть от длины окна.
    half = max(24 * 30, n // 2)
    engineered_half = fe.engineer_features(sample.iloc[:half].copy())
    schema_full = {c for c in produced if c in mandatory}
    schema_half = {c for c in engineered_half.columns if c in mandatory}
    schema_drift = sorted(schema_full.symmetric_difference(schema_half))

    # D. Warm-up / sparsity (WARN)
    nan_warnings = []
    for m in present:
        nan_frac = float(engineered[m].isna().mean())
        if nan_frac > nan_warn_threshold:
            nan_warnings.append({"feature": m, "nan_frac": round(nan_frac, 3)})

    # Per-block summary
    blocks: dict[str, dict] = {}
    for name in mandatory:
        spec = FEATURE_REGISTRY[name]
        b = blocks.setdefault(spec.block, {"phase": spec.phase, "total": 0,
                                           "present": 0, "missing": []})
        b["total"] += 1
        if name in produced:
            b["present"] += 1
        else:
            b["missing"].append(name)

    critical = bool(missing_engineering or missing_transformer or schema_drift)
    warn = bool(nan_warnings)
    if critical:
        status, exit_code = "CRITICAL", EXIT_CRITICAL
    elif warn:
        status, exit_code = "WARN", EXIT_WARN
    else:
        status, exit_code = "OK", EXIT_OK

    return {
        "status": status,
        "exit_code": exit_code,
        "total_columns": len(produced),
        "mandatory_count": len(mandatory),
        "missing_engineering": missing_engineering,
        "missing_transformer": missing_transformer,
        "schema_drift": schema_drift,
        "nan_warnings": nan_warnings,
        "blocks": blocks,
        "source_blocks": list(BLOCK_SOURCE_COLUMNS.keys()),
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# Feature Coverage Audit (Фаза 3.5.1)",
        "",
        f"**Status: {result['status']}** (exit {result['exit_code']})",
        f"- Всего колонок на выходе engineer_features: {result['total_columns']}",
        f"- Mandatory-фич в registry: {result['mandatory_count']}",
        "",
        "## Покрытие по блокам",
        "",
        "| Блок | Фаза | present/total | missing |",
        "|---|---|---|---|",
    ]
    for block, b in sorted(result["blocks"].items()):
        miss = ", ".join(b["missing"]) if b["missing"] else "—"
        lines.append(f"| {block} | {b['phase']} | {b['present']}/{b['total']} | {miss} |")

    if result["missing_engineering"]:
        lines += ["", "## [CRITICAL] не созданы engineer_features",
                  "", *[f"- {m}" for m in result["missing_engineering"]]]
    if result["missing_transformer"]:
        lines += ["", "## [CRITICAL] отфильтрованы DataTransformer",
                  "", *[f"- {m}" for m in result["missing_transformer"]]]
    if result["schema_drift"]:
        lines += ["", "## [CRITICAL] нестабильная схема (зависит от длины окна)",
                  "", *[f"- {m}" for m in result["schema_drift"]]]
    if result["nan_warnings"]:
        lines += ["", "## [WARN] warm-up / разреженность (NaN > порога)", ""]
        lines += [f"- {w['feature']}: NaN={w['nan_frac']}" for w in result["nan_warnings"]]
    if result["status"] == "OK":
        lines += ["", "[OK] Все mandatory-фичи доходят до обучающей матрицы и стабильны."]
    return "\n".join(lines)


class Command(BaseCommand):
    help = "Аудит покрытия фич перед Feature Freeze / bulk-tune (Фаза 3.5.1)."

    def add_arguments(self, parser):
        parser.add_argument("--rows", type=int, default=24 * 120,
                            help="Размер синтетического окна (часов).")
        parser.add_argument("--json", type=str, default=None,
                            help="Путь для сохранения машинного JSON-отчёта.")
        parser.add_argument("--nan-threshold", type=float, default=0.20,
                            help="Порог доли NaN для WARN.")
        parser.add_argument("--strict", action="store_true",
                            help="Ненулевой exit при CRITICAL (для CI / pre-tune gate).")

    def handle(self, *args, **opts):
        result = run_audit(n=opts["rows"], nan_warn_threshold=opts["nan_threshold"])

        self.stdout.write(render_markdown(result))

        if opts["json"]:
            with open(opts["json"], "w", encoding="utf-8") as fh:
                json.dump(result, fh, ensure_ascii=False, indent=2)
            self.stdout.write(f"\nJSON сохранён: {opts['json']}")

        if result["status"] == "CRITICAL":
            self.stderr.write(self.style.ERROR("CRITICAL: незакрытые разрывы покрытия фич."))
            if opts["strict"]:
                raise SystemExit(EXIT_CRITICAL)
        elif result["status"] == "WARN":
            self.stdout.write(self.style.WARNING("WARN: см. warm-up предупреждения."))
        else:
            self.stdout.write(self.style.SUCCESS("OK: покрытие фич полное."))
