"""Feature Freeze Gate (Фаза 3.6).

Замораживает состав фич перед дорогостоящим bulk-tune. Идея: имя Optuna-студии
версионируется `FEATURE_FREEZE_VERSION`, а snapshot (отсортированный список колонок
+ SHA256) фиксируется в `hyperparams/features_snapshot_<version>.json`.

Если набор колонок `engineer_features` изменился, а версия НЕ bump'нута —
`assert_feature_freeze` падает с диффом (что добавилось/убавилось) и инструкцией:
либо откатить изменение фич, либо bump'нуть `FEATURE_FREEZE_VERSION` (новая студия,
накопленные trials старой версии при этом сохраняются как prior).

Накопление trials в SQLite корректно ТОЛЬКО при неизменных (version + target).
Меняешь состав фич без смены таргета — landscape гиперов почти не меняется,
но snapshot защищает от случайного дрейфа (забыли/сломали блок фич).
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Bump при ОСОЗНАННОМ изменении состава фич или таргета.
# То же значение зашито в имени Optuna-студии (hyperparams_tuner).
# 2026.05.30 — финализация feature set: добавлены math-analysis блоки 3.5.2
# (wavelet) / 3.5.3 (signatures) / 3.5.4 (OU). Первая полноценная заморозка
# перед bulk-tune; прежний лейбл 2026.04.17 не использовался (студий/снапшота
# не было).
# 2026.06.17 — research-дополнение (Группы A/B/C): +76 колонок — B1 range-vol,
# B4 complexity (Hurst/Higuchi/entropy), B3 SSR/NVT, B2 perp-basis/funding-
# dispersion, A3 Coinbase premium, A4/C2 Deribit DVOL/skew/VRP, A1 OFI,
# C1 miner/Hash-Ribbons. Снапшот пересоздан freeze_features --force.
# 2026.07.06 — дедуп raw+scaled: убран задвоенный scaled-концат в
# preprocessing_data (df_train_std/processed CSV: ~492→~250 колонок). Схема
# engineer_features НЕ менялась → freeze-хэш тот же, но реальный модельный вход
# изменился (ушли _1-дубли), поэтому bump ради СЕГРЕГАЦИИ Optuna-студий:
# clean-trials не должны смешаться с dup-space trials остановленного перебора.
# 2026.09.13 — чистка ML-слоя: (1) убран close-only прокси
# create_multitimeframe_features (rsi_4h/bb_position_4h/ema_cross_4h/
# volatility_4h + 1d-аналоги) — остался полноценный OHLC-ресемпл
# create_real_mtf_features; (2) финальное заполнение пропусков переведено с
# ffill().bfill() на чистый ffill — bfill протягивал будущее назад (утечка);
# (3) NON_FEATURE_COLUMNS дополнены chunk_id/has_gap/symbol и др., они больше
# не уезжают в X. Состав и значения фич изменились → новая студия Optuna.
FEATURE_FREEZE_VERSION = "2026.09.13"

SNAPSHOT_DIR = Path("hyperparams")

# Колонки, не являющиеся признаками (target / служебные / цены-таргеты).
#
# ЕДИНЫЙ список для всего ML-слоя: train_models, tree_models и bar_sampling_ab
# раньше дропали каждый свой набор, и в основном обучающем пайплайне в X
# попадал `chunk_id` — монотонный int64-счётчик отрезков истории, ровно тот
# «признак эпохи», против которого написан nonstationary_features.
NON_FEATURE_COLUMNS = {
    "date",
    "target",
    "series",
    "symbol",
    "cryptocurrency",
    "news_hour",
    "chunk_id",
    "has_gap",
    "time_since_last_bar_minutes",
    "trend_strength",
    "target_trend_strength_norm",
    "market_regime",
    "close_price_1h",
    "close_price_24h",
}


class FeatureFreezeError(RuntimeError):
    """Состав фич разошёлся со snapshot, а версия не bump'нута."""


def reference_feature_columns(rows: int = 24 * 90) -> list[str]:
    """Детерминированный список feature-колонок на эталонном входе.

    Использует тот же синтетический unified-DF, что и audit_feature_coverage
    (все source-колонки всех блоков), поэтому отражает ПОЛНУЮ схему фич.
    """
    from crypto_analysis.management.commands.audit_feature_coverage import (
        build_audit_sample,
    )
    from crypto_analysis.ml_models.feature_engineering import FeatureEngineer

    sample = build_audit_sample(n=rows)
    out = FeatureEngineer().engineer_features(sample.copy())
    return sorted(c for c in out.columns if c not in NON_FEATURE_COLUMNS)


def schema_hash(columns) -> str:
    payload = "\n".join(sorted(columns))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def snapshot_path(version: str = FEATURE_FREEZE_VERSION) -> Path:
    return SNAPSHOT_DIR / f"features_snapshot_{version}.json"


def save_feature_snapshot(version: str = FEATURE_FREEZE_VERSION, rows: int = 24 * 90) -> dict:
    cols = reference_feature_columns(rows=rows)
    snap = {
        "version": version,
        "hash": schema_hash(cols),
        "n_features": len(cols),
        "columns": cols,
        "created_at": datetime.now(UTC).isoformat(),
    }
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_path(version).write_text(
        json.dumps(snap, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Feature snapshot сохранён: %s (%d фич)", snapshot_path(version), len(cols))
    return snap


def load_feature_snapshot(version: str = FEATURE_FREEZE_VERSION) -> dict | None:
    path = snapshot_path(version)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def assert_feature_freeze(
    version: str = FEATURE_FREEZE_VERSION, autocreate: bool = True, rows: int = 24 * 90
) -> dict:
    """Проверяет, что текущая схема фич совпадает со snapshot версии.

    autocreate=True: если snapshot отсутствует — создаёт его (первый запуск freeze).
    Несовпадение хэша → FeatureFreezeError с диффом и инструкцией.
    """
    current = reference_feature_columns(rows=rows)
    current_hash = schema_hash(current)

    snap = load_feature_snapshot(version)
    if snap is None:
        if autocreate:
            logger.warning(
                "Feature snapshot для версии %s отсутствует — создаю (первый freeze).",
                version,
            )
            return save_feature_snapshot(version=version, rows=rows)
        raise FeatureFreezeError(
            f"Нет snapshot для версии {version}. Запусти save_feature_snapshot "
            f"или manage.py freeze_features."
        )

    if snap["hash"] == current_hash:
        return {"status": "ok", "version": version, "n_features": len(current)}

    prev = set(snap.get("columns", []))
    cur = set(current)
    added = sorted(cur - prev)
    removed = sorted(prev - cur)
    raise FeatureFreezeError(
        "Состав фич изменился, но FEATURE_FREEZE_VERSION не bump'нут.\n"
        f"  версия: {version}\n"
        f"  добавлено ({len(added)}): {added[:20]}{' …' if len(added) > 20 else ''}\n"
        f"  убрано ({len(removed)}): {removed[:20]}{' …' if len(removed) > 20 else ''}\n"
        "Действие: либо откати изменение фич, либо bump FEATURE_FREEZE_VERSION "
        "(в ml_models/feature_freeze.py) и пересоздай snapshot — это начнёт новую "
        "Optuna-студию, сохранив старые trials как prior."
    )
