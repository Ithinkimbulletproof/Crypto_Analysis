"""
Management command: import_wf_reports.

Одноразовый бэкфилл: прочитать все `models/wf_reports/wf_*.json`
и создать соответствующие WalkForwardResult в БД (Фаза 1.1).
Идемпотентен — повторный запуск пропускает уже импортированные.

Уникальность определяется парой (report_path), поэтому один и тот же
JSON-файл не импортируется дважды.

Использование:
    python manage.py import_wf_reports
    python manage.py import_wf_reports --dry-run
    python manage.py import_wf_reports --dir models/wf_reports
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from django.core.management.base import BaseCommand

from crypto_analysis.models import WalkForwardResult
from crypto_analysis.symbols import to_slash

WF_FILENAME_RE = re.compile(
    r"^wf_(?P<currency>.+?)_(?P<horizon>\d+[hd])_"
    r"(?P<ts>\d{8}_\d{6})\.json$"
)


class Command(BaseCommand):
    help = "Бэкфилл WalkForwardResult из JSON-отчётов models/wf_reports/"

    def add_arguments(self, parser):
        parser.add_argument("--dir", type=str, default="models/wf_reports")
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **opts):
        report_dir = Path(opts["dir"])
        dry_run = opts["dry_run"]

        if not report_dir.exists():
            self.stdout.write(
                self.style.WARNING(f"Директория {report_dir} не найдена — нечего импортировать")
            )
            return

        files = sorted(report_dir.glob("wf_*.json"))
        if not files:
            self.stdout.write(self.style.WARNING("JSON-отчётов не найдено"))
            return

        self.stdout.write(f"Найдено {len(files)} JSON-отчётов в {report_dir}")

        existing_paths = set(WalkForwardResult.objects.values_list("report_path", flat=True))

        created = 0
        skipped_existing = 0
        skipped_error = 0

        for fpath in files:
            path_str = str(fpath)
            if path_str in existing_paths:
                skipped_existing += 1
                continue

            try:
                with open(fpath, encoding="utf-8") as f:
                    report = json.load(f)
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Read error {fpath}: {e}"))
                skipped_error += 1
                continue

            currency = report.get("currency") or _parse_currency_from_name(fpath.name)
            horizon = report.get("horizon") or _parse_horizon_from_name(fpath.name)
            if not currency or not horizon:
                skipped_error += 1
                continue

            ts_raw = report.get("timestamp")
            ts_parsed = _parse_report_timestamp(ts_raw, fpath.name)

            gate = report.get("gate", {}) or {}
            gate_passed = bool(gate.get("passed"))
            recommendation = gate.get("recommendation", "review")
            gate_reasons = list(gate.get("reasons", []))

            if dry_run:
                self.stdout.write(f"[DRY] would import {fpath.name}")
                created += 1
                continue

            WalkForwardResult.objects.create(
                currency=currency,
                horizon=horizon,
                model_type=report.get("model_type", "stacking"),
                timestamp=ts_parsed,
                n_folds=report.get("n_folds"),
                train_size=report.get("train_size"),
                test_size=report.get("test_size") or report.get("oof_size"),
                f1_weighted=report.get("f1_weighted"),
                accuracy=report.get("accuracy"),
                long_precision=report.get("LONG_precision"),
                long_recall=report.get("LONG_recall"),
                short_precision=report.get("SHORT_precision"),
                short_recall=report.get("SHORT_recall"),
                long_count=report.get("LONG_count"),
                short_count=report.get("SHORT_count"),
                hold_count=report.get("HOLD_count"),
                cscv_overfit_probability=report.get("cscv_overfit_probability"),
                information_coefficient=report.get("information_coefficient"),
                psi_max_feature=report.get("psi_max_feature"),
                gate_passed=gate_passed,
                gate_reasons=gate_reasons,
                recommendation=recommendation,
                report_path=path_str,
                raw_metrics={
                    k: v
                    for k, v in report.items()
                    if isinstance(v, (int, float, str, bool, list, dict, type(None)))
                },
            )
            created += 1

        self.stdout.write(
            self.style.SUCCESS(
                f"Импортировано: {created} | уже было: {skipped_existing} | ошибок: {skipped_error}"
            )
        )


def _parse_currency_from_name(name: str) -> str:
    m = WF_FILENAME_RE.match(name)
    if not m:
        return ""
    return to_slash(m.group("currency"))


def _parse_horizon_from_name(name: str) -> str:
    m = WF_FILENAME_RE.match(name)
    return m.group("horizon") if m else ""


def _parse_report_timestamp(ts_raw, fname: str) -> datetime:
    if ts_raw:
        try:
            return datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        except Exception:
            pass
    m = WF_FILENAME_RE.match(fname)
    if m:
        try:
            return datetime.strptime(m.group("ts"), "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
        except Exception:
            pass
    return datetime.now(UTC)
