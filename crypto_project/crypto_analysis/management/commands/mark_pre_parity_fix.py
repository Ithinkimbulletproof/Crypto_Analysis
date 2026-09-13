"""
Management command: mark_pre_parity_fix.

Фаза 1.4: помечает ModelVersion-записи (и их backtest-отчёты), созданные
ДО применения fix'а Backtest/Live Feature Parity, флагом
backtest_validity='pre_parity_fix'.

Критерий: `trained_at < --cutoff` (либо `--all` — пометить вообще всё
со статусом ok).

Использование:
    python manage.py mark_pre_parity_fix --cutoff 2026-04-18T00:00:00Z
    python manage.py mark_pre_parity_fix --all
    python manage.py mark_pre_parity_fix --cutoff 2026-04-18T00:00:00Z --dry-run
    python manage.py mark_pre_parity_fix --reset  # вернуть всё в 'ok' (для тестов)
"""

from __future__ import annotations

import datetime as dt

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from crypto_analysis.models import ModelVersion


class Command(BaseCommand):
    help = "Пометить ModelVersion как pre_parity_fix (Фаза 1.4)."

    def add_arguments(self, parser):
        parser.add_argument(
            "--cutoff",
            type=str,
            default="",
            help="ISO-8601, напр. 2026-04-18T00:00:00Z. "
            "Всё trained_at < cutoff получит pre_parity_fix.",
        )
        parser.add_argument(
            "--all", action="store_true", help="Пометить все записи со status='ok'."
        )
        parser.add_argument(
            "--reset", action="store_true", help="Вернуть pre_parity_fix → ok (для отладки)."
        )
        parser.add_argument("--dry-run", action="store_true", help="Только показать, не менять БД.")

    def handle(self, *args, **opts):
        cutoff_raw: str = opts["cutoff"].strip()
        mark_all: bool = opts["all"]
        reset: bool = opts["reset"]
        dry_run: bool = opts["dry_run"]

        if reset:
            qs = ModelVersion.objects.filter(backtest_validity="pre_parity_fix")
            n = qs.count()
            self.stdout.write(f"[RESET] {n} записей pre_parity_fix → ok")
            if not dry_run:
                qs.update(backtest_validity="ok")
            return

        if not cutoff_raw and not mark_all:
            raise CommandError("Укажите --cutoff ISO-8601 или --all (или --reset)")

        if mark_all:
            qs = ModelVersion.objects.filter(backtest_validity="ok")
            label = "all status='ok'"
        else:
            try:
                cutoff = dt.datetime.fromisoformat(cutoff_raw.replace("Z", "+00:00"))
            except ValueError as e:
                raise CommandError(f"Некорректный --cutoff: {e}") from e
            if timezone.is_naive(cutoff):
                cutoff = timezone.make_aware(cutoff, timezone.utc)
            qs = ModelVersion.objects.filter(
                trained_at__lt=cutoff,
                backtest_validity="ok",
            )
            label = f"trained_at < {cutoff.isoformat()}"

        n = qs.count()
        self.stdout.write(f"Кандидатов на pre_parity_fix ({label}): {n}")

        if n == 0:
            return

        sample = qs.order_by("-trained_at")[:5]
        self.stdout.write("Первые 5 (самые свежие):")
        for mv in sample:
            self.stdout.write(
                f"  #{mv.pk} {mv.currency}/{mv.horizon}/{mv.model_type} "
                f"version={mv.version_hash} trained_at={mv.trained_at.isoformat()}"
            )

        if dry_run:
            self.stdout.write(self.style.WARNING("DRY-RUN: изменений не делаем."))
            return

        updated = qs.update(backtest_validity="pre_parity_fix")
        self.stdout.write(
            self.style.SUCCESS(
                f"Обновлено {updated} ModelVersion: backtest_validity → pre_parity_fix"
            )
        )
