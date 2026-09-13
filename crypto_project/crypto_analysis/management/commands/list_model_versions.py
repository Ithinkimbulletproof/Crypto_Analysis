"""
Management command: list_model_versions.

Таблица всех ModelVersion (или только champion) с ключевыми метриками.

Использование:
    python manage.py list_model_versions                       # только champion
    python manage.py list_model_versions --all                 # все статусы
    python manage.py list_model_versions --status candidate
    python manage.py list_model_versions --currency BTC/USDT
    python manage.py list_model_versions --currency BTC/USDT --history  # все версии этой пары
"""

from __future__ import annotations

from django.core.management.base import BaseCommand

from crypto_analysis.models import ModelVersion


class Command(BaseCommand):
    help = "Показать ModelVersion (реестр champion/challenger/archived/rejected)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--all", action="store_true", help="Все статусы (по умолчанию только champion)"
        )
        parser.add_argument(
            "--status",
            type=str,
            default="",
            help="Конкретный статус (champion, candidate, archived, …)",
        )
        parser.add_argument("--currency", type=str, default="")
        parser.add_argument("--horizon", type=str, default="")
        parser.add_argument("--model-type", type=str, default="")
        parser.add_argument(
            "--history",
            action="store_true",
            help="Показать всю историю (игнорирует --all/--status)",
        )
        parser.add_argument("--limit", type=int, default=200)

    def handle(self, *args, **opts):
        qs = ModelVersion.objects.all()
        if opts["currency"]:
            qs = qs.filter(currency=opts["currency"])
        if opts["horizon"]:
            qs = qs.filter(horizon=opts["horizon"])
        if opts["model_type"]:
            qs = qs.filter(model_type=opts["model_type"])

        if opts["history"]:
            qs = qs.order_by("currency", "horizon", "-trained_at")
        else:
            if opts["status"]:
                qs = qs.filter(status=opts["status"])
            elif not opts["all"]:
                qs = qs.filter(status="champion")
            qs = qs.order_by("-trained_at")

        qs = qs[: opts["limit"]]

        rows = list(qs)
        if not rows:
            self.stdout.write(self.style.WARNING("Нет ModelVersion по этим фильтрам"))
            return

        hdr = (
            f"{'Currency':12s} {'Horizon':7s} {'Model':12s} {'Status':12s} "
            f"{'Hash':9s} {'F1':>6s} {'CSCV':>6s} {'Trained':16s} "
            f"{'Promoted':16s}"
        )
        self.stdout.write(hdr)
        self.stdout.write("-" * len(hdr))

        for v in rows:
            f1 = f"{v.f1_weighted:.3f}" if v.f1_weighted is not None else "   -"
            cscv = f"{v.cscv_overfit_prob:.2f}" if v.cscv_overfit_prob is not None else "   -"
            trained = v.trained_at.strftime("%Y-%m-%d %H:%M") if v.trained_at else "-"
            promo = v.promoted_at.strftime("%Y-%m-%d %H:%M") if v.promoted_at else "-"
            self.stdout.write(
                f"{v.currency:12s} {v.horizon:7s} {v.model_type:12s} "
                f"{v.status:12s} {v.version_hash[:8]:9s} "
                f"{f1:>6s} {cscv:>6s} {trained:16s} {promo:16s}"
            )

        self.stdout.write("")
        self.stdout.write(self.style.SUCCESS(f"Записей: {len(rows)}"))
