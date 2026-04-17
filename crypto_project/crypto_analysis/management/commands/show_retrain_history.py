"""
Management command: show_retrain_history.

Таблица RetrainEvent: какие auto-retrain циклы запускались, с какими триггерами
и чем закончились (promoted/rejected/rolled_back/failed/blocked).
По умолчанию показывает последние 50 событий.

Использование:
    python manage.py show_retrain_history
    python manage.py show_retrain_history --currency BTC/USDT --horizon 24h
    python manage.py show_retrain_history --action rejected --limit 100
    python manage.py show_retrain_history --days 30
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from django.core.management.base import BaseCommand
from django.db.models import Count

from crypto_analysis.models import RetrainEvent


class Command(BaseCommand):
    help = "История auto-retrain циклов (RetrainEvent)"

    def add_arguments(self, parser):
        parser.add_argument("--currency", type=str, default="")
        parser.add_argument("--horizon", type=str, default="")
        parser.add_argument("--action", type=str, default="",
                            help="promoted/rejected/rolled_back/failed/blocked")
        parser.add_argument("--trigger", type=str, default="")
        parser.add_argument("--days", type=int, default=0,
                            help="Только события за последние N дней")
        parser.add_argument("--limit", type=int, default=50)
        parser.add_argument("--summary", action="store_true",
                            help="Только сводная статистика по action'ам")

    def handle(self, *args, **opts):
        qs = RetrainEvent.objects.all()

        if opts["currency"]:
            qs = qs.filter(currency=opts["currency"])
        if opts["horizon"]:
            qs = qs.filter(horizon=opts["horizon"])
        if opts["action"]:
            qs = qs.filter(action=opts["action"])
        if opts["trigger"]:
            qs = qs.filter(trigger=opts["trigger"])
        if opts["days"] and opts["days"] > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(days=opts["days"])
            qs = qs.filter(started_at__gte=cutoff)

        if opts["summary"]:
            summary = qs.values("action").annotate(n=Count("id")).order_by("-n")
            total = qs.count()
            self.stdout.write(f"Всего событий: {total}")
            for s in summary:
                pct = (s["n"] / total * 100) if total else 0
                self.stdout.write(
                    f"  {s['action']:15s} {s['n']:>5d}  ({pct:5.1f}%)"
                )
            return

        qs = qs.order_by("-started_at")[: opts["limit"]]
        rows = list(qs)
        if not rows:
            self.stdout.write(self.style.WARNING("Нет RetrainEvent по фильтрам"))
            return

        hdr = (f"{'Started':16s} {'Currency':10s} {'Horiz':5s} "
               f"{'Trigger':10s} {'Action':12s} {'Dur':>6s} "
               f"{'PrevHash':9s} {'NewHash':9s} {'DQ':>4s}")
        self.stdout.write(hdr)
        self.stdout.write("-" * len(hdr))

        for e in rows:
            dur = f"{e.duration_sec:.0f}s" if e.duration_sec is not None else "   -"
            prev_hash = (e.previous_version.version_hash[:8]
                         if e.previous_version else "-")
            new_hash = (e.new_version.version_hash[:8]
                        if e.new_version else "-")
            dq = f"{e.data_quality_score:.2f}" if e.data_quality_score is not None else "  -"
            started = e.started_at.strftime("%Y-%m-%d %H:%M") if e.started_at else "-"

            self.stdout.write(
                f"{started:16s} {e.currency:10s} {e.horizon:5s} "
                f"{e.trigger:10s} {e.action:12s} {dur:>6s} "
                f"{prev_hash:9s} {new_hash:9s} {dq:>4s}"
            )
            if e.reasons:
                self.stdout.write(
                    f"   reasons: {'; '.join(e.reasons)[:200]}"
                )
            if e.error_message:
                self.stdout.write(f"   error:   {e.error_message[:200]}")

        self.stdout.write("")
        self.stdout.write(self.style.SUCCESS(f"Записей: {len(rows)}"))
