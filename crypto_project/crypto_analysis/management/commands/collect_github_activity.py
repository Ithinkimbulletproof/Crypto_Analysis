"""
Django management command: collect_github_activity.

GitHub dev-activity collector (Фаза 2.1e).
Free, 60 req/h без токена, 5000 req/h с токеном (env GITHUB_TOKEN).
21 монета × 3 endpoints = 63 req/цикл — в --loop с interval=12h
не упрётся в лимит даже без токена.

Использование:
    python manage.py collect_github_activity                       # один проход
    python manage.py collect_github_activity --loop                # фоновой
    python manage.py collect_github_activity --loop --interval-hours 12

Советуется установить токен (GitHub → Settings → Developer → Personal
Access Token → classic, без scope, только public_repo read) и положить
в .env как GITHUB_TOKEN=...
"""
import signal
import sys
import time

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.github_activity_collector import collect_all_coins


class Command(BaseCommand):
    help = "GitHub dev-activity collector (commits, stars, contributors)"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--interval-hours", type=int, default=12)

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)

        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка GitHub collector…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"GitHub activity: loop={loop} interval={interval_hours}h"
        ))

        while running:
            try:
                n = collect_all_coins()
                self.stdout.write(f"Cycle: wrote {n} rows")
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Cycle error: {e}"))

            if not loop:
                break

            self.stdout.write(f"Next cycle in {interval_hours}h")
            time.sleep(interval_hours * 3600)
