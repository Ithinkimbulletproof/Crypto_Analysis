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

from crypto_analysis.fetching.github_activity_collector import collect_all_coins
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "GitHub dev-activity collector (commits, stars, contributors)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser)
        self.add_interval_argument(parser, flag="--interval-hours", default=12)

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)

        flag = self.install_shutdown("\nОстановка GitHub collector…", exit_process=True)

        self.announce_loop("GitHub activity", loop=loop, interval_hours=interval_hours)

        def _cycle():
            n = collect_all_coins()
            self.stdout.write(f"Cycle: wrote {n} rows")

        self.run_periodic(
            _cycle,
            flag=flag,
            loop=loop,
            interval_sec=interval_hours * 3600,
            next_message=f"Next cycle in {interval_hours}h",
            error_prefix="Cycle error",
        )
