"""
Мягкая остановка live_monitor.

Монитор проверяет файл-флаг в начале цикла, между фазами и во время сна
(`Command._stop_requested`). Команда создаёт этот файл, поэтому монитор
завершает текущий цикл и выходит штатно, не обрывая работу с ордерами —
в отличие от принудительного завершения процесса.

Путь к файлу зависит от рабочей директории монитора, поэтому она читается
из реестра, который live_monitor пишет при старте.
"""

import os

from django.core.management.base import BaseCommand

# Константы берём у самого монитора, чтобы путь к флагу был задан ровно
# в одном месте: разъехавшиеся копии пути делают механизм неработающим.
from crypto_analysis.management.commands.live_monitor import (
    REGISTRY_CWD_FILE,
    STOP_FILE_NAME,
)
from crypto_analysis.trading.strategy_config import DATA_DIR


class Command(BaseCommand):
    help = "Мягко остановить live_monitor: создаёт файл-флаг остановки"

    def add_arguments(self, parser):
        parser.add_argument(
            "--cwd",
            type=str,
            default=None,
            help=(
                "Рабочая директория запущенного монитора. По умолчанию берётся "
                f"из {REGISTRY_CWD_FILE}, а если его нет — текущая директория."
            ),
        )

    def handle(self, *args, **options):
        cwd = options.get("cwd") or self._registered_cwd() or os.getcwd()
        stop_dir = os.path.join(cwd, DATA_DIR)
        os.makedirs(stop_dir, exist_ok=True)
        stop_file = os.path.join(stop_dir, STOP_FILE_NAME)

        with open(stop_file, "w", encoding="utf-8") as f:
            f.write("stop")

        self.stdout.write(self.style.SUCCESS(f"Флаг остановки создан: {stop_file}"))
        self.stdout.write("Монитор завершит текущий цикл и выйдет (до 2 секунд при простое).")

    def _registered_cwd(self) -> str | None:
        """Рабочая директория монитора из реестра; None, если реестра нет."""
        try:
            with open(REGISTRY_CWD_FILE, encoding="utf-8") as f:
                return f.read().strip() or None
        except OSError:
            self.stdout.write(
                self.style.WARNING(
                    f"Реестр {REGISTRY_CWD_FILE} не найден — используем текущую директорию."
                )
            )
            return None
