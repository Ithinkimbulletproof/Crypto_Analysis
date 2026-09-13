"""Общий скелет management-команд ``collect_*``.

Девятнадцать команд повторяли один и тот же каркас: разбор ``--pairs`` и
превращение пар в биржевые символы, объявление ``--loop``/``--interval``,
установка обработчиков SIGINT/SIGTERM, сон между циклами с опросом флага
остановки, ``try/except`` вокруг шага и печать «следующий цикл через …».
Каркас занимал 40-60 строк на команду, и копии успели разойтись в двух
местах — оба расхождения ниже сохранены как параметры, а не сведены
молча к одному варианту.

РАСХОЖДЕНИЕ 1 — что делает обработчик сигнала:

* ``exit_process=False`` — гасит только флаг; цикл доживает текущий шаг и
  выходит сам. Так сделано в командах, пишущих в БД пачками: ``SystemExit``
  из обработчика прилетал в произвольную точку, в том числе посреди
  ``bulk_create``.
* ``exit_process=True`` — дополнительно зовёт ``sys.exit(0)``, обрывая
  работу там, где её застал сигнал. Так сделано в остальных командах.

Второй вариант — известная проблема (см. комментарий в первых), но на
рефакторинге поведение не меняется: режим выбирает вызывающая команда.

РАСХОЖДЕНИЕ 2 — сон между циклами. Часть команд спала одним
``time.sleep(N)``, часть — отрезками по :data:`SHUTDOWN_POLL_SEC` с
проверкой флага. Здесь сон всегда с опросом: для команд первой группы это
неотличимо (их обработчик и так обрывал сон через ``SystemExit``), зато
вторая группа получает свой ранний выход.

ПОЧЕМУ НЕ ``fetching.collector_runtime.run_collector_loop``. Тот цикл —
для демонов внутри ``fetching/``: он вечный (одноразового прохода нет),
пишет в ``logging``, а не в ``self.stdout``/``self.stderr`` со стилями
Django, и спит с джиттером, чтобы коллекторы не долбили внешние API в
такт. Командам нужно ровно обратное: режим «один проход без --loop»,
вывод в поток команды и точный интервал, который пользователь задал
флагом. Это два разных цикла на двух слоях, а не одна копия в двух
местах; общего кода у них нет.
"""

from __future__ import annotations

import signal
import sys
import time
from collections.abc import Callable, Iterable
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.symbols import to_exchange_symbol

# Шаг опроса флага остановки во время сна между циклами (секунды).
SHUTDOWN_POLL_SEC = 2

# Тексты по умолчанию, повторявшиеся в командах дословно.
DEFAULT_PAIRS_HELP = "Пары через запятую. По умолчанию — CRYPTOPAIRS из .env"
DEFAULT_BATCH_HELP = "Размер пакета для bulk-вставки в БД (default: 50)"
DEFAULT_STOP_MESSAGE = "\nОстановка…"


class ShutdownFlag:
    """Флаг «цикл ещё работает»; гасится обработчиком сигнала.

    Объект вместо ``nonlocal running`` — чтобы флагом можно было делиться
    между обработчиком сигнала, функцией сна и телом цикла, не таская
    замыкания через границы модулей. ``while flag:`` читается так же, как
    прежнее ``while running:``.
    """

    __slots__ = ("running",)

    def __init__(self) -> None:
        self.running = True

    def __bool__(self) -> bool:
        return self.running


def sleep_until_next_cycle(
    seconds: float,
    flag: ShutdownFlag | None = None,
    *,
    poll_sec: float = SHUTDOWN_POLL_SEC,
) -> None:
    """Сон ``seconds`` короткими отрезками: сигнал прерывает его между ними."""
    deadline = time.time() + seconds
    while (flag is None or flag.running) and time.time() < deadline:
        time.sleep(min(poll_sec, deadline - time.time()))


def install_shutdown_handlers(
    command: BaseCommand,
    message: str = DEFAULT_STOP_MESSAGE,
    *,
    stop: Callable[[], object] | None = None,
    exit_process: bool = False,
) -> ShutdownFlag:
    """Повесить обработчики SIGINT/SIGTERM и вернуть флаг «цикл работает».

    Свободная функция, а не только метод :class:`CollectorCommand`: тот же
    обработчик нужен долгим командам, которые коллекторами не являются и от
    базы не наследуются (``walk_forward_backtest``). Наследовать их от
    ``CollectorCommand`` ради двух строк ``signal.signal`` значило бы выдать
    им заодно ``--pairs``/``--loop`` и поменять ``--help``.

    ``message`` печатается в ``command.stdout`` стилем WARNING — так, как
    это делали все прежние копии. ``stop`` (остановка WS-коллектора) зовётся
    до выхода. Про ``exit_process`` см. «РАСХОЖДЕНИЕ 1» в докстроке модуля.
    """
    flag = ShutdownFlag()

    def _shutdown(signum: int, frame: Any) -> None:
        flag.running = False
        command.stdout.write(command.style.WARNING(message))
        if stop is not None:
            stop()
        if exit_process:
            sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    return flag


class CollectorCommand(BaseCommand):
    """База для команд ``collect_*``.

    Ничего не делает сама по себе: набор кирпичей, из которых собран
    ``handle`` каждой команды. Разбит на четыре части — объявление
    аргументов, разбор опций, установка останова, запуск цикла.
    """

    # ------------------------------------------------------------------
    # Аргументы. Помощь передаётся явно: у команд она исторически разная
    # (и местами отсутствует), а ``--help`` менять нельзя.
    # ------------------------------------------------------------------

    @staticmethod
    def add_pairs_argument(parser: Any, *, help: str | None = DEFAULT_PAIRS_HELP) -> None:
        """``--pairs BTC/USDT,ETH/USDT`` — пустая строка означает «из настроек»."""
        parser.add_argument("--pairs", type=str, default="", help=help)

    @staticmethod
    def add_loop_argument(parser: Any, *, help: str | None = None) -> None:
        """``--loop`` — работать бесконечно вместо одного прохода."""
        parser.add_argument("--loop", action="store_true", help=help)

    @staticmethod
    def add_interval_argument(
        parser: Any,
        *,
        default: int,
        flag: str = "--interval",
        help: str | None = None,
    ) -> None:
        """Интервал цикла. Единица измерения зашита в имя флага и в текст помощи."""
        parser.add_argument(flag, type=int, default=default, help=help)

    @staticmethod
    def add_batch_argument(
        parser: Any, *, default: int = 50, help: str | None = DEFAULT_BATCH_HELP
    ) -> None:
        """``--batch`` — размер пачки для ``bulk_create`` у WS-коллекторов."""
        parser.add_argument("--batch", type=int, default=default, help=help)

    # ------------------------------------------------------------------
    # Разбор опций
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_pairs(
        options: dict[str, Any],
        *,
        key: str = "pairs",
        default: Iterable[str] | None = None,
    ) -> list[str]:
        """Пары из ``--pairs`` или, если флаг пуст, из ``default``/CRYPTOPAIRS."""
        raw = options.get(key) or ""
        if raw:
            return [p.strip() for p in raw.split(",") if p.strip()]
        if default is not None:
            return list(default)
        return list(settings.CRYPTOPAIRS)

    @classmethod
    def resolve_symbols(
        cls,
        options: dict[str, Any],
        *,
        key: str = "pairs",
        default: Iterable[str] | None = None,
    ) -> list[str]:
        """Пары, схлопнутые в биржевые символы: ``BTC/USDT`` → ``BTCUSDT``."""
        return [to_exchange_symbol(p) for p in cls.resolve_pairs(options, key=key, default=default)]

    # ------------------------------------------------------------------
    # Останов
    # ------------------------------------------------------------------

    def install_shutdown(
        self,
        message: str = DEFAULT_STOP_MESSAGE,
        *,
        stop: Callable[[], object] | None = None,
        exit_process: bool = False,
    ) -> ShutdownFlag:
        """Повесить обработчик SIGINT/SIGTERM и вернуть флаг для цикла.

        ``stop`` — метод остановки WS-коллектора (вызывается до выхода).
        Про ``exit_process`` см. «РАСХОЖДЕНИЕ 1» в докстроке модуля.
        """
        return install_shutdown_handlers(self, message, stop=stop, exit_process=exit_process)

    # ------------------------------------------------------------------
    # Запуск
    # ------------------------------------------------------------------

    def run_ws_collector(self, collector: Any, *, message: str = DEFAULT_STOP_MESSAGE) -> None:
        """Блокирующий запуск WebSocket-коллектора с корректным остановом."""
        self.install_shutdown(message, stop=collector.stop, exit_process=True)
        collector.start()

    def announce_loop(
        self,
        label: str,
        *,
        loop: bool,
        interval_hours: int,
        backfill: bool | None = None,
    ) -> None:
        """Строка-шапка режима: ``<label>: loop=… interval=…h [backfill=…]``."""
        tail = "" if backfill is None else f" backfill={backfill}"
        self.stdout.write(
            self.style.SUCCESS(f"{label}: loop={loop} interval={interval_hours}h{tail}")
        )

    def run_warmup(
        self, warmup: Callable[[], object], *, error_prefix: str = "Backfill error"
    ) -> None:
        """Разовый прогрев (обычно backfill истории): его падение не срывает цикл."""
        try:
            warmup()
        except Exception as e:
            self.stderr.write(self.style.ERROR(f"{error_prefix}: {e}"))

    def run_periodic(
        self,
        step: Callable[[], object],
        *,
        flag: ShutdownFlag,
        loop: bool,
        interval_sec: float,
        next_message: str,
        error_prefix: str,
    ) -> None:
        """Шаг → (если ``--loop``) сон → шаг → … пока не погашен ``flag``.

        Без ``--loop`` шаг выполняется ровно один раз. Падение шага пишется
        в stderr и не останавливает цикл: внешние API отваливаются
        регулярно, а коллектор должен это пережить.
        """
        while flag:
            try:
                step()
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"{error_prefix}: {e}"))

            if not loop:
                break

            self.stdout.write(next_message)
            sleep_until_next_cycle(interval_sec, flag)


__all__ = [
    "DEFAULT_BATCH_HELP",
    "DEFAULT_PAIRS_HELP",
    "DEFAULT_STOP_MESSAGE",
    "SHUTDOWN_POLL_SEC",
    "CollectorCommand",
    "ShutdownFlag",
    "sleep_until_next_cycle",
]
