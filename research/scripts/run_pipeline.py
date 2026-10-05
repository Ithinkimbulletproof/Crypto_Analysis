"""Сборка исследования одной командой: от пустого каталога до вердикта.

Зачем нужен отдельный запускатель. Скрипты исследования связаны неявными
зависимостями по файлам, и порядок запуска нигде не был записан. На чистом
клоне это рвётся в четырёх местах подряд: ``fetch_funding`` требует
``perp_calendar.parquet`` от ``check_shortability``, ``evaluate_net_alpha``
требует ``spread_model.json`` от ``calibrate_spread``, а ``portfolio_sorts`` и
``funding_neutral_sorts`` — вселенную от ``build_universe``. Каждый обрыв
выглядит как ``FileNotFoundError`` глубоко внутри pandas, а не как «сначала
запусти вот это».

Отдельная тонкость, ради которой нельзя обойтись цепочкой ``&&``: часть шагов
возвращает код 1 ОСОЗНАННО. Это стоп-краны раздела 7 — они сообщают, что
порог пробит, и при этом честно записывают свои выходные файлы. Обычный
``&&`` остановил бы сборку на предупреждении, а ``;`` проглотил бы настоящую
ошибку. Поэтому каждый шаг здесь объявляет, какие файлы обязан оставить после
себя, и различаются три исхода: успех, сработавший стоп-кран (файлы на месте)
и поломка (файлов нет).

Запуск:
    python -m research.scripts.run_pipeline              # всё, пропуская готовое
    python -m research.scripts.run_pipeline --force      # пересобрать с нуля
    python -m research.scripts.run_pipeline --only build_universe check_shortability
    python -m research.scripts.run_pipeline --plan       # только показать порядок

Полная сборка с пустого каталога — порядка часа, почти всё время уходит на
выкачку дневной панели (около 21 тысячи файлов) и календаря фондирования.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Step:
    """Шаг пайплайна: модуль, его выходные файлы и смысл.

    ``outputs`` — то, по чему проверяется и «уже собрано», и «шаг отработал».
    ``stop_valve`` помечает шаги, которым код возврата 1 разрешён по смыслу:
    это заранее объявленный стоп-кран, а не сбой.
    """

    name: str
    what: str
    outputs: tuple[str, ...]
    stop_valve: bool = False
    needs: tuple[str, ...] = field(default_factory=tuple)
    # Модуль и аргументы, если шаг — тот же скрипт с другими опциями.
    module: str = ""
    args: tuple[str, ...] = field(default_factory=tuple)


# Порядок установлен эмпирически: именно в нём сборка проходит на чистом клоне.
STEPS: tuple[Step, ...] = (
    Step(
        "build_listing_calendar",
        "период листинга каждой пары по составу файлов архива",
        ("universe/listing_calendar_usdt.parquet",),
    ),
    Step(
        "build_daily_panel",
        "дневные бары спотовых USDT-пар за всю историю",
        ("panel/daily_ohlcv_usdt.parquet",),
        needs=("universe/listing_calendar_usdt.parquet",),
    ),
    Step(
        "build_universe",
        "вселенная без смещения выживания плюс смещённый двойник",
        (
            "universe/universe_survivorship_free.parquet",
            "universe/universe_biased_today.parquet",
        ),
        stop_valve=True,
        needs=("panel/daily_ohlcv_usdt.parquet",),
    ),
    Step(
        "check_shortability",
        "перп-календарь point-in-time: когда какую монету можно было шортить",
        ("universe/perp_calendar.parquet",),
        stop_valve=True,
        needs=("universe/universe_survivorship_free.parquet",),
    ),
    Step(
        "fetch_funding",
        "ставки фондирования по всем перпам",
        ("costs/funding.parquet",),
        needs=("universe/perp_calendar.parquet",),
    ),
    Step(
        "calibrate_spread",
        "модель спреда по настоящим котировкам bookTicker",
        ("costs/spread_model.json",),
        # Панель нужна как источник оборота и размаха, перп-календарь — чтобы
        # выбрать символы: файлы bookTicker существуют только у USD-M перпов,
        # и без календаря выборка соберёт спотовые монеты и сплошные 404.
        needs=(
            "panel/daily_ohlcv_usdt.parquet",
            "universe/perp_calendar.parquet",
        ),
    ),
    Step(
        "fetch_perp_data",
        "перпы для экспериментов A и B: соответствие споту, дневные цены, фондирование",
        (
            "universe/perp_map.parquet",
            "panel/daily_perp_usdt.parquet",
            "costs/funding_by_spot.parquet",
        ),
        # Фондирование перпов с точным символом берётся готовым у fetch_funding,
        # докачиваются только контракты с множителем (1000PEPEUSDT и т.п.).
        needs=(
            "panel/daily_ohlcv_usdt.parquet",
            "costs/funding.parquet",
        ),
    ),
    Step(
        "build_daily_panel_2017",
        "дневные бары с 2017-08 в отдельный файл — для попытки 35 (MA200 и выборка до T2)",
        ("panel/daily_ohlcv_usdt_2017.parquet",),
        # Код 1 здесь — найденная аномалия, а не сбой: файл пишется до проверки
        # качества, и в архиве до 2021 есть одна несогласованная строка
        # (AUDUSDT 2020-11-13, close выше high) — у фиатной пары, которую
        # попытка 35 исключает. Сама попытка повторяет проверку качества на
        # своей вселенной, и там любая проблема — поломка.
        stop_valve=True,
        needs=("universe/listing_calendar_usdt.parquet",),
        module="build_daily_panel",
        args=("--start-month", "2017-08", "--out", "panel/daily_ohlcv_usdt_2017.parquet"),
    ),
    Step(
        "fetch_dated_futures",
        "датированные фьючерсы COIN-M и USD-M: дневные бары и mark-цены — для попытки 36",
        ("panel/daily_dated_futures.parquet",),
    ),
    Step(
        "fetch_perp37",
        "USD-M перпы для попытки 37: klines всех USDT-перпов, премия и фондирование топ-30, манифест",
        (
            "attempt37/perp_klines.parquet",
            "attempt37/premium.parquet",
            "attempt37/funding.parquet",
            "attempt37/manifest.csv",
        ),
        needs=("panel/daily_ohlcv_usdt_2017.parquet",),
        module="ml_timing37",
        args=("--fetch",),
    ),
)


def _exists(rel: str) -> bool:
    return (DATA_DIR / rel).exists()


def _missing(step: Step) -> list[str]:
    return [o for o in step.outputs if not _exists(o)]


def _run(step: Step) -> tuple[str, float]:
    """Запустить шаг и вернуть (исход, секунды).

    Исходы: ok — код 0; stop_valve — код 1 у шага со стоп-краном, причём файлы
    на месте; failed — всё остальное.
    """
    started = time.monotonic()
    # Модуль запуска фиксирован кодом, а не вводом пользователя.
    proc = subprocess.run(
        [sys.executable, "-m", f"research.scripts.{step.module or step.name}", *step.args],
        check=False,
    )
    elapsed = time.monotonic() - started

    if proc.returncode == 0:
        return ("ok" if not _missing(step) else "failed"), elapsed
    if proc.returncode == 1 and step.stop_valve and not _missing(step):
        return "stop_valve", elapsed
    return "failed", elapsed


def _fmt(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} с"
    return f"{seconds / 60:.1f} мин"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="пересобрать даже готовое")
    parser.add_argument("--only", nargs="+", metavar="ШАГ", help="запустить только эти шаги")
    parser.add_argument("--plan", action="store_true", help="показать порядок и выйти")
    args = parser.parse_args()

    known = {s.name for s in STEPS}
    if args.only:
        unknown = sorted(set(args.only) - known)
        if unknown:
            print(f"неизвестные шаги: {', '.join(unknown)}")
            print(f"доступные: {', '.join(s.name for s in STEPS)}")
            return 2
        steps = tuple(s for s in STEPS if s.name in set(args.only))
    else:
        steps = STEPS

    print(f"каталог данных: {DATA_DIR}\n")
    print(f"{'шаг':<26} {'состояние':<12} что делает")
    print("-" * 100)
    for s in steps:
        state = "готово" if not _missing(s) else "нужно собрать"
        print(f"{s.name:<26} {state:<12} {s.what}")
    print()

    if args.plan:
        return 0

    stopped: list[str] = []
    for step in steps:
        if not args.force and not _missing(step):
            print(f"[пропуск]  {step.name}: файлы уже на месте")
            continue

        absent = [n for n in step.needs if not _exists(n)]
        if absent:
            print(f"[ОТКАЗ]    {step.name}: нет входных файлов: {', '.join(absent)}")
            print("           соберите предыдущие шаги или запустите без --only")
            return 1

        print(f"[запуск]   {step.name}: {step.what}")
        outcome, elapsed = _run(step)

        if outcome == "ok":
            print(f"[готово]   {step.name} за {_fmt(elapsed)}")
        elif outcome == "stop_valve":
            stopped.append(step.name)
            print(
                f"[СТОП-КРАН] {step.name} за {_fmt(elapsed)}: порог пробит, "
                "файлы записаны. Смотрите вывод шага — это заранее объявленная "
                "проверка, а не сбой."
            )
        else:
            lost = _missing(step)
            print(f"[ПОЛОМКА]  {step.name} за {_fmt(elapsed)}")
            if lost:
                print(f"           не создано: {', '.join(lost)}")
            return 1

    print()
    if stopped:
        print(f"сборка прошла, сработавшие стоп-краны: {', '.join(stopped)}")
        print("это ожидаемо: они сообщают о найденных аномалиях, а не о сбое")
    else:
        print("сборка прошла, ни один стоп-кран не сработал")
    print("\nдальше считаются результаты:")
    print("  python -m research.scripts.portfolio_sorts")
    print("  python -m research.scripts.shortability_by_quintile")
    print("  python -m research.scripts.evaluate_net_alpha")
    print("  python -m research.scripts.deflated_and_walkforward")
    print("  python -m research.scripts.funding_neutral_sorts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
