"""Run the forward-only local paper experiment from the repository root."""

import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

from .archive import fingerprint, read_db
from .report import make_report, render
from .runtime import collect, stop_path

DEFAULT = Path(__file__).resolve().parents[1] / "intraday-data" / "paper.sqlite3"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальная бумажная торговля Bybit")
    subs = parser.add_subparsers(dest="action", required=True)
    run = subs.add_parser("run", help="Сбор и бумажное исполнение")
    run.add_argument("--seconds", type=int, help="Ограничить длительность сеанса")
    report = subs.add_parser("report", help="Отчёт о сделках и качестве событий")
    report.add_argument("--json", action="store_true")
    journal = subs.add_parser("journal", help="Последние записи журнала в порядке получения")
    journal.add_argument(
        "--kind", help="Например: signal, skip, decision, entry, exit, funding_adjustment"
    )
    journal.add_argument("--limit", type=int, default=30)
    stop = subs.add_parser("stop", help="Сохранить запрет входа и запросить закрытие позиций")
    resume = subs.add_parser("resume", help="Снять ручной запрет для следующего запуска")
    for sub in (run, report, journal, stop, resume):
        sub.add_argument("--db", type=Path, default=DEFAULT)
    args = parser.parse_args(argv)
    path = args.db.resolve()
    flag = stop_path(path)
    if args.action == "run":
        if args.seconds is not None and args.seconds <= 0:
            parser.error("--seconds должно быть положительным")
        print(f"Бумажный режим · {path}", flush=True)
        result = collect(path, args.seconds)
        print(json.dumps(result, ensure_ascii=False))
        if result["open_positions"] or result["pending"] or result["funding_pending"]:
            print("Остались обязательства. Следующий запуск с этой БД продолжит их обработку.")
            return 2
        return int(
            not all(result["fresh_books_this_run"].values())
            and result["stop"] == "run_duration_elapsed"
        )
    if args.action in {"stop", "resume"}:
        if args.action == "stop":
            path.parent.mkdir(parents=True, exist_ok=True)
            flag.touch()
            print(f"Ручная остановка установлена: {flag}")
        else:
            flag.unlink(missing_ok=True)
            print("Ручная остановка снята. Для продолжения выполните run.")
        return 0
    if not path.is_file():
        parser.error(f"Файл БД отсутствует: {path}")
    with closing(read_db(path)) as db:
        if args.action == "report":
            result = make_report(db, time.time_ns() // 1000000)
            if result["protocol_sha256"] != fingerprint():
                raise ValueError("Для отчёта нужен код версии, записанной в базе эксперимента.")
            print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else render(result))
        else:
            if args.limit <= 0:
                parser.error("--limit должно быть положительным")
            query = "SELECT body FROM journal"
            params = []
            if args.kind:
                query += " WHERE kind=?"
                params.append(args.kind)
            rows = db.execute(query + " ORDER BY id DESC LIMIT ?", [*params, args.limit])
            for (line,) in reversed(rows.fetchall()):
                print(line)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        sys.exit(f"Ошибка локального бумажного контура: {exc}")
