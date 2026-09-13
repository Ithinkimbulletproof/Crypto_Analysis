"""Консистентный бэкап hyperparams/ для _daily_backup_dump.ps1.

`optuna_studies.db` пишется активным bulk-tune → сырое копирование/зазиповка
даёт битую копию. Здесь online-backup через sqlite API (безопасно при активной
записи — движок сам копирует страницы с блокировкой) + статичные JSON (freeze
snapshot, best_params). Аргумент: папка назначения (создаётся заново).
"""

import os
import shutil
import sqlite3
import sys


def main() -> int:
    proj = os.path.dirname(os.path.abspath(__file__))
    hp = os.path.join(proj, "hyperparams")
    dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(proj, "_hp_backup")

    if not os.path.isdir(hp):
        print("no hyperparams/ to back up")
        return 0

    if os.path.isdir(dest):
        shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)

    db = os.path.join(hp, "optuna_studies.db")
    if os.path.exists(db):
        src = sqlite3.connect(db, timeout=60)
        dst = sqlite3.connect(os.path.join(dest, "optuna_studies.db"))
        try:
            with dst:
                src.backup(dst)
        finally:
            src.close()
            dst.close()

    n_json = 0
    for root, _dirs, files in os.walk(hp):
        for f in files:
            if f.endswith(".json"):
                rel = os.path.relpath(os.path.join(root, f), hp)
                out = os.path.join(dest, rel)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                shutil.copy2(os.path.join(root, f), out)
                n_json += 1

    print(f"hyperparams: optuna_studies.db + {n_json} json -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
