"""Тесты per-process логирования и health-скана (crypto_project/log_handlers.py).

Покрытие:
  * process_log_name — вывод имени per-process файла из argv;
  * SafeRotatingFileHandler — штатная ротация (один писатель) И graceful-degrade
    при залоченном rename (WinError 32 эмулируется) без шторма исключений;
  * scan_logs — подсчёт ERROR/WARN и последняя строка.
"""

import logging

from crypto_project.log_handlers import (
    SafeRotatingFileHandler,
    process_log_name,
    scan_logs,
)


class TestProcessLogName:
    def test_manage_command(self):
        assert process_log_name(["manage.py", "collect_orderbook", "--loop"]) == "collect_orderbook"

    def test_manage_no_subcommand(self):
        assert process_log_name(["manage.py"]) == "app"

    def test_option_instead_of_command(self):
        assert process_log_name(["manage.py", "--help"]) == "app"

    def test_plain_script(self):
        assert process_log_name(["data_status.py"]) == "data_status"

    def test_slash_normalized(self):
        assert "/" not in process_log_name(["manage.py", "weird/name"])


class TestSafeRotatingFileHandler:
    @staticmethod
    def _attach(handler):
        lg = logging.getLogger(f"test_srfh_{id(handler)}")
        lg.handlers[:] = [handler]
        lg.setLevel(logging.DEBUG)
        lg.propagate = False
        return lg

    def test_normal_rotation_when_uncontended(self, tmp_path):
        path = tmp_path / "t.log"
        h = SafeRotatingFileHandler(str(path), maxBytes=200, backupCount=2, encoding="utf-8")
        lg = self._attach(h)
        for _ in range(50):
            lg.info("x" * 50)
        h.close()
        # один писатель → rename-ротация отработала, бэкап создан
        assert (tmp_path / "t.log.1").exists()

    def test_graceful_when_rename_locked(self, tmp_path, monkeypatch):
        path = tmp_path / "t.log"
        h = SafeRotatingFileHandler(str(path), maxBytes=200, backupCount=2, encoding="utf-8")

        def boom(src, dst):  # эмуляция WinError 32: файл держит другой процесс
            raise PermissionError(32, "file is used by another process")

        monkeypatch.setattr(h, "rotate", boom)
        lg = self._attach(h)

        # НЕ должно бросать исключение наружу (нет per-line шторма)
        for _ in range(50):
            lg.info("y" * 50)

        # Проверяем НАБЛЮДАЕМОЕ поведение, а не приватный cooldown-атрибут:
        # ротации не случилось, а записи продолжают идти в основной файл.
        h.close()
        assert path.exists()
        assert path.read_text(encoding="utf-8").count("y" * 50) >= 1  # запись продолжалась
        assert not (tmp_path / "t.log.1").exists()  # ротации не было (rename падал)


class TestScanLogs:
    def test_empty_dir(self, tmp_path):
        assert scan_logs(tmp_path) == []

    def test_missing_dir(self, tmp_path):
        assert scan_logs(tmp_path / "nope") == []

    def test_counts_errors_warnings_and_last_line(self, tmp_path):
        (tmp_path / "collect_x.log").write_text(
            "INFO 2026-06-17 10:00:00 collect_x ok\n"
            "ERROR 2026-06-17 10:01:00 collect_x boom\n"
            "WARNING 2026-06-17 10:02:00 collect_x meh\n"
            "INFO 2026-06-17 10:03:00 collect_x last line here\n",
            encoding="utf-8",
        )
        rows = scan_logs(tmp_path)
        assert len(rows) == 1
        r = rows[0]
        assert r["name"] == "collect_x.log"
        assert r["errors"] == 1
        assert r["warnings"] == 1
        assert r["last"].endswith("last line here")
        assert r["age_min"] >= 0
