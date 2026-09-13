"""
Test-only settings — SQLite in-memory DB + stub env vars.

Используется pytest через `DJANGO_SETTINGS_MODULE=crypto_project.settings_test`
(прописано в pyproject.toml, секция [tool.pytest.ini_options]).
Импортирует весь production settings.py, но переопределяет:

* DATABASES  → sqlite :memory: (никаких подключений к Postgres).
* Обязательные env-переменные получают безопасные заглушки, чтобы
  settings.py не падал в CI / на чистой машине без `.env`.
* Всё, что ведёт на биржу (ключи, testnet, live-флаги стратегий), ЖЁСТКО
  обнуляется — не setdefault. Иначе `load_dotenv()` внутри settings.py
  подтянул бы боевой `.env` разработчика и прогон тестов зависел бы от
  содержимого конкретной машины (вплоть до валидных ключей от счёта).
"""

import os

os.environ.setdefault("SECRET_KEY", "test-secret-key-not-for-production")
os.environ.setdefault("DEBUG", "False")
os.environ.setdefault("ALLOWED_HOSTS", "localhost,127.0.0.1")

os.environ.setdefault("DB_NAME", "test_db")
os.environ.setdefault("DB_USER", "test_user")
os.environ.setdefault("DB_PASSWORD", "test_pass")
os.environ.setdefault("DB_HOST", "localhost")
os.environ.setdefault("DB_PORT", "5432")

os.environ.setdefault("CRYPTOPAIRS", "BTC/USDT,ETH/USDT")
os.environ.setdefault("SIGNAL_PAIRS", "BTC/USDT,ETH/USDT")
os.environ.setdefault("EXTERNAL_ASSETS", "")

# --- Биржа и live-контуры: жёсткий override, а не setdefault ----------------
os.environ["BYBIT_API_KEY"] = ""
os.environ["BYBIT_API_SECRET"] = ""
os.environ["BYBIT_API_KEY_2"] = ""
os.environ["BYBIT_API_SECRET_2"] = ""
os.environ["BYBIT_TESTNET"] = "True"
os.environ["TELEGRAM_BOT_TOKEN"] = ""
os.environ["TELEGRAM_CHAT_ID"] = ""
os.environ["TELEGRAM_ENABLED"] = "False"
# Живые стратегии в тестах выключены обе (в проде GRID_ENABLED_LIVE=True).
os.environ["SIGNAL_ENABLED_LIVE"] = "0"
os.environ["GRID_ENABLED_LIVE"] = "0"

from crypto_project.settings import *  # noqa: F403

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
    }
}

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {
        "null": {"class": "logging.NullHandler"},
    },
    "root": {
        "handlers": ["null"],
        "level": "CRITICAL",
    },
}

PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
