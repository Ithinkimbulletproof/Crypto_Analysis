"""
Test-only settings — SQLite in-memory DB + stub env vars.

Используется pytest через `DJANGO_SETTINGS_MODULE=crypto_project.settings_test`.
Импортирует весь production settings.py, но переопределяет:

* DATABASES  → sqlite :memory: (никаких подключений к Postgres).
* Обязательные env-переменные получают безопасные заглушки, чтобы
  settings.py не падал в CI / на чистой машине без `.env`.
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
os.environ.setdefault("SIGNAL_PAIRS",  "BTC/USDT,ETH/USDT")
os.environ.setdefault("EXTERNAL_ASSETS", "")

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "")
os.environ.setdefault("TELEGRAM_CHAT_ID",  "")
os.environ.setdefault("BYBIT_API_KEY",     "")
os.environ.setdefault("BYBIT_API_SECRET",  "")

from crypto_project.settings import *  # noqa: E402,F401,F403

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME":   ":memory:",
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
