import os
from pathlib import Path

from dotenv import load_dotenv

from crypto_project.log_handlers import process_log_name

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.getenv("SECRET_KEY")

DEBUG = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")

ALLOWED_HOSTS = [
    h.strip() for h in os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()
]

INSTALLED_APPS = [
    "django_extensions",
    "crypto_analysis",
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "crypto_project.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "crypto_project.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("DB_NAME"),
        "USER": os.getenv("DB_USER"),
        "PASSWORD": os.getenv("DB_PASSWORD"),
        "HOST": os.getenv("DB_HOST", "localhost"),
        "PORT": os.getenv("DB_PORT", "5432"),
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]


LANGUAGE_CODE = "en-us"

TIME_ZONE = "UTC"

USE_I18N = True

USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Per-process лог-файл: каждый процесс (коллектор/команда/live_monitor) пишет в
# logs/<команда>.log. Один писатель на файл ⇒ rename-ротация работает на Windows
# и сразу видно, чем занят и не падает ли конкретный инструмент. См. log_handlers.
PROC_LOG_NAME = process_log_name()
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "verbose": {
            "format": "{levelname} {asctime} {name} {message}",
            "style": "{",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "verbose",
        },
        # Единственный файловый хендлер: имя файла уже зависит от процесса
        # (PROC_LOG_NAME), поэтому отдельные хендлеры под каждый коллектор не
        # нужны — они лишь создавали второго писателя в тот же файл.
        "file": {
            "class": "crypto_project.log_handlers.SafeRotatingFileHandler",
            "filename": str(LOG_DIR / f"{PROC_LOG_NAME}.log"),
            "maxBytes": LOG_MAX_BYTES,
            "backupCount": LOG_BACKUP_COUNT,
            "formatter": "verbose",
            "encoding": "utf-8",
        },
    },
    "root": {
        "handlers": ["console", "file"],
        "level": "INFO",
    },
    "loggers": {
        "django": {
            "handlers": ["console", "file"],
            "level": "WARNING",
            "propagate": False,
        },
        # Сторонние шумные логгеры: режем INFO/DEBUG, чтобы не топить per-tool
        # файлы (наследуют root-хендлеры через propagate).
        "urllib3": {"level": "WARNING"},
        "websocket": {"level": "ERROR"},
        "optuna": {"level": "WARNING"},
        "ccxt": {"level": "WARNING"},
        "matplotlib": {"level": "WARNING"},
        "lightgbm": {"level": "WARNING"},
        "crypto_analysis": {
            "handlers": ["console", "file"],
            "level": "INFO",
            "propagate": False,
        },
    },
}

MARKET_WINDOWS = [7, 14, 30]

# Telegram уведомления
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Bybit API
BYBIT_API_KEY = os.getenv("BYBIT_API_KEY", "")
BYBIT_API_SECRET = os.getenv("BYBIT_API_SECRET", "")
# Опционально: второй ключ (другой IP) — fallback при ошибке 10010 Unmatched IP (например при VPN)
BYBIT_API_KEY_2 = os.getenv("BYBIT_API_KEY_2", "")
BYBIT_API_SECRET_2 = os.getenv("BYBIT_API_SECRET_2", "")
BYBIT_TESTNET = os.getenv("BYBIT_TESTNET", "False").lower() in ("true", "1", "yes")

# Торговые константы (POSITION_SIZE_PCT, MIN_ORDER_USD, интервалы live_monitor
# и др.) живут в crypto_analysis.trading.strategy_config и в самих командах —
# в settings их не дублируем.

# --- Пары для торговли (из .env, см. .env.example) ---
# Дефолт нужен, чтобы свежий клон без .env импортировался и `manage.py check`
# проходил: реальный набор пар всё равно задаётся CRYPTOPAIRS/SIGNAL_PAIRS.
DEFAULT_PAIRS = "BTC/USDT,ETH/USDT,SOL/USDT"
_raw_crypto = os.getenv("CRYPTOPAIRS", DEFAULT_PAIRS)
_raw_signal = os.getenv("SIGNAL_PAIRS", DEFAULT_PAIRS)
CRYPTOPAIRS = [s.strip() for s in _raw_crypto.split(",") if s.strip()]
SIGNAL_PAIRS = [s.strip() for s in _raw_signal.split(",") if s.strip()]
CRYPTOPAIRS_UNDERSCORE = [s.replace("/", "_") for s in CRYPTOPAIRS]
SIGNAL_PAIRS_UNDERSCORE = {s.replace("/", "_") for s in SIGNAL_PAIRS}

_raw_external = os.getenv("EXTERNAL_ASSETS", "")
EXTERNAL_ASSETS = [s.strip() for s in _raw_external.split(",") if s.strip()]
