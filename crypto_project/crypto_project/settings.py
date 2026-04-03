from pathlib import Path
import os
from dotenv import load_dotenv


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.getenv("SECRET_KEY")

DEBUG = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")

ALLOWED_HOSTS = [
    h.strip()
    for h in os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
    if h.strip()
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
LOG_DIR.mkdir(exist_ok=True)

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {message}',
            'style': '{',
        },
        'simple': {
            'format': '{levelname} {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'verbose',
        },
        'file': {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': str(LOG_DIR / 'crypto_analysis.log'),
            'maxBytes': 10 * 1024 * 1024,  # 10 MB
            'backupCount': 5,
            'formatter': 'verbose',
            'encoding': 'utf-8',
        },
        'file_monitor': {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': str(LOG_DIR / 'live_monitor.log'),
            'maxBytes': 10 * 1024 * 1024,  # 10 MB
            'backupCount': 5,
            'formatter': 'verbose',
            'encoding': 'utf-8',
        },
    },
    'root': {
        'handlers': ['console', 'file'],
        'level': 'INFO',
    },
    'loggers': {
        'django': {
            'handlers': ['console', 'file'],
            'level': 'INFO',
            'propagate': False,
        },
        'crypto_analysis': {
            'handlers': ['console', 'file'],
            'level': 'INFO',
            'propagate': False,
        },
        'crypto_analysis.management.commands.live_monitor': {
            'handlers': ['console', 'file_monitor'],
            'level': 'INFO',
            'propagate': False,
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

# Live Monitor настройки
LIVE_MONITOR_INTERVAL = 15 * 60  # Интервал мониторинга в секундах (15 минут)
# Торговые константы (POSITION_SIZE_PCT, MIN_ORDER_USD и др.)
# определены в crypto_analysis.trading.strategy_config

# --- Пары для торговли (из .env) ---
_raw_crypto = os.getenv("CRYPTOPAIRS")
_raw_signal = os.getenv("SIGNAL_PAIRS")
CRYPTOPAIRS = [s.strip() for s in _raw_crypto.split(",") if s.strip()]
SIGNAL_PAIRS = [s.strip() for s in _raw_signal.split(",") if s.strip()]
CRYPTOPAIRS_UNDERSCORE = [s.replace("/", "_") for s in CRYPTOPAIRS]
SIGNAL_PAIRS_UNDERSCORE = set(s.replace("/", "_") for s in SIGNAL_PAIRS)

_raw_external = os.getenv("EXTERNAL_ASSETS", "")
EXTERNAL_ASSETS = [s.strip() for s in _raw_external.split(",") if s.strip()]

# Пороги деградации моделей
DEGRADATION_THRESHOLD_WARNING = 0.3
DEGRADATION_THRESHOLD_CRITICAL = 0.5
DEGRADATION_THRESHOLD_STOP = 0.7
