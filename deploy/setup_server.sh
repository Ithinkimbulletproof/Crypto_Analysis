#!/bin/bash
# =============================================================
# Деплой Crypto Analysis на Yandex Cloud VM (Ubuntu/Debian)
# Запускать от root или через sudo
# =============================================================

set -e

APP_USER="crypto"
APP_DIR="/home/${APP_USER}/Crypto_Analysis"
VENV_DIR="${APP_DIR}/.venv"
PROJECT_DIR="${APP_DIR}/crypto_project"

echo "=========================================="
echo "  Установка Crypto Analysis"
echo "=========================================="

# === 1. Системные пакеты ===
echo "[1/8] Обновление системы и установка пакетов..."
apt update && apt upgrade -y
apt install -y \
    python3 python3-pip python3-venv python3-dev \
    postgresql postgresql-contrib libpq-dev \
    git curl htop nano \
    build-essential

# === 2. Создание пользователя ===
echo "[2/8] Создание пользователя ${APP_USER}..."
if ! id -u ${APP_USER} &>/dev/null; then
    useradd -m -s /bin/bash ${APP_USER}
    echo "Пользователь ${APP_USER} создан"
else
    echo "Пользователь ${APP_USER} уже существует"
fi

# === 3. PostgreSQL ===
echo "[3/8] Настройка PostgreSQL..."
systemctl enable postgresql
systemctl start postgresql

# Создание БД и пользователя (если не существуют)
sudo -u postgres psql -tc "SELECT 1 FROM pg_roles WHERE rolname='postgres'" | grep -q 1 || \
    sudo -u postgres psql -c "ALTER USER postgres PASSWORD '1234';"
sudo -u postgres psql -tc "SELECT 1 FROM pg_database WHERE datname='crypto_db'" | grep -q 1 || \
    sudo -u postgres createdb crypto_db

echo "PostgreSQL настроен"

# === 4. Копирование проекта ===
echo "[4/8] Подготовка директории проекта..."
if [ ! -d "${APP_DIR}" ]; then
    echo "ВНИМАНИЕ: Скопируй проект в ${APP_DIR}"
    echo "Например: scp -r ./Crypto_Analysis ${APP_USER}@сервер:/home/${APP_USER}/"
    echo "Или: git clone <repo_url> ${APP_DIR}"
    mkdir -p ${APP_DIR}
fi
chown -R ${APP_USER}:${APP_USER} /home/${APP_USER}

# === 5. Python venv и зависимости ===
echo "[5/8] Создание виртуального окружения..."
sudo -u ${APP_USER} bash -c "
    cd ${APP_DIR}
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
    pip install python-telegram-bot
"

# === 6. Django миграции ===
echo "[6/8] Django миграции..."
sudo -u ${APP_USER} bash -c "
    cd ${PROJECT_DIR}
    source ${VENV_DIR}/bin/activate
    python manage.py migrate
    python manage.py collectstatic --noinput 2>/dev/null || true
"

# === 7. Systemd сервис ===
echo "[7/8] Установка systemd-сервиса..."
cp ${APP_DIR}/deploy/crypto-monitor.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable crypto-monitor
echo "Сервис crypto-monitor установлен и включён"

# === 8. Создание директорий для данных ===
echo "[8/8] Создание рабочих директорий..."
sudo -u ${APP_USER} bash -c "
    mkdir -p ${PROJECT_DIR}/data_exports
    mkdir -p ${PROJECT_DIR}/logs
    mkdir -p ${PROJECT_DIR}/models
    mkdir -p ${PROJECT_DIR}/predictions_exports
    mkdir -p ${PROJECT_DIR}/latest_predictions
"

echo ""
echo "=========================================="
echo "  Установка завершена!"
echo "=========================================="
echo ""
echo "Следующие шаги:"
echo ""
echo "1. Скопируй проект на сервер (если ещё не скопирован):"
echo "   scp -r . ${APP_USER}@<IP>:/home/${APP_USER}/Crypto_Analysis/"
echo ""
echo "2. Скопируй обученные модели:"
echo "   scp -r crypto_project/models/ ${APP_USER}@<IP>:${PROJECT_DIR}/models/"
echo ""
echo "3. Отредактируй .env на сервере:"
echo "   nano ${PROJECT_DIR}/.env"
echo "   - Поменяй ALLOWED_HOSTS на IP сервера"
echo "   - Поменяй DB_PASSWORD на надёжный пароль"
echo "   - Добавь BYBIT_API_KEY и BYBIT_API_SECRET"
echo ""
echo "4. Запусти мониторинг:"
echo "   sudo systemctl start crypto-monitor"
echo ""
echo "5. Проверь статус:"
echo "   sudo systemctl status crypto-monitor"
echo "   sudo journalctl -u crypto-monitor -f"
echo ""
echo "6. Логи:"
echo "   tail -f ${PROJECT_DIR}/logs/live_monitor.log"
echo ""
