#!/bin/bash
# =============================================================
# Управление Crypto Analysis на сервере
# Использование: ./manage_server.sh [команда]
# =============================================================

APP_USER="crypto"
APP_DIR="/home/${APP_USER}/Crypto_Analysis"
PROJECT_DIR="${APP_DIR}/crypto_project"
VENV="${APP_DIR}/.venv/bin"
SERVICE="crypto-monitor"

case "$1" in
    start)
        echo "Запуск ${SERVICE}..."
        sudo systemctl start ${SERVICE}
        sleep 2
        sudo systemctl status ${SERVICE} --no-pager
        ;;
    stop)
        echo "Остановка ${SERVICE}..."
        sudo systemctl stop ${SERVICE}
        echo "Остановлен"
        ;;
    restart)
        echo "Перезапуск ${SERVICE}..."
        sudo systemctl restart ${SERVICE}
        sleep 2
        sudo systemctl status ${SERVICE} --no-pager
        ;;
    status)
        sudo systemctl status ${SERVICE} --no-pager
        ;;
    logs)
        echo "Логи мониторинга (Ctrl+C для выхода):"
        sudo journalctl -u ${SERVICE} -f
        ;;
    logs-file)
        echo "Логи из файла (Ctrl+C для выхода):"
        tail -f ${PROJECT_DIR}/logs/live_monitor.log
        ;;
    predict)
        echo "Запуск предсказаний..."
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py make_predictions
        ;;
    prepare)
        echo "Обновление данных..."
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py prepare_data
        ;;
    backtest)
        echo "Запуск бэктеста..."
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py backtest
        ;;
    once)
        echo "Один цикл мониторинга..."
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py live_monitor --once
        ;;
    test-tg)
        echo "Тест Telegram..."
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py shell -c "
from crypto_analysis.trading.telegram_notifier import send_message
result = send_message('Тест с сервера Crypto Analysis')
print('OK' if result else 'ОШИБКА')
"
        ;;
    migrate)
        echo "Миграции Django..."
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py migrate
        ;;
    shell)
        echo "Django shell..."
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py shell
        ;;
    update)
        echo "Обновление проекта из git..."
        cd ${APP_DIR}
        sudo -u ${APP_USER} git pull
        sudo -u ${APP_USER} ${VENV}/pip install -r requirements.txt
        sudo -u ${APP_USER} ${VENV}/python ${PROJECT_DIR}/manage.py migrate
        sudo systemctl restart ${SERVICE}
        echo "Обновлено и перезапущено"
        ;;
    deploy-models)
        echo "Укажи путь к архиву с моделями:"
        echo "Использование: $0 deploy-models /path/to/models.tar.gz"
        if [ -n "$2" ]; then
            echo "Распаковка моделей из $2..."
            sudo -u ${APP_USER} tar -xzf "$2" -C ${PROJECT_DIR}/
            echo "Модели обновлены. Перезапуск..."
            sudo systemctl restart ${SERVICE}
        fi
        ;;
    *)
        echo "Управление Crypto Analysis"
        echo ""
        echo "Использование: $0 {команда}"
        echo ""
        echo "Команды:"
        echo "  start         - Запустить мониторинг"
        echo "  stop          - Остановить мониторинг"
        echo "  restart       - Перезапустить мониторинг"
        echo "  status        - Статус сервиса"
        echo "  logs          - Логи в реальном времени (journalctl)"
        echo "  logs-file     - Логи из файла"
        echo "  predict       - Запустить предсказания вручную"
        echo "  prepare       - Обновить данные"
        echo "  backtest      - Запустить бэктест"
        echo "  once          - Один цикл мониторинга"
        echo "  test-tg       - Тест Telegram уведомлений"
        echo "  migrate       - Миграции БД"
        echo "  shell         - Django shell"
        echo "  update        - Обновить из git и перезапустить"
        echo "  deploy-models - Обновить модели из архива"
        echo ""
        ;;
esac
