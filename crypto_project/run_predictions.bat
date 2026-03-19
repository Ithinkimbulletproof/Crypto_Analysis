@echo off
chcp 65001 >nul

cd /d "C:\Program Files\PyProjects\Crypto_Analysis\crypto_project"
"C:\Program Files\PyProjects\Crypto_Analysis\.venv\Scripts\python.exe" manage.py live_monitor
