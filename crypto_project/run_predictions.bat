@echo off
chcp 65001 >nul

cd /d "C:\Program Files\PyProjects\Crypto_Analysis\crypto_project"

:: Liquidation collector (background, separate process)
start /B "" "C:\Program Files\PyProjects\Crypto_Analysis\.venv\Scripts\python.exe" manage.py collect_liquidations

:: Live monitor (foreground - keeps console alive)
"C:\Program Files\PyProjects\Crypto_Analysis\.venv\Scripts\python.exe" manage.py live_monitor
