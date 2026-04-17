@echo off
cd /d "C:\Program Files\PyProjects\Crypto_Analysis\crypto_project"

REM Запускаем лаунчер через pythonw.exe, чтобы не было видно даже окна самого лаунчера
start "" /B "C:\Program Files\PyProjects\Crypto_Analysis\.venv\Scripts\pythonw.exe" _launcher.py
