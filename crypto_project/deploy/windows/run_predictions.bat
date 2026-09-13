@echo off
REM Запускает дневной бэкап и лаунчер фоновых процессов.
REM Пути вычисляются от расположения скрипта (deploy\windows), поэтому
REM репозиторий можно клонировать в любой каталог.
setlocal
set "PROJECT_DIR=%~dp0..\.."
set "REPO_ROOT=%~dp0..\..\.."
set "PYTHONW=%REPO_ROOT%\.venv\Scripts\pythonw.exe"

call "%~dp0daily_backup.bat"

if not exist "%PYTHONW%" (
    echo Не найден "%PYTHONW%". Создайте виртуальное окружение в корне репозитория.
    exit /b 1
)

cd /d "%PROJECT_DIR%"
REM pythonw.exe — чтобы не появлялось окно консоли самого лаунчера
start "" /B "%PYTHONW%" _launcher.py
endlocal
