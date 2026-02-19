@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo [%date% %time%] Запуск crypto predictions (loop)...
call "%~dp0..\.venv\Scripts\activate.bat"
python manage.py make_predictions --loop
