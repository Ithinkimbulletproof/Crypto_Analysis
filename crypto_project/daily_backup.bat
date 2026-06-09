@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0_daily_backup_dump.ps1"
exit /b %ERRORLEVEL%
