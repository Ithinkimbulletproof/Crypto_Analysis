@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0backup_dump.ps1"
exit /b %ERRORLEVEL%
