@echo off
echo Stopping all Crypto Analysis background processes...
echo.

REM Kills any python process that is running manage.py, _watchdog.py, or _launcher.py
powershell -Command "Get-CimInstance Win32_Process | Where-Object {($_.Name -match 'python') -and ($_.CommandLine -match 'manage.py' -or $_.CommandLine -match '_watchdog.py' -or $_.CommandLine -match '_launcher.py')} | Invoke-CimMethod -MethodName Terminate"

echo.
echo All background bots and collectors have been stopped.
echo.
pause
