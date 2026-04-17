@echo off
REM Creates a Windows Task Scheduler task to auto-start collectors on user login.
REM Run this script ONCE as Administrator.

set "VBS=C:\Program Files\PyProjects\Crypto_Analysis\crypto_project\run_hidden.vbs"

schtasks /create /tn "CryptoAnalysis_Autostart" /tr "wscript.exe \"%VBS%\"" /sc onlogon /rl highest /f

if %ERRORLEVEL% equ 0 (
    echo.
    echo  Task "CryptoAnalysis_Autostart" created successfully.
    echo  Collectors will auto-start COMPLETELY INVISIBLY when you log in.
    echo.
) else (
    echo.
    echo  FAILED. Run this script as Administrator.
    echo.
)
pause
