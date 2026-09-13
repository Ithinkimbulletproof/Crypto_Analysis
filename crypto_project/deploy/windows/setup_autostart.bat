@echo off
REM Создаёт задачу планировщика Windows: автозапуск коллекторов при входе в систему.
REM Запускать ОДИН раз от имени администратора.
setlocal
set "VBS=%~dp0run_hidden.vbs"

if not exist "%VBS%" (
    echo Не найден "%VBS%".
    exit /b 1
)

schtasks /create /tn "CryptoAnalysis_Autostart" /tr "wscript.exe \"%VBS%\"" /sc onlogon /rl highest /f

if %ERRORLEVEL% equ 0 (
    echo.
    echo  Задача "CryptoAnalysis_Autostart" создана.
    echo  Коллекторы будут стартовать при входе в систему без видимых окон.
    echo.
) else (
    echo.
    echo  Не удалось создать задачу. Запустите скрипт от имени администратора.
    echo.
)
endlocal
pause
