Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "C:\Program Files\PyProjects\Crypto_Analysis\crypto_project"
WshShell.Run """C:\Program Files\PyProjects\Crypto_Analysis\crypto_project\run_predictions.bat""", 0, False
Set WshShell = Nothing
