' Запускает run_predictions.bat полностью скрыто (без окна консоли).
' Каталоги вычисляются от расположения самого скрипта.
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir  = fso.GetParentFolderName(WScript.ScriptFullName)
projectDir = fso.GetAbsolutePathName(scriptDir & "\..\..")

shell.CurrentDirectory = projectDir
shell.Run """" & scriptDir & "\run_predictions.bat""", 0, False

Set shell = Nothing
Set fso = Nothing
