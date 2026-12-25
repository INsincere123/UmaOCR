@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "UMAOCR_BAT_ERROR_HANDLER=1"
cd /d "%~dp0"
if not exist logs mkdir logs
echo Updating BWIKI glossary: characters, skills, support cards, items, races, factors and conditions.
echo Progress log: "%~dp0logs\glossary-import-latest.log"
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\build_glossary.py" %* >"%~dp0logs\glossary-import-latest.log" 2>&1
set "RESULT=%ERRORLEVEL%"
type "%~dp0logs\glossary-import-latest.log"
if not "%RESULT%"=="0" (
  powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\Show-Error.ps1" -Title "Update-Glossary" -LogPath "%~dp0logs\glossary-import-latest.log" -ExitCode %RESULT%
) else (
  echo.
  echo Glossary update completed successfully. See the results and log path above.
)
pause
exit /b %RESULT%
