@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "UMAOCR_BAT_ERROR_HANDLER=1"
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist ".venv\Scripts\python.exe" (
  echo Python environment is missing. Run Prepare-Environment.bat first.>"%~dp0logs\app-latest.log"
  set "RESULT=1"
  goto failed
)
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py" %* >"%~dp0logs\app-latest.log" 2>&1
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" exit /b 0
:failed
type "%~dp0logs\app-latest.log"
powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\Show-Error.ps1" -Title "Start-UmaOCR" -LogPath "%~dp0logs\app-latest.log" -ExitCode %RESULT%
pause
exit /b %RESULT%
