@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "UMAOCR_BAT_ERROR_HANDLER=1"
cd /d "%~dp0"
if not exist logs mkdir logs
echo Checking window tracking and positioned subtitles on controlled test windows.
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\check_window_overlay.py" %* >"%~dp0logs\window-overlay-latest.log" 2>&1
set "RESULT=%ERRORLEVEL%"
type "%~dp0logs\window-overlay-latest.log"
if not "%RESULT%"=="0" (
  powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\Show-Error.ps1" -Title "Check-WindowOverlay" -LogPath "%~dp0logs\window-overlay-latest.log" -ExitCode %RESULT%
)
pause
exit /b %RESULT%
