@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"
if not exist logs mkdir logs
echo Close UmaOCR normally before clearing translation caches.
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\clear_translation_cache.py" %* >"%~dp0logs\clear-cache-latest.log" 2>&1
set "RESULT=%ERRORLEVEL%"
type "%~dp0logs\clear-cache-latest.log"
if not "%RESULT%"=="0" (
  powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\Show-Error.ps1" -Title "Clear-TranslationCache" -LogPath "%~dp0logs\clear-cache-latest.log" -ExitCode %RESULT%
)
pause
exit /b %RESULT%
