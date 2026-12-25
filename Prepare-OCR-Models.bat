@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "UMAOCR_BAT_ERROR_HANDLER=1"
cd /d "%~dp0"
if not exist logs mkdir logs
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\prepare_ocr_models.py" %* >"%~dp0logs\prepare-ocr-models-latest.log" 2>&1
set "RESULT=%ERRORLEVEL%"
type "%~dp0logs\prepare-ocr-models-latest.log"
if not "%RESULT%"=="0" (
  powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\Show-Error.ps1" -Title "Prepare-OCR-Models" -LogPath "%~dp0logs\prepare-ocr-models-latest.log" -ExitCode %RESULT%
  pause
)
exit /b %RESULT%
