@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "UMAOCR_BAT_ERROR_HANDLER=1"
cd /d "%~dp0"
echo [1] 原版
echo [2] 中国大陆镜像（阿里云 PyPI、魔搭 ModelScope，llama.cpp 走 GitHub 加速代理）
choice /C 12 /N /M "请选择下载源 [1/2]："
if errorlevel 3 exit /b 1
if not errorlevel 1 exit /b 1
set "SOURCE_ID=%ERRORLEVEL%"
set "UMAOCR_SETUP_SOURCE=huggingface"
set "PIP_INDEX_URL=https://pypi.org/simple"
if "%SOURCE_ID%"=="2" (
  set "UMAOCR_SETUP_SOURCE=modelscope"
  set "PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/"
)
echo 正在准备环境，请稍候。日志见 logs\prepare-latest.log
if not exist logs mkdir logs
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Prepare-Environment.ps1" %* >"%~dp0logs\prepare-latest.log" 2>&1
set "RESULT=%ERRORLEVEL%"
type "%~dp0logs\prepare-latest.log"
if not "%RESULT%"=="0" (
  powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\Show-Error.ps1" -Title "Prepare-Environment" -LogPath "%~dp0logs\prepare-latest.log" -ExitCode %RESULT%
  pause
)
exit /b %RESULT%
