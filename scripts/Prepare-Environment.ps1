param([switch]$SkipTranslation, [switch]$WithOnnxOCR, [switch]$WithDevTools, [switch]$MainDependenciesOnly)
. (Join-Path $PSScriptRoot 'ErrorReporting.ps1')
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$root = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $root
$log = Join-Path $root 'logs\prepare-latest.log'
trap {
    if (Test-Path -LiteralPath $log) { Add-Content -LiteralPath $log -Encoding UTF8 -Value "$_" }
    Write-UmaScriptFailure -Record $_ -ScriptName 'Prepare-Environment.ps1'
    exit 1
}
function Write-SetupLine($line) {
    $text = "$line".TrimEnd() -replace '(https?://[^?\s]+)\?\S+', '$1'
    if ($text) {
        Write-Host $text
        Add-Content -LiteralPath $log -Value $text -Encoding UTF8
    }
}
function Invoke-SetupCommand($exe, $options) {
    # Windows PowerShell treats native stderr (including uv progress) as errors.
    $ErrorActionPreference = 'Continue'
    & $exe @options 2>&1 | ForEach-Object { Write-SetupLine $_ }
    if ($LASTEXITCODE -ne 0) { throw "$exe failed ($LASTEXITCODE)" }
}
New-Item -ItemType Directory -Force -Path logs,reports,.downloads,.models,runtime | Out-Null
Set-Content -LiteralPath $log -Encoding UTF8 -Value "Source: $env:UMAOCR_SETUP_SOURCE"
if (-not [Environment]::Is64BitOperatingSystem) { throw 'Windows x64 required' }
Write-SetupLine '[1/4] 校验并解压 aria2'
if ((Get-FileHash tools/aria2.zip).Hash -ne '67D015301EEF0B612191212D564C5BB0A14B5B9C4796B76454276A4D28D9B288') {
    throw 'Invalid tools/aria2.zip'
}
Expand-Archive -LiteralPath tools/aria2.zip -DestinationPath runtime/aria2 -Force
$aria = Join-Path $root 'runtime\aria2\aria2-1.37.0-win-64bit-build1\aria2c.exe'
$uv = Join-Path $root 'runtime\uv-0.14.0\uv.exe'
$python = Join-Path $root 'runtime\cpython-3.13.18\python\python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONHOME = $null
$env:PYTHONPATH = $null
Write-SetupLine '[2/4] 准备 uv 和 Python 3.13（优先复用已安装工具）'
$plan = Get-Content -LiteralPath tools/bootstrap.txt
$pending = @()
$required = @()
if (!(Test-Path -LiteralPath $uv -PathType Leaf)) { $required += 0 }
if (!(Test-Path -LiteralPath $python -PathType Leaf) -or !(Test-Path -LiteralPath "$python.ready")) { $required += 3 }
foreach ($i in $required) {
    $archive = Join-Path '.downloads' $plan[$i+1].Substring(5)
    $hash = $plan[$i+2].Split('=')[-1]
    if ((Test-Path -LiteralPath $archive) -and (Get-FileHash -LiteralPath $archive).Hash -eq $hash) { continue }
    $url = $plan[$i]
    if ($env:UMAOCR_SETUP_SOURCE -eq 'modelscope') { $url = "https://ghproxy.net/$url" }
    $pending += @($url, $plan[$i+1], $plan[$i+2])
}
if ($pending.Count) {
    $pending | Set-Content .downloads/bootstrap.txt -Encoding ascii
    $downloadOptions = @('--no-conf','-x16','-s16','-k1M','-c','--check-integrity=true','--auto-file-renaming=false','--file-allocation=none','--enable-color=false','--allow-overwrite=true','--lowest-speed-limit=32K','--max-tries=5','--retry-wait=3','--summary-interval=5','-d','.downloads','-i','.downloads/bootstrap.txt')
    try { Invoke-SetupCommand $aria $downloadOptions }
    catch {
        Write-SetupLine '下载未完成，使用单连接重试并取消低速限制'
        $retry = @('-x1','-s1') + @($downloadOptions | Where-Object { $_ -notin '-x16','-s16','--lowest-speed-limit=32K' })
        Invoke-SetupCommand $aria $retry
    }
}
foreach ($i in $required) {
    $archive = Join-Path '.downloads' $plan[$i+1].Substring(5)
    if ((Get-FileHash -LiteralPath $archive).Hash -ne $plan[$i+2].Split('=')[-1]) { throw "Invalid $archive" }
}
if ($required -contains 0) { Expand-Archive -LiteralPath .downloads/uv-0.14.0.zip -DestinationPath runtime/uv-0.14.0 -Force }
if ($required -contains 3) {
    New-Item -ItemType Directory -Force runtime/cpython-3.13.18 | Out-Null
    Invoke-SetupCommand 'tar.exe' @('-xf','.downloads/python-3.13.18.tar.gz','-C','runtime/cpython-3.13.18')
    Invoke-SetupCommand $python @('-I','-c','import ssl, venv, ensurepip')
    Set-Content -LiteralPath "$python.ready" -Value 'ok'
}
$options = @('-I','-X','utf8','-u','scripts/setup_environment.py',$uv,$aria)
if ($MainDependenciesOnly) { $options += '--main-only' }
if ($SkipTranslation) { $options += '--skip-translation' }
if ($WithDevTools) { $options += '--dev' }
Invoke-SetupCommand $python $options
if ($MainDependenciesOnly) { Write-SetupLine '主环境基础依赖准备完成。' }
else { Write-SetupLine '准备完成。可运行 Start-UmaOCR.bat。' }
