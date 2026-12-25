param([switch]$SkipTranslation, [switch]$WithOnnxOCR, [switch]$WithDevTools, [switch]$MainDependenciesOnly)
. (Join-Path $PSScriptRoot 'ErrorReporting.ps1')
trap {
    Write-UmaScriptFailure -Record $_ -ScriptName 'Prepare-Environment.ps1'
    exit 1
}
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $projectRoot
New-Item -ItemType Directory -Force -Path logs,reports,.downloads,.models | Out-Null
Write-Host "Setup source: $env:UMAOCR_SETUP_SOURCE"
$basePython = (Get-Command python -ErrorAction Stop).Source
$pythonVersion = & $basePython -c "import sys; print('.'.join(map(str,sys.version_info[:2])))"
if ($pythonVersion -ne '3.13') { throw 'This environment was validated for Python 3.13 x64.' }
$environments = if ($MainDependenciesOnly) { @('.venv') } else { @('.venv','.venv-wgc') }
foreach ($environment in $environments) {
    $interpreter = Join-Path $projectRoot "$environment\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $interpreter)) {
        & $basePython -m venv (Join-Path $projectRoot $environment)
        if ($LASTEXITCODE -ne 0) { throw "Failed to create $environment" }
    }
    $requirements = if ($environment -eq '.venv') { 'requirements.txt' } else { 'requirements-wgc.txt' }
    $lockName = if ($environment -eq '.venv') { 'requirements.lock.txt' } else { 'requirements-wgc.lock.txt' }
    if (Test-Path -LiteralPath $lockName) { $requirements = $lockName }
    & $interpreter -m pip install -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed: $environment" }
    & $interpreter -m pip check
    if ($LASTEXITCODE -ne 0) { throw "Dependency validation failed: $environment" }
}
if ($MainDependenciesOnly) {
    Write-Host 'Main dependencies prepared; OCR, WGC and translation preparation skipped.'
    exit 0
}
$mainPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
# -WithOnnxOCR remains accepted for old BAT invocations; OCR is now required.
# The CPU/GPU wheels install the same Python module and DLL paths. Remove
# the old CPU distribution first; never resolve both through extras.
$cpuOrtInstalled = & $mainPython -c "from importlib.metadata import distributions; print(any(d.metadata['Name'].lower() == 'onnxruntime' for d in distributions()))"
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect ONNX Runtime distributions.' }
if ($cpuOrtInstalled -eq 'True') {
    & $mainPython -m pip uninstall -y onnxruntime
    if ($LASTEXITCODE -ne 0) { throw 'Cannot replace CPU ONNX Runtime. Close UmaOCR and retry.' }
}
$ocrRequirements = if (Test-Path -LiteralPath requirements-ocr.lock.txt) { 'requirements-ocr.lock.txt' } else { 'requirements-ocr.txt' }
& $mainPython -m pip install -r $ocrRequirements -c requirements.lock.txt
if ($LASTEXITCODE -ne 0) { throw 'OCR installation failed.' }
& $mainPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'OCR dependency validation failed.' }
& $mainPython (Join-Path $PSScriptRoot 'prepare_ocr_models.py')
if ($LASTEXITCODE -ne 0) { throw 'OCR model preparation failed. Retry Prepare-OCR-Models.bat.' }
if (-not $SkipTranslation) {
    & $mainPython (Join-Path $PSScriptRoot 'prepare_llama_runtime.py')
    if ($LASTEXITCODE -ne 0) { throw 'llama.cpp runtime preparation failed.' }
    & $mainPython (Join-Path $PSScriptRoot 'download_hy_model.py')
    if ($LASTEXITCODE -ne 0) { throw 'Hy-MT2 preparation failed.' }
}
if ($WithDevTools) {
    & $mainPython -m pip install -r requirements-dev.lock.txt -c requirements.lock.txt -c requirements-ocr.lock.txt
    if ($LASTEXITCODE -ne 0) { throw 'Development tool installation failed.' }
    & $mainPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Development dependency validation failed.' }
}
Write-Host 'Environment preparation finished. Run Check-Environment.bat.'
