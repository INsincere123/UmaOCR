. (Join-Path $PSScriptRoot 'ErrorReporting.ps1')
trap {
    Write-UmaScriptFailure -Record $_ -ScriptName 'Collect-Hardware.ps1'
    exit 1
}
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$projectRoot = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force (Join-Path $projectRoot 'reports') | Out-Null
$gpuDetails = & nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
$report = [ordered]@{
    Timestamp = (Get-Date).ToString('o')
    OS = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,OSArchitecture
    Computer = Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,TotalPhysicalMemory
    CPU = Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
    GPU = $gpuDetails
    Drives = Get-PSDrive -PSProvider FileSystem | Select-Object Name,Free,Used
    Tools = Get-Command python,git,nvidia-smi -ErrorAction SilentlyContinue | Select-Object Name,Source
    GameProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '(?i)umamusume|umamusumeprettyderby' } | Select-Object Name,ExecutablePath)
    GameValidation = 'Not performed; process detection alone is not compatibility evidence.'
}
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $projectRoot 'reports\hardware.json') -Encoding UTF8
Write-Host 'Hardware report: reports\hardware.json'
