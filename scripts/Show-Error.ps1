param([string]$Title, [string]$LogPath, [int]$ExitCode = 1, [int]$AutoCloseSeconds = 0)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'ErrorReporting.ps1')
[void](Show-UmaErrorDialog -Title $Title -LogPath $LogPath -ExitCode $ExitCode -AutoCloseSeconds $AutoCloseSeconds)
