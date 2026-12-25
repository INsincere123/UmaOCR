# Shared by BAT failure dialogs and directly invoked PowerShell scripts.
function Show-UmaErrorDialog {
    param([string]$Title, [string]$LogPath, [int]$ExitCode = 1, [int]$AutoCloseSeconds = 0)
    $tail = 'No log file was created. Check that the project folder is writable.'
    if ($LogPath -and (Test-Path -LiteralPath $LogPath -PathType Leaf)) {
        try { $tail = (Get-Content -LiteralPath $LogPath -Encoding UTF8 -Tail 18 -ErrorAction Stop) -join "`r`n" }
        catch { $tail = $_.Exception.Message }
    }
    if ($tail.Length -gt 1800) { $tail = $tail.Substring($tail.Length - 1800) }
    $footer = if ($env:UMAOCR_BAT_ERROR_HANDLER -eq '1') { '关闭弹窗后命令窗口仍会保留，按任意键退出。' } else { '可从上述日志文件查看完整错误。' }
    $message = "脚本运行失败：$Title`r`n退出码：$ExitCode`r`n`r`n日志位置：`r`n$LogPath`r`n`r`n错误详情（日志末尾）：`r`n$tail`r`n`r`n$footer"
    try {
        $shell = New-Object -ComObject WScript.Shell
        # Error icon + system-modal: the error must not disappear behind the game.
        $result = $shell.Popup($message, $AutoCloseSeconds, 'UmaOCR — 运行失败', 0x1010)
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($shell)
        return $result
    } catch {
        if ($AutoCloseSeconds -gt 0) { throw }
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show($message, 'UmaOCR — 运行失败', 'OK', 'Error')
    }
}

function Write-UmaScriptFailure {
    param([System.Management.Automation.ErrorRecord]$Record, [string]$ScriptName)
    $detail = "$($Record.ToString())`r`n$($Record.InvocationInfo.PositionMessage)`r`n$($Record.ScriptStackTrace)"
    # BAT owns the outer log and dialog. Nested service scripts must not show duplicates.
    if ($env:UMAOCR_BAT_ERROR_HANDLER -eq '1') {
        [Console]::Error.WriteLine($detail)
        return
    }
    $root = Split-Path $PSScriptRoot -Parent
    $name = [IO.Path]::GetFileNameWithoutExtension($ScriptName)
    $fileName = '{0}-failed-{1}-{2}.log' -f $name,(Get-Date -Format 'yyyyMMdd-HHmmss'),$PID
    $logPath = Join-Path $root "logs\$fileName"
    try {
        New-Item -ItemType Directory -Force (Split-Path $logPath -Parent) -ErrorAction Stop | Out-Null
        [IO.File]::WriteAllText($logPath, $detail, (New-Object Text.UTF8Encoding($true)))
    } catch {
        $logPath = Join-Path ([IO.Path]::GetTempPath()) "UmaOCR-$fileName"
        [IO.File]::WriteAllText($logPath, $detail, (New-Object Text.UTF8Encoding($true)))
    }
    [Console]::Error.WriteLine($detail)
    [void](Show-UmaErrorDialog -Title $name -LogPath $logPath)
}
