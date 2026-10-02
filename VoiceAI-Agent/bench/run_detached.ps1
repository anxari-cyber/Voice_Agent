# Run a bench in its own process (survives the tool's background time limit).
# Usage: powershell -File bench\run_detached.ps1 -Out <log file> -PyArgs "-m bench.conversation_test --turns 20"
param([Parameter(Mandatory = $true)][string]$Out, [Parameter(Mandatory = $true)][string]$PyArgs)
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$p = Start-Process -FilePath $python -ArgumentList $PyArgs -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput $Out -RedirectStandardError "$Out.err" -PassThru
"started pid $($p.Id)"
