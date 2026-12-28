[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$TaskArguments,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
$env:PYTHONNOUSERSITE = "1"
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $cleanPython = Join-Path $projectRoot "output\research\ub4_r3\clean_environment\venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $cleanPython) {
        $PythonExe = $cleanPython
    } else {
        $PythonExe = "python"
    }
}
if (-not $TaskArguments -or $TaskArguments.Count -eq 0) {
    $TaskArguments = @("--help")
}
& $PythonExe (Join-Path $projectRoot "run_project_ub4_r3.py") @TaskArguments
exit $LASTEXITCODE
