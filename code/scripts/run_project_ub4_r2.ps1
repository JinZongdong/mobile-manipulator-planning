[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$TaskArguments,
    [string]$PythonExe = "",
    [switch]$Verify,
    [switch]$Qualify,
    [string]$OutputRoot = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $configPath = Join-Path $projectRoot ".venv\pyvenv.cfg"
    if (Test-Path -LiteralPath $configPath) {
        $entry = Get-Content -LiteralPath $configPath |
            Where-Object { $_ -match '^executable\s*=' } |
            Select-Object -First 1
        if ($entry) {
            $candidatePython = (($entry -split '=', 2)[1]).Trim()
            if (Test-Path -LiteralPath $candidatePython) {
                $PythonExe = $candidatePython
                $sitePath = Join-Path $projectRoot ".venv\Lib\site-packages"
                if (Test-Path -LiteralPath $sitePath) {
                    $env:PYTHONPATH = $sitePath
                }
            }
        }
    }
    if ([string]::IsNullOrWhiteSpace($PythonExe)) {
        $PythonExe = "python"
    }
}

if ($Verify -and $Qualify) {
    throw "Choose Verify or Qualify, not both."
}
if ($Verify) {
    & $PythonExe (Join-Path $projectRoot "freeze_ub4_r2.py") --verify
} elseif ($Qualify) {
    if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
        throw "Qualification requires a new OutputRoot; existing results are never overwritten."
    }
    & $PythonExe (Join-Path $projectRoot "qualify_ub4_r2.py") --output-root $OutputRoot
} else {
    if (-not $TaskArguments -or $TaskArguments.Count -eq 0) {
        $TaskArguments = @("--help")
    }
    & $PythonExe (Join-Path $projectRoot "run_project_ub4_r2.py") @TaskArguments
}
exit $LASTEXITCODE
