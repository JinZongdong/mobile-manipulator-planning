# Recommended project entry point from any working directory.
param(
    [ValidateSet('ub4.7', 'ub4.7-estimated')]
    [string]$System = 'ub4.7'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$configPath = Join-Path $projectRoot '.venv\pyvenv.cfg'
if (-not (Test-Path -LiteralPath $configPath)) {
    throw "Virtual environment config not found: $configPath"
}
$pythonLine = Get-Content -LiteralPath $configPath |
    Where-Object { $_ -match '^executable\s*=' } | Select-Object -First 1
if (-not $pythonLine) { throw "Python executable not listed in: $configPath" }
$pythonExe = ($pythonLine -split '=', 2)[1].Trim()
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Python executable not found: $pythonExe"
}
$env:PYTHONPATH = Join-Path $projectRoot '.venv\Lib\site-packages'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
& $pythonExe (Join-Path $projectRoot 'run_project.py') --system $System @args
exit $LASTEXITCODE
