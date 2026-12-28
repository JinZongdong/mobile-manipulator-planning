# Reproduce the mechanics sweeps, planner benchmarks, and paper figures.
$ErrorActionPreference = 'Stop'
$scriptFile = $MyInvocation.MyCommand.Path
if (-not $scriptFile) { $scriptFile = $PSCommandPath }
$projectRoot = if ($scriptFile) { Split-Path -Parent $scriptFile } else { (Get-Location).Path }
$venvRoot = Join-Path $projectRoot '.venv'
$configPath = Join-Path $venvRoot 'pyvenv.cfg'
if (-not (Test-Path -LiteralPath $configPath)) {
    throw "Virtual environment config not found: $configPath"
}
$pythonLine = Get-Content -LiteralPath $configPath | Where-Object { $_ -match '^executable\s*=' } | Select-Object -First 1
if (-not $pythonLine) { throw "Python executable not listed in: $configPath" }
$pythonExe = ($pythonLine -split '=', 2)[1].Trim()
if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python executable not found: $pythonExe" }
$packages = Join-Path $venvRoot 'Lib\site-packages'
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$packages;$env:PYTHONPATH" } else { $packages }
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLBACKEND = 'Agg'
& $pythonExe (Join-Path $projectRoot 'research_experiments.py') @args
exit $LASTEXITCODE
