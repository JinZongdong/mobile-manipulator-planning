# Load the project's packages without the virtualenv launcher, which can fail on Unicode paths.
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
if (-not $pythonLine) {
    throw "Python executable not listed in: $configPath"
}
$pythonExe = ($pythonLine -split '=', 2)[1].Trim()
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Python executable not found: $pythonExe"
}
$packages = Join-Path $venvRoot 'Lib\site-packages'
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$packages;$env:PYTHONPATH" } else { $packages }
$env:PYTHONIOENCODING = 'utf-8'
try {
    $LASTEXITCODE = $null
    & $pythonExe (Join-Path $projectRoot 'main.py') @args
    if ($null -eq $LASTEXITCODE) { throw "Python process did not start: $pythonExe" }
    exit $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine("Project launch failed: $($_.Exception.Message)")
    exit 1
}
