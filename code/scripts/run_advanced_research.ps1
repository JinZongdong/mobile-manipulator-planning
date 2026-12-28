param(
    [switch]$SkipFormal
)

# Reproduce the advanced mechanics, Full-planner and formal-ablation evidence.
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
if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python executable not found: $pythonExe" }
$env:PYTHONPATH = Join-Path $projectRoot '.venv\Lib\site-packages'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:MPLBACKEND = 'Agg'

$scripts = @(
    'mechanics_acceptance.py',
    'dynamic_mechanics_validation.py',
    'mechanics_extrapolation.py',
    'full_method_acceptance.py'
)
if (-not $SkipFormal) { $scripts += 'formal_ablation.py' }
$scripts += 'research_extension_figures.py'

foreach ($script in $scripts) {
    Write-Host "[advanced research] $script"
    & $pythonExe (Join-Path $projectRoot $script)
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
