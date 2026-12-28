param(
    [switch]$SmokeTask,
    [switch]$RebuildBaselineArtifacts,
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$configPath = Join-Path $projectRoot '.venv\pyvenv.cfg'
$pythonLine = Get-Content -LiteralPath $configPath |
    Where-Object { $_ -match '^executable\s*=' } | Select-Object -First 1
if (-not $pythonLine) { throw "Python executable not listed in: $configPath" }
$pythonExe = ($pythonLine -split '=', 2)[1].Trim()
$env:PYTHONPATH = Join-Path $projectRoot '.venv\Lib\site-packages'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:MPLBACKEND = 'Agg'

& $pythonExe (Join-Path $projectRoot 'environment_audit.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& powershell -NoProfile -ExecutionPolicy Bypass -File `
    (Join-Path $projectRoot 'run_v2_checks.ps1') -RequireFinalV2
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($SmokeTask) {
    $report = Join-Path $projectRoot `
        "output\research\reports_v2_reproduction\fixed_seed$Seed.json"
    & $pythonExe (Join-Path $projectRoot 'main_v2.py') --no-render `
        --fixed-layout --instruction "把红色方块放到绿色区域" --seed $Seed `
        --planner astar --task-planner full --carry-mode assisted --retries 1 `
        --v2-experiment-label reproduction_smoke --report $report
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($RebuildBaselineArtifacts) {
    & $pythonExe (Join-Path $projectRoot 'final_sci_figures.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $pythonExe (Join-Path $projectRoot 'verify_final_sci_results.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '[reproduction] all requested checks passed'
exit 0
