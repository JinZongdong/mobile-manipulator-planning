param(
    [string]$PythonExe = 'python',
    [string]$SitePackages = '',
    [switch]$UseExistingEnvironment,
    [switch]$SmokeTask,
    [switch]$WithRgb,
    [switch]$WithStateEstimation,
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:MPLBACKEND = 'Agg'

if ($UseExistingEnvironment) {
    $pythonPath = $PythonExe
    if ($SitePackages) { $env:PYTHONPATH = $SitePackages }
} else {
    $venvRoot = Join-Path $projectRoot '.venv-repro-ub4v7'
    $pythonPath = Join-Path $venvRoot 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        & $PythonExe -m venv $venvRoot
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $pythonPath -m pip install --disable-pip-version-check `
        -r (Join-Path $projectRoot 'requirements-reproduction-v3.txt')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$auditArgs = @((Join-Path $projectRoot 'ub4_v7_reproduction_audit.py'))
if ($WithRgb) { $auditArgs += '--require-rgb' }
if ($WithStateEstimation) { $auditArgs += '--require-state-estimation' }
& $pythonPath @auditArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $pythonPath (Join-Path $projectRoot 'verify_ub4_v6_promotion.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonPath (Join-Path $projectRoot 'ub4_v7_feedback_coverage_validation.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonPath (Join-Path $projectRoot 'ub4_v7_payload_feedback_validation.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonPath (Join-Path $projectRoot 'ub4_v7_state_confidence_validation.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($SmokeTask) {
    $report = Join-Path $projectRoot `
        "output\research\reports_ub4_v7_reproduction\seed$Seed.json"
    & $pythonPath (Join-Path $projectRoot 'run_project.py') --system ub4.7 `
        --no-render --fixed-layout --instruction 'move red block to green zone' `
        --seed $Seed --planner ustable --tracking stopgo --task-planner full `
        --carry-mode assisted --operation-hold brake --retries 1 `
        --v2-experiment-label external_reproduction_smoke --report $report
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($WithRgb) {
    $report = Join-Path $projectRoot `
        'output\research\reports_ub4_v7_reproduction\rgb_fixed.json'
    & $pythonPath (Join-Path $projectRoot 'run_project.py') --system ub4.7 `
        --fixed-layout --instruction 'move red block to green zone' `
        --planner ustable --tracking stopgo --task-planner full `
        --carry-mode assisted --operation-hold brake --retries 1 `
        --v2-experiment-label external_reproduction_rgb --report $report
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($WithStateEstimation) {
    $report = Join-Path $projectRoot `
        'output\research\reports_ub4_v7_reproduction\state_fixed.json'
    & $pythonPath (Join-Path $projectRoot 'run_project.py') `
        --system ub4.7-estimated --state-estimation-seed 20261010 `
        --no-render --fixed-layout --instruction 'move red block to green zone' `
        --planner ustable --tracking stopgo --task-planner full `
        --carry-mode assisted --operation-hold brake --retries 1 `
        --v2-experiment-label external_reproduction_state --report $report
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '[reproduction-ub4-v7] all requested checks passed'
exit 0
