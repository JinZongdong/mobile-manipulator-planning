param(
    [string]$PythonExe = "python",
    [switch]$UseExistingEnvironment,
    [switch]$SmokeTask,
    [switch]$RebuildEvidence,
    [switch]$RequireFinal,
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:MPLBACKEND = 'Agg'

if ($UseExistingEnvironment) {
    $pythonPath = $PythonExe
} else {
    $venvRoot = Join-Path $projectRoot '.venv-repro'
    $pythonPath = Join-Path $venvRoot 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        & $PythonExe -m venv $venvRoot
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $pythonPath -m pip install --disable-pip-version-check `
        -r (Join-Path $projectRoot 'requirements-reproduction-v3.txt')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$auditArgs = @((Join-Path $projectRoot 'environment_audit_v3.py'))
if ($RequireFinal) { $auditArgs += '--require-final' }
& $pythonPath @auditArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $pythonPath (Join-Path $projectRoot 'freeze_ub4_v3.py') --verify
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonPath (Join-Path $projectRoot 'freeze_v3_system.py') --verify
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (Test-Path -LiteralPath (Join-Path $projectRoot `
        'output\research\data\state_estimation_pilot_manifest.json')) {
    & $pythonPath (Join-Path $projectRoot 'freeze_state_estimation_pilot.py') --verify
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $pythonPath (Join-Path $projectRoot 'verify_ub4_v3.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonPath (Join-Path $projectRoot 'audit_independent_safety_v3.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($SmokeTask) {
    $report = Join-Path $projectRoot `
        "output\research\reports_v3_reproduction\seed$Seed.json"
    & $pythonPath (Join-Path $projectRoot 'main_v3.py') --no-render `
        --fixed-layout --instruction "move red block to green zone" --seed $Seed `
        --planner ustable --task-planner full --carry-mode assisted --retries 1 `
        --v2-experiment-label external_reproduction_smoke --report $report
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($RebuildEvidence) {
    & $pythonPath (Join-Path $projectRoot 'rebuild_v3_evidence.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '[reproduction-v3] all requested checks passed'
exit 0
