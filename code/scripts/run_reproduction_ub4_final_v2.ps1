param(
    [string]$PythonExe = "python",
    [switch]$SmokeTask,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:MPLBACKEND = "Agg"

& $PythonExe (Join-Path $projectRoot "ub4_final_release_audit_v2.py") --verify
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonExe (Join-Path $projectRoot "ub4_v9_release_holdout_v2.py") --freeze-only
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($SmokeTask) {
    $reportDir = Join-Path $projectRoot `
        "output\research\reports_ub4_final_reproduction"
    New-Item -ItemType Directory -Force -Path $reportDir | Out-Null
    $report = Join-Path $reportDir "smoke_seed$Seed.json"
    & $PythonExe (Join-Path $projectRoot "run_project_final.py") `
        --no-render --instruction "move red block to green zone" `
        --fixed-layout --seed $Seed --planner ustable --tracking stopgo `
        --task-planner full --carry-mode assisted --operation-hold brake `
        --retries 1 --v2-experiment-label external_reproduction_final `
        --report $report
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[reproduction-final-v2] requested checks passed"
exit 0

