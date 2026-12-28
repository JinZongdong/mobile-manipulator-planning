param(
    [switch]$WithRgbPilot,
    [switch]$RequireFinalV2
)

# Fast, non-destructive reproducibility checks for the frozen baseline and V2.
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

$scripts = @(
    'environment_audit.py',
    'freeze_ub4.py',
    'verify_core_figures.py',
    'verify_independent_safety_dataset.py',
    'verify_final_sci_results.py',
    'failure_taxonomy.py',
    'full_failure_counterfactual.py',
    'failure_recovery_evaluation.py',
    'language_interface_validation.py',
    'closed_loop_feedback_validation.py',
    'rgb_perception_confirmation.py',
    'sci_v2_protocol.py'
)
if ($WithRgbPilot) { $scripts += 'rgb_perception_validation.py' }

foreach ($script in $scripts) {
    Write-Host "[V2 check] $script"
    & $pythonExe (Join-Path $projectRoot $script)
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($RequireFinalV2) {
    $finalDirectory = Join-Path $projectRoot 'output\research\reports_v2_final'
    $finalChecks = @(
        'freeze_v2.py',
        'physical_transport_evaluation.py',
        'rgb_e2e_evaluation.py',
        'language_rgb_e2e_validation.py'
    )
    foreach ($script in $finalChecks) {
        Write-Host "[V2 final check] $script"
        & $pythonExe (Join-Path $projectRoot $script)
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $pythonExe (Join-Path $projectRoot 'v2_statistics.py') `
        $finalDirectory --require-final
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $pythonExe (Join-Path $projectRoot 'v2_results_figure.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $pythonExe (Join-Path $projectRoot 'v2_stage_gate_audit.py') `
        --require-internal-complete
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $pythonExe (Join-Path $projectRoot 'v2_evidence_manifest.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
