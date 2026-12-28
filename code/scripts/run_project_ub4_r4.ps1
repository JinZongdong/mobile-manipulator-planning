[CmdletBinding(PositionalBinding=$false)]
param([string]$PythonExe, [Parameter(ValueFromRemainingArguments=$true)][string[]]$ProjectArgs)
$ErrorActionPreference = 'Stop'
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
if (-not $PythonExe) {
    $candidatePython = Join-Path $PSScriptRoot 'output/research/ub4_r3/clean_environment/venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $candidatePython) { $PythonExe = $candidatePython }
    else { $PythonExe = 'python' }
}
& $PythonExe (Join-Path $PSScriptRoot 'run_project_ub4_r4.py') @ProjectArgs
exit $LASTEXITCODE
