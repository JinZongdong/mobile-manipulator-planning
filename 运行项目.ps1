[CmdletBinding(PositionalBinding=$false)]
param([string]$PythonExe, [Parameter(ValueFromRemainingArguments=$true)][string[]]$ProjectArgs)
$ErrorActionPreference = 'Stop'
if (-not $PythonExe) {
    $PythonExe = Join-Path $PSScriptRoot 'environment/runtime/venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        $PythonExe = Join-Path $PSScriptRoot 'output/research/ub4_r3/clean_environment/venv/Scripts/python.exe'
    }
    if (-not (Test-Path -LiteralPath $PythonExe)) { $PythonExe = 'python' }
}
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
& $PythonExe (Join-Path $PSScriptRoot 'project.py') @ProjectArgs
exit $LASTEXITCODE
