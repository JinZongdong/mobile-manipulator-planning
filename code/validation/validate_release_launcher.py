"""Nonphysics launcher binding acceptance and preserved initial-failure capture.

Only --help is ever passed to an actual launcher. Other options are bound to
an in-memory parameter/default-selection probe that cannot start Python.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parent
R3_LAUNCHER = ROOT / "run_project_ub4_r3.ps1"
R3_PROTOCOL = ROOT / "output/research/ub4_r3/paired_holdout/protocol.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def fresh_save(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError("Use a new output file inside the project workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def case_arguments(arguments):
    return " ".join(value if re.fullmatch(r"--?[A-Za-z][A-Za-z_-]*", value)
                    else ps_quote(value) for value in arguments)


def clean_environment():
    env = {name: value for name, value in os.environ.items()
           if name.upper() not in {"PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"}}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    return env


def help_only(powershell, launcher, *, invocation="command"):
    command = [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
    if invocation == "command":
        # This is the documented interactive-shell invocation. PowerShell
        # -File can bind differently and must not substitute for this probe.
        command += ["-Command", "& " + ps_quote(launcher) + " --help"]
    elif invocation == "file":
        command += ["-File", str(launcher), "--help"]
    else:
        raise ValueError("Unknown launcher invocation mode")
    started = time.perf_counter()
    row = subprocess.run(command, cwd=ROOT, env=clean_environment(),
                         capture_output=True, timeout=60)
    return {"arguments": command, "returncode": row.returncode,
            "invocation": invocation,
            "wall_s": time.perf_counter() - started,
            "stdout": row.stdout.decode("utf-8-sig", errors="replace"),
            "stderr": row.stderr.decode("utf-8-sig", errors="replace"),
            "stdout_sha256": hashlib.sha256(row.stdout).hexdigest(),
            "stderr_sha256": hashlib.sha256(row.stderr).hexdigest(),
            "only_actual_project_argument": "--help", "physics_requested": False}


PROBE_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$payload = [Console]::In.ReadToEnd() | ConvertFrom-Json
$tokens = $null
$parseErrors = $null
$tree = [System.Management.Automation.Language.Parser]::ParseInput(
    [string]$payload.source_text, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -ne 0) { throw 'Launcher source does not parse' }
if (-not $tree.ParamBlock) { throw 'Launcher has no explicit parameter block' }
$parameterNames = @($tree.ParamBlock.Parameters | ForEach-Object { $_.Name.VariablePath.UserPath })
if (($parameterNames -join ',') -ne 'PythonExe,ProjectArgs') { throw 'Unknown launcher parameter contract' }
if (@($tree.ParamBlock.Parameters | Where-Object { $null -ne $_.DefaultValue }).Count) {
    throw 'Unexpected executable parameter defaults in probe header'
}
$binding = @($tree.ParamBlock.Attributes | Where-Object { $_.TypeName.Name -eq 'CmdletBinding' })
$nonpositional = @($binding | ForEach-Object { $_.NamedArguments } | Where-Object {
    $_.ArgumentName -eq 'PositionalBinding' -and $_.Argument.Extent.Text -eq '$false' }).Count -eq 1
$remaining = @($tree.ParamBlock.Parameters[1].Attributes | Where-Object {
    $_.TypeName.Name -eq 'Parameter' } | ForEach-Object { $_.NamedArguments } | Where-Object {
    $_.ArgumentName -eq 'ValueFromRemainingArguments' -and $_.Argument.Extent.Text -eq '$true' }).Count -eq 1
$defaults = @($tree.EndBlock.Statements | Where-Object {
    $_ -is [System.Management.Automation.Language.IfStatementAst] -and
    $_.Clauses[0].Item1.Extent.Text -match '^-not\s+\$PythonExe$' })
if ($defaults.Count -ne 1) { throw 'Unknown default interpreter selection block' }
$defaultAst = $defaults[0]
$commands = @($defaultAst.FindAll({ param($node)
    $node -is [System.Management.Automation.Language.CommandAst] }, $true))
if (@($commands | Where-Object { $_.GetCommandName() -notin @('Join-Path','Test-Path') }).Count) {
    throw 'Interpreter-selection probe may only Join-Path and Test-Path'
}
if (@($defaultAst.FindAll({ param($node)
    $node -is [System.Management.Automation.Language.InvokeMemberExpressionAst] -or
    $node -is [System.Management.Automation.Language.ExitStatementAst] }, $true)).Count) {
    throw 'Unexpected executable expression in interpreter-selection probe'
}
$header = ([string]$payload.source_text).Substring(0, $tree.ParamBlock.Extent.EndOffset)
$defaultText = $defaultAst.Extent.Text.Replace('$PSScriptRoot', '$launcherProbeRoot')
$body = $header + "`n" + $defaultText + "`n" +
    '[pscustomobject]@{ PythonExe = $PythonExe; ProjectArgs = @($ProjectArgs | Where-Object { $null -ne $_ }) }'
# There is no launcher call-operator or exit statement in this probe. Its
# callable content is only the original parameter/default-choice contract.
$probeScript = [scriptblock]::Create($body)
$rows = @()
foreach ($case in $payload.cases) {
    $launcherProbeRoot = [string]$case.probe_root
    $invoke = [scriptblock]::Create('& $probeScript ' + [string]$case.argument_text)
    $actual = & $invoke
    $rows += [pscustomobject]@{ name = $case.name; python_exe = [string]$actual.PythonExe;
        project_args = @($actual.ProjectArgs); actual_native_process_started = $false }
}
$result = [ordered]@{ parse_error_count = $parseErrors.Count;
    nonpositional_binding_declared = $nonpositional;
    remaining_arguments_declared = $remaining;
    probe_excludes_external_launcher_call_and_exit = $true;
    selection_commands = @($commands | ForEach-Object { $_.GetCommandName() }); rows = $rows }
$json = ConvertTo-Json $result -Depth 20 -Compress
[Console]::Out.WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($json)))
"""


def in_memory_probe(powershell, source_text):
    candidate = ROOT / "output/research/ub4_r3/clean_environment/venv/Scripts/python.exe"
    default_python = str(candidate) if candidate.is_file() else "python"
    custom = r"C:\Program Files\Python\python.exe"
    report = r"C:\release probe\results with spaces\report.json"
    cases = [
        ("no_arguments_default_interpreter", [], default_python, [], ROOT),
        ("first_help_is_not_PythonExe", ["--help"], default_python, ["--help"], ROOT),
        ("first_auto_is_not_PythonExe", ["--auto"], default_python, ["--auto"], ROOT),
        ("first_no_render_is_not_PythonExe", ["--no-render"], default_python, ["--no-render"], ROOT),
        ("multiple_options_seed_and_report_spaces", ["--auto", "--no-render", "--seed", "71011", "--report", report],
            default_python, ["--auto", "--no-render", "--seed", "71011", "--report", report], ROOT),
        ("named_interpreter_path_with_spaces", ["-PythonExe", custom, "--auto", "--seed", "71011"],
            custom, ["--auto", "--seed", "71011"], ROOT),
        ("named_interpreter_after_project_flags", ["--no-render", "-PythonExe", custom, "--seed", "71011"],
            custom, ["--no-render", "--seed", "71011"], ROOT),
        ("fallback_without_clean_interpreter", ["--help"], "python", ["--help"],
            ROOT / "output/research/ub4_r4/development/nonexistent_launcher_probe_root"),
    ]
    payload = {"source_text": source_text, "cases": [{"name": name,
        "argument_text": case_arguments(arguments), "probe_root": str(probe_root)}
        for name, arguments, _, _, probe_root in cases]}
    encoded = base64.b64encode(PROBE_SCRIPT.encode("utf-16-le")).decode("ascii")
    row = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        input=json.dumps(payload, ensure_ascii=True).encode("ascii"), cwd=ROOT,
        env=clean_environment(), capture_output=True, timeout=30)
    if row.returncode:
        raise RuntimeError("In-memory launcher binding probe failed: " + row.stderr.decode("utf-8", errors="replace"))
    result = json.loads(base64.b64decode(row.stdout.strip()).decode("utf-8"))
    actual = {item["name"]: item for item in result["rows"]}
    checks = {"PowerShell_AST_parses": result["parse_error_count"] == 0,
        "explicit_nonpositional_binding": result["nonpositional_binding_declared"],
        "project_arguments_collect_remaining_options": result["remaining_arguments_declared"],
        "in_memory_probe_has_no_external_process_or_exit": result["probe_excludes_external_launcher_call_and_exit"]}
    for name, _, python, arguments, _ in cases:
        observed = actual[name]
        checks[name] = (Path(observed["python_exe"]) == Path(python) and
            observed["project_args"] == arguments and not observed["actual_native_process_started"])
    return {"checks": checks, "details": result, "clean_interpreter_present": candidate.is_file()}


def run(args):
    release = getattr(args, "release", "r4")
    output = args.output or ROOT / (f"output/research/ub4_{release}/development/launcher_initial_failure.json"
        if args.capture_initial_failure else f"output/research/ub4_{release}/components/launcher_v1.json")
    if output.exists():
        raise FileExistsError("Preserve previous launcher evidence; select a new output file")
    launcher = (ROOT / f"run_project_ub4_{release}.ps1").resolve(strict=True)
    source_bytes = launcher.read_bytes()
    expected_r3 = read(R3_PROTOCOL)["source_sha256"][R3_LAUNCHER.name]
    before_r3 = sha(R3_LAUNCHER)
    powershell = args.powershell or shutil.which("pwsh") or shutil.which("powershell")
    if not powershell:
        raise FileNotFoundError("PowerShell is required for launcher binding acceptance")
    actual = help_only(powershell, launcher) if args.capture_initial_failure else None
    result = {"scope": "launcher binding and help only; no physics, no seed sampling",
        "mode": "initial_failure_capture" if args.capture_initial_failure else "launcher_acceptance",
        "release_under_test": release,
        "launcher": str(launcher), "launcher_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_text": source_bytes.decode("utf-8-sig"),
        "source_bytes_base64": base64.b64encode(source_bytes).decode("ascii"),
        "old_frozen_R3_launcher_sha256": before_r3, "expected_frozen_R3_launcher_sha256": expected_r3,
        "actual_help": actual, "physics_requested": False, "new_test_seeds_sampled": False}
    if args.capture_initial_failure:
        result["actual_help_file_compatibility"] = help_only(powershell, launcher, invocation="file")
        text = actual["stdout"] + actual["stderr"]
        observed = actual["returncode"] == 1 and "--help" in text and bool(re.search(
            "CommandNotFoundException|not recognized|无法将|未识别|not found", text, re.IGNORECASE))
        result.update(passed=False, functional_acceptance_passed=False,
            expected_initial_failure_observed=observed,
            capture_valid=observed and before_r3 == expected_r3 and sha(R3_LAUNCHER) == before_r3
                and sha(launcher) == result["launcher_sha256"],
            failure_interpretation=("Interactive -Command invocation binds first --help as PythonExe; "
                "-File compatibility is recorded separately and may already succeed; "
                "preserved as failure, not a functional pass"))
    else:
        probe = in_memory_probe(powershell, result["source_text"])
        result.update(probe)
        actual = help_only(powershell, launcher)
        result["actual_help"] = actual
        result["actual_help_file_compatibility"] = help_only(powershell, launcher, invocation="file")
        checks = result["checks"]
        checks["actual_help_exits_zero_without_requesting_task"] = actual["returncode"] == 0
        checks["actual_help_prints_usage"] = "usage:" in actual["stdout"].lower()
        checks["actual_File_help_remains_compatible"] = (
            result["actual_help_file_compatibility"]["returncode"] == 0 and
            "usage:" in result["actual_help_file_compatibility"]["stdout"].lower())
        checks[f"current_{release.upper()}_launcher_unchanged_during_probe"] = sha(launcher) == result["launcher_sha256"]
        checks["old_frozen_R3_launcher_matches_protocol_and_remains_unchanged"] = (
            before_r3 == expected_r3 and sha(R3_LAUNCHER) == before_r3)
        result["passed"] = all(checks.values())
    fresh_save(output, result)
    return result, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=("r4", "r5"), default="r4")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--powershell")
    parser.add_argument("--capture-initial-failure", action="store_true")
    args = parser.parse_args()
    result, output = run(args)
    print(json.dumps({"output": str(output), "passed": result["passed"],
        "capture_valid": result.get("capture_valid"), "checks": result.get("checks")}, ensure_ascii=True))
    if not result.get("capture_valid", result["passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
