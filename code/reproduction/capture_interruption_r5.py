"""Capture an external interruption ledger without editing original R5 evidence.

This is not a native worker result or a retroactive process-exit observation.
Only the four explicitly supplied historical PIDs are queried. A missing final
worker report leaves its exit, elapsed time, final state and post-run source
observation unknown, even when the source matches at this later inspection.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "output/research/ub4_r5/paired_holdout/protocol.json"
EXPECTED_PROTOCOL_SHA = "3937449561f62a46c6fd6e50011e3fc83b1b86713006bd6bbf05046447a4a17d"
CLIENT_TZ = timezone(timedelta(hours=8))


def now():
    moment = datetime.now(timezone.utc)
    return {"utc": moment.isoformat(), "client_UTC_plus_8": moment.astimezone(CLIENT_TZ).isoformat()}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("ascii")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON " + value)))


def relative(path):
    path = Path(path).resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError("Evidence paths must be specific paths in the workspace")
    return path.relative_to(ROOT).as_posix()


def original_graph(directory):
    values = {relative(path): sha(path) for path in sorted(Path(directory).rglob("*")) if path.is_file()}
    return {"artifact_count": len(values), "artifact_graph_sha256": canonical_sha(values), "artifact_sha256": values}


def observe_pids(pids, *, execute=subprocess.run):
    if not pids or len(set(pids)) != len(pids) or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise ValueError("Only explicit distinct positive PIDs may be queried")
    executable = shutil.which("pwsh") or shutil.which("powershell")
    if executable is None:
        return {"status": "unknown", "query_succeeded": False, "queried_pids": pids, "reason": "PowerShell unavailable"}
    expression = " OR ".join("ProcessId=" + str(pid) for pid in pids)
    script = r"""$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$probeTime=[DateTimeOffset]::UtcNow
try {
 $ownedRows=@(Get-CimInstance Win32_Process -Filter '__FILTER__' -ErrorAction Stop | Select-Object ProcessId,ParentProcessId,CreationDate)
 [ordered]@{status='known';query_succeeded=$true;observed_at_utc=$probeTime.ToString('o');observed_at_client_UTC_plus_8=$probeTime.ToOffset([TimeSpan]::FromHours(8)).ToString('o');observed_count=$ownedRows.Count;processes=$ownedRows} | ConvertTo-Json -Depth 5 -Compress
} catch {
 [ordered]@{status='unknown';query_succeeded=$false;observed_at_utc=$probeTime.ToString('o');reason=$_.Exception.Message;error_id=$_.FullyQualifiedErrorId} | ConvertTo-Json -Depth 4 -Compress
}
""".replace("__FILTER__", expression)
    command = [executable, "-NoProfile", "-NonInteractive", "-EncodedCommand",
        base64.b64encode(script.encode("utf-16-le")).decode("ascii")]
    try:
        result = execute(command, capture_output=True, text=True, encoding="utf-8-sig", errors="replace", timeout=30)
        if result.returncode:
            raise RuntimeError("Scoped process query exited " + str(result.returncode))
        value = json.loads(result.stdout)
        if not isinstance(value, dict) or value.get("status") not in {"known", "unknown"}:
            raise ValueError("Invalid process observation")
        if value["status"] == "known":
            rows = value.get("processes")
            if value.get("query_succeeded") is not True or not isinstance(rows, list) or value.get("observed_count") != len(rows):
                raise ValueError("Incomplete process observation")
            if any(row.get("ProcessId") not in pids for row in rows):
                raise ValueError("Process query returned an out-of-scope PID")
        return {**value, "queried_pids": pids, "query_scope": expression,
            "read_only": True, "no_process_terminated": True,
            "absence_is_not_a_historical_exitcode_or_cause": True}
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"status": "unknown", "query_succeeded": False, "queried_pids": pids,
            "reason": str(exc), "read_only": True, "no_process_terminated": True}


def completed_case(directory, spec, row, source_expected):
    stem = directory / "cases" / spec["label"]
    files = {suffix: Path(str(stem) + suffix) for suffix in (
        ".result.json", ".json", ".log", ".started.json", ".handshake.json")}
    values = {suffix: sha(path) for suffix, path in files.items()}
    result, started, handshake, raw = (read(files[suffix]) for suffix in
        (".result.json", ".started.json", ".handshake.json", ".json"))
    identity = raw.get("r3_validation_identity") or {}
    checks = {
        "exact_registered_spec": row.get("spec") == spec,
        "persisted_native_result_equals_progress": canonical_sha(result) == canonical_sha(row),
        "report_byte_identity": values[".json"] == row.get("report_sha256"),
        "log_byte_identity": values[".log"] == row.get("log_sha256"),
        "handshake_byte_identity": values[".handshake.json"] == row.get("handshake_sha256"),
        "startup_spec_and_protocol": started.get("spec") == spec and started.get("protocol_sha256") == row.get("protocol_sha256"),
        "startup_registered_source_identity": started.get("source_sha256") == source_expected,
        "startup_token_and_parent_child": started.get("run_token") == handshake.get("run_token") == row.get("run_token") and
            (handshake.get("worker_pid") == started.get("launcher_pid") or handshake.get("worker_parent_pid") == started.get("launcher_pid")),
        "raw_final_validation_identity": identity.get("run_token") == row.get("run_token") and
            identity.get("worker_pid") == handshake.get("worker_pid") and
            identity.get("handshake_sha256") == values[".handshake.json"],
    }
    return {"spec": spec, "native_result": row, "native_passed_unchanged": row.get("passed"),
        "evidence_files": {suffix: {"path": relative(files[suffix]), "sha256": digest} for suffix, digest in values.items()},
        "checks": checks, "all_byte_and_identity_bindings_passed": all(checks.values())}


def external_interrupted_case(directory, spec, expected_protocol):
    stem = directory / "cases" / spec["label"]
    started_path, handshake_path, log_path = (Path(str(stem) + suffix) for suffix in (".started.json", ".handshake.json", ".log"))
    started, handshake = read(started_path), read(handshake_path)
    raw_path, result_path = Path(str(stem) + ".json"), Path(str(stem) + ".result.json")
    checks = {"no_final_native_result": not result_path.exists(), "no_final_raw_report": not raw_path.exists(),
        "exact_registered_startup_spec": started.get("spec") == spec,
        "startup_protocol": started.get("protocol_sha256") == expected_protocol == (handshake.get("binding") or {}).get("protocol_sha256"),
        "startup_token_bound": started.get("run_token") == handshake.get("run_token"),
        "startup_parent_child_bound": handshake.get("worker_parent_pid") == started.get("launcher_pid")}
    if not all(checks.values()):
        raise ValueError("Interrupted-case evidence shape/identity differs; do not guess a replacement result")
    modified = datetime.fromtimestamp(log_path.stat().st_mtime, timezone.utc)
    return {"spec": spec, "status": "interrupted_without_final_native_result", "is_native_result": False,
        "observed_startup": {"started_at_recorded": started.get("started_at"), "launcher_pid": started.get("launcher_pid"),
            "worker_pid": handshake.get("worker_pid"), "worker_parent_pid": handshake.get("worker_parent_pid"),
            "run_token": started.get("run_token")},
        "observed_log_last_modified_utc": modified.isoformat(),
        "observed_log_last_modified_client_UTC_plus_8": modified.astimezone(CLIENT_TZ).isoformat(),
        "log_mtime_is_not_worker_finish_time": True,
        "evidence_files": {"started": {"path": relative(started_path), "sha256": sha(started_path)},
            "handshake": {"path": relative(handshake_path), "sha256": sha(handshake_path)},
            "log": {"path": relative(log_path), "sha256": sha(log_path)}},
        "checks": checks,
        "native_exitcode": None, "native_returncode": None, "native_wall_s": None,
        "native_finished_at": None, "native_source_after": None, "native_source_unchanged": None,
        "final_state": None, "final_successes": None, "native_passed": None,
        "failure_cause": None, "failure_cause_status": "unknown",
        "interpretation": "The prior conversation interruption and later process absence are context, not proof of OS power loss, a numerical abort, an exit code, elapsed duration or final target outcome"}


def capture(protocol_path, target, coordinator_pids, *, process_query=observe_pids):
    protocol_path, target = Path(protocol_path).resolve(), Path(target).resolve()
    relative(protocol_path); relative(target)
    if target.exists() or target.is_relative_to(protocol_path.parent):
        raise FileExistsError("Append-only ledger must be outside original formal evidence")
    protocol = read(protocol_path)
    if sha(protocol_path) != EXPECTED_PROTOCOL_SHA:
        raise ValueError("Unexpected original R5 protocol bytes")
    directory = protocol_path.parent
    before = original_graph(directory)
    progress_path = directory / "progress.json"
    progress = read(progress_path)
    specs, rows = protocol["cases"], progress["rows"]
    if progress.get("complete") is not False or len(specs) != 24 or len(rows) != 11:
        raise ValueError("This explicit capture expects the observed 11/24 interruption, not an arbitrary resume")
    if (directory / "summary.json").exists():
        raise ValueError("An original final summary now exists; recapture the actual state instead")
    if [row.get("spec") for row in rows] != specs[:len(rows)]:
        raise ValueError("Original progress is not the exact registered prefix")
    completed = [completed_case(directory, spec, row, protocol["source_sha256"]) for spec, row in zip(specs, rows)]
    if not all(case["all_byte_and_identity_bindings_passed"] for case in completed):
        raise ValueError("Completed native result identity/byte binding failed")
    interrupted = external_interrupted_case(directory, specs[len(rows)], EXPECTED_PROTOCOL_SHA)
    not_started = specs[len(rows) + 1:]
    if any(list((directory / "cases").glob(spec["label"] + ".*")) for spec in not_started):
        raise ValueError("A presumed unstarted case already has artifacts")
    active_ids = [interrupted["observed_startup"]["launcher_pid"], interrupted["observed_startup"]["worker_pid"], *coordinator_pids]
    observation = process_query(active_ids)
    if observation.get("status") != "known" or observation.get("query_succeeded") is not True or observation.get("observed_count") != 0:
        raise RuntimeError("PID absence is unconfirmed; do not publish a cleanup assertion or launch a continuation")
    current = {name: sha(ROOT / name) for name in protocol["source_sha256"]}
    if current != protocol["source_sha256"]:
        raise ValueError("Current frozen dependency identity changed")
    after = original_graph(directory)
    if before != after:
        raise RuntimeError("Original evidence changed during read-only capture")
    snapshot_path = target.parent / "original_progress_snapshot_v1.json"
    if snapshot_path.exists():
        raise FileExistsError("Preserve every existing evidence snapshot")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(progress_path, snapshot_path)
    if sha(snapshot_path) != before["artifact_sha256"][relative(progress_path)]:
        raise RuntimeError("Byte-preserving progress snapshot mismatch")
    over = [{"spec": row["spec"], "native_passed": row.get("passed"), "native_timed_out": row.get("timed_out"),
        "recorded_wall_s": row["wall_s"], "strict_budget_s": protocol["timeout_s_per_case"],
        "strict_unadjusted_wall_status": "FAIL", "sleep_subtracted": False, "original_result_rewritten": False}
        for row in rows if isinstance(row.get("wall_s"), (int, float)) and not isinstance(row.get("wall_s"), bool)
        and math.isfinite(row["wall_s"]) and row["wall_s"] > protocol["timeout_s_per_case"]]
    case_statuses = [{"spec": case["spec"], "status": "completed_native",
        "evidence_paths": {"result": case["evidence_files"][".result.json"]["path"],
            "report": case["evidence_files"][".json"]["path"],
            "started": case["evidence_files"][".started.json"]["path"],
            "handshake": case["evidence_files"][".handshake.json"]["path"],
            "log": case["evidence_files"][".log"]["path"]}, "native_result_is_original": True} for case in completed]
    case_statuses.append({"spec": interrupted["spec"], "status": interrupted["status"],
        "evidence_paths": {key: info["path"] for key, info in interrupted["evidence_files"].items()},
        "native_unknowns": {key: interrupted[key] for key in ("native_exitcode", "native_returncode", "native_wall_s",
            "native_finished_at", "native_source_after", "native_source_unchanged", "final_state", "final_successes", "native_passed", "failure_cause")}})
    case_statuses.extend({"spec": spec, "status": "not_started", "evidence_paths": {}} for spec in not_started)
    value = {"schema_version": 1, "role": "externally_observed_interruption_not_native_result_or_requalification",
        "observed_at": now(), "capture_tool": relative(__file__), "capture_tool_sha256": sha(__file__),
        "original_protocol": {"path": relative(protocol_path), "sha256": EXPECTED_PROTOCOL_SHA},
        "original_artifact_graph": before,
        "snapshot_progress": {"path": relative(snapshot_path), "sha256": sha(snapshot_path), "byte_identical_to_original": True},
        "original_progress_complete": False, "original_final_summary_present": False,
        "original_registered_case_count": len(specs), "original_native_result_count": len(rows),
        "completed_cases": completed, "interrupted_case": interrupted, "case_statuses": case_statuses,
        "not_started_cases": not_started, "not_started_case_count": len(not_started),
        "not_started_case_artifacts_absent": True, "owned_process_observation": observation,
        "historical_coordinator_pids": {"pids": coordinator_pids,
            "provenance": "Specific prior coordinator PIDs supplied from the parent agent's historical launch observation; no historical exit code or creation identity inferred from current absence"},
        "current_frozen_identity": {"observed_at": now(), "dependency_count": len(current), "all_match": True,
            "observed_source_sha256": current, "is_independent_later_observation": True,
            "not_original_worker_source_after": True},
        "original_strict_wall_failures": over,
        "original_evidence_unchanged_during_capture": before == after,
        "no_robot_run": True, "no_process_terminated": True, "no_original_file_modified": True,
        "qualification_or_promotion_claimed": False,
        "interpretation_limits": ["This is a typed external interruption ledger, not a synthetic native worker row",
            "The observed prefix remains incomplete; subsequent controlled execution cannot retroactively complete this original batch",
            "Unknown final outcomes, exit/elapsed/source-after fields remain null",
            "The native-passed 2131-second case remains strict-wall FAIL without sleep subtraction",
            "No process at four historical PIDs now does not establish when or why those processes exited"]}
    with target.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if original_graph(directory) != before:
        raise RuntimeError("Original evidence changed after snapshot; preserve this ledger as failed capture for review")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coordinator-pids", type=int, nargs=2, required=True)
    args = parser.parse_args()
    value = capture(args.protocol, args.output, args.coordinator_pids)
    print(json.dumps({"captured": True, "native_results": value["original_native_result_count"],
        "interrupted_label": value["interrupted_case"]["spec"]["label"], "not_started": value["not_started_case_count"],
        "artifact_count": value["original_artifact_graph"]["artifact_count"], "ledger_sha256": sha(args.output)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
