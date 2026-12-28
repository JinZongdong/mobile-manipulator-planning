"""Independent strict-wall audit of preserved R5 results; never rewrite them.

Reads only registered rows already in a progress/summary snapshot and their
explicit files, not the whole live formal directory. Low-power events explain
host context but are never subtracted from recorded wall time or used to waive
the preregistered budget. This utility runs no robot task or power-state change.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "output/research/ub4_r5/paired_holdout/protocol.json"
EXPECTED_PROTOCOL_SHA256 = "3937449561f62a46c6fd6e50011e3fc83b1b86713006bd6bbf05046447a4a17d"
SOURCES = {
    "windows_wait_timeout": "https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject",
    "python_wait": "https://docs.python.org/3.14/library/subprocess.html#subprocess.Popen.wait",
    "python_perf_counter": "https://docs.python.org/3.14/library/time.html#time.perf_counter",
    "user_requested_sleep": "https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate",
}


def utc_now():
    return datetime.now(timezone.utc)


def iso(value):
    return value.astimezone(timezone.utc).isoformat()


def parse_time(value):
    if not isinstance(value, str):
        raise ValueError("Timestamp must explicitly include a timezone")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Timezone-naive timestamp is not acceptable")
    return parsed.astimezone(timezone.utc)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def relative(path):
    path = Path(path).resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError("Project evidence/output must be a specific path inside the project")
    return path.relative_to(ROOT).as_posix()


class Reader:
    def __init__(self):
        self.pins, self.errors = {}, []

    def read(self, path, *, optional=False):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        name = relative(path)
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            if not optional:
                self.errors.append({"path": name, "error": "missing"})
            return None
        self.pins[name] = hashlib.sha256(payload).hexdigest()
        try:
            value = json.loads(payload.decode("utf-8-sig"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(value, dict):
                raise ValueError("Expected an object")
            return value
        except (ValueError, UnicodeError) as exc:
            self.errors.append({"path": name, "error": str(exc)})
            return None


def case_wall_check(row, budget_s):
    wall = row.get("wall_s") if isinstance(row, dict) else None
    known = finite(wall) and wall >= 0 and finite(budget_s) and budget_s > 0
    within = known and wall <= budget_s
    native = row.get("passed") if isinstance(row, dict) else None
    return {"native_passed": native, "native_timed_out": row.get("timed_out") if isinstance(row, dict) else None,
        "recorded_wall_s": wall if finite(wall) else None, "wall_measurement_valid": known,
        "strict_unadjusted_wall_budget_s": budget_s if finite(budget_s) else None,
        "strict_wall_budget_pass": bool(within), "strict_wall_status": "PASS" if within else "FAIL" if known else "UNKNOWN",
        "over_budget_s": max(0., wall - budget_s) if known else None,
        "native_and_strict_wall_pass": native is True and bool(within),
        "native_pass_contradicts_strict_wall_budget": native is True and known and not within,
        "sleep_duration_subtracted": False, "sleep_events_can_waive_budget_failure": False}


def query_power_events(start, finish, *, runner=subprocess.run):
    executable = shutil.which("pwsh") or shutil.which("powershell")
    if executable is None:
        return {"status": "unknown", "reason": "PowerShell unavailable", "events": None}
    script = r"""$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
try {
 # Get-WinEvent's hashtable time values are interpreted in local time.
 # Convert the explicit UTC bounds to local before calling the cmdlet, while
 # keeping recorded event identity and all comparisons in explicit UTC.
 $runtimeStart=[DateTimeOffset]::Parse('__START__').LocalDateTime
 $runtimeEnd=[DateTimeOffset]::Parse('__FINISH__').LocalDateTime
 try { $runtimeEvents=@(Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='Microsoft-Windows-Kernel-Power';Id=506,507;StartTime=$runtimeStart;EndTime=$runtimeEnd} -ErrorAction Stop) }
 catch { if ($_.FullyQualifiedErrorId -like '*NoMatchingEventsFound*') {$runtimeEvents=@()} else {throw} }
 $runtimeRows=@($runtimeEvents | Sort-Object TimeCreated,RecordId | Select-Object -First 513 | ForEach-Object {
  [ordered]@{TimeCreatedUTC=$_.TimeCreated.ToUniversalTime().ToString('o');TimeCreatedLocal=$_.TimeCreated.ToString('o');Id=[int]$_.Id;ProviderName=$_.ProviderName;RecordId=[long]$_.RecordId;Message=$_.Message}
 })
 [ordered]@{status='known';events=$runtimeRows;query_count=$runtimeEvents.Count;truncated=($runtimeEvents.Count -gt 512)} | ConvertTo-Json -Depth 6 -Compress
} catch { [ordered]@{status='unknown';events=$null;reason=$_.Exception.Message;error_id=$_.FullyQualifiedErrorId} | ConvertTo-Json -Depth 4 -Compress }
""".replace("__START__", iso(start)).replace("__FINISH__", iso(finish))
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    command = [executable, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
    try:
        result = runner(command, capture_output=True, text=True, encoding="utf-8-sig", errors="replace", timeout=30)
        if result.returncode:
            raise RuntimeError(f"PowerShell exited {result.returncode}: {result.stderr}")
        value = json.loads(result.stdout)
        if not isinstance(value, dict) or value.get("status") not in {"known", "unknown"}:
            raise ValueError("Unknown event-query response")
        if value["status"] == "known":
            rows = value.get("events")
            if (not isinstance(rows, list) or value.get("truncated") is not False or
                type(value.get("query_count")) is not int or value["query_count"] != len(rows) or len(rows) > 512):
                raise ValueError("Incomplete event-query coverage")
            for row in rows:
                if (not isinstance(row, dict) or row.get("Id") not in (506, 507) or
                    row.get("ProviderName") != "Microsoft-Windows-Kernel-Power" or type(row.get("RecordId")) is not int or
                    not isinstance(row.get("Message"), str) or not start <= parse_time(row.get("TimeCreatedUTC")) <= finish):
                    raise ValueError("Malformed or out-of-window event")
        else:
            value["events"] = None
        return {**value, "query_window_utc": {"start": iso(start), "finish": iso(finish)}, "query_is_read_only": True,
            "Get_WinEvent_time_inputs": "explicit DateTimeOffset converted to LocalDateTime; captured events compared in UTC",
            "no_power_state_or_policy_change_requested": True, "query_executable": executable,
            "query_stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(), "query_stderr": result.stderr}
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"status": "unknown", "events": None, "reason": str(exc), "error_type": type(exc).__name__,
            "query_window_utc": {"start": iso(start), "finish": iso(finish)}, "query_is_read_only": True}


def events_during_case(power, started, wall_s):
    if power.get("status") != "known":
        return {"status": "unknown", "matching_event_count": None, "events": None,
            "sleep_is_not_a_budget_waiver": True}
    try:
        start = parse_time((started or {}).get("started_at"))
        if not finite(wall_s) or wall_s < 0:
            raise ValueError("Unknown case wall measurement")
        finish = start + timedelta(seconds=wall_s)
        rows = [event for event in power["events"] if start <= parse_time(event["TimeCreatedUTC"]) <= finish]
        return {"status": "known", "matching_event_count": len(rows), "events": rows,
            "approximate_case_window_utc": {"start": iso(start), "finish": iso(finish)},
            "window_precision_note": "started_at is persisted after Popen and the perf_counter start; this is contextual overlap, not exact suspension attribution",
            "low_power_events_overlap_recorded_case": bool(rows), "sleep_is_not_a_budget_waiver": True,
            "adjusted_runtime_not_computed": True}
    except (ValueError, KeyError, OverflowError) as exc:
        return {"status": "unknown", "matching_event_count": None, "events": None, "reason": str(exc),
            "sleep_is_not_a_budget_waiver": True}


def source_review(reader, protocol):
    source_path = ROOT / "validation_ub4_r3.py"
    payload = source_path.read_bytes()
    name = relative(source_path)
    reader.pins[name] = hashlib.sha256(payload).hexdigest()
    source = payload.decode("utf-8-sig")
    wait = inspect.getsource(subprocess.Popen._wait)
    subprocess_path = Path(subprocess.__file__)
    return {"frozen_process_engine": name, "frozen_engine_matches_protocol": reader.pins[name] == protocol.get("source_sha256", {}).get(name),
        "timer_started_before_Popen": source.index("started = time.perf_counter()", source.index("def run_case(")) < source.index("process = subprocess.Popen", source.index("def run_case(")),
        "frozen_wait_call": "process.wait(timeout=timeout_s)" in source,
        "elapsed_after_wait_uses_perf_counter": "elapsed = time.perf_counter() - started" in source,
        "no_post_wait_wall_budget_recheck_in_original_pass_expression": "wall_s" not in source.split('result["passed"] = ', 1)[1].split("save(result_path", 1)[0],
        "installed_python": sys.version, "installed_subprocess_module": str(subprocess_path),
        "installed_subprocess_module_sha256": hashlib.sha256(subprocess_path.read_bytes()).hexdigest(),
        "installed_windows_wait_uses_WaitForSingleObject": "_winapi.WaitForSingleObject" in wait,
        "perf_counter_clock": vars(time.get_clock_info("perf_counter")),
        "independent_review_conclusion": "The native wait timeout and unadjusted elapsed wall are not guaranteed to enforce the same budget across host low-power states; retained wall overrun remains FAIL regardless of native passed.",
        "primary_sources": SOURCES,
        "primary_source_interpretation": ["Microsoft documents Windows 8+ waits excluding low-power-state time from their timeout interval",
            "The installed Windows Python _wait directly invokes WaitForSingleObject; the frozen engine relies on its TimeoutExpired flag",
            "perf_counter is an elapsed-duration measurement; the recorded large value is retained without power-event subtraction",
            "A keep-awake request is not a guarantee against user-requested sleep"]}


def audit(protocol_path, *, power_query=query_power_events, finished_at=None):
    reader = Reader()
    protocol_path = Path(protocol_path).resolve()
    protocol = reader.read(protocol_path)
    if protocol is None:
        raise ValueError("Cannot audit a missing or malformed protocol")
    captured_at = finished_at or utc_now()
    progress_path, summary_path = protocol_path.parent / "progress.json", protocol_path.parent / "summary.json"
    summary = reader.read(summary_path, optional=True)
    progress = reader.read(progress_path, optional=True)
    rows = (summary or {}).get("cases", (progress or {}).get("rows", []))
    by_label = {row.get("spec", {}).get("label"): row for row in rows}
    power = power_query(parse_time(protocol["frozen_at"]), captured_at)
    cases = []
    for spec in protocol["cases"]:
        label = spec["label"]
        if not isinstance(label, str) or not label or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in label):
            raise ValueError("Unsafe case label")
        prefix = protocol_path.parent / "cases" / label
        started = reader.read(str(prefix) + ".started.json", optional=True)
        row = by_label.get(label)
        item = {"spec": spec, "status": "not_recorded_in_snapshot", "native_passed": None,
            "strict_wall_status": "UNKNOWN", "strict_wall_budget_pass": False,
            "started_evidence_present": started is not None}
        if row is not None:
            persisted = reader.read(str(prefix) + ".result.json")
            raw = reader.read(str(prefix) + ".json", optional=True)
            item.update(case_wall_check(row, protocol.get("timeout_s_per_case")))
            item.update({"status": "recorded", "result_path": relative(str(prefix) + ".result.json"),
                "snapshot_row_equals_persisted_result": row == persisted, "exact_registered_spec": row.get("spec") == spec,
                "raw_report_hash_bound": raw is not None and reader.pins.get(relative(str(prefix) + ".json")) == row.get("report_sha256"),
                "raw_elapsed_s": (raw or {}).get("summary", {}).get("elapsed_s"),
                "raw_task_planning_wall_time_s": (raw or {}).get("summary", {}).get("task_planning_wall_time_s"),
                "raw_successes": (raw or {}).get("summary", {}).get("successes"),
                "original_task_complete": row.get("task_complete"), "original_process_source_checks_not_rewritten": True,
                "host_power_context": events_during_case(power, started, row.get("wall_s"))})
        cases.append(item)
    recorded = [item for item in cases if item["status"] == "recorded"]
    complete = ((progress or {}).get("complete") is True and summary is not None and
        len(rows) == len(by_label) == len(protocol["cases"]) == len(recorded))
    checks = {"fixed_R5_protocol_bytes": reader.pins[relative(protocol_path)] == EXPECTED_PROTOCOL_SHA256,
        "all_registered_results_complete": complete,
        "all_recorded_rows_bound_to_registered_result_and_report": bool(recorded) and all(item["snapshot_row_equals_persisted_result"] and item["exact_registered_spec"] and item["raw_report_hash_bound"] for item in recorded),
        "all_recorded_wall_measurements_valid": bool(recorded) and all(item["wall_measurement_valid"] for item in recorded),
        "all_recorded_unadjusted_wall_budgets_pass": bool(recorded) and all(item["strict_wall_budget_pass"] for item in recorded)}
    groups = {}
    for implementation, label in (("r2", "R4"), ("r3", "R5")):
        values = [item for item in cases if item["spec"]["implementation"] == implementation]
        present = [item for item in values if item["status"] == "recorded"]
        groups[label] = {"expected_cases": len(values), "recorded_cases": len(present), "native_passed_cases": sum(item["native_passed"] is True for item in present),
            "strict_wall_passed_cases": sum(item["strict_wall_budget_pass"] is True for item in present),
            "native_and_strict_wall_passed_cases": sum(item["native_and_strict_wall_pass"] is True for item in present),
            "over_budget_labels": [item["spec"]["label"] for item in present if item["strict_wall_status"] == "FAIL"],
            "unknown_wall_labels": [item["spec"]["label"] for item in values if item["strict_wall_status"] == "UNKNOWN"]}
    review = source_review(reader, protocol)
    checks["frozen_process_engine_identity_preserved"] = review["frozen_engine_matches_protocol"]
    return {"schema_version": 1, "captured_at_utc": iso(captured_at), "role": "independent_unadjusted_wall_budget_audit_not_requalification",
        "audit_tool": relative(__file__), "audit_tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol": relative(protocol_path), "protocol_sha256": reader.pins[relative(protocol_path)],
        "partial_snapshot": not complete, "registered_case_count": len(protocol["cases"]), "recorded_case_count": len(recorded),
        "checks": checks, "passed": all(checks.values()), "strict_wall_gate_observed_failure": any(item["strict_wall_status"] == "FAIL" for item in recorded),
        "original_summary_passed": (summary or {}).get("passed"), "original_summary_and_rows_unchanged": True,
        "groups": groups, "cases": cases, "system_power_events": power, "wait_and_clock_review": review,
        "input_sha256_at_read": dict(sorted(reader.pins.items())), "read_errors": reader.errors,
        "acceptance_policy": "Compare each recorded wall_s directly to the original protocol timeout; no sleep subtraction, no adjusted reclassification, no replaced seed",
        "interpretation": "A partial audit is never a completed 24-case pass. Host low-power overlap is contextual evidence, not proof of exclusive causation or a safety failure.",
        "no_simulation_or_power_policy_mutation": True, "live_formal_directory_graph_hashed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    relative(target)
    if target.exists():
        raise FileExistsError("Preserve every earlier partial/final timing audit")
    data = audit(args.protocol)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: data[key] for key in ("passed", "partial_snapshot", "recorded_case_count", "strict_wall_gate_observed_failure", "groups")}, ensure_ascii=True))
    if not data["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
