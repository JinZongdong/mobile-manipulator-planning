"""Pure mock contracts for the independent wall-budget audit; no robot runs."""
from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import audit_runtime_budget_r5 as audit


def run():
    checks = {}
    over = audit.case_wall_check({"passed": True, "timed_out": False, "wall_s": 2131.1537177}, 1800)
    checks["native_passed_over_wall_budget_stays_FAIL"] = (over["native_passed"] is True and over["native_timed_out"] is False and
        over["strict_wall_status"] == "FAIL" and over["strict_wall_budget_pass"] is False and over["native_and_strict_wall_pass"] is False)
    checks["no_sleep_adjusted_runtime_or_waiver"] = over["sleep_duration_subtracted"] is False and over["sleep_events_can_waive_budget_failure"] is False
    checks["exact_boundary_is_accepted_without_relaxation"] = audit.case_wall_check({"passed": True, "wall_s": 1800}, 1800)["strict_wall_budget_pass"]
    checks["any_boundary_overrun_is_not_rounded_down"] = not audit.case_wall_check({"passed": True, "wall_s": 1800.0000001}, 1800)["strict_wall_budget_pass"]
    checks["native_failure_not_rewritten_by_fast_wall"] = not audit.case_wall_check({"passed": False, "wall_s": 1}, 1800)["native_and_strict_wall_pass"]
    for label, value in (("missing", None), ("NaN", float("nan")), ("inf", float("inf")), ("negative", -1), ("bool", True), ("string", "1")):
        row = audit.case_wall_check({"passed": True, "wall_s": value}, 1800)
        checks[label + "_wall_is_unknown_not_zero_or_pass"] = row["strict_wall_status"] == "UNKNOWN" and not row["strict_wall_budget_pass"]
    start, finish = datetime(2026, 10, 24, 7, 40, tzinfo=timezone.utc), datetime(2026, 10, 24, 9, tzinfo=timezone.utc)
    events = [{"TimeCreatedUTC": "2026-10-24T07:53:52+00:00", "TimeCreatedLocal": "2026-10-24T15:53:52+08:00", "Id": 506,
        "ProviderName": "Microsoft-Windows-Kernel-Power", "RecordId": 100, "Message": "SYNTHETIC enter"},
        {"TimeCreatedUTC": "2026-10-24T07:59:47+00:00", "TimeCreatedLocal": "2026-10-24T15:59:47+08:00", "Id": 507,
        "ProviderName": "Microsoft-Windows-Kernel-Power", "RecordId": 101, "Message": "SYNTHETIC exit"}]
    def response(value, **kwargs):
        return SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr="", **kwargs)
    known = {"status": "known", "events": events, "query_count": 2, "truncated": False}
    with patch.object(audit.shutil, "which", return_value="SYNTHETIC_NOT_EXECUTED_POWERSHELL"):
        captured_scripts = []
        def event_runner(command, **kwargs):
            captured_scripts.append(base64.b64decode(command[-1]).decode("utf-16-le"))
            return response(known)
        captured = audit.query_power_events(start, finish, runner=event_runner)
        checks["filtered_power_records_retain_UTC_local_ID_recordid_and_message"] = captured["status"] == "known" and captured["events"] == events
        checks["event_cmdlet_receives_local_time_bounds_from_explicit_UTC_inputs"] = all(
            phrase in captured_scripts[0] for phrase in ("Parse('2026-10-24T07:40:00+00:00').LocalDateTime", "Parse('2026-10-24T09:00:00+00:00').LocalDateTime"))
        unknown = audit.query_power_events(start, finish, runner=lambda *a, **kw: response({"status": "unknown", "reason": "Access denied", "events": []}))
        checks["denied_read_remains_unknown_not_zero_events"] = unknown["status"] == "unknown" and unknown["events"] is None
        failed = audit.query_power_events(start, finish, runner=lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="SYNTHETIC denied"))
        checks["nonzero_query_exit_remains_unknown"] = failed["status"] == "unknown" and failed["events"] is None
        truncated = deepcopy(known)
        truncated["truncated"] = True
        checks["truncated_power_capture_not_claimed_complete"] = audit.query_power_events(start, finish, runner=lambda *a, **kw: response(truncated))["status"] == "unknown"
        dropped = deepcopy(known)
        dropped["events"] = events[:1]
        checks["dropped_event_count_rejected"] = audit.query_power_events(start, finish, runner=lambda *a, **kw: response(dropped))["status"] == "unknown"
        invalid = deepcopy(known)
        invalid["events"][0]["TimeCreatedUTC"] = "2026-10-24T07:53:52"
        checks["timezone_naive_event_not_silently_assumed_local"] = audit.query_power_events(start, finish, runner=lambda *a, **kw: response(invalid))["status"] == "unknown"
    context = audit.events_during_case(captured, {"started_at": "2026-10-24T15:50:53+08:00"}, 2131.1537177)
    checks["correct_local_to_UTC_event_overlap"] = context["matching_event_count"] == 2 and context["low_power_events_overlap_recorded_case"] is True
    checks["overlap_does_not_generate_adjusted_runtime"] = context["adjusted_runtime_not_computed"] is True and audit.case_wall_check({"passed": True, "wall_s": 2131.1537177}, 1800)["strict_wall_status"] == "FAIL"
    checks["unknown_power_context_not_treated_as_no_sleep"] = audit.events_during_case(unknown, {}, 1)["matching_event_count"] is None

    specs = [{"label": "SYNTHETIC_" + method, "implementation": method, "seed": 71011, "mode": "truth_assisted", "single": False} for method in ("r2", "r3")]
    base = audit.ROOT / "SYNTHETIC_RUNTIME_FIXTURE"
    protocol_path = base / "protocol.json"
    protocol = {"frozen_at": "2026-10-24T15:40:00+08:00", "timeout_s_per_case": 1800, "cases": specs}
    raw = {"summary": {"successes": 3, "trials": 3, "elapsed_s": 2129.43955, "task_planning_wall_time_s": 167.71918}}
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    rows = [{"spec": spec, "passed": True, "timed_out": False, "wall_s": 2131.1537177 if spec["implementation"] == "r3" else 100,
        "task_complete": True, "report_sha256": digest(raw)} for spec in specs]
    documents = {str(protocol_path): protocol, str(base / "progress.json"): {"complete": True, "rows": rows},
        str(base / "summary.json"): {"passed": True, "cases": rows}}
    for row in rows:
        prefix = base / "cases" / row["spec"]["label"]
        documents[str(prefix) + ".result.json"] = row
        documents[str(prefix) + ".json"] = raw
        documents[str(prefix) + ".started.json"] = {"started_at": "2026-10-24T15:50:53+08:00"}
    class MockReader:
        def __init__(self): self.pins, self.errors = {}, []
        def read(self, path, **kwargs):
            value = documents.get(str(path))
            if value is not None: self.pins[audit.relative(path)] = digest(value)
            return deepcopy(value)
    before = deepcopy(documents)
    with patch.object(audit, "Reader", MockReader), patch.object(audit, "source_review", return_value={"frozen_engine_matches_protocol": True}), \
         patch.object(audit, "EXPECTED_PROTOCOL_SHA256", digest(protocol)):
        completed = audit.audit(protocol_path, power_query=lambda *args: captured, finished_at=finish)
        checks["complete_native_passed_summary_kept_but_strict_wall_audit_fails"] = (completed["partial_snapshot"] is False and
            completed["original_summary_passed"] is True and completed["passed"] is False and
            completed["groups"]["R5"]["native_passed_cases"] == 1 and completed["groups"]["R5"]["strict_wall_passed_cases"] == 0)
        checks["audit_does_not_rewrite_original_rows_or_summary"] = documents == before
        documents.pop(str(base / "summary.json"))
        documents[str(base / "progress.json")] = {"complete": False, "rows": rows[:1]}
        partial = audit.audit(protocol_path, power_query=lambda *args: captured, finished_at=finish)
        checks["partial_success_not_mislabelled_full_protocol_pass"] = (partial["partial_snapshot"] is True and partial["passed"] is False and
            partial["recorded_case_count"] == 1 and partial["registered_case_count"] == 2 and partial["groups"]["R5"]["unknown_wall_labels"] == ["SYNTHETIC_r3"])
    return {"scope": "pure mock wall-budget and power-event contracts; no robot, new seed, power change or formal evidence edit",
        "passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    audit.relative(target)
    if target.exists(): raise FileExistsError("Preserve previous component evidence")
    data = run()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": data["passed"], "check_count": len(data["checks"]), "failed": [key for key, value in data["checks"].items() if value is not True]}, ensure_ascii=True))
    if not data["passed"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
