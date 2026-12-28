"""Generated-file and mock contracts for typed interruption capture; no robot."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import capture_interruption_r5 as capture


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf-8")


def build(base):
    directory = base / "formal"
    cases = directory / "cases"
    cases.mkdir(parents=True)
    script = base / "capture_interruption_r5.py"
    shutil.copyfile(capture.__file__, script)
    (base / "controlfixture.py").write_text("# generated mock input, not robot code\n", encoding="utf-8")
    sources = {"controlfixture.py": capture.sha(base / "controlfixture.py")}
    specs = [{"label": "SYNTHETIC_" + str(index), "implementation": "r3" if index % 2 else "r2",
        "seed": 100 + index, "mode": "truth_assisted", "single": False,
        "hash_seed": 0, "query_delay_ms": 0.} for index in range(24)]
    protocol = {"cases": specs, "source_sha256": sources, "timeout_s_per_case": 1800}
    protocol_path = directory / "protocol.json"
    save(protocol_path, protocol)
    digest = capture.sha(protocol_path)
    rows = []
    for index, spec in enumerate(specs[:12]):
        stem = cases / spec["label"]
        started = {"spec": spec, "protocol_sha256": digest, "source_sha256": sources,
            "run_token": "SYNTHETIC_TOKEN_" + str(index), "launcher_pid": 20000 + index,
            "started_at": "2026-10-24T17:14:12+08:00"}
        handshake = {"run_token": started["run_token"], "worker_pid": 10000 + index,
            "worker_parent_pid": started["launcher_pid"], "binding": {"protocol_sha256": digest}}
        save(Path(str(stem) + ".started.json"), started)
        save(Path(str(stem) + ".handshake.json"), handshake)
        log = Path(str(stem) + ".log")
        log.write_text("SYNTHETIC ONLY\n", encoding="utf-8")
        if index == 11:
            break
        raw = {"r3_validation_identity": {"run_token": started["run_token"],
            "worker_pid": handshake["worker_pid"], "handshake_sha256": capture.sha(Path(str(stem) + ".handshake.json"))}}
        save(Path(str(stem) + ".json"), raw)
        row = {"spec": spec, "protocol_sha256": digest, "run_token": started["run_token"],
            "passed": True, "timed_out": False, "wall_s": 2131.1537177 if index == 2 else 100.,
            "report_sha256": capture.sha(Path(str(stem) + ".json")), "log_sha256": capture.sha(log),
            "handshake_sha256": capture.sha(Path(str(stem) + ".handshake.json"))}
        save(Path(str(stem) + ".result.json"), row)
        rows.append(row)
    save(directory / "progress.json", {"complete": False, "rows": rows})
    return protocol_path, digest, script, specs


def run():
    checks = {}
    temp_parent = capture.ROOT / "output/research/ub4_r5/components"
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="interruption_capture_contract_", dir=temp_parent) as temporary:
        root = Path(temporary).resolve()
        if not root.is_relative_to(temp_parent.resolve()) or not root.name.startswith("interruption_capture_contract_"):
            raise RuntimeError("Generated fixture cleanup target must be inside its dedicated workspace parent")
        counter = 0
        def attempt(mutate=None, observation=None):
            nonlocal counter
            counter += 1
            base = root / ("case_" + str(counter)); base.mkdir()
            protocol_path, digest, script, specs = build(base)
            if mutate:
                mutate(base, protocol_path, specs)
            observed = observation if observation is not None else {"status": "known", "query_succeeded": True,
                "observed_count": 0, "processes": [], "queried_pids": [20011, 10011, 30001, 30002]}
            with patch.object(capture, "ROOT", base), patch.object(capture, "EXPECTED_PROTOCOL_SHA", digest), patch.object(capture, "__file__", str(script)):
                before = capture.original_graph(protocol_path.parent)
                target = base / "recovery/ledger.json"
                value = capture.capture(protocol_path, target, [30001, 30002], process_query=lambda pids: deepcopy(observed))
                after = capture.original_graph(protocol_path.parent)
            return value, before, after, target
        value, before, after, target = attempt()
        checks["original_formal_bytes_and_artifact_members_never_modified"] = before == after == value["original_artifact_graph"]
        checks["all24_registered_statuses_present_in_original_order"] = len(value["case_statuses"]) == 24 and [item["spec"] for item in value["case_statuses"]] == [*map(lambda c: c["spec"], value["completed_cases"]), value["interrupted_case"]["spec"], *value["not_started_cases"]]
        checks["native11_interrupted1_unstarted12_are_distinct_types"] = [item["status"] for item in value["case_statuses"]] == ["completed_native"] * 11 + ["interrupted_without_final_native_result"] + ["not_started"] * 12
        checks["all_completed_byte_and_startup_bindings_hold"] = all(case["all_byte_and_identity_bindings_passed"] for case in value["completed_cases"])
        checks["unknown_native_outcomes_are_null_not_fabricated_failure_rows"] = all(item is None for item in value["case_statuses"][11]["native_unknowns"].values()) and value["interrupted_case"]["is_native_result"] is False
        checks["current_source_observation_does_not_replace_worker_source_after"] = value["current_frozen_identity"]["not_original_worker_source_after"] is True and value["interrupted_case"]["native_source_after"] is None
        checks["native_wall_overrun_is_retained_as_strict_FAIL"] = len(value["original_strict_wall_failures"]) == 1 and value["original_strict_wall_failures"][0]["native_passed"] is True and value["original_strict_wall_failures"][0]["strict_unadjusted_wall_status"] == "FAIL"
        snapshot = target.parent / "original_progress_snapshot_v1.json"
        checks["copied_progress_is_exact_original_bytes"] = snapshot.read_bytes() == (target.parent.parent / "formal/progress.json").read_bytes()
        checks["ledger_readback_equals_captured_value"] = capture.read(target) == value
        checks["incomplete_original_is_never_promoted_by_capture"] = value["original_progress_complete"] is False and value["qualification_or_promotion_claimed"] is False

        def expect_failure(label, mutate=None, observation=None):
            try:
                attempt(mutate, observation)
            except (ValueError, RuntimeError, FileNotFoundError, FileExistsError):
                checks[label] = True
            else:
                checks[label] = False
        def change_progress(base, transform):
            path = base / "formal/progress.json"; data = capture.read(path); transform(data); save(path, data)
        expect_failure("wrong_original_prefix_order_rejected", lambda b,p,s: change_progress(b, lambda d: d["rows"].reverse()))
        expect_failure("completed_original_cannot_be_relabelled_interrupted", lambda b,p,s: change_progress(b, lambda d: d.update(complete=True)))
        expect_failure("missing_completed_native_report_rejected", lambda b,p,s: (b / "formal/cases/SYNTHETIC_0.json").unlink())
        expect_failure("modified_original_native_report_rejected", lambda b,p,s: save(b / "formal/cases/SYNTHETIC_0.json", {"changed": True}))
        expect_failure("unexpected_final_native_result_on_interrupted_case_rejected", lambda b,p,s: save(b / "formal/cases/SYNTHETIC_11.result.json", {}))
        expect_failure("new_artifact_on_presumed_unstarted_case_rejected", lambda b,p,s: save(b / "formal/cases/SYNTHETIC_12.started.json", {}))
        expect_failure("current_source_drift_rejected", lambda b,p,s: (b / "controlfixture.py").write_text("# drift", encoding="utf-8"))
        expect_failure("access_denied_process_query_stays_unknown_and_blocks_capture", observation={"status": "unknown", "query_succeeded": False, "reason": "SYNTHETIC denied"})
        expect_failure("historical_PID_now_alive_blocks_capture_instead_of_killing_it", observation={"status": "known", "query_succeeded": True, "observed_count": 1, "processes": [{"ProcessId": 10011}]})
        for label, pids in (("empty", []), ("duplicate", [1, 1]), ("nonpositive", [0]), ("bool", [True])):
            try: capture.observe_pids(pids, execute=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must not query")))
            except ValueError: checks[label + "_PID_scope_rejected_before_query"] = True
            else: checks[label + "_PID_scope_rejected_before_query"] = False
        with patch.object(capture.shutil, "which", return_value="SYNTHETIC_POWERSHELL_NOT_EXECUTED"):
            def response(data): return SimpleNamespace(returncode=0, stdout=json.dumps(data))
            unknown = capture.observe_pids([1], execute=lambda *a, **kw: response({"status": "unknown", "query_succeeded": False, "reason": "Denied"}))
            checks["query_error_never_becomes_an_empty_success"] = unknown["status"] == "unknown" and unknown["query_succeeded"] is False
            outside = capture.observe_pids([1], execute=lambda *a, **kw: response({"status": "known", "query_succeeded": True, "observed_count": 1, "processes": [{"ProcessId": 2}]}))
            checks["out_of_scope_process_response_rejected"] = outside["status"] == "unknown"
    return {"schema_version": 1, "passed": all(checks.values()), "checks": checks,
        "scope": "Generated fixture files and mocked process queries only; no robot, real process query or original evidence mutation",
        "capture_source_sha256": capture.sha(capture.__file__), "test_source_sha256": capture.sha(__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve(); capture.relative(target)
    if target.exists(): raise FileExistsError("Preserve earlier contract evidence")
    value = run(); target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    print(json.dumps({"passed": value["passed"], "checks": len(value["checks"]), "failed": [name for name, passed in value["checks"].items() if not passed]}))
    if not value["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
