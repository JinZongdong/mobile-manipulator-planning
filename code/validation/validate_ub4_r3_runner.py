"""Synthetic contracts of the R3 validation tool; no physics or new seeds."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import validation_ub4_r3 as validation


def truth_report():
    return {"seed": 71011, "summary": {"successes": 3, "trials": 3,
        "persistent_contact_loss_event_count": 0, "payload_drop_event_count": 0,
        "max_predicted_safety_utilization": .7, "invalid_control_observation_count": 0,
        "task_planning_wall_time_s": 2., "simulated_task_s": 10.},
        "planning": {"execution_feedback": {"numerical_abort_count": 0},
                     "speed_contract": {"fault_count": 0}},
        "ub4_r2_manipulation_safety": {"numerical_abort_latched": False},
        "perception_mode": "ground_truth", "transport": "probe_lift_verified_then_assisted_constraint",
        "trials": [{"success": True, "target_color": color} for color in ("red", "blue", "yellow")],
        "payload_feedback": {"active_abort": False}}


def run(output):
    checks = {}
    base = truth_report()
    checks["valid_truth_case"] = all(validation.report_checks(base, "truth_assisted").values())
    bad = deepcopy(base)
    bad["summary"]["successes"] = 2
    checks["incomplete_task_rejected"] = not all(validation.report_checks(bad, "truth_assisted").values())
    bad = deepcopy(base)
    bad["planning"]["speed_contract"]["fault_count"] = 1
    checks["speed_fault_rejected"] = not all(validation.report_checks(bad, "truth_assisted").values())
    fresh = {"color": "red", "valid": True, "source": "fixed_rgb", "timestamp_s": 10.,
             "measurement_timestamp_s": 10., "request_timestamp_s": 10., "confidence": 1.,
             "xy_m": [.1, .2], "is_cached_estimate": False, "is_current_RGB_measurement": True}
    cached = {**fresh, "source": "fixed_rgb_cached_estimate_after_active_reobserve",
              "request_timestamp_s": 11., "confidence": .8, "is_cached_estimate": True,
              "is_current_RGB_measurement": False, "original_measurement_age_s": 1.}
    recovery = {"unresolved_observation_count": 0, "truth_used_for_RGB_correction": False,
                "cached_timestamp_policy": "original_measurement_time_not_request_time"}
    observation = {"records": [fresh, cached]}
    checks["valid_cached_estimate_has_original_timestamp"] = all(validation.rgb_cache_checks(observation, recovery).values())
    for name, update in (
        ("expired_cache", {"request_timestamp_s": 31., "original_measurement_age_s": 21.}),
        ("negative_age", {"request_timestamp_s": 9., "original_measurement_age_s": -1.}),
        ("nonfinite_age", {"original_measurement_age_s": float("nan")}),
        ("timestamp_reset", {"timestamp_s": 11.}),
        ("no_original_measurement", {"timestamp_s": 9., "measurement_timestamp_s": 9., "original_measurement_age_s": 2.}),
        ("confidence_increased", {"confidence": 1.1}),
        ("cache_disguised_as_current", {"is_cached_estimate": False, "is_current_RGB_measurement": True}),
    ):
        bad_observation = deepcopy(observation)
        bad_observation["records"][1].update(update)
        checks[name + "_rejected"] = not all(validation.rgb_cache_checks(bad_observation, recovery).values())
    for name, update in (("fresh_old_measurement", {"request_timestamp_s": 11.}),
                         ("fresh_confidence_above_one", {"confidence": 1.1})):
        bad_observation = deepcopy(observation)
        bad_observation["records"][0].update(update)
        checks[name + "_rejected"] = not all(validation.rgb_cache_checks(bad_observation, recovery).values())
    rgb = deepcopy(base)
    rgb.update({"perception_mode": "rgb_closed_loop", "transport": "contact_friction_only_after_probe_lift",
                "ub4_r3_rgb_recovery": recovery,
                "control_observation": {"truth_xy_used_in_rgb_control": False,
                    "records": [{**fresh, "color": color} for color in ("red", "blue", "yellow")] +
                               [{"color": "red", "valid": False}]}})
    rgb["summary"]["invalid_control_observation_count"] = 1
    checks["RGB_rejected_observation_followed_by_valid_observation_allowed"] = all(
        validation.report_checks(rgb, "rgb_physical", implementation="r3").values())
    bad = deepcopy(rgb)
    bad["control_observation"]["truth_xy_used_in_rgb_control"] = True
    checks["RGB_truth_correction_rejected"] = not all(validation.report_checks(bad, "rgb_physical", implementation="r3").values())
    bad = deepcopy(rgb)
    bad["ub4_r3_rgb_recovery"]["unresolved_observation_count"] = 1
    checks["unresolved_observation_rejected"] = not all(validation.report_checks(bad, "rgb_physical", implementation="r3").values())
    bad = deepcopy(rgb)
    bad["transport"] = "probe_lift_verified_then_assisted_constraint"
    checks["assistance_in_physical_mode_rejected"] = not all(validation.report_checks(bad, "rgb_physical", implementation="r3").values())
    a = {"summary": {"simulated_task_s": 5., "elapsed_s": 10.}, "dynamics": {"layout_cache_status": "generated"},
         "ub4_r2_task_search": {"sessions": [{"selected_action": {"x": 1.}, "work": {"queries": 3}}]}}
    b = deepcopy(a)
    b["summary"]["elapsed_s"] = 20.
    b["dynamics"]["layout_cache_status"] = "restored"
    b["ub4_r2_task_search"]["sessions"][0]["r3_performance"] = {"hits": 5}
    b["ub4_r3_rgb_recovery"] = {"events": []}
    checks["paired_comparison_omits_only_added_telemetry_and_cache_loading_status"] = (
        validation.decision_physics_payload(a) == validation.decision_physics_payload(b))
    b["summary"]["simulated_task_s"] = 6.
    checks["paired_comparison_preserves_physical_time"] = validation.decision_physics_payload(a) != validation.decision_physics_payload(b)
    b["summary"]["simulated_task_s"] = 5.
    b["ub4_r2_task_search"]["sessions"][0]["selected_action"]["x"] = 2.
    checks["paired_comparison_preserves_selected_action"] = validation.decision_physics_payload(a) != validation.decision_physics_payload(b)
    snapshot = validation.source_snapshot("r3")
    checks["dynamic_components_in_source_closure"] = all(name in snapshot for name in (
        "validate_ub4_r3_rgb.py", "validate_ub4_r3_search.py", "validate_ub4_r3_integration.py", Path(__file__).name))
    checks["R2_protocol_and_bundle_in_source_identity"] = all(name in snapshot for name in (
        validation.R2_PROTOCOL.relative_to(validation.ROOT).as_posix(),
        validation.read_json(validation.R2_PROTOCOL)["source_bundle"]))
    checks["postprocessing_publisher_not_frozen_as_execution_source"] = "package_ub4_r3.py" not in snapshot
    try:
        validation.project_path(validation.ROOT.parent)
        checks["outside_project_output_rejected"] = False
    except ValueError:
        checks["outside_project_output_rejected"] = True

    # Exercise streaming, overwrite refusal, timeout and protocol replay using
    # an explicit fake worker; no simulator or actual layout generator runs.
    fixture = validation.project_path(output).parent / f"runner_fixture_{uuid.uuid4().hex[:10]}"
    fixture.mkdir(parents=True, exist_ok=False)
    cache = {"present": True, "sha256": "synthetic-layout", "cache_identity_valid": True,
             "relative_path": "synthetic-not-a-physical-cache", "block_xy_m": {}}
    originals = (validation.source_snapshot, validation.layout_input, validation.verify,
                 validation.subprocess.Popen, validation.terminate_owned_worker)
    call_count = [0]
    timed_out = [False]
    return_code = [0]
    mutate_source_on_wait = [False]
    source_changed = [False]
    cleanup_confirmed = [True]
    class FakeProcess:
        pid = 12345
        def __init__(self, command, **kwargs):
            call_count[0] += 1
            self.handle = kwargs["stdout"]
            self.handle.write("SYNTHETIC_WORKER_FIXTURE_NOT_A_SIMULATION\n")
            self.handle.flush()
            def arg(name):
                return command[command.index(name) + 1]
            binding = {"role": arg("--role"), "implementation": arg("--implementation"),
                "seed": int(arg("--seed")), "mode": arg("--mode"), "single": "--single" in command,
                "label": arg("--label"), "hash_seed": int(arg("--hash-seed")),
                "query_delay_ms": float(arg("--query-delay-ms")),
                "protocol_sha256": arg("--protocol-sha256") if "--protocol-sha256" in command else None}
            handshake = {"schema_version": 1, "run_token": arg("--run-token"),
                "worker_pid": self.pid, "worker_parent_pid": 54321,
                "python_executable": sys.executable, "python_prefix": sys.prefix,
                "validation_runner_sha256": validation.sha(validation.__file__), "binding": binding}
            validation.save(Path(arg("--handshake")), handshake)
            payload = truth_report()
            payload["r3_validation_identity"] = {**binding,
                "worker_pid": self.pid, "worker_parent_pid": 54321,
                "run_token": arg("--run-token"), "handshake_sha256": validation.sha(arg("--handshake")),
                "python_executable": sys.executable, "python_prefix": sys.prefix,
                "initial_layout_cache": cache}
            validation.save(Path(arg("--report")), payload)
        def wait(self, timeout=None):
            checks["log_visible_before_child_exit"] = Path(self.handle.name).read_text(encoding="utf-8").startswith("SYNTHETIC")
            if timed_out[0] and timeout is not None:
                raise subprocess.TimeoutExpired("synthetic", timeout)
            if mutate_source_on_wait[0]:
                source_changed[0] = True
            return return_code[0]
        def kill(self):
            checks["timeout_child_killed"] = True
    try:
        validation.source_snapshot = lambda implementation="r3": {"synthetic": "changed" if source_changed[0] else "identity"}
        validation.layout_input = lambda seed: deepcopy(cache)
        validation.verify = lambda path: {"passed": True, "protocol_sha256": "synthetic-protocol"}
        validation.subprocess.Popen = FakeProcess
        def fake_terminate(process):
            process.kill()
            process.wait()
            return {"method": "synthetic_fake_process_only", "tree_termination_confirmed": cleanup_confirmed[0]}
        validation.terminate_owned_worker = fake_terminate
        spec = {"implementation": "r3", "seed": 71011, "mode": "truth_assisted", "label": "fixture"}
        first = validation.run_case(spec, fixture / "single", role="synthetic_component_fixture")
        checks["fresh_worker_case_identity_pass"] = first["passed"] and first["worker_pid"] == 12345
        try:
            validation.run_case(spec, fixture / "single", role="synthetic_component_fixture")
            checks["existing_result_never_reused_or_overwritten"] = False
        except FileExistsError:
            checks["existing_result_never_reused_or_overwritten"] = True
        timed_out[0] = True
        failed = validation.run_case({**spec, "label": "timeout"}, fixture / "single", role="synthetic_component_fixture", timeout_s=1)
        checks["timeout_preserved_as_failure"] = failed["timed_out"] and failed["returncode"] == -999 and not failed["passed"]
        timed_out[0] = False
        return_code[0] = 3
        nonzero = validation.run_case({**spec, "label": "nonzero"}, fixture / "single", role="synthetic_component_fixture")
        return_code[0] = 0
        mutate_source_on_wait[0] = True
        changed = validation.run_case({**spec, "label": "source_changed"}, fixture / "single", role="synthetic_component_fixture")
        mutate_source_on_wait[0] = False
        source_changed[0] = False
        for name, candidate_result in (("nonzero_exit", nonzero), ("timeout", failed), ("source_drift", changed)):
            baseline = deepcopy(first)
            baseline["spec"]["implementation"] = "r2"
            judged = validation.aggregate({"cases": [1, 2], "role": "synthetic"},
                                          [baseline, candidate_result], {"passed": True})
            checks["aggregate_rejects_complete_safe_report_with_" + name] = (
                candidate_result["task_complete"] and candidate_result["safety_checks_passed"] and
                not candidate_result["passed"] and not judged["checks"]["all_R3_qualification_pass"] and
                not judged["passed"] and judged["R3_complete_layouts"] == 1)
        baseline = deepcopy(first)
        baseline["spec"]["implementation"] = "r2"
        baseline["passed"] = False
        baseline["returncode"] = 3
        independent = validation.aggregate({"cases": [1, 2], "role": "synthetic"},
                                           [baseline, first], {"passed": True})
        checks["baseline_process_failure_retained_without_rejecting_valid_candidate"] = (
            independent["passed"] and independent["R2_complete_layouts"] == 1 and
            independent["R2_qualification_pass_layouts"] == 0 and independent["R3_qualification_pass_layouts"] == 1)
        # Parsing and 3/3 completion do not qualify a report whose later
        # semantic processing fails. Keep task facts, fail closed on audit.
        baseline["passed"] = True
        baseline["returncode"] = 0
        for function_name in ("semantic_payload", "decision_physics_payload"):
            original_digest = getattr(validation, function_name)
            def reject_digest(payload):
                raise ValueError("synthetic late report digest error")
            try:
                setattr(validation, function_name, reject_digest)
                late = validation.run_case({**spec, "label": "late_" + function_name},
                    fixture / "single", role="synthetic_component_fixture")
            finally:
                setattr(validation, function_name, original_digest)
            judged = validation.aggregate({"cases": [1, 2], "role": "synthetic"},
                [baseline, late], {"passed": True})
            checks["late_" + function_name + "_error_preserves_completion_but_rejects_qualification"] = (
                late["returncode"] == 0 and late["task_complete"] and
                late["summary"]["successes"] == 3 and late["source_unchanged"] and
                late["checks"]["worker_report_identity"] and
                late["invalid_report_error"] == "synthetic late report digest error" and
                not late["report_processing_valid"] and not late["checks"]["report_processing_valid"] and
                not late["safety_checks_passed"] and not late["passed"] and
                judged["R3_complete_layouts"] == 1 and
                not judged["checks"]["all_R3_qualification_pass"] and not judged["passed"])
        restored = validation.run_case({**spec, "label": "after_late_report_errors"},
            fixture / "single", role="synthetic_component_fixture")
        checks["restored_report_processing_qualifies_normal_case"] = (
            restored["passed"] and restored["safety_checks_passed"] and restored["task_complete"] and
            restored["report_processing_valid"] and restored["checks"]["report_processing_valid"])
        protocol = {"role": "synthetic_component_fixture_not_a_holdout", "timeout_s_per_case": 1,
            "cases": [{**spec, "implementation": method, "label": method} for method in ("r2", "r3")]}
        protocol_path = fixture / "reference" / "protocol.json"
        validation.save(protocol_path, protocol)
        reference = validation.holdout(SimpleNamespace(protocol=protocol_path, command="holdout", resume=False))
        count_before_replay = call_count[0]
        replay_path = fixture / "replay"
        replay = validation.holdout(SimpleNamespace(protocol=protocol_path, command="replay", output_root=replay_path, resume=False))
        summary = validation.read_json(replay_path / "summary.json")
        checks["replay_actually_reexecutes_all_cases"] = call_count[0] - count_before_replay == 2 and replay["passed"]
        checks["replay_is_not_labeled_fresh_test"] = summary["role"] == "registered_protocol_replay_not_fresh_test"
        checks["replay_reference_protocol_identity_saved"] = summary["reference_protocol_sha256"] == "synthetic-protocol"
        checks["original_evaluation_results_preserved"] = validation.read_json(Path(reference["summary"]))["role"] == protocol["role"]
        rows = summary["cases"]
        rows[1]["passed"] = False
        rows[1]["safety_checks_passed"] = False
        separated = validation.aggregate(protocol, rows, {"passed": True})
        checks["task_completion_separate_from_safety_qualification"] = (
            separated["R3_complete_layouts"] == 1 and separated["R3_qualification_pass_layouts"] == 0 and not separated["passed"])
        rows[1]["initial_layout_cache"]["sha256"] = "different"
        mismatch = validation.aggregate(protocol, rows, {"passed": True})
        checks["paired_initial_cache_mismatch_rejected"] = not mismatch["checks"]["every_pair_same_initial_layout_cache"]
        timed_out[0] = True
        cleanup_confirmed[0] = False
        unconfirmed_protocol = fixture / "unconfirmed_cleanup" / "protocol.json"
        validation.save(unconfirmed_protocol, protocol)
        before_unconfirmed = call_count[0]
        try:
            validation.holdout(SimpleNamespace(protocol=unconfirmed_protocol, command="holdout", resume=False))
            checks["cleanup_unconfirmed_stops_before_next_case"] = False
        except RuntimeError as exc:
            checks["cleanup_unconfirmed_stops_before_next_case"] = (
                "cleanup_unconfirmed" in str(exc) and call_count[0] - before_unconfirmed == 1)
        progress = validation.read_json(unconfirmed_protocol.parent / "progress.json")
        checks["cleanup_unconfirmed_result_and_progress_preserved"] = (
            progress["cleanup_unconfirmed"] and len(progress["rows"]) == 1 and
            progress["rows"][0]["timed_out"] and progress["rows"][0]["cleanup_unconfirmed"])
        timed_out[0] = False
        cleanup_confirmed[0] = True
        # A subsequent healthy environment cannot erase an earlier unconfirmed
        # cleanup. Check both persisted flags independently, before any Popen.
        original_result_path = (unconfirmed_protocol.parent / "cases" /
            (progress["rows"][0]["spec"]["label"] + ".result.json"))
        for flag_scope in ("both", "progress_only", "row_only"):
            if flag_scope == "both":
                resume_protocol = unconfirmed_protocol
                resume_progress_path = resume_protocol.parent / "progress.json"
                resume_result_path = original_result_path
            else:
                resume_protocol = fixture / ("resume_cleanup_" + flag_scope) / "protocol.json"
                validation.save(resume_protocol, protocol)
                old_progress = deepcopy(progress)
                old_progress["cleanup_unconfirmed"] = flag_scope == "progress_only"
                old_progress["rows"][0]["cleanup_unconfirmed"] = flag_scope == "row_only"
                resume_progress_path = resume_protocol.parent / "progress.json"
                resume_result_path = (resume_protocol.parent / "cases" /
                    (old_progress["rows"][0]["spec"]["label"] + ".result.json"))
                validation.save(resume_progress_path, old_progress)
                validation.save(resume_result_path, old_progress["rows"][0])
            before_hashes = (validation.sha(resume_protocol), validation.sha(resume_progress_path),
                             validation.sha(resume_result_path))
            before_resume_count = call_count[0]
            try:
                validation.holdout(SimpleNamespace(protocol=resume_protocol, command="holdout", resume=True))
                rejected = False
            except RuntimeError as exc:
                rejected = "cleanup_unconfirmed" in str(exc)
            after_hashes = (validation.sha(resume_protocol), validation.sha(resume_progress_path),
                            validation.sha(resume_result_path))
            checks["resume_" + flag_scope + "_cleanup_rejected_without_Popen_or_file_changes"] = (
                rejected and call_count[0] == before_resume_count and before_hashes == after_hashes)
    finally:
        (validation.source_snapshot, validation.layout_input, validation.verify,
         validation.subprocess.Popen, validation.terminate_owned_worker) = originals

    # Real interpreter processes exercise Windows venv redirectors; they import
    # only this stdlib runner and never instantiate a simulator or a layout.
    probes = []
    probe_binding = {"role": "nonphysics_process_identity_component", "label": "probe"}
    probe_code = """import json,sys,validation_ub4_r3 as v
binding=json.loads(sys.argv[3]); h=v.emit_worker_handshake(sys.argv[1],sys.argv[2],binding)
identity={**binding,**{k:h[k] for k in ('worker_pid','worker_parent_pid','python_executable','python_prefix')},
'run_token':sys.argv[2],'handshake_sha256':v.sha(sys.argv[1])}
print(json.dumps(identity,ensure_ascii=True),flush=True)
if len(sys.argv)>4:
 import time; time.sleep(30)
"""
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    env["PYTHONNOUSERSITE"] = "1"
    for index in range(2):
        token = secrets.token_hex(24)
        path = fixture / f"real_handshake_{index}.json"
        child = subprocess.Popen([sys.executable, "-c", probe_code, str(path), token,
                                  json.dumps(probe_binding)], cwd=validation.ROOT, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        stdout, stderr = child.communicate(timeout=10)
        identity = json.loads(stdout)
        handshake = validation.read_json(path)
        kwargs = {"expected": probe_binding, "run_token": token, "launcher_pid": child.pid,
                  "handshake_digest": validation.sha(path), "runner_digest": validation.sha(validation.__file__)}
        verified = validation.worker_binding_checks(handshake, identity, **kwargs)
        checks[f"real_process_{index}_startup_and_report_bound"] = child.returncode == 0 and all(verified.values())
        probes.append({"launcher_pid": child.pid, "worker_pid": handshake["worker_pid"],
                       "worker_parent_pid": handshake["worker_parent_pid"], "returncode": child.returncode,
                       "checks": verified})
        if index == 0:
            bad = {**identity, "run_token": secrets.token_hex(24)}
            checks["real_report_wrong_token_rejected"] = not all(validation.worker_binding_checks(handshake, bad, **kwargs).values())
            bad = {**handshake, "run_token": secrets.token_hex(24)}
            checks["real_handshake_wrong_token_rejected"] = not all(validation.worker_binding_checks(bad, identity, **kwargs).values())
            bad = {**identity, "worker_pid": handshake["worker_pid"] + 1}
            checks["real_report_worker_pid_mismatch_rejected"] = not all(validation.worker_binding_checks(handshake, bad, **kwargs).values())
            bad = {**handshake, "worker_pid": child.pid + 1000000, "worker_parent_pid": 0}
            matching_bad_identity = {**identity, "worker_pid": bad["worker_pid"], "worker_parent_pid": 0}
            checks["unrelated_process_chain_rejected_even_if_report_matches"] = not all(
                validation.worker_binding_checks(bad, matching_bad_identity, **kwargs).values())
            bad = {**identity, "handshake_sha256": "wrong"}
            checks["real_report_wrong_handshake_digest_rejected"] = not all(validation.worker_binding_checks(handshake, bad, **kwargs).values())
    token = secrets.token_hex(24)
    path = fixture / "real_timeout_handshake.json"
    with (fixture / "real_timeout.log").open("x", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, "-c", probe_code, str(path), token,
                                  json.dumps(probe_binding), "sleep"], cwd=validation.ROOT,
                                 env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 5.
        while not path.exists() and time.monotonic() < deadline and child.poll() is None:
            time.sleep(.02)
        try:
            child.wait(timeout=.05)
            checks["real_timeout_worker_still_live_before_cleanup"] = False
        except subprocess.TimeoutExpired:
            checks["real_timeout_worker_still_live_before_cleanup"] = path.is_file()
        finally:
            stopped = validation.terminate_owned_worker(child)
        checks["real_timeout_owned_tree_termination_confirmed"] = stopped["tree_termination_confirmed"] and child.poll() is not None
        probes.append({"launcher_pid": child.pid, "handshake": validation.read_json(path), "termination": stopped})
    result = {"scope": "synthetic runner contracts plus real nonphysics venv process identity; no simulation or new test seeds",
              "checks": checks, "fixture_directory": str(fixture.relative_to(validation.ROOT)),
              "real_venv_process_probes": probes,
              "passed": all(checks.values())}
    validation.save(validation.project_path(output), result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
