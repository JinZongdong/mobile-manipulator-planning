"""R4 runner contracts; synthetic reports and tiny nonphysics processes only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from types import SimpleNamespace
import uuid

import validate_ub4_r3_runner as frozen_contracts
import validation_ub4_r3 as frozen_engine
import validation_ub4_r4 as validation


def truth_report():
    report = frozen_contracts.truth_report()
    report.update({"report_schema_version": 19,
        "software_variant": "ub4_9_r4_nominal_recovery_and_empty_hand_retraction",
        "ub4_v9_release": {"version": "U-B4.9-R4"},
        "ub4_r4_component_configuration": {"nominal_recovery_active": True, "final_failure_recovery_active": True},
        "ub4_r4_observation_recovery": {"events": []},
        "ub4_r4_final_failure_recovery": {"events": []}})
    return report


def run(output):
    output = validation.project_path(output)
    if output.exists():
        raise FileExistsError(output)
    checks = {}
    # Re-run all frozen process-engine contracts without changing their source
    # or any original result. The synthetic fixtures use only old seed 71011.
    old_output = output.with_name(output.stem + "_inherited_R3_contracts.json")
    old_result = frozen_contracts.run(old_output)
    checks["all_56_frozen_process_engine_contracts"] = old_result["passed"] and len(old_result["checks"]) == 56
    checks["isolated_engine_object_does_not_mutate_R3_import"] = (
        validation.engine is not frozen_engine and
        Path(frozen_engine.__file__).name == "validation_ub4_r3.py" and
        frozen_engine.RELEASES["r3"] == "main_ub4_9_r3" and
        Path(validation.engine.__file__).name == "validation_ub4_r4.py" and
        validation.engine.RELEASES == validation.IMPLEMENTATION_MAPPING)
    original = validation.preserved_R3_identity()
    checks["R1_R2_R3_sources_and_all_125_R3_artifacts_preserved"] = original["passed"] and original["artifact_count"] == 125
    snapshot = validation.source_snapshot()
    r3_protocol = validation.read_json(validation.R3_PROTOCOL)
    checks["all_69_R3_frozen_sources_and_all_125_formal_artifacts_pinned"] = (
        all(snapshot.get(name) == digest for name, digest in r3_protocol["source_sha256"].items()) and
        all(snapshot.get(name) == digest for name, digest in original["artifact_sha256"].items()))
    checks["R4_dynamic_source_closure_complete"] = all(name in snapshot for name in (
        "main_ub4_9_r4.py", "observation_ub4_9_r4.py", "recovery_ub4_9_r4.py",
        "run_project_ub4_r4.py", "validation_ub4_r4.py", Path(__file__).name))
    checks["old_R3_protocol_cannot_be_accepted_as_new_R4_protocol"] = not validation.verify(validation.R3_PROTOCOL)["passed"]
    base = truth_report()
    checks["actual_R4_report_schema19_and_version_qualifies"] = all(
        validation.report_checks(base, "truth_assisted", implementation="r3").values())
    for field, value in (("report_schema_version", 18),
                         ("software_variant", "ub4_9_r3_observation_and_exact_cache"),
                         ("ub4_v9_release", {"version": "U-B4.9-R3"}),
                         ("ub4_v9_release", None), ("ub4_v9_release", [])):
        bad = deepcopy(base)
        bad[field] = value
        checks["old_candidate_" + field + "_" + type(value).__name__ + "_rejected"] = not all(
            validation.report_checks(bad, "truth_assisted", implementation="r3").values())
    checks["R2_baseline_not_required_to_claim_R4_version"] = all(
        validation.report_checks(frozen_contracts.truth_report(), "truth_assisted", implementation="r2").values())
    for name, value in (("disabled", {"nominal_recovery_active": False, "final_failure_recovery_active": True}),
                        ("final_failure_disabled", {"nominal_recovery_active": True, "final_failure_recovery_active": False}),
                        ("missing", None)):
        bad = deepcopy(base)
        if value is None:
            bad.pop("ub4_r4_component_configuration")
        else:
            bad["ub4_r4_component_configuration"] = value
        checks["R4_component_configuration_" + name + "_cannot_qualify"] = not all(
            validation.report_checks(bad, "truth_assisted", implementation="r3").values())
    config_ablation = deepcopy(base)
    config_ablation["ub4_r4_component_configuration"]["nominal_recovery_active"] = False
    checks["configuration_label_retained_in_full_semantic_but_not_truth_common"] = (
        validation.semantic_payload(base) != validation.semantic_payload(config_ablation) and
        validation.decision_physics_payload(base) == validation.decision_physics_payload(config_ablation))
    a, b = deepcopy(base), deepcopy(base)
    b["ub4_r4_observation_recovery"]["events"].append({"action": "nominal_goal_reobserve"})
    b["ub4_r4_final_failure_recovery"]["events"].append({"action": "empty_hand_fold"})
    checks["full_semantic_retains_both_R4_telemetry_blocks"] = validation.semantic_payload(a) != validation.semantic_payload(b)
    checks["truth_common_omits_only_added_top_level_R4_telemetry"] = validation.decision_physics_payload(a) == validation.decision_physics_payload(b)
    b["trials"][0]["final_failure_recovery"] = {"action": "empty_hand_fold", "simulated_s": 2.}
    checks["truth_common_keeps_actual_failure_recovery_action"] = validation.decision_physics_payload(a) != validation.decision_physics_payload(b)
    b = deepcopy(a)
    b["summary"]["simulated_task_s"] += 1.
    checks["truth_common_keeps_actual_physical_time"] = validation.decision_physics_payload(a) != validation.decision_physics_payload(b)

    fixture = output.parent / ("r4_runner_fixture_" + uuid.uuid4().hex[:10])
    fixture.mkdir(parents=True, exist_ok=False)
    cache = {"present": True, "sha256": "synthetic-layout", "cache_identity_valid": True,
        "relative_path": "synthetic-not-a-real-layout", "block_xy_m": {}}
    engine = validation.engine
    originals = (engine.source_snapshot, engine.layout_input, engine.subprocess.Popen, engine.verify,
                 validation.preserved_R3_identity)
    calls = [0]
    class FakeProcess:
        pid = 12345
        def __init__(self, command, **kwargs):
            calls[0] += 1
            self.handle = kwargs["stdout"]
            self.handle.write("R4_SYNTHETIC_COMPONENT_NOT_SIMULATION\n")
            self.handle.flush()
            def arg(name):
                return command[command.index(name) + 1]
            binding = {"role": arg("--role"), "implementation": arg("--implementation"),
                "seed": int(arg("--seed")), "mode": arg("--mode"), "single": "--single" in command,
                "label": arg("--label"), "hash_seed": int(arg("--hash-seed")),
                "query_delay_ms": float(arg("--query-delay-ms")),
                "protocol_sha256": arg("--protocol-sha256") if "--protocol-sha256" in command else None}
            handshake = {"schema_version": 1, "run_token": arg("--run-token"),
                "worker_pid": self.pid, "worker_parent_pid": 54321, "python_executable": sys.executable,
                "python_prefix": sys.prefix, "validation_runner_sha256": validation.sha(validation.__file__),
                "binding": binding}
            validation.save(arg("--handshake"), handshake)
            report = truth_report()
            report["r3_validation_identity"] = {**binding, "worker_pid": self.pid,
                "worker_parent_pid": 54321, "run_token": arg("--run-token"),
                "handshake_sha256": validation.sha(arg("--handshake")),
                "python_executable": sys.executable, "python_prefix": sys.prefix,
                "initial_layout_cache": cache}
            validation.save(arg("--report"), report)
            checks["worker_command_uses_new_R4_runner_file"] = Path(command[1]).name == "validation_ub4_r4.py"
        def wait(self, timeout=None):
            return 0
    try:
        engine.source_snapshot = lambda implementation="r3": {"synthetic": "identity"}
        engine.layout_input = lambda seed: deepcopy(cache)
        engine.subprocess.Popen = FakeProcess
        engine.verify = lambda path: {"passed": True, "protocol_sha256": "synthetic-R4-protocol"}
        spec = {"implementation": "r4", "seed": 71011, "mode": "truth_assisted", "label": "synthetic_r4"}
        candidate = validation.run_case(spec, fixture / "direct", role="synthetic_R4_fixture")
        checks["public_R4_maps_to_explicit_engine_alias_and_qualifies"] = (
            candidate["passed"] and candidate["spec"]["implementation"] == "r3" and
            candidate["checks"]["R4_actual_candidate_release"] and candidate["checks"]["worker_report_identity"])
        baseline = deepcopy(candidate)
        baseline["spec"]["implementation"] = "r2"
        protocol = {"role": "synthetic_R4_component_not_holdout", "cases": [1, 2]}
        judged = validation.aggregate(protocol, [baseline, candidate], {"passed": True})
        checks["aggregate_names_actual_R4_not_previous_R3_candidate"] = (
            judged["passed"] and judged["release"] == validation.RELEASE and
            judged["implementation_mapping"]["r3"] == "main_ub4_9_r4" and
            judged["R4_complete_layouts"] == 1 and "R3_complete_layouts" not in judged)
        unsafe = deepcopy(candidate)
        unsafe["passed"] = False
        unsafe["safety_checks_passed"] = False
        checks["R4_qualification_failure_cannot_pass_with_3_of_3_report"] = not validation.aggregate(
            protocol, [baseline, unsafe], {"passed": True})["passed"]
        incomplete = deepcopy(candidate)
        incomplete["task_complete"] = False
        incomplete["passed"] = False
        rejected = validation.aggregate(protocol, [baseline, incomplete], {"passed": True})
        checks["strict_R4_completion_gate_retained_even_when_safe"] = (
            not rejected["passed"] and not rejected["checks"]["all_R4_cases_complete"] and
            rejected["checks"]["all_R4_safety_checks_pass"])
        protocol = {"role": "synthetic_R4_component_not_holdout", "timeout_s_per_case": 1,
            "cases": [{**spec, "implementation": method, "label": method} for method in ("r2", "r3")]}
        path = fixture / "original_protocol" / "protocol.json"
        validation.save(path, protocol)
        first = engine.holdout(SimpleNamespace(protocol=path, command="holdout", resume=False))
        progress_sha = validation.sha(path.parent / "progress.json")
        summary_sha = validation.sha(path.parent / "summary.json")
        count = calls[0]
        replay_out = fixture / "replay"
        replay = engine.holdout(SimpleNamespace(protocol=path, command="replay", output_root=replay_out, resume=False))
        replay_summary = validation.read_json(replay_out / "summary.json")
        checks["R4_replay_runs_new_workers_and_retains_reference_protocol"] = (
            first["passed"] and replay["passed"] and calls[0] - count == 2 and
            replay_summary["reference_protocol_sha256"] == "synthetic-R4-protocol" and
            replay_summary["role"] == "registered_protocol_replay_not_fresh_test")
        checks["R4_replay_preserves_original_progress_and_results"] = (
            validation.sha(path.parent / "progress.json") == progress_sha and
            validation.sha(path.parent / "summary.json") == summary_sha)
        # Failure before seed sampling must never instantiate a random generator
        # or create the proposed formal directory.
        blocked_out = fixture / "never_created_protocol"
        validation.preserved_R3_identity = lambda: {"passed": False}
        try:
            validation.freeze(SimpleNamespace(output_root=blocked_out, development_seeds=[71011],
                truth_layouts=8, rgb_physical_layouts=4, timeout_s=1800))
            checks["R3_parent_identity_failure_blocks_freeze_before_sampling"] = False
        except RuntimeError:
            checks["R3_parent_identity_failure_blocks_freeze_before_sampling"] = not blocked_out.exists()
    finally:
        (engine.source_snapshot, engine.layout_input, engine.subprocess.Popen, engine.verify,
         validation.preserved_R3_identity) = originals

    # Real clean-venv child: verify that the new adapter, not the old file, is
    # bound to the startup token/PID chain. No simulator is imported.
    binding = {"role": "R4_nonphysics_process_probe", "label": "r4_probe"}
    token = secrets.token_hex(24)
    handshake_path = fixture / "R4_real_handshake.json"
    code = """import json,sys,validation_ub4_r4 as v
b=json.loads(sys.argv[3]); h=v.engine.emit_worker_handshake(sys.argv[1],sys.argv[2],b)
i={**b,**{k:h[k] for k in ('worker_pid','worker_parent_pid','python_executable','python_prefix')},
'run_token':sys.argv[2],'handshake_sha256':v.sha(sys.argv[1])}
print(json.dumps(i,ensure_ascii=True),flush=True)
"""
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    env["PYTHONNOUSERSITE"] = "1"
    child = subprocess.Popen([sys.executable, "-c", code, str(handshake_path), token, json.dumps(binding)],
        cwd=validation.ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    stdout, stderr = child.communicate(timeout=10)
    identity = json.loads(stdout)
    handshake = validation.read_json(handshake_path)
    kwargs = {"expected": binding, "run_token": token, "launcher_pid": child.pid,
        "handshake_digest": validation.sha(handshake_path), "runner_digest": validation.sha(validation.__file__)}
    checks["real_R4_adapter_startup_and_report_identity_bound"] = (
        child.returncode == 0 and all(engine.worker_binding_checks(handshake, identity, **kwargs).values()))
    old_kwargs = {**kwargs, "runner_digest": validation.sha(frozen_engine.__file__)}
    checks["real_R4_handshake_cannot_be_bound_as_old_R3_runner"] = not all(
        engine.worker_binding_checks(handshake, identity, **old_kwargs).values())
    checks["all_R3_parent_evidence_unchanged_after_components"] = validation.preserved_R3_identity()["passed"]
    result = {"scope": "R4 adapter contracts, inherited frozen process contracts, synthetic reports and nonphysics process; no fresh seeds or simulation",
        "passed": all(checks.values()), "checks": checks,
        "inherited_R3_contracts_path": old_output.relative_to(validation.ROOT).as_posix(),
        "inherited_R3_contract_count": len(old_result["checks"]),
        "fixture_directory": fixture.relative_to(validation.ROOT).as_posix(),
        "R3_parent_identity": {key: value for key, value in original.items() if key != "artifact_sha256"},
        "real_process_probe": {"launcher_pid": child.pid, "handshake": handshake, "returncode": child.returncode, "stderr": stderr}}
    validation.save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]),
        "checks": result["checks"], "inherited_R3_contract_count": result["inherited_R3_contract_count"]}, ensure_ascii=True, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
