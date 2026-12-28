"""R5 adapter contracts with synthetic reports and tiny process probes only."""
from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import validate_ub4_r4_runner as old_contracts
import validation_ub4_r4 as frozen_R4
import validation_ub4_r5 as validation


def navigation(invoked=False):
    event = {"event": "refined_escape", "event_id": 1, "start_xy_m": [.1, .2], "goal_xy_m": [.2, .3],
        "geometry_candidate_returned": True, "rejection_reason": None,
        "work": {"rays_considered": 1, "distance_samples": 5, "bridge_certificates": 1, "rest_astar_queries": 1},
        "certificate": {"valid": True, "drawdown_upper_bound_m": .001, "minimum_planning_clearance_m": .05,
            "physical_min_clearance_m": .06, "max_sample_spacing_m": .0005, "planning_margin_residual_m": .01},
        "parent_route_validation": {"status": "accepted_by_parent_full_gate", "full_mechanics_accepted": True, "mechanics_gate_bypassed": False}}
    event["certificate"].update({"start_xy_m": [.1, .2], "rest_first_xy_m": [.2, .2], "length_m": .1,
        "sample_count": 201, "sampled_drawdown_m": 0., "rounding_allowance_m": 1e-12,
        "drawdown_upper_bound_m": .001000000001, "clearance_Lipschitz_constant": 1., "full_dynamic_planning_radii_retained": True,
        "planning_extra_margin_m": .04, "physical_block_radius_cap_m": .05,
        "per_obstacle_analytic_physical_min_m": {"synthetic_obstacle": .060000000001},
        "per_obstacle_analytic_planning_min_m": {"synthetic_obstacle": .050000000001},
        "arrival_ball_radius_m": .067, "arrival_ball_all_grid_cells_free": True,
        "arrival_ball_full_planning_protection_maintained": True,
        "arrival_ball_certificate": {"valid": True, "rejection_reasons": [], "radius_m": .067,
            "center_xy_m": [.2, .2], "minimum_occupied_cell_distance_m": .08, "map_boundary_distance_m": .2,
            "grid_voronoi_half_width_m": .02, "grid_voronoi_cells_closed_for_conservative_rounding_ties": True,
            "all_grid_cells_free": True, "minimum_planning_clearance_m": .045,
            "full_planning_protection_maintained": True, "full_dynamic_planning_radii_retained": True,
            "planning_extra_margin_m": .04, "rounding_allowance_m": 1e-12}})
    return {"enabled": True, "detached": True, "fallback_invoked_count": int(invoked),
        "geometry_candidate_returned_count": int(invoked), "events": [event] if invoked else [],
        "policy": deepcopy(validation.NAVIGATION_POLICY), "input_rejection_count": 0, "input_rejections": [],
        "geometry_candidate_is_not_full_action_acceptance": True, "mechanics_and_safety_thresholds_changed": False}


def execution(invoked=False, verified=True):
    event = {"event": "protected_refined_exit_checkpoint", "navigation_event_id": 1,
        "binding_valid": True, "motion_invoked": True, "inherited_drive_returned_success": verified,
        "actual_exit_verified": verified, "fresh_plan_required": True, "direct_tail_execution_permitted": False,
        "parent_three_round_budget_changed": False, "failure_reason": None if verified else "inherited_motion_or_measured_exit_postcondition_failed",
        "source_path_sha256": "a" * 64, "start_xy_m": [.1, .2], "target_xy_m": [.2, .2], "start_time_s": 1.,
        "full_mechanics_accepted": True, "constraint_mode": "full", "route_speed_contract": {
            "index": 1, "holding": False, "profile_linear_limit_mps": .18, "profile_angular_limit_rps": .55,
            "recommendation": 1., "feedback_scale": 1., "transport_scale": 1.,
            "evaluated_linear_limit_mps": .18, "evaluated_angular_limit_rps": .55},
        "final_xy_m": [.2, .2] if verified else [.1, .2], "final_distance_to_checkpoint_m": 0. if verified else .1,
        "final_grid_free": verified, "final_physical_clearance_m": .02, "geometry_unchanged": True,
        "inherited_abort_latch_active": False, "finished_time_s": 2.,
        "outcome": "exit_verified_requires_fresh_plan" if verified else "exit_unverified_stop_and_parent_bounded_replan"}
    return {"enabled": True, "detached": True, "guard_chain": "inherited_frozen_R4_R2_R1",
        "policy": "query_bound_bridge_checkpoint_then_measured_exit_and_parent_fresh_plan",
        "all_trackers_intercepted_before_lookahead_or_waypoint_skipping": True,
        "original_empty_or_loaded_arrival_tolerances_preserved": True,
        "parent_three_round_budget_changed": False, "terminal_bridge_abort_latched": False,
        "terminal_bridge_abort_reason": None, "checkpoint_count": int(invoked), "verified_exit_count": int(invoked and verified),
        "events": [event] if invoked else []}


def candidate_report():
    report = old_contracts.truth_report()
    report.update({"report_schema_version": 20, "software_variant": "ub4_9_r5_certified_refined_navigation_recovery",
        "ub4_v9_release": {"version": "U-B4.9-R5"}, "ub4_r5_navigation_recovery": navigation(),
        "ub4_r5_component_configuration": {"certified_refined_navigation_active": True,
            "R4_controller_preserved": True, "R4_driver_guard_chain_preserved": True,
            "protected_refined_exit_execution_active": True}})
    report.setdefault("planning", {})["refined_exit_execution"] = execution()
    return report


def run(output):
    output = validation.project_path(output)
    if output.exists():
        raise FileExistsError(output)
    checks, details = {}, {}
    inherited_path = output.with_name(output.stem + "_inherited_R4_contracts.json")
    inherited = old_contracts.run(inherited_path)
    checks["all_inherited_R4_and_frozen_process_contracts"] = inherited["passed"]
    checks["isolated_adapter_does_not_mutate_frozen_R4_module"] = (
        validation.parent is not frozen_R4 and frozen_R4.IMPLEMENTATION_MAPPING["r2"] == "main_ub4_9_r2" and
        frozen_R4.engine.RELEASES["r3"] == "main_ub4_9_r4" and Path(validation.engine.__file__).name == "validation_ub4_r5.py")
    checks["R4_fixed_protocol_and_source_identity_preserved"] = (
        validation.sha(validation.R4_PROTOCOL) == validation.R4_PROTOCOL_SHA256 and frozen_R4.verify(validation.R4_PROTOCOL)["passed"])
    readiness = validation.preserved_R4_identity()
    checks["R4_graph_is_either_reviewed_and_valid_or_unpinned_without_live_hashing"] = (
        readiness["passed"] if validation.R4_ARTIFACT_GRAPH_SHA256 is not None else
        readiness["passed"] is False and readiness["artifact_directory_hashed"] is False)
    fixture = output.parent / ("R5_synthetic_runner_" + uuid.uuid4().hex[:10])
    fixture.mkdir(parents=True, exist_ok=False)
    with patch.object(validation.random, "SystemRandom", side_effect=AssertionError("New seed sampling forbidden in this component")), \
         patch.object(validation, "preserved_R4_identity", return_value={"passed": False, "reason": "synthetic unreviewed parent"}):
        try:
            validation.freeze(SimpleNamespace(output_root=fixture / "never_created_protocol", development_seeds=[71011],
                truth_layouts=8, rgb_physical_layouts=4, timeout_s=1800))
            checks["freeze_refused_before_random_or_partial_parent_pin"] = False
        except RuntimeError:
            checks["freeze_refused_before_random_or_partial_parent_pin"] = not (fixture / "never_created_protocol").exists()
    checks["actual_R4_baseline_contract_qualifies"] = all(validation.report_checks(old_contracts.truth_report(), "truth_assisted", implementation="r2").values())
    old_R2 = deepcopy(old_contracts.truth_report())
    old_R2.pop("ub4_r4_component_configuration")
    old_R2.update({"report_schema_version": 17, "software_variant": "old_R2", "ub4_v9_release": {"version": "U-B4.9-R2"}})
    checks["alias_r2_cannot_silently_accept_actual_old_R2"] = not all(validation.report_checks(old_R2, "truth_assisted", implementation="r2").values())
    report = candidate_report()
    checks["R5_actual_release_and_all_inherited_guards_qualify"] = all(validation.report_checks(report, "truth_assisted", implementation="r3").values())
    for name, mutate in (
        ("old_R4_candidate_version", lambda r: r.update(report_schema_version=19)),
        ("lost_R4_nominal_recovery", lambda r: r["ub4_r4_component_configuration"].update(nominal_recovery_active=False)),
        ("disabled_new_nav", lambda r: r["ub4_r5_component_configuration"].update(certified_refined_navigation_active=False)),
        ("changed_controller", lambda r: r["ub4_r5_component_configuration"].update(R4_controller_preserved=False)),
        ("changed_driver_guard_chain", lambda r: r["ub4_r5_component_configuration"].update(R4_driver_guard_chain_preserved=False)),
        ("disabled_protected_execution", lambda r: r["ub4_r5_component_configuration"].update(protected_refined_exit_execution_active=False)),
    ):
        bad = deepcopy(report)
        mutate(bad)
        checks[name + "_cannot_qualify"] = not all(validation.report_checks(bad, "truth_assisted", implementation="r3").values())
    checks["valid_invoked_geometry_and_parent_gate_contract"] = all(validation.navigation_checks(navigation(True)).values())
    actual_nav = importlib.import_module("nav_ub4_9_r5").navigation_recovery_summary()
    checks["actual_new_nav_summary_matches_strong_report_interface_without_simulation"] = all(validation.navigation_checks(actual_nav).values())
    multiple = navigation(True)
    multiple["events"].append(deepcopy(multiple["events"][0]))
    multiple["events"][1]["event_id"] = 2
    multiple.update(fallback_invoked_count=2, geometry_candidate_returned_count=2)
    checks["real_one_based_multiple_navigation_event_identity_passes"] = all(validation.navigation_checks(multiple).values())
    multiple["events"][0]["event_id"], multiple["events"][1]["event_id"] = 0, 1
    checks["zero_based_navigation_event_identity_is_rejected"] = not all(validation.navigation_checks(multiple).values())
    for name, mutate in (
        ("policy_budget_changed", lambda n: n["policy"].update(max_refined_rays=57)),
        ("events_dropped", lambda n: n.update(events=[])),
        ("returned_count_mismatch", lambda n: n.update(geometry_candidate_returned_count=0)),
        ("ray_budget_exceeded", lambda n: n["events"][0]["work"].update(rays_considered=57)),
        ("distance_budget_exceeded", lambda n: n["events"][0]["work"].update(distance_samples=2241)),
        ("rest_Astar_budget_exceeded", lambda n: n["events"][0]["work"].update(rest_astar_queries=57)),
        ("bad_endpoint", lambda n: n["events"][0].update(start_xy_m=[.1])),
        ("certificate_invalid", lambda n: n["events"][0]["certificate"].update(valid=False)),
        ("drawdown_over_original_gate", lambda n: n["events"][0]["certificate"].update(drawdown_upper_bound_m=.0021)),
        ("planning_margin_insufficient", lambda n: n["events"][0]["certificate"].update(minimum_planning_clearance_m=.039)),
        ("physical_clearance_insufficient", lambda n: n["events"][0]["certificate"].update(physical_min_clearance_m=.011)),
        ("sampling_too_coarse", lambda n: n["events"][0]["certificate"].update(max_sample_spacing_m=.00051)),
        ("forged_margin_residual", lambda n: n["events"][0]["certificate"].update(planning_margin_residual_m=.1)),
        ("actual_bridge_too_long", lambda n: n["events"][0]["certificate"].update(length_m=.4001)),
        ("drawdown_formula_not_verified", lambda n: n["events"][0]["certificate"].update(sampled_drawdown_m=.01)),
        ("full_radii_not_retained", lambda n: n["events"][0]["certificate"].update(full_dynamic_planning_radii_retained=False)),
        ("arrival_ball_missing", lambda n: n["events"][0]["certificate"].pop("arrival_ball_certificate")),
        ("arrival_ball_touches_occupied_cell", lambda n: n["events"][0]["certificate"]["arrival_ball_certificate"].update(minimum_occupied_cell_distance_m=.067)),
        ("arrival_ball_crosses_map_boundary", lambda n: n["events"][0]["certificate"]["arrival_ball_certificate"].update(map_boundary_distance_m=.066)),
        ("arrival_ball_loses_full_margin", lambda n: n["events"][0]["certificate"]["arrival_ball_certificate"].update(minimum_planning_clearance_m=.039)),
        ("arrival_ball_radii_reduced", lambda n: n["events"][0]["certificate"]["arrival_ball_certificate"].update(full_dynamic_planning_radii_retained=False)),
        ("arrival_ball_flat_nested_disagree", lambda n: n["events"][0]["certificate"].update(arrival_ball_all_grid_cells_free=False)),
        ("mechanics_bypass_claimed", lambda n: n["events"][0]["parent_route_validation"].update(mechanics_gate_bypassed=True)),
        ("hidden_rejected_input", lambda n: n.update(input_rejection_count=1)),
        ("geometry_confused_with_full_acceptance", lambda n: n["events"][0]["parent_route_validation"].update(full_mechanics_accepted=None)),
    ):
        bad = navigation(True)
        mutate(bad)
        checks[name + "_rejected"] = not all(validation.navigation_checks(bad).values())
    not_evaluated = navigation(True)
    not_evaluated["events"][0]["parent_route_validation"] = {"status": "not_evaluated_by_geometry_helper", "full_mechanics_accepted": None, "mechanics_gate_bypassed": False}
    checks["geometry_candidate_can_be_reported_without_claiming_full_acceptance"] = all(validation.navigation_checks(not_evaluated).values())
    reference = navigation(True)
    reference["events"][0]["parent_route_validation"].update(status="geometry_reference_not_selected_as_returned_bridge", full_mechanics_accepted=None)
    checks["geometry_reference_not_selected_is_not_full_acceptance"] = all(validation.navigation_checks(reference).values())
    reference["events"][0]["parent_route_validation"]["full_mechanics_accepted"] = True
    checks["reference_only_cannot_claim_full_acceptance"] = not all(validation.navigation_checks(reference).values())
    reference["events"][0]["parent_route_validation"]["full_mechanics_accepted"] = None
    checks["reference_only_cannot_bind_actual_exit_motion"] = not all(validation.refined_exit_execution_checks(execution(True), reference).values())
    checks["verified_measured_exit_with_parent_gate_link_passes"] = all(validation.refined_exit_execution_checks(execution(True), navigation(True)).values())
    checks["explicit_unverified_stopped_exit_can_recover_without_false_success"] = all(validation.refined_exit_execution_checks(execution(True, False), navigation(True)).values())
    for name, mutate in (
        ("execution_events_hidden", lambda e: e.update(events=[])),
        ("execution_verified_count_forged", lambda e: e.update(verified_exit_count=0)),
        ("direct_tail_spliced", lambda e: e["events"][0].update(direct_tail_execution_permitted=True)),
        ("parent_budget_enlarged", lambda e: e["events"][0].update(parent_three_round_budget_changed=True)),
        ("motion_without_binding", lambda e: e["events"][0].update(binding_valid=False)),
        ("exit_claim_without_motion", lambda e: e["events"][0].update(motion_invoked=False)),
        ("exit_outside_original_arrival_ball", lambda e: e["events"][0].update(final_distance_to_checkpoint_m=.068)),
        ("exit_occupied", lambda e: e["events"][0].update(final_grid_free=False)),
        ("exit_physical_clearance_insufficient", lambda e: e["events"][0].update(final_physical_clearance_m=.011)),
        ("exit_geometry_changed", lambda e: e["events"][0].update(geometry_unchanged=False)),
        ("exit_abort_ignored", lambda e: e["events"][0].update(inherited_abort_latch_active=True)),
        ("exit_distance_inconsistent", lambda e: e["events"][0].update(final_xy_m=[.21, .2])),
        ("navigation_link_missing", lambda e: e["events"][0].update(navigation_event_id=99)),
        ("full_gate_not_accepted", lambda e: e["events"][0].update(full_mechanics_accepted=False)),
        ("speed_contract_missing", lambda e: e["events"][0].pop("route_speed_contract")),
        ("speed_contract_nonfinite", lambda e: e["events"][0]["route_speed_contract"].update(recommendation=float("nan"))),
        ("speed_contract_inconsistent", lambda e: e["events"][0]["route_speed_contract"].update(evaluated_angular_limit_rps=.6)),
        ("terminal_abort_reclassified_as_replan", lambda e: e.update(terminal_bridge_abort_latched=True, terminal_bridge_abort_reason="abort")),
    ):
        bad = execution(True)
        mutate(bad)
        checks[name + "_rejected"] = not all(validation.refined_exit_execution_checks(bad, navigation(True)).values())
    a, b = old_contracts.truth_report(), candidate_report()
    checks["no_op_common_records_keep_R4_semantics_equal"] = validation.decision_physics_payload(a) == validation.decision_physics_payload(b)
    b["ub4_r5_navigation_recovery"] = navigation(True)
    checks["full_semantic_keeps_R5_events_common_omits_only_added_R5_blocks"] = (
        validation.semantic_payload(a) != validation.semantic_payload(b) and
        validation.decision_physics_payload(a) == validation.decision_physics_payload(b))
    b["ub4_r4_final_failure_recovery"]["events"].append({"actual_action": "fold"})
    checks["common_keeps_R4_recovery_events"] = validation.decision_physics_payload(a) != validation.decision_physics_payload(b)
    b = candidate_report()
    b["trials"][0]["final_failure_recovery"] = {"steps": 465}
    checks["common_keeps_actual_changed_trial_actions"] = validation.decision_physics_payload(a) != validation.decision_physics_payload(b)

    specs = [{"implementation": method, "seed": 71011, "mode": "truth_assisted", "label": "SYNTHETIC_" + method,
        "single": False, "hash_seed": 0, "query_delay_ms": 0.} for method in ("r2", "r3")]
    def row(spec):
        return {"spec": spec, "summary": {"successes": 3, "trials": 3}, "task_complete": True,
            "passed": True, "safety_checks_passed": True, "R5_annotation_valid": True, "returncode": 0,
            "timed_out": False, "source_unchanged": True, "report_processing_valid": True, "cleanup_unconfirmed": False,
            "checks": {"synthetic_runtime_check": True}, "navigation_recovery": navigation() if spec["implementation"] == "r3" else None,
            "refined_exit_execution": execution() if spec["implementation"] == "r3" else None,
            "decision_physics_sha256": "same", "initial_layout_cache": {"sha256": "synthetic_cache"}}
    rows = [row(spec) for spec in specs]
    protocol = {"role": "SYNTHETIC_R5_CONTRACT_NOT_A_TEST", "cases": specs}
    checks["valid_no_op_pair_passes_all_strict_gates"] = validation.aggregate(protocol, rows, {"passed": True})["passed"]
    changed = deepcopy(rows)
    changed[1]["decision_physics_sha256"] = "changed_actual_actions"
    checks["no_fallback_truth_difference_fails_preregistered_equivalence_gate"] = not validation.aggregate(protocol, changed, {"passed": True})["passed"]
    changed[1]["navigation_recovery"] = navigation(True)
    invoked = validation.aggregate(protocol, changed, {"passed": True})
    checks["invoked_certified_pair_keeps_difference_without_posthoc_equality_claim"] = (
        invoked["passed"] and not invoked["paired_layouts"][0]["truth_common_equality_required"] and
        not invoked["paired_layouts"][0]["same_recorded_decisions_work_and_physics"] and
        invoked["cases"][1]["decision_physics_sha256"] == "changed_actual_actions")
    changed[1]["navigation_recovery"]["events"][0]["work"]["rays_considered"] = 57
    checks["invoked_pair_cannot_waive_certificate_or_budget_gate"] = not validation.aggregate(protocol, changed, {"passed": True})["passed"]
    for name, mutate in (
        ("safe_incomplete", lambda v: v[1].update(task_complete=False, passed=False, summary={"successes": 2, "trials": 3})),
        ("nonzero_exit", lambda v: v[1].update(returncode=1)),
        ("timeout", lambda v: v[1].update(timed_out=True)),
        ("source_change", lambda v: v[1].update(source_unchanged=False)),
        ("annotation_failure", lambda v: v[1].update(R5_annotation_valid=False)),
        ("unknown_baseline_object_count", lambda v: v[0].update(summary={})),
        ("wrong_input", lambda v: v[1].update(initial_layout_cache={"sha256": "different"})),
    ):
        bad = deepcopy(rows)
        mutate(bad)
        checks[name + "_cannot_pass_aggregate"] = not validation.aggregate(protocol, bad, {"passed": True})["passed"]

    engine = validation.engine
    cache = {"present": True, "sha256": "synthetic_layout", "cache_identity_valid": True, "relative_path": "SYNTHETIC_NO_LAYOUT"}
    class FakeProcess:
        pid = 12345
        def __init__(self, command, **kwargs):
            kwargs["stdout"].write("R5_SYNTHETIC_WORKER_NOT_SIMULATION\n")
            kwargs["stdout"].flush()
            def arg(name):
                return command[command.index(name) + 1]
            binding = {"role": arg("--role"), "implementation": arg("--implementation"), "seed": int(arg("--seed")),
                "mode": arg("--mode"), "single": "--single" in command, "label": arg("--label"), "hash_seed": int(arg("--hash-seed")),
                "query_delay_ms": float(arg("--query-delay-ms")), "protocol_sha256": None}
            handshake = {"run_token": arg("--run-token"), "worker_pid": self.pid, "worker_parent_pid": 999,
                "python_executable": sys.executable, "python_prefix": sys.prefix, "validation_runner_sha256": validation.sha(validation.__file__), "binding": binding}
            validation.save(arg("--handshake"), handshake)
            raw = candidate_report() if binding["implementation"] == "r3" else old_contracts.truth_report()
            raw["r3_validation_identity"] = {**binding, **{key: handshake[key] for key in ("worker_pid", "worker_parent_pid", "python_executable", "python_prefix")},
                "run_token": arg("--run-token"), "handshake_sha256": validation.sha(arg("--handshake")), "initial_layout_cache": cache}
            validation.save(arg("--report"), raw)
            checks["worker_uses_new_R5_runner_path"] = Path(command[1]).name == "validation_ub4_r5.py"
        def wait(self, timeout=None):
            return 0
    with patch.object(engine, "source_snapshot", return_value={"synthetic": "identity"}), \
         patch.object(engine, "layout_input", return_value=cache), patch.object(engine.subprocess, "Popen", FakeProcess):
        for public in ("r4", "r5"):
            result = validation.run_case({**specs[1], "label": "public_" + public, "implementation": public}, fixture / "workers", role="SYNTHETIC_R5_CONTRACT")
            checks["public_" + public + "_release_and_process_identity_bound"] = result["passed"] and result["R5_annotation_valid"] and result["spec"]["implementation"] == validation.PUBLIC_TO_ENGINE[public]

    # A real child imports only the adapter/stdlib validation source, not a simulator.
    token, path = secrets.token_hex(24), fixture / "real_R5_handshake.json"
    binding = {"role": "R5_NONPHYSICS_PROCESS_IDENTITY", "label": "probe"}
    code = """import json,sys,validation_ub4_r5 as v
b=json.loads(sys.argv[3]);h=v.engine.emit_worker_handshake(sys.argv[1],sys.argv[2],b)
i={**b,**{k:h[k] for k in ('worker_pid','worker_parent_pid','python_executable','python_prefix')},'run_token':sys.argv[2],'handshake_sha256':v.sha(sys.argv[1])}
print(json.dumps(i,ensure_ascii=True),flush=True)
"""
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    env["PYTHONNOUSERSITE"] = "1"
    child = subprocess.Popen([sys.executable, "-c", code, str(path), token, json.dumps(binding)], cwd=validation.ROOT,
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    stdout, stderr = child.communicate(timeout=10)
    handshake, identity = validation.read_json(path), json.loads(stdout)
    bound = engine.worker_binding_checks(handshake, identity, expected=binding, run_token=token, launcher_pid=child.pid,
        handshake_digest=validation.sha(path), runner_digest=validation.sha(validation.__file__))
    checks["real_R5_venv_handshake_and_report_bound"] = child.returncode == 0 and all(bound.values())
    checks["R4_protocol_and_old_R3_evidence_unchanged_after_components"] = frozen_R4.verify(validation.R4_PROTOCOL)["passed"]
    captured = io.StringIO()
    cli_row = {"passed": True, "checks": {"synthetic": True}, "wall_s": 1., "cleanup_unconfirmed": False,
        "navigation_recovery": navigation(True), "refined_exit_execution": execution(True)}
    with patch.object(validation, "run_case", return_value=cli_row), patch.object(sys, "argv", ["validation_ub4_r5.py", "develop",
            "--implementation", "r5", "--seed", "71011", "--mode", "truth_assisted", "--label", "synthetic_cli",
            "--output-root", "SYNTHETIC_NOT_CREATED"]), redirect_stdout(captured):
        validation.main()
    terminal = json.loads(captured.getvalue())
    checks["development_cli_prints_counts_without_dumping_complete_event_evidence"] = (
        terminal["navigation_counts"]["fallback_invoked_count"] == 1 and terminal["execution_counts"]["checkpoint_count"] == 1 and
        "navigation_recovery" not in terminal and "refined_exit_execution" not in terminal and "events" not in captured.getvalue())
    result = {"scope": "pure synthetic R5 adapter contracts and tiny process identity; no physics or fresh test seeds",
        "passed": all(checks.values()), "checks": checks, "details": details,
        "inherited_R4_contract_count": len(inherited["checks"]), "inherited_R3_process_contract_count": inherited["inherited_R3_contract_count"],
        "inherited_contracts_path": inherited_path.relative_to(validation.ROOT).as_posix(),
        "parent_R4_formal_graph_intentionally_unpinned": validation.R4_ARTIFACT_GRAPH_SHA256 is None,
        "real_process_probe": {"launcher_pid": child.pid, "handshake": handshake, "returncode": child.returncode, "stderr": stderr}}
    validation.save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]), "checks": result["checks"]}, ensure_ascii=True, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
