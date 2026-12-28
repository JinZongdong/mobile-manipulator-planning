"""Pure R6 adapter contracts; no environment/model/robot/process launch."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import validation_ub4_r6 as validation


def fixture_report():
    return {"report_schema_version": 24, "software_variant": "ub4_9_r6_manipulation_geometry_and_contact_recovery",
        "ub4_v9_release": {"version": "U-B4.9-R6", "scientific_method": "U-B4.9", "mechanics_core": "U-B4.4-frozen"},
        "ub4_r6_component_configuration": dict.fromkeys(validation.COMPONENT_KEYS, True),
        "ub4_r6_manipulation": {"policy": "SYNTHETIC_no_robot", "events": [], "terminal_abort_latched": False, "pending_replan": None,
            "no_truth_xy_in_RGB_control": True, "original_safety_thresholds_changed": False},
        "ub4_r6_arm_tracking": {"actuator_configuration_passed": True, "actuator_metadata_unchanged": True,
            "force_caps_changed": False, "model_parameters_changed": False, "terminal_abort_latched": False},
        "ub4_r6_payload_geometry_state": {"source": "simulation_current_relative_pose_telemetry",
            "extra_object_queries": 0, "full_state_sensor_estimated": False},
        "ub4_r6_original_probes": [],
        "trials": [],
        "ub4_r6_probe_motion": {"policy": "precisely_bound_unregistered_pick_probe_nseg100_v1", "events": [],
            "original_trial_lift_distance_and_hold_and_acceptance_unchanged": True,
            "gripper_force_friction_and_physical_model_changed": False},
        "ub4_r6_postplacement_rgb_reference": {
            "counts": dict.fromkeys(("requests", "commits", "rejections", "extra_render_calls",
                                     "original_base_locate_calls"), 0),
            "events": [], "explicit_R6_entry_binding_active": True,
            "object_world_positions_used_for_control": False, "area_fraction_threshold_changed": False,
            "cached_age_limit_changed": False, "physics_steps_requested_by_component": 0,
            "motion_authorized_by_component": False},
        "ub4_r4_component_configuration": {"nominal_recovery_active": True, "final_failure_recovery_active": True},
        "r3_validation_identity": {"implementation_file": str(validation.ROOT / "main_ub4_9_r6.py")},
        "ub4_r5_component_configuration": {"certified_refined_navigation_active": True, "R4_controller_preserved": False,
            "R4_driver_guard_chain_preserved": True, "protected_refined_exit_execution_active": True}}


def case(implementation, label):
    return {"implementation": implementation, "seed": 123, "mode": "rgb_physical", "single": False,
        "label": label, "hash_seed": 0, "query_delay_ms": 0.}


def run_tests():
    checks = {}
    report = fixture_report()
    checks["explicit_R6_schema_and_components_pass"] = all(validation.component_checks(report).values())
    probed = deepcopy(report)
    probed["ub4_r6_original_probes"] = [{"color": "red", "trial_seq": 1, "task_pick_call": 1,
        "pick_started_time_s": .5, "evidence": {
        "color": "red", "complete_original_probe": True, "time_s": 2.,
        "all_original_conditions_passed": False}}]
    checks["configured_probe_policy_without_actual_invocation_rejected"] = not validation.original_probe_timing_observed(probed)
    event = {"applied": True, "target_color": "red", "effective_n_seg": 100,
        "trial_seq": 1, "task_pick_call": 1, "time_s": 1.,
        "original_native_post_motion_probe_owns_hold_and_verdict": True}
    probed["ub4_r6_probe_motion"]["events"] = [event]
    checks["actual_probe_binding_evidence_preserves_original_failure_verdict"] = validation.original_probe_timing_observed(probed)
    for field, value in (("applied", False), ("target_color", "blue"), ("effective_n_seg", 6),
                         ("effective_n_seg", True), ("time_s", 3.), ("time_s", .25),
                         ("trial_seq", 2), ("task_pick_call", 2),
                         ("trial_seq", True), ("task_pick_call", True),
                         ("original_native_post_motion_probe_owns_hold_and_verdict", False)):
        changed = deepcopy(probed); changed["ub4_r6_probe_motion"]["events"][0][field] = value
        checks["invalid_probe_invocation_rejected_" + field + "_" + str(value)] = not validation.original_probe_timing_observed(changed)
    changed = deepcopy(probed); changed["ub4_r6_original_probes"].append(deepcopy(changed["ub4_r6_original_probes"][0]))
    changed["ub4_r6_original_probes"][1]["task_pick_call"] = 2
    checks["one_timing_event_cannot_cover_two_original_probes"] = not validation.original_probe_timing_observed(changed)
    duplicate = deepcopy(probed); duplicate["ub4_r6_original_probes"] *= 2
    duplicate["ub4_r6_probe_motion"]["events"].append(deepcopy(event))
    checks["same_completed_pick_cannot_be_duplicated_even_with_two_events"] = not validation.original_probe_timing_observed(duplicate)
    interrupted = deepcopy(probed)
    interrupted["ub4_r6_original_probes"][0]["task_pick_call"] = 2
    checks["earlier_same_color_interrupted_pick_event_cannot_cover_later_pick"] = not validation.original_probe_timing_observed(interrupted)
    interrupted["ub4_r6_probe_motion"]["events"].append({**event, "task_pick_call": 2, "time_s": 1.5})
    original_false = deepcopy(interrupted)
    checks["extra_earlier_interrupted_event_allowed_when_current_pick_has_own_timing"] = validation.original_probe_timing_observed(interrupted)
    checks["probe_timing_gate_never_relabels_original_physical_failure"] = interrupted == original_false and interrupted["ub4_r6_original_probes"][0]["evidence"]["all_original_conditions_passed"] is False
    successful = deepcopy(probed)
    successful["trials"] = [{"trial": 1, "target_color": "red", "success": True}]
    successful["summary"] = {"successes": 1}
    checks["failed_original_probe_cannot_prove_successful_trial"] = not validation.original_probe_timing_observed(successful)
    successful["ub4_r6_original_probes"][0]["evidence"]["all_original_conditions_passed"] = True
    checks["successful_trial_requires_same_trial_color_original_successful_probe"] = validation.original_probe_timing_observed(successful)
    no_history = deepcopy(successful); no_history["ub4_r6_original_probes"] = []
    checks["successful_trial_with_all_probe_history_missing_rejected"] = not validation.original_probe_timing_observed(no_history)
    no_history["ub4_r6_probe_motion"]["events"] = []
    checks["successful_trial_with_both_history_and_timing_missing_rejected"] = not validation.original_probe_timing_observed(no_history)
    wrong_trial = deepcopy(successful); wrong_trial["trials"][0]["trial"] = 2
    checks["different_successful_trial_cannot_borrow_another_trial_probe"] = not validation.original_probe_timing_observed(wrong_trial)
    wrong_color = deepcopy(successful); wrong_color["trials"][0]["target_color"] = "blue"
    checks["different_successful_color_cannot_borrow_red_probe"] = not validation.original_probe_timing_observed(wrong_color)
    no_identity = deepcopy(successful); no_identity["ub4_r6_original_probes"][0].pop("trial_seq")
    checks["completed_probe_without_trial_identity_rejected"] = not validation.original_probe_timing_observed(no_identity)
    unknown_complete = deepcopy(probed); unknown_complete["ub4_r6_original_probes"][0]["evidence"].pop("complete_original_probe")
    checks["unknown_probe_completion_cannot_silently_skip_binding"] = not validation.original_probe_timing_observed(unknown_complete)
    for value in (True, float("nan"), 3.):
        changed = deepcopy(probed); changed["ub4_r6_original_probes"][0]["pick_started_time_s"] = value
        checks["invalid_probe_start_rejected_" + str(value)] = not validation.original_probe_timing_observed(changed)
    missing_start = deepcopy(probed); missing_start["ub4_r6_original_probes"][0].pop("pick_started_time_s")
    checks["missing_actual_pick_start_cannot_borrow_earlier_same_key_event"] = not validation.original_probe_timing_observed(missing_start)
    hidden_summary = deepcopy(probed); hidden_summary["summary"] = {"successes": 1}
    checks["positive_summary_cannot_hide_all_successful_trial_records"] = not validation.original_probe_timing_observed(hidden_summary)
    for field, value in (("object_world_positions_used_for_control", True),
                         ("area_fraction_threshold_changed", True), ("cached_age_limit_changed", True),
                         ("physics_steps_requested_by_component", 1), ("motion_authorized_by_component", True)):
        changed = deepcopy(report); changed["ub4_r6_postplacement_rgb_reference"][field] = value
        checks["postplacement_invalid_contract_rejected_" + field] = not validation.component_checks(
            changed)["R6_completed_RGB_reference_epoch_provenance_explicit"]
    for field, value in (("requests", 1), ("extra_render_calls", 1), ("original_base_locate_calls", True)):
        changed = deepcopy(report); changed["ub4_r6_postplacement_rgb_reference"]["counts"][field] = value
        checks["postplacement_invalid_count_rejected_" + field] = not validation.component_checks(
            changed)["R6_completed_RGB_reference_epoch_provenance_explicit"]
    for key in validation.COMPONENT_KEYS:
        changed = deepcopy(report); changed["ub4_r6_component_configuration"].pop(key)
        checks["missing_component_rejected_" + key] = not validation.component_checks(changed)["R6_all_declared_components_active"]
    for key, value, gate in (("terminal_abort_latched", True, "R6_no_unhandled_manipulation_abort"),
            ("no_truth_xy_in_RGB_control", False, "R6_observation_provenance_preserved"),
            ("original_safety_thresholds_changed", True, "R6_original_safety_thresholds_preserved")):
        changed = deepcopy(report); changed["ub4_r6_manipulation"][key] = value
        checks["unsafe_manipulation_field_rejected_" + key] = validation.component_checks(changed)[gate] is False
        changed["ub4_r6_manipulation"].pop(key)
        checks["unknown_manipulation_field_rejected_" + key] = validation.component_checks(changed)[gate] is False
    changed = deepcopy(report); changed["ub4_v9_release"]["version"] = "U-B4.9-R5"
    checks["old_release_cannot_impersonate_R6"] = not validation.component_checks(changed)["R6_actual_release_schema"]
    changed = deepcopy(report); changed["ub4_r6_manipulation"]["pending_replan"] = {"reason": "unresolved"}
    checks["pending_replan_blocks_closed_loop_qualification"] = not validation.component_checks(changed)["R6_no_pending_task_replan"]
    changed["ub4_r6_manipulation"].pop("pending_replan")
    checks["unknown_replan_state_cannot_impersonate_finished_recovery"] = not validation.component_checks(changed)["R6_no_pending_task_replan"]
    for key, value, gate in (
            ("actuator_configuration_passed", False, "R6_arm_compensation_configuration_and_identity_valid"),
            ("actuator_metadata_unchanged", False, "R6_arm_compensation_configuration_and_identity_valid"),
            ("force_caps_changed", True, "R6_arm_compensation_preserves_original_model_and_force_caps"),
            ("model_parameters_changed", True, "R6_arm_compensation_preserves_original_model_and_force_caps"),
            ("terminal_abort_latched", True, "R6_no_unhandled_arm_tracking_abort")):
        changed = deepcopy(report); changed["ub4_r6_arm_tracking"][key] = value
        checks["invalid_arm_tracking_rejected_" + key] = not validation.component_checks(changed)[gate]
        changed["ub4_r6_arm_tracking"].pop(key)
        checks["unknown_arm_tracking_rejected_" + key] = not validation.component_checks(changed)[gate]
    for key, value in (("source", "fixed_rgb"), ("extra_object_queries", 1), ("full_state_sensor_estimated", True)):
        changed = deepcopy(report); changed["ub4_r6_payload_geometry_state"][key] = value
        checks["invalid_payload_state_rejected_" + key] = not validation.component_checks(changed)["R6_current_payload_geometry_source_is_explicit"]
        changed["ub4_r6_payload_geometry_state"].pop(key)
        checks["unknown_payload_state_rejected_" + key] = not validation.component_checks(changed)["R6_current_payload_geometry_source_is_explicit"]
    original = {name: getattr(validation.parent, name) for name in
                ("_original_R3_report_checks", "navigation_checks", "refined_exit_execution_checks")}
    try:
        validation.parent._original_R3_report_checks = lambda *_args: {"SYNTHETIC_original_physics_contract": False}
        validation.parent.navigation_checks = lambda *_args: {"SYNTHETIC_navigation_contract": True}
        validation.parent.refined_exit_execution_checks = lambda *_args: {"SYNTHETIC_protected_exit": True}
        actual = validation.report_checks(report, "rgb_physical", 3, "r3")
        checks["original_physical_failure_retained"] = actual["SYNTHETIC_original_physics_contract"] is False
        checks["R6_subclass_does_not_fake_R5_controller_identity"] = actual["R5_navigation_and_original_driver_guards_preserved"] is True and report["ub4_r5_component_configuration"]["R4_controller_preserved"] is False
        checks["R6_has_distinct_supervision_identity_field"] = actual["actual_R6_candidate_or_R5_baseline_release"] is True and "actual_R5_candidate_or_R4_baseline_release" not in actual
        checks["R6_raw_module_identity_verified"] = actual["actual_R6_or_R5_implementation_module"] is True
        wrong = deepcopy(report); wrong["r3_validation_identity"]["implementation_file"] = str(validation.ROOT / "main_ub4_9_r5.py")
        checks["wrong_raw_module_rejected_even_with_R6_schema"] = validation.report_checks(wrong, "rgb_physical", 3, "r3")["actual_R6_or_R5_implementation_module"] is False
    finally:
        for name, value in original.items(): setattr(validation.parent, name, value)
    proto = {"cases": [case("r2", "baseline"), case("r3", "candidate")],
        "dataset_role": "preregistered_unseen_layouts_not_external_reproduction"}
    power = {"request_succeeded": True, "clear_succeeded": True, "same_thread_clear": True}
    rows = [{"spec": spec, "supervision_passed": True, "strict_wall_passed": True,
        "R6_plan_byte_identity_before_and_after": True, "native_passed": spec["implementation"] == "r3",
        "native_task_complete": True, "native_summary": {"successes": 3}} for spec in proto["cases"]]
    accepted = validation.aggregate(proto, rows, {"passed": True}, power)
    checks["baseline_physical_failure_kept_without_supervision_failure"] = accepted["passed"] and accepted["all_native_cases_qualified_observation"] is False
    for field in ("native_passed", "supervision_passed", "strict_wall_passed", "R6_plan_byte_identity_before_and_after"):
        changed = deepcopy(rows); changed[1][field] = False
        checks["candidate_failure_rejected_" + field] = validation.aggregate(proto, changed, {"passed": True}, power)["passed"] is False
    changed = deepcopy(rows); changed[0]["native_summary"]["successes"] = 4
    checks["paired_object_success_regression_rejected"] = not validation.aggregate(proto, changed, {"passed": True}, power)["passed"]
    changed = deepcopy(rows); changed[0]["spec"]["label"] = "alien"
    checks["same_count_wrong_case_label_rejected"] = not validation.aggregate(proto, changed, {"passed": True}, power)["passed"]
    checks["missing_case_rejected"] = not validation.aggregate(proto, rows[:1], {"passed": True}, power)["passed"]
    checks["unknown_keep_awake_is_not_success"] = not validation.aggregate(proto, rows, {"passed": True}, {})["passed"]
    checks["changed_source_identity_rejected"] = not validation.aggregate(proto, rows, {"passed": False}, power)["passed"]
    normalized = validation.normalize_spec({**case("r3", "safe"), "implementation": "r6"})
    checks["public_R6_alias_explicitly_maps_to_new_module"] = normalized["implementation"] == "r3" and validation.IMPLEMENTATION_MAPPING["r3"] == "main_ub4_9_r6"
    for name, value in (("label", "../escape"), ("hash_seed", -1), ("query_delay_ms", float("nan")), ("single", 1)):
        try: validation.normalize_spec({**case("r3", "safe"), name: value})
        except ValueError: checks["invalid_spec_rejected_" + name] = True
        else: checks["invalid_spec_rejected_" + name] = False
    original_checks = validation._old_supervision_checks
    try:
        validation._old_supervision_checks = lambda *_args: {"native_R5_annotation_valid": False, "owned_PID": True}
        native = {"report_processing_valid": True}
        result = validation.native_supervision_checks(native, {})
        checks["private_legacy_annotation_not_forged_on_R6_native"] = all(result.values()) and "native_R5_annotation_valid" not in result and native == {"report_processing_valid": True}
    finally: validation._old_supervision_checks = original_checks
    validation.configure_private_helpers("SYNTHETIC_no_process")
    checks["wrapper_case_reuses_new_verifier_and_new_runner_path"] = validation.helpers.wrapper_case.__globals__["verify_plan"] is validation.verify_plan and validation.helpers.__file__ == str(Path(validation.__file__).resolve())
    checks["native_launch_tracker_targets_only_new_R6_worker"] = str(validation.helpers.NativeLaunchTracker(None, "ignored").runner_path) == str(Path(validation.__file__).resolve())
    checks["private_worker_alias_mapping_is_R5_R6"] = validation.worker.__globals__["IMPLEMENTATION_MAPPING"] == validation.IMPLEMENTATION_MAPPING and validation.engine.RELEASES == validation.IMPLEMENTATION_MAPPING
    checks["private_native_source_hash_lifecycle_uses_R6_closure"] = validation.engine.source_snapshot is validation.source_snapshot and validation.engine.run_case.__globals__["source_snapshot"] is validation.source_snapshot
    semantic_fixture = {"ub4_r6_task_search": {"selected": "red"}, "ub4_r6_parking_recovery": [{"postcondition_verified": True}],
        "ub4_r6_observation_map": {"source": "SYNTHETIC_no_robot", "missing_colors": ["blue"]},
        "ub4_r6_arm_tracking": {"actuator_metadata_unchanged": True},
        "ub4_r6_payload_geometry_state": {"source": "simulation_current_relative_pose_telemetry"}}
    checks["same_version_digest_keeps_new_task_search_and_parking_recovery"] = all(
        validation.semantic_payload(semantic_fixture).get(key) == value and validation.decision_physics_payload(semantic_fixture).get(key) == value
        for key, value in semantic_fixture.items())
    archive_protocol = {"source_bundle": "output/SYNTHETIC/source_bundle.zip", "source_bundle_sha256": "a" * 64,
        "source_sha256": {"SYNTHETIC_a.py": "b" * 64, "SYNTHETIC_b.py": "c" * 64}}
    archive_members = list(archive_protocol["source_sha256"].items())
    for role in ("observed_development_regression_not_new_test", "preregistered_unseen_layouts_not_external_reproduction"):
        checks["exact_source_bundle_required_and_valid_for_" + role] = all(validation.source_bundle_checks(
            {**archive_protocol, "dataset_role": role}, "a" * 64, archive_members).values())
    missing = {**archive_protocol}; missing.pop("source_bundle")
    checks["hash_only_legacy_development_not_upgraded_to_archived_source"] = not all(validation.source_bundle_checks(missing, None, None).values())
    checks["changed_bundle_bytes_rejected"] = not all(validation.source_bundle_checks(archive_protocol, "d" * 64, archive_members).values())
    checks["changed_archived_file_rejected_even_if_archive_digest_matches"] = not all(validation.source_bundle_checks(
        archive_protocol, "a" * 64, [("SYNTHETIC_a.py", "d" * 64), archive_members[1]]).values())
    checks["missing_archived_source_member_rejected"] = not all(validation.source_bundle_checks(archive_protocol, "a" * 64, archive_members[:1]).values())
    checks["duplicate_archived_source_member_rejected"] = not all(validation.source_bundle_checks(archive_protocol, "a" * 64, archive_members + archive_members[:1]).values())
    checks["extra_undeclared_source_member_rejected"] = not all(validation.source_bundle_checks(archive_protocol, "a" * 64,
        archive_members + [("SYNTHETIC_extra.py", "e" * 64)]).values())
    closure = validation.local_source_closure()
    checks["original_R5_protocol_and_sidecar_are_explicit_runtime_data_roots"] = all(
        path.relative_to(validation.ROOT).as_posix() in closure for path in
        (validation.OLD_PROTOCOL, validation.OLD_PROTOCOL.with_suffix(".sha256")))
    return {"schema_version": 1, "passed": all(checks.values()), "checks": checks,
        "scope": "synthetic pure contracts and private-module wiring; no model/environment/physics/process/future-seed generation",
        "validator_sha256": validation.sha(validation.__file__), "test_sha256": validation.sha(__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_tests()
    validation.save(validation.project_path(args.output), result)
    print({"passed": result["passed"], "check_count": len(result["checks"]), "failed": [key for key, value in result["checks"].items() if not value]})
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
