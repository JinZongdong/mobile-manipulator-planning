"""R5/R6 development and preregistered paired validation with strict supervision.

Only this new adapter's private module objects are rebound. Original robot,
validation, evidence and process-helper files remain unchanged. Development
runs are observed regressions, never new holdout or external reproduction.
Older development protocols without a source bundle retain their historical
hash-only evidence status; this adapter never reconstructs or upgrades them.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parent
RELEASE = "U-B4.9-R6-candidate"
IMPLEMENTATION_MAPPING = {"r2": "main_ub4_9_r5", "r3": "main_ub4_9_r6"}
PUBLIC_TO_ENGINE = {"r5": "r2", "r6": "r3"}
BUDGET_S = 1800.0
OLD_PROTOCOL = ROOT / "output/research/ub4_r5/paired_holdout/protocol.json"
OLD_PROTOCOL_SHA256 = "3937449561f62a46c6fd6e50011e3fc83b1b86713006bd6bbf05046447a4a17d"
OLD_HELPERS = {
    "controlled_replay_r5.py": "48f8904f9123250c51428008573a248ad8cec86a66dd2208d4810374eef3c3c3",
    "validate_controlled_replay_r5.py": "90a2594e75f6c999ce91e4b02f64aa12edc58d61239764bf3b5d5937162f0817",
}
COMPONENT_KEYS = (
    "full_end_effector_geometry_active", "manipulation_step_guard_active", "task_geometry_gate_active",
    "R4_nominal_recovery_preserved", "R4_final_failure_recovery_preserved", "R5_navigation_recovery_preserved",
    "model_based_arm_bias_compensation_active", "current_payload_relative_geometry_active",
    "qualified_native_RGB_adapter_active", "verified_empty_pick_feedback_recovery_active",
    "native_retry_navigation_and_target_handoff_active",
    "exact_current_pose_no_extra_turn_active",
    "verified_native_pick_arrival_precision_active",
    "bounded_original_probe_timing_active",
    "empty_original_resolution_lattice_phase_active",
    "exact_geometric_reference_memo_active",
    "explicit_fixed_transport_binding_active",
    "exact_native_clearance_table_active",
    "completed_RGB_placement_reference_epoch_active",
    "known_payload_lattice_phase_context_active",
    "payload_centered_release_reference_active",
    "failed_probe_stricter_precision_inputs_active",
    "postrelease_navigation_clearance_prevention_active",
    "actual_empty_legacy_body_axis_exit_active", "legacy_escape_per_step_Nav_guard_active",
)
# These entry points are loaded dynamically; AST imports alone cannot find them.
DYNAMIC_ROOTS = (
    "main_ub4_9_r5.py", "main_ub4_9_r6.py", "task_manipulation_r6.py",
    "manipulation_geometry_r6.py", "manipulation_guard_r6.py", "run_project_ub4_r6.py",
    "validate_manipulation_geometry_r6.py", "validate_manipulation_guard_r6.py",
    "validate_manipulation_integration_r6.py", "probe_validation_supervision_r6.py",
    "validate_manipulation_observation_r6.py",
    "validate_release_pose_r6.py",
    "validate_release_fk_integration_r6.py",
    "validate_release_center_r6.py", "validate_inner_parking_order_r6.py",
    "output/research/ub4_r6/fixtures/release_pose_v5_fk_fixture.json",
    "validate_arm_tracking_r6.py", "validate_payload_geometry_state_r6.py",
    "validate_rgb_visibility_r6.py", "validate_rgb_perception_r6.py",
    "validate_recovery_task_session_r6.py", "validate_pick_feedback_recovery_r6.py",
    "validate_rgb_feedback_binding_r6.py",
    "validate_pick_navigation_recovery_r6.py", "validate_verified_arrival_state_r6.py",
    "validate_exact_zero_turn_r6.py",
    "validate_recovery_noop_integration_r6.py",
    "validate_pick_arrival_precision_r6.py",
    "validate_probe_motion_r6.py", "validate_probe_entry_binding_r6.py",
    "validate_nav_phase_lattice_r6.py",
    "validate_coarse_goal_alias_r6.py",
    "validate_strict_parking_precision_r6.py",
    "validate_departure_readiness_r6.py",
    "validate_legacy_body_axis_exit_r6.py",
    "output/research/ub4_r6/fixtures/nav_phase_lattice_406_reference.py",
    "validate_phase_payload_context_r6.py",
    "validate_geometric_astar_memo_r6.py", "validate_sat_projection_r6.py",
    "output/research/ub4_r6/fixtures/geometry_reference_949_r6.py",
    "validate_transport_policy_r6.py", "validate_transport_entry_binding_r6.py",
    "validate_clearance_penalty_precompute_r6.py",
    "validate_recovery_observation_refresh_r6.py",
    "validate_partial_route_pose_replan_r6.py",
    "validate_postplacement_rgb_epoch_r6.py", "validate_postplacement_entry_binding_r6.py",
    "validation_ub4_r6.py", "validate_validation_ub4_r6.py", "validation_ub4_r5.py",
    "validation_ub4_r4.py", "validation_ub4_r3.py", *OLD_HELPERS,
)


def _private(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


parent = _private("_r6_private_R5_adapter", "validation_ub4_r5.py")
helpers = _private("_r6_private_reviewed_process_helpers", "controlled_replay_r5.py")
engine = parent.engine
_native_run_case = parent._process_run_case
_old_supervision_checks = helpers.native_supervision_checks
_tracker_class = helpers.NativeLaunchTracker
sha, read_json, save, now, project_path = engine.sha, engine.read_json, engine.save, engine.now, engine.project_path
MODES = engine.MODES


def normalize_spec(value):
    spec = deepcopy(value)
    spec["implementation"] = PUBLIC_TO_ENGINE.get(spec.get("implementation"), spec.get("implementation"))
    required = ("implementation", "seed", "mode", "single", "label", "hash_seed", "query_delay_ms")
    if any(name not in spec for name in required):
        raise ValueError("Case specification is incomplete")
    if spec["implementation"] not in IMPLEMENTATION_MAPPING or spec["mode"] not in MODES:
        raise ValueError("Unknown implementation or perception/transport mode")
    import re
    if not isinstance(spec["label"], str) or re.fullmatch(r"[A-Za-z0-9_-]+", spec["label"]) is None:
        raise ValueError("Label must be a filename-safe ASCII identifier")
    if type(spec["single"]) is not bool or type(spec["seed"]) is not int or spec["seed"] < 0:
        raise ValueError("Invalid single-target flag or random seed")
    if type(spec["hash_seed"]) is not int or not 0 <= spec["hash_seed"] <= 4294967295:
        raise ValueError("Invalid Python hash seed")
    delay = spec["query_delay_ms"]
    if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or not 0 <= delay < 1000:
        raise ValueError("Query delay must be finite and within [0,1000) ms")
    return spec


def old_source_pins():
    if sha(OLD_PROTOCOL) != OLD_PROTOCOL_SHA256:
        raise RuntimeError("Original R5 protocol changed")
    if OLD_PROTOCOL.with_suffix(".sha256").read_text(encoding="ascii").strip() != OLD_PROTOCOL_SHA256:
        raise RuntimeError("Original R5 protocol sidecar changed")
    pins = read_json(OLD_PROTOCOL)["source_sha256"]
    if len(pins) != 339:
        raise RuntimeError("Original 339-file source/evidence identity changed")
    return pins


def local_source_closure():
    pending = [ROOT / name for name in DYNAMIC_ROOTS]
    found = set(old_source_pins())
    # The original protocol cannot list its own bytes in its 339-file map.
    # R6 reads it at startup, so it is a separate required runtime-data root.
    found.update(path.relative_to(ROOT).as_posix() for path in (OLD_PROTOCOL, OLD_PROTOCOL.with_suffix(".sha256")))
    walked = set()
    while pending:
        path = pending.pop().resolve()
        if path in walked:
            continue
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(path)
        walked.add(path)
        found.add(path.relative_to(ROOT).as_posix())
        if path.suffix == ".py":
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
                names = ([item.name for item in node.names] if isinstance(node, ast.Import)
                         else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
                for name in names:
                    child = ROOT / (name.split(".")[0] + ".py") if name else None
                    if child is not None and child.is_file() and child.resolve() not in walked:
                        pending.append(child)
    return found


def source_snapshot(implementation="r3"):
    values = {name: sha(ROOT / name) for name in sorted(local_source_closure())}
    for name, expected in {**old_source_pins(), **OLD_HELPERS}.items():
        if values.get(name) != expected:
            raise RuntimeError("Frozen original source/evidence changed: " + name)
    return values


def original_probe_timing_observed(report):
    """A configured policy cannot substitute for its actual invocation.

    Each completed original physical probe needs a distinct preceding timing
    event from the SAME trial, color and native pick call. Extra interrupted
    attempts are allowed but cannot stand in for a different completed pick.
    A successful trial also needs an original successful probe; this check
    never changes its recorded physical verdict.
    """
    history = report.get("ub4_r6_original_probes")
    motion = report.get("ub4_r6_probe_motion")
    if (not isinstance(history, list) or not isinstance(motion, dict)
            or motion.get("policy") != "precisely_bound_unregistered_pick_probe_nseg100_v1"
            or motion.get("original_trial_lift_distance_and_hold_and_acceptance_unchanged") is not True
            or motion.get("gripper_force_friction_and_physical_model_changed") is not False
            or not isinstance(motion.get("events"), list)):
        return False
    trials = report.get("trials")
    if not isinstance(trials, list):
        return False
    successful_trials = set()
    for trial in trials:
        if not isinstance(trial, dict) or type(trial.get("success")) is not bool:
            return False
        if trial["success"]:
            seq, color = trial.get("trial"), trial.get("target_color")
            if type(seq) is not int or seq < 1 or color not in ("red", "blue", "yellow"):
                return False
            trial_key = (seq, color)
            if trial_key in successful_trials:
                return False
            successful_trials.add(trial_key)
    summary = report.get("summary")
    if isinstance(summary, dict) and "successes" in summary:
        if type(summary["successes"]) is not int or summary["successes"] != len(successful_trials):
            return False
    events = motion["events"]
    used = set()
    completed_picks, successful_probes = set(), set()
    for row in history:
        if not isinstance(row, dict) or not isinstance(row.get("evidence"), dict):
            return False
        evidence = row["evidence"]
        if evidence.get("complete_original_probe") is False:
            continue
        seq, call = row.get("trial_seq"), row.get("task_pick_call")
        color, finished = row.get("color"), evidence.get("time_s")
        started = row.get("pick_started_time_s")
        if (evidence.get("complete_original_probe") is not True
                or type(evidence.get("all_original_conditions_passed")) is not bool
                or type(seq) is not int or seq < 1 or type(call) is not int or call < 1
                or color not in ("red", "blue", "yellow") or evidence.get("color") != color
                or isinstance(started, bool) or not isinstance(started, (int, float))
                or not math.isfinite(started) or started < 0.
                or isinstance(finished, bool) or not isinstance(finished, (int, float))
                or not math.isfinite(finished) or finished < started):
            return False
        pick_key = (seq, color, call)
        if pick_key in completed_picks:
            return False
        completed_picks.add(pick_key)
        matched = None
        for index, event in enumerate(events):
            if index in used or not isinstance(event, dict):
                continue
            stamp, segments = event.get("time_s"), event.get("effective_n_seg")
            if (event.get("applied") is True and event.get("target_color") == color
                    and type(event.get("trial_seq")) is int and event["trial_seq"] == seq
                    and type(event.get("task_pick_call")) is int and event["task_pick_call"] == call
                    and type(segments) is int and segments >= 100
                    and not isinstance(stamp, bool) and isinstance(stamp, (int, float))
                    and math.isfinite(stamp) and started <= stamp <= finished
                    and event.get("original_native_post_motion_probe_owns_hold_and_verdict") is True):
                matched = index
                break
        if matched is None:
            return False
        used.add(matched)
        if evidence["all_original_conditions_passed"]:
            successful_probes.add((seq, color))
    return successful_trials <= successful_probes


def component_checks(report):
    configuration = report.get("ub4_r6_component_configuration")
    manipulation = report.get("ub4_r6_manipulation")
    arm_tracking = report.get("ub4_r6_arm_tracking")
    payload_state = report.get("ub4_r6_payload_geometry_state")
    release = report.get("ub4_v9_release")
    epoch = report.get("ub4_r6_postplacement_rgb_reference")
    counts = epoch.get("counts") if isinstance(epoch, dict) else None
    epoch_counts = bool(isinstance(counts, dict) and all(
        type(counts.get(name)) is int and counts[name] >= 0 for name in
        ("requests", "commits", "rejections", "extra_render_calls", "original_base_locate_calls")))
    return {
        "R6_actual_release_schema": report.get("report_schema_version") == 24 and
            report.get("software_variant") == "ub4_9_r6_manipulation_geometry_and_contact_recovery" and
            isinstance(release, dict) and release.get("version") == "U-B4.9-R6" and
            release.get("scientific_method") == "U-B4.9" and release.get("mechanics_core") == "U-B4.4-frozen",
        "R6_all_declared_components_active": isinstance(configuration, dict) and
            all(configuration.get(name) is True for name in COMPONENT_KEYS),
        "R6_manipulation_telemetry_explicit": isinstance(manipulation, dict) and
            isinstance(manipulation.get("policy"), str) and bool(manipulation["policy"].strip()) and
            isinstance(manipulation.get("events"), list) and all(isinstance(event, dict) for event in manipulation["events"]),
        "R6_no_unhandled_manipulation_abort": isinstance(manipulation, dict) and
            manipulation.get("terminal_abort_latched") is False,
        "R6_no_pending_task_replan": isinstance(manipulation, dict) and
            "pending_replan" in manipulation and manipulation["pending_replan"] is None,
        "R6_observation_provenance_preserved": isinstance(manipulation, dict) and
            manipulation.get("no_truth_xy_in_RGB_control") is True,
        "R6_original_safety_thresholds_preserved": isinstance(manipulation, dict) and
            manipulation.get("original_safety_thresholds_changed") is False,
        "R6_original_probe_motion_has_actual_invocation_evidence": original_probe_timing_observed(report),
        "R6_completed_RGB_reference_epoch_provenance_explicit": isinstance(epoch, dict) and
            epoch_counts and counts["requests"] == counts["commits"] + counts["rejections"] and
            counts["original_base_locate_calls"] <= counts["extra_render_calls"] <= counts["requests"] and
            epoch.get("explicit_R6_entry_binding_active") is True and
            epoch.get("object_world_positions_used_for_control") is False and
            epoch.get("area_fraction_threshold_changed") is False and
            epoch.get("cached_age_limit_changed") is False and
            epoch.get("physics_steps_requested_by_component") == 0 and
            epoch.get("motion_authorized_by_component") is False and
            isinstance(epoch.get("events"), list),
        "R6_arm_compensation_configuration_and_identity_valid": isinstance(arm_tracking, dict) and
            arm_tracking.get("actuator_configuration_passed") is True and
            arm_tracking.get("actuator_metadata_unchanged") is True,
        "R6_arm_compensation_preserves_original_model_and_force_caps": isinstance(arm_tracking, dict) and
            arm_tracking.get("force_caps_changed") is False and arm_tracking.get("model_parameters_changed") is False,
        "R6_no_unhandled_arm_tracking_abort": isinstance(arm_tracking, dict) and
            arm_tracking.get("terminal_abort_latched") is False,
        "R6_current_payload_geometry_source_is_explicit": isinstance(payload_state, dict) and
            payload_state.get("source") == "simulation_current_relative_pose_telemetry" and
            type(payload_state.get("extra_object_queries")) is int and payload_state["extra_object_queries"] == 0 and
            payload_state.get("full_state_sensor_estimated") is False,
    }


def report_checks(report, mode, expected_targets=3, implementation="r2"):
    implementation = PUBLIC_TO_ENGINE.get(implementation, implementation)
    identity = report.get("r3_validation_identity")
    module_file = identity.get("implementation_file") if isinstance(identity, dict) else None
    actual_module = isinstance(module_file, str) and implementation in IMPLEMENTATION_MAPPING and Path(module_file).resolve() == (
        ROOT / (IMPLEMENTATION_MAPPING[implementation] + ".py")).resolve()
    if implementation == "r2":
        checks = parent.report_checks(report, mode, expected_targets, "r3")
        valid_release = checks.pop("actual_R5_candidate_or_R4_baseline_release", False)
        checks["actual_R6_candidate_or_R5_baseline_release"] = valid_release
        checks["actual_R6_or_R5_implementation_module"] = actual_module
        return checks
    if implementation != "r3":
        raise ValueError("Unknown R5/R6 implementation alias")
    # This is the original R3 physical and RGB contract, with no R5-version impersonation.
    checks = parent._original_R3_report_checks(report, mode, expected_targets, "r3")
    recovery = report.get("ub4_r4_component_configuration")
    checks["R4_both_declared_recovery_components_active"] = isinstance(recovery, dict) and all(
        recovery.get(name) is True for name in ("nominal_recovery_active", "final_failure_recovery_active"))
    navigation = report.get("ub4_r5_component_configuration")
    checks["R5_navigation_and_original_driver_guards_preserved"] = isinstance(navigation, dict) and all(
        navigation.get(name) is True for name in ("certified_refined_navigation_active",
            "R4_driver_guard_chain_preserved", "protected_refined_exit_execution_active"))
    checks.update(parent.navigation_checks(report.get("ub4_r5_navigation_recovery")))
    checks.update(parent.refined_exit_execution_checks((report.get("planning") or {}).get("refined_exit_execution"),
                                                       report.get("ub4_r5_navigation_recovery")))
    checks.update(component_checks(report))
    from departure_readiness_r6 import departure_report_checks
    checks.update(departure_report_checks(report, rgb=mode == "rgb_physical"))
    from legacy_body_axis_exit_r6 import legacy_exit_report_checks
    checks.update(legacy_exit_report_checks(report))
    checks["actual_R6_candidate_or_R5_baseline_release"] = checks["R6_actual_release_schema"]
    checks["actual_R6_or_R5_implementation_module"] = actual_module
    return checks


def semantic_payload(report):
    return {**parent.semantic_payload(report), **{key: parent.parent._semantic_clean(report.get(key)) for key in
        ("ub4_r6_manipulation", "ub4_r6_component_configuration", "ub4_r6_task_search", "ub4_r6_parking_recovery", "ub4_r6_pick_recovery", "ub4_r6_observation_map",
         "ub4_r6_arm_tracking", "ub4_r6_payload_geometry_state", "ub4_r6_release_height",
         "ub4_r6_rgb_visibility", "ub4_r6_pick_feedback_recovery", "ub4_r6_pick_navigation_recovery",
         "ub4_r6_original_probes", "ub4_r6_pick_action_revalidations", "ub4_r6_exact_no_rotation",
         "ub4_r6_native_arrival_precision", "ub4_r6_probe_motion", "ub4_r6_lattice_phase",
         "ub4_r6_geometric_reference_memo", "ub4_r6_fixed_transport_policy",
          "ub4_r6_clearance_penalty_table", "ub4_r6_postplacement_rgb_reference", "ub4_r6_departure_readiness", "ub4_r6_legacy_empty_exit")}}


def decision_physics_payload(report):
    # Geometry filtering intentionally changes decisions. This digest is for exact
    # same-version repeats, never an equality requirement between R5 and R6.
    return {**parent.decision_physics_payload(report), **{key: parent.parent._semantic_clean(report.get(key)) for key in
        ("ub4_r6_manipulation", "ub4_r6_task_search", "ub4_r6_parking_recovery", "ub4_r6_pick_recovery", "ub4_r6_observation_map",
         "ub4_r6_arm_tracking", "ub4_r6_payload_geometry_state", "ub4_r6_release_height",
         "ub4_r6_rgb_visibility", "ub4_r6_pick_feedback_recovery", "ub4_r6_pick_navigation_recovery",
         "ub4_r6_original_probes", "ub4_r6_pick_action_revalidations", "ub4_r6_exact_no_rotation",
         "ub4_r6_native_arrival_precision", "ub4_r6_probe_motion", "ub4_r6_lattice_phase",
         "ub4_r6_geometric_reference_memo", "ub4_r6_fixed_transport_policy",
         "ub4_r6_clearance_penalty_table", "ub4_r6_postplacement_rgb_reference", "ub4_r6_departure_readiness", "ub4_r6_legacy_empty_exit")}}


def source_bundle_checks(protocol, actual_digest, members):
    """Pure byte-identity contract, shared by development and formal roles."""
    expected = protocol.get("source_sha256")
    recorded_digest = protocol.get("source_bundle_sha256")
    recorded = (isinstance(protocol.get("source_bundle"), str) and bool(protocol["source_bundle"])
        and isinstance(recorded_digest, str) and len(recorded_digest) == 64
        and all(char in "0123456789abcdef" for char in recorded_digest))
    records = members if isinstance(members, list) else []
    names = [name for name, _ in records]
    return {"source_bundle_recorded": recorded,
        "source_bundle_byte_identity": recorded and actual_digest == recorded_digest,
        "source_bundle_exact_declared_members": bool(isinstance(expected, dict) and expected and members is not None
            and len(names) == len(set(names)) == len(expected) and set(names) == set(expected)),
        "source_bundle_declared_file_bytes": bool(isinstance(expected, dict) and expected and members is not None
            and dict(records) == expected)}


def inspect_source_bundle(protocol):
    """Read archived bytes only; never extract or repair a historical bundle."""
    try:
        bundle = project_path(protocol["source_bundle"])
        actual = sha(bundle)
        members = []
        with zipfile.ZipFile(bundle) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    raise ValueError("Source bundles contain exactly declared files")
                digest = hashlib.sha256()
                with archive.open(info) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                members.append((info.filename, digest.hexdigest()))
        return source_bundle_checks(protocol, actual, members)
    except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile):
        return source_bundle_checks(protocol, None, None)


def verify(path):
    path = project_path(path)
    protocol = read_json(path)
    current = source_snapshot()
    cases = protocol.get("cases", [])
    normalized = [normalize_spec(spec) for spec in cases]
    checks = {
        "R6_release_and_explicit_alias_mapping": protocol.get("release") == RELEASE and
            protocol.get("implementation_mapping") == IMPLEMENTATION_MAPPING,
        "source_identity": protocol.get("source_sha256") == current,
        "original_339_files_and_reviewed_helpers_preserved": all(current.get(name) == value for name, value in old_source_pins().items()),
        "original_protocol_byte_identity": protocol.get("parent_R5_protocol_sha256") == OLD_PROTOCOL_SHA256,
        "strict_1800_seconds_includes_wrapper_startup_and_exit": protocol.get("timeout_s_per_case") == BUDGET_S,
        "protocol_sidecar": path.with_suffix(".sha256").read_text(encoding="ascii").strip() == sha(path),
        "explicit_nonempty_unique_cases": bool(cases) and cases == normalized and
            len({spec["label"] for spec in cases}) == len(cases),
        "role_is_explicit": protocol.get("dataset_role") in (
            "observed_development_regression_not_new_test", "preregistered_unseen_layouts_not_external_reproduction"),
    }
    checks.update(inspect_source_bundle(protocol))
    if protocol.get("dataset_role") == "preregistered_unseen_layouts_not_external_reproduction":
        pairs = {}
        for spec in cases:
            pairs.setdefault((spec["seed"], spec["mode"]), set()).add(spec["implementation"])
        checks["each_holdout_layout_paired_R5_R6"] = all(value == {"r2", "r3"} for value in pairs.values()) and len(cases) == 2 * len(pairs)
    return {"passed": all(checks.values()), "checks": checks, "protocol_sha256": sha(path),
        "legacy_development_without_source_bundle": protocol.get("dataset_role") == "observed_development_regression_not_new_test"
            and not protocol.get("source_bundle"),
        "historical_protocol_or_evidence_modified": False}


def supervisor_source_hashes():
    names = ("validation_ub4_r6.py", "validate_validation_ub4_r6.py", *OLD_HELPERS)
    values = {name: sha(ROOT / name) for name in names}
    if any(values[name] != expected for name, expected in OLD_HELPERS.items()):
        raise RuntimeError("Reviewed process helpers changed")
    return values


def verify_plan(path, runner=None):
    path = project_path(path)
    plan = read_json(path)
    protocol_path = project_path(plan["reference_protocol"])
    identity = verify(protocol_path)
    protocol = read_json(protocol_path)
    checks = {"protocol_identity": identity["passed"], "protocol_byte_pin": sha(protocol_path) == plan["reference_protocol_sha256"],
        "guard_identity": plan["guard_source_sha256"] == supervisor_source_hashes(),
        "exact_protocol_cases": plan["cases"] == protocol["cases"],
        "plan_directory_binding": path.parent == project_path(plan["output_root"]),
        "strict_budget": plan.get("wall_budget_s_per_case") == BUDGET_S and plan.get("native_timeout_s_per_case") == BUDGET_S,
        "role_binding": plan.get("role") == protocol["dataset_role"]}
    return {"passed": all(checks.values()), "checks": checks}


def native_supervision_checks(native, completion):
    # Reuse the reviewed owned-PID/token/exit checks without inventing an R5
    # annotation on an R6 native result. Everything else stays unchanged.
    checks = _old_supervision_checks(native, completion)
    checks.pop("native_R5_annotation_valid", None)
    checks["native_R6_adapter_report_processed"] = isinstance(native, dict) and native.get("report_processing_valid") is True
    return checks


def native_runner():
    return SimpleNamespace(engine=engine, run_case=_native_run_case, verify=verify)


def configure_private_helpers(role):
    helpers.__file__ = str(Path(__file__).resolve())
    helpers.ROLE = role
    helpers.load_runner = native_runner
    helpers.verify_plan = verify_plan
    helpers.source_hashes = supervisor_source_hashes
    helpers.NativeLaunchTracker = lambda original, _old_path: _tracker_class(original, Path(__file__).resolve())
    helpers.native_supervision_checks = native_supervision_checks
    helpers.NATIVE_SUPERVISION_CHECKS = tuple(
        "actual_R6_candidate_or_R5_baseline_release" if name == "actual_R5_candidate_or_R4_baseline_release" else name
        for name in helpers.NATIVE_SUPERVISION_CHECKS)
    if "actual_R6_or_R5_implementation_module" not in helpers.NATIVE_SUPERVISION_CHECKS:
        helpers.NATIVE_SUPERVISION_CHECKS += ("actual_R6_or_R5_implementation_module",)


def aggregate(protocol, rows, identity, power):
    expected = {spec["label"]: spec for spec in protocol["cases"]}
    observed = {row["spec"]["label"]: row for row in rows}
    candidate = [row for row in rows if row["spec"]["implementation"] == "r3"]
    candidate_expected = [spec for spec in protocol["cases"] if spec["implementation"] == "r3"]
    pair_comparisons = []
    for row in candidate:
        baseline = next((other for other in rows if other["spec"]["implementation"] == "r2" and
            all(other["spec"].get(key) == row["spec"].get(key) for key in ("seed", "mode", "single", "hash_seed", "query_delay_ms"))), None)
        if baseline is not None:
            first = (baseline.get("native_summary") or {}).get("successes")
            second = (row.get("native_summary") or {}).get("successes")
            pair_comparisons.append({"seed": row["spec"]["seed"], "mode": row["spec"]["mode"],
                "baseline_successes": first, "candidate_successes": second,
                "object_successes_not_lower": type(first) is int and type(second) is int and second >= first,
                "layout_completion_not_lower": not bool(baseline.get("native_task_complete")) or row.get("native_task_complete") is True})
    checks = {"frozen_source_identity": identity.get("passed") is True,
        "all_requested_cases_recorded_once": len(rows) == len(expected) == len(observed) and set(observed) == set(expected) and
            all(observed[label]["spec"] == spec for label, spec in expected.items() if label in observed),
        "all_case_identity_and_owned_cleanup_passed": len(rows) == len(expected) and all(row.get("supervision_passed") is True for row in rows),
        "all_strict_outer_1800_second_walls_passed": len(rows) == len(expected) and all(row.get("strict_wall_passed") is True for row in rows),
        "plan_bytes_unchanged_across_every_case": len(rows) == len(expected) and all(row.get("R6_plan_byte_identity_before_and_after") is True for row in rows),
        "all_R6_layouts_and_safety_qualified": len(candidate) == len(candidate_expected) > 0 and all(row.get("native_passed") is True for row in candidate),
        "paired_object_and_layout_success_not_lower": all(item["object_successes_not_lower"] and item["layout_completion_not_lower"] for item in pair_comparisons),
        "temporary_keep_awake_requested_and_cleared": all(power.get(name) is True for name in ("request_succeeded", "clear_succeeded", "same_thread_clear"))}
    if protocol["dataset_role"] == "preregistered_unseen_layouts_not_external_reproduction":
        checks["all_R6_cases_have_matching_R5_baseline"] = len(pair_comparisons) == len(candidate_expected)
    return {"schema_version": 1, "release": RELEASE, "dataset_role": protocol["dataset_role"],
        "implementation_mapping": IMPLEMENTATION_MAPPING, "complete": len(rows) == len(expected),
        "expected_case_count": len(expected), "completed_case_count": len(rows),
        "native_qualified_count": sum(row.get("native_passed") is True for row in rows),
        "strict_wall_passed_count": sum(row.get("strict_wall_passed") is True for row in rows),
        "all_native_cases_qualified_observation": len(rows) == len(expected) and all(row.get("native_passed") is True for row in rows),
        "baseline_failure_is_not_supervision_failure": True, "pair_comparisons": pair_comparisons,
        "checks": checks, "passed": all(checks.values()), "rows": rows}


def run(plan_path, expected_plan_sha256):
    plan_path = project_path(plan_path)
    if sha(plan_path) != expected_plan_sha256 or not verify_plan(plan_path)["passed"]:
        raise RuntimeError("Plan byte/source identity did not match before launch")
    plan = read_json(plan_path)
    out = project_path(plan["output_root"])
    progress_path = out / "progress.json"
    if progress_path.exists():
        raise FileExistsError("Never overwrite or resume opened R6 runs")
    configure_private_helpers(plan["role"])
    progress = {"schema_version": 1, "release": RELEASE, "role": plan["role"], "complete": False,
        "plan_sha256": expected_plan_sha256, "rows": [], "started_at": now()}
    save(progress_path, progress)
    keep = helpers.TemporarySystemRequired()
    try:
        with keep:
            for spec in plan["cases"]:
                if sha(plan_path) != expected_plan_sha256 or not verify_plan(plan_path)["passed"]:
                    raise RuntimeError("Plan/source changed between case launches")
                outer, native = helpers.run_outer_case(spec, out, plan_path, plan, native_runner())
                outer["R6_plan_byte_identity_before_and_after"] = sha(plan_path) == expected_plan_sha256
                outer["native_summary"] = native.get("summary") if isinstance(native, dict) else None
                outer["native_task_complete"] = native.get("task_complete") if isinstance(native, dict) else None
                progress["rows"].append(outer)
                save(progress_path, progress, exclusive=False)
                if outer.get("supervision_passed") is not True or outer.get("strict_wall_passed") is not True or outer["R6_plan_byte_identity_before_and_after"] is not True:
                    progress["stop_reason"] = "identity_cleanup_or_wall_requires_review"
                    break
    finally:
        progress["finished_at"] = now()
        progress["complete"] = len(progress["rows"]) == len(plan["cases"])
        progress["keep_awake"] = keep.record
        save(progress_path, progress, exclusive=False)
    protocol = read_json(project_path(plan["reference_protocol"]))
    result = aggregate(protocol, progress["rows"], verify(project_path(plan["reference_protocol"])), keep.record)
    result.update(plan_sha256=expected_plan_sha256, finished_at=now(), keep_awake=keep.record,
                  old_safety_failures_reclassified=False, external_reproduction=False)
    save(out / "summary.json", result)
    return result


def _write_protocol(out, cases, role, *, development_audits=None):
    out = project_path(out)
    if out.exists():
        raise FileExistsError("All R6 runs/protocols need a fresh output directory")
    sources = source_snapshot()
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"schema_version": 1, "release": RELEASE, "frozen_at": now(), "dataset_role": role,
        "implementation_mapping": IMPLEMENTATION_MAPPING, "parent_R5_protocol_sha256": OLD_PROTOCOL_SHA256,
        "old_339_source_files_preserved": True, "source_sha256": sources, "timeout_s_per_case": BUDGET_S,
        "cases": [normalize_spec(case) for case in cases], "development_audits": development_audits or [],
        "acceptance": "all R6 tasks and original physics gates; no lower paired object/layout success; all strict walls/identity/cleanup",
        "baseline_success_or_safety_required_for_supervision": False,
        "cross_version_decision_physics_equality_required": False, "external_reproduction_claimed": False}
    # Every new run preserves exact source bytes, including development runs.
    # This does not reconstruct missing bundles for already observed versions.
    bundle = out / "source_bundle.zip"
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in sorted(sources):
            archive.write(ROOT / name, name)
    protocol.update(source_bundle=bundle.relative_to(ROOT).as_posix(), source_bundle_sha256=sha(bundle))
    if not all(inspect_source_bundle(protocol).values()):
        raise RuntimeError("Archived source bytes did not match the declared source snapshot")
    protocol_path = out / "protocol.json"
    save(protocol_path, protocol)
    protocol_path.with_suffix(".sha256").write_text(sha(protocol_path) + "\n", encoding="ascii")
    plan = {"schema_version": 1, "release": RELEASE, "role": role,
        "output_root": out.relative_to(ROOT).as_posix(), "reference_protocol": protocol_path.relative_to(ROOT).as_posix(),
        "reference_protocol_sha256": sha(protocol_path), "guard_source_sha256": supervisor_source_hashes(),
        "cases": deepcopy(protocol["cases"]), "wall_budget_s_per_case": BUDGET_S, "native_timeout_s_per_case": BUDGET_S}
    save(out / "plan.json", plan)
    return {"prepared": True, "executed": False, "protocol": protocol_path.relative_to(ROOT).as_posix(),
        "plan": (out / "plan.json").relative_to(ROOT).as_posix(), "plan_sha256": sha(out / "plan.json")}


def development_audit_binding(path):
    """Recompute development qualification instead of trusting a passed flag."""
    path = project_path(path)
    summary, out = read_json(path), path.parent
    plan_path = out / "plan.json"
    plan = read_json(plan_path)
    protocol = read_json(project_path(plan["reference_protocol"]))
    identity = verify(project_path(plan["reference_protocol"]))
    if (summary.get("release") != RELEASE or summary.get("dataset_role") != "observed_development_regression_not_new_test"
            or summary.get("plan_sha256") != sha(plan_path) or not verify_plan(plan_path)["passed"]):
        raise ValueError("Development identity/plan byte binding failed")
    configure_private_helpers(plan["role"])
    for row in summary.get("rows", []):
        spec = row["spec"]
        label = spec["label"]
        native_path = out / "cases" / (label + ".result.json")
        native = read_json(native_path)
        raw_path = out / "cases" / (label + ".json")
        raw = read_json(raw_path)
        outer_path = out / "outer" / (label + ".outer.result.json")
        outer = read_json(outer_path)
        request = read_json(out / "outer" / (label + ".request.json"))
        wrapper_handshake_path = out / "outer" / (label + ".wrapper.handshake.json")
        wrapper_completion_path = out / "outer" / (label + ".wrapper.complete.json")
        handshake = read_json(wrapper_handshake_path)
        completion = read_json(wrapper_completion_path)
        augmentations = {"native_summary", "native_task_complete", "R6_plan_byte_identity_before_and_after"}
        if ({name: value for name, value in row.items() if name not in augmentations} != outer or
                sha(native_path) != outer.get("native_result_sha256") or
                sha(native_path) != completion.get("native_result_sha256") or
                sha(wrapper_handshake_path) != outer.get("wrapper_handshake_sha256") or
                sha(wrapper_completion_path) != outer.get("wrapper_completion_sha256") or
                completion.get("cleanup_confirmed") is not True or
                sha(raw_path) != native.get("report_sha256") or native.get("spec") != spec or
                request.get("spec") != spec or request.get("plan_sha256") != sha(plan_path) or
                request.get("reference_protocol_sha256") != sha(project_path(plan["reference_protocol"])) or
                native.get("protocol_sha256") != request.get("reference_protocol_sha256")):
            raise ValueError("Development outer/native/raw graph binding failed")
        wrapper_checks = helpers.wrapper_binding_checks(handshake, completion, request, outer["outer_supervision"]["launcher_pid"])
        if not all(wrapper_checks.values()) or not all(native_supervision_checks(native, completion).values()):
            raise ValueError("Development wrapper/native process identity failed")
        raw_checks = report_checks(raw, spec["mode"], 1 if spec["single"] else 3, spec["implementation"])
        final_handshake_path = out / "cases" / (label + ".handshake.json")
        final_handshake = read_json(final_handshake_path)
        expected = {name: spec[name] for name in ("implementation", "seed", "mode", "single", "label", "hash_seed", "query_delay_ms")}
        expected.update(role=plan["role"], protocol_sha256=sha(project_path(plan["reference_protocol"])))
        process_checks = engine.worker_binding_checks(final_handshake, raw.get("r3_validation_identity"),
            expected=expected, run_token=native["run_token"], launcher_pid=native["launcher_pid"],
            handshake_digest=sha(final_handshake_path), runner_digest=protocol["source_sha256"]["validation_ub4_r6.py"])
        if not all(process_checks.values()) or raw.get("seed") != spec["seed"]:
            raise ValueError("Development final raw worker/seed identity failed")
        if any((native.get("checks") or {}).get(name) is not value for name, value in raw_checks.items()):
            raise ValueError("Development native physical checks do not match raw report")
        if (native.get("summary") != raw.get("summary") or row.get("native_summary") != raw.get("summary") or
                row.get("native_task_complete") is not raw_checks["all_requested_targets_complete"] or
                row.get("native_passed") is not native.get("passed")):
            raise ValueError("Development task outcomes do not match native/raw evidence")
    recomputed = aggregate(protocol, summary.get("rows", []), identity, summary.get("keep_awake", {}))
    if (not recomputed["passed"] or summary.get("passed") is not True or
            summary.get("checks") != recomputed["checks"] or not summary.get("complete")):
        raise ValueError("Development qualification did not recompute")
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path), "plan_sha256": sha(plan_path)}


def freeze(args):
    # The root owner runs this only after development is completed. Merely
    # importing/testing this adapter never chooses or inspects future seeds.
    sources = source_snapshot()
    audits = []
    for path in args.development_audit:
        path = project_path(path)
        plan_path = path.parent / "plan.json"
        plan = read_json(plan_path)
        protocol = read_json(project_path(plan["reference_protocol"]))
        if protocol["source_sha256"] != sources:
            raise ValueError("Development evidence belongs to different source/plan bytes")
        audits.append(development_audit_binding(path))
    if not audits:
        raise ValueError("Do not freeze before development is complete")
    observed, _ = engine.historical_seeds()
    selected, cases = set(), []
    generator = random.SystemRandom()
    for mode, count in (("truth_assisted", args.truth_layouts), ("rgb_physical", args.rgb_physical_layouts)):
        for index in range(1, count + 1):
            for _ in range(10000):
                seed = generator.randrange(100000, 2000000000)
                if seed not in observed | selected and not engine.layout_input(seed)["present"]:
                    break
            else:
                raise RuntimeError("Could not select an unseen uncached seed")
            selected.add(seed)
            for public, alias in PUBLIC_TO_ENGINE.items():
                cases.append({"implementation": alias, "seed": seed, "mode": mode, "single": False,
                    "label": f"{mode}_{index:02d}_{public}", "hash_seed": 0, "query_delay_ms": 0.})
    return _write_protocol(args.output_root, cases, "preregistered_unseen_layouts_not_external_reproduction", development_audits=audits)


# These are private in-memory adapters, never modifications to imported public
# validation modules or frozen on-disk implementations.
engine.__file__ = str(Path(__file__).resolve())
engine.RELEASES = dict(IMPLEMENTATION_MAPPING)
engine.run_case = _native_run_case
engine.source_snapshot, engine.report_checks = source_snapshot, report_checks
engine.semantic_payload, engine.decision_physics_payload = semantic_payload, decision_physics_payload
parent.__file__ = str(Path(__file__).resolve())
parent.IMPLEMENTATION_MAPPING = dict(IMPLEMENTATION_MAPPING)
worker = parent.worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("develop")
    dev.add_argument("--implementation", choices=tuple(PUBLIC_TO_ENGINE), default="r6")
    dev.add_argument("--seed", type=int, required=True)
    dev.add_argument("--mode", choices=MODES, required=True)
    dev.add_argument("--single", action="store_true")
    dev.add_argument("--label", required=True)
    dev.add_argument("--hash-seed", type=int, default=0)
    dev.add_argument("--query-delay-ms", type=float, default=0.)
    dev.add_argument("--output-root", type=Path, required=True)
    sealed = sub.add_parser("freeze")
    sealed.add_argument("--output-root", type=Path, required=True)
    sealed.add_argument("--development-audit", type=Path, nargs="+", required=True)
    sealed.add_argument("--truth-layouts", type=int, default=8)
    sealed.add_argument("--rgb-physical-layouts", type=int, default=4)
    checked = sub.add_parser("verify")
    checked.add_argument("--protocol", type=Path, required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--plan", type=Path, required=True)
    execute.add_argument("--expected-plan-sha256", required=True)
    wrapper = sub.add_parser("_case")
    wrapper.add_argument("--request", type=Path, required=True)
    hidden = sub.add_parser("_worker")
    for name in ("implementation", "seed", "mode", "label", "hash-seed", "query-delay-ms"):
        action = next(item for item in dev._actions if item.dest == name.replace("-", "_"))
        hidden.add_argument("--" + name, type=action.type, default=action.default, required=name in ("implementation", "seed", "mode", "label"))
    for name in ("report", "handshake"):
        hidden.add_argument("--" + name, type=Path, required=True)
    for name in ("role", "run-token"):
        hidden.add_argument("--" + name, required=True)
    hidden.add_argument("--protocol-sha256")
    hidden.add_argument("--single", action="store_true")
    args = parser.parse_args()
    if args.command == "_worker":
        worker(args)
        return
    if args.command == "_case":
        request = read_json(project_path(args.request))
        plan = read_json(project_path(request["plan_path"]))
        configure_private_helpers(plan["role"])
        completion = helpers.wrapper_case(project_path(args.request))
        if completion.get("exception") or completion.get("cleanup_confirmed") is not True:
            raise SystemExit(1)
        return
    if args.command == "develop":
        spec = normalize_spec({name: getattr(args, name) for name in
            ("implementation", "seed", "mode", "single", "label", "hash_seed", "query_delay_ms")})
        prepared = _write_protocol(args.output_root, [spec], "observed_development_regression_not_new_test")
        result = run(prepared["plan"], prepared["plan_sha256"])
    elif args.command == "freeze":
        if not all(1 <= count <= 100 for count in (args.truth_layouts, args.rgb_physical_layouts)):
            parser.error("Both layout counts must be within [1,100]")
        result = freeze(args)
    elif args.command == "verify":
        result = verify(args.protocol)
    else:
        result = run(args.plan, args.expected_plan_sha256)
    print(json.dumps({key: value for key, value in result.items() if key not in ("rows", "source_sha256")}, ensure_ascii=True), flush=True)
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
