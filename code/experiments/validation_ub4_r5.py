"""Preregistered R4/R5 navigation-recovery validation; old releases stay frozen.

Public implementations are r4/r5. The inherited process engine retains r2/r3
aliases, explicitly mapped to main_ub4_9_r4/main_ub4_9_r5 in every protocol.
Freeze is disabled until the completed R4 evidence graph is independently pinned.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
R4_PROTOCOL = ROOT / "output/research/ub4_r4/paired_holdout/protocol.json"
R4_PROTOCOL_SHA256 = "d6996131a8179c7cb188096902c9a8709ddc9620060470bc626682e1b058a19d"
R4_ARTIFACT_COUNT = 125
# Deliberately not inferred from an incomplete/live directory. The owner must
# provide the completed, reviewed graph before freezing any R5 test seeds.
R4_ARTIFACT_GRAPH_SHA256 = "c01a1f942ebd0814f76426c23a16c154905c215a984caac80799945094312d32"
RELEASE = "U-B4.9-R5-candidate"
IMPLEMENTATION_MAPPING = {"r2": "main_ub4_9_r4", "r3": "main_ub4_9_r5"}
PUBLIC_TO_ENGINE = {"r4": "r2", "r5": "r3"}
RUNNER_SOURCE = "validation_ub4_r5.py"
NAVIGATION_POLICY = {
    "extra_direction_tiers_deg": [[22.5 + 45. * index for index in range(8)],
                                  [11.25 + 22.5 * index for index in range(16)],
                                  [5.625 + 11.25 * index for index in range(32)]],
    "tier_selection": "first_tier_with_candidates_then_shortest_actual_returned_path",
    "distance_step_m": .01, "max_escape_distance_m": .4, "drawdown_limit_m": .002,
    "max_actual_bridge_distance_m": .4,
    "planning_extra_margin_m": .04, "max_refined_rays": 56, "max_distance_samples": 2240,
    "max_rest_astar_queries": 56, "drawdown_sample_spacing_max_m": .0005,
    "physical_clearance_min_m": .012, "original_escape_absolute_min_m": -.005,
    "arrival_ball_radius_m": .067,
    "arrival_ball_rule": "closed_67mm_ball_disjoint_from_all_closed_occupied_grid_Voronoi_squares_and_inside_map",
    "execution_handoff": "consume_exact_full_gate_query_token_drive_only_bridge_then_replan_within_parent_budget",
    "bridge_representation": "actual_start_directly_to_rest_first_quantized_point",
    "rest_rules": "inherited_fine_grid_Astar_no_diagonal_corner_cut",
}

_spec = importlib.util.spec_from_file_location("_r5_isolated_r4_validation_adapter", ROOT / "validation_ub4_r4.py")
parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent)
engine = parent.engine
_parent_report_checks = parent.report_checks
_original_R3_report_checks = parent._original_report_checks
_parent_semantic_payload = parent.semantic_payload
_parent_verify = parent.verify
_process_run_case = engine.run_case
engine.__file__ = str(Path(__file__).resolve())
engine.RELEASES = dict(IMPLEMENTATION_MAPPING)
MODES = engine.MODES
sha, read_json, save, now, project_path = engine.sha, engine.read_json, engine.save, engine.now, engine.project_path


def preserved_R4_identity():
    # Do not hash the live formal directory before all 24 cases are complete.
    progress_path, summary_path = R4_PROTOCOL.parent / "progress.json", R4_PROTOCOL.parent / "summary.json"
    ready = False
    try:
        ready = (read_json(progress_path).get("complete") is True and summary_path.is_file())
    except (OSError, ValueError, AttributeError):
        pass
    if not ready or R4_ARTIFACT_GRAPH_SHA256 is None:
        return {"passed": False, "formal_complete": ready, "artifact_directory_hashed": False,
            "reason": "Completed R4 evidence graph must be reviewed and pinned before R5 freeze",
            "checks": {"R4_complete_and_reviewed_graph_pinned": False}}
    artifacts = {path.relative_to(ROOT).as_posix(): sha(path)
        for path in sorted(R4_PROTOCOL.parent.rglob("*")) if path.is_file()}
    graph = hashlib.sha256(json.dumps(artifacts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    identity = _parent_verify(R4_PROTOCOL)
    checks = {"R1_R2_R3_R4_frozen_sources_and_protocols": identity["passed"],
        "R4_fixed_protocol": sha(R4_PROTOCOL) == R4_PROTOCOL_SHA256,
        "R4_all_formal_outcomes_preserved": len(artifacts) == R4_ARTIFACT_COUNT and graph == R4_ARTIFACT_GRAPH_SHA256}
    return {"passed": all(checks.values()), "formal_complete": True, "checks": checks,
        "artifact_directory_hashed": True, "artifact_count": len(artifacts), "artifact_graph_sha256": graph,
        "artifact_sha256": artifacts, "protocol_sha256": sha(R4_PROTOCOL)}


def local_source_closure():
    found, walked = set(), set()
    pending = [ROOT / "main_ub4_9_r5.py", Path(__file__).resolve()]
    pending += [ROOT / name for name in ("execution_navigation_ub4_9_r5.py", "validate_r5_exit_execution.py")]
    pending += [path for path in sorted(ROOT.glob("*ub4*r5*.py")) if path.name != "package_ub4_r5.py"]
    while pending:
        path = pending.pop().resolve()
        if path in walked:
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        walked.add(path)
        found.add(path.relative_to(ROOT).as_posix())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
            names = ([item.name for item in node.names] if isinstance(node, ast.Import)
                else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            for name in names:
                path = ROOT / f"{name.split('.')[0]}.py" if name else None
                if path is not None and path.is_file() and path.resolve() not in walked:
                    pending.append(path)
    if (ROOT / "run_project_ub4_r5.ps1").is_file():
        found.add("run_project_ub4_r5.ps1")
    return found


def source_snapshot(implementation="r3"):
    preserved = preserved_R4_identity()
    if not preserved["passed"]:
        raise RuntimeError(preserved)
    found = set(read_json(R4_PROTOCOL)["source_sha256"]) | set(preserved["artifact_sha256"]) | local_source_closure()
    return {name: sha(ROOT / name) for name in sorted(found)}


def _finite(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def navigation_checks(summary):
    if not isinstance(summary, dict):
        return {"R5_navigation_report_available": False}
    invoked, returned, events = summary.get("fallback_invoked_count"), summary.get("geometry_candidate_returned_count"), summary.get("events")
    counts = type(invoked) is int and invoked >= 0 and type(returned) is int and 0 <= returned <= invoked
    shape = counts and isinstance(events, list) and len(events) == invoked
    budgets, certificates, route_status = bool(shape), bool(shape), bool(shape)
    count_returned = 0
    for event in events if isinstance(events, list) else []:
        if not isinstance(event, dict):
            budgets = certificates = route_status = False
            continue
        work = event.get("work", {})
        budgets &= event.get("event") == "refined_escape" and isinstance(work, dict)
        for key in ("start_xy_m", "goal_xy_m"):
            xy = event.get(key)
            budgets &= isinstance(xy, (list, tuple)) and len(xy) == 2 and all(_finite(value) for value in xy)
        for key, maximum in (("rays_considered", 56), ("distance_samples", 2240), ("bridge_certificates", 2240), ("rest_astar_queries", 56)):
            value = work.get(key) if isinstance(work, dict) else None
            budgets &= type(value) is int and 0 <= value <= maximum
        accepted = event.get("geometry_candidate_returned")
        certificates &= type(accepted) is bool
        count_returned += accepted is True
        certificate = event.get("certificate")
        if accepted is True:
            certificates &= isinstance(certificate, dict)
            if isinstance(certificate, dict):
                required = ("drawdown_upper_bound_m", "minimum_planning_clearance_m", "physical_min_clearance_m", "max_sample_spacing_m", "planning_margin_residual_m",
                    "sampled_drawdown_m", "rounding_allowance_m", "length_m")
                valid_numbers = all(_finite(certificate.get(key)) for key in required)
                certificates &= certificate.get("valid") is True and valid_numbers
                if valid_numbers:
                    certificates &= (0 <= certificate["drawdown_upper_bound_m"] <= .002 and
                        certificate["minimum_planning_clearance_m"] >= .04 and certificate["physical_min_clearance_m"] >= .012 and
                        0 <= certificate["max_sample_spacing_m"] <= .0005 and certificate["planning_margin_residual_m"] >= 0 and
                        math.isclose(certificate["planning_margin_residual_m"], certificate["minimum_planning_clearance_m"] - .04,
                                     rel_tol=0., abs_tol=1e-9))
                    first, finish, count = certificate.get("start_xy_m"), certificate.get("rest_first_xy_m"), certificate.get("sample_count")
                    points_ok = isinstance(first, (list, tuple)) and isinstance(finish, (list, tuple)) and len(first) == len(finish) == 2 and all(
                        _finite(value) for value in (*first, *finish))
                    certificates &= points_ok and first == event.get("start_xy_m") and type(count) is int and count >= 2
                    length, spacing, sampled, rounding = (certificate[key] for key in ("length_m", "max_sample_spacing_m", "sampled_drawdown_m", "rounding_allowance_m"))
                    certificates &= 0 <= length <= .4 and sampled >= 0 and rounding == 1e-12 and certificate.get("clearance_Lipschitz_constant") == 1.
                    certificates &= certificate.get("full_dynamic_planning_radii_retained") is True and certificate.get("planning_extra_margin_m") == .04 and certificate.get("physical_block_radius_cap_m") == .05
                    if points_ok and type(count) is int and count >= 2 and 0 <= length <= .4:
                        certificates &= math.isclose(length, math.dist(first, finish), rel_tol=0., abs_tol=1e-9) and count == max(1, math.ceil(length / .0005)) + 1
                        certificates &= math.isclose(spacing, length / (count - 1), rel_tol=0., abs_tol=1e-12)
                    else:
                        certificates = False
                    upper = sampled + 2. * spacing + rounding
                    certificates &= certificate["drawdown_upper_bound_m"] >= upper - 1e-15 and math.isclose(certificate["drawdown_upper_bound_m"], upper, rel_tol=0., abs_tol=1e-12)
                    physical, planning = (certificate.get(key) for key in ("per_obstacle_analytic_physical_min_m", "per_obstacle_analytic_planning_min_m"))
                    minima_ok = isinstance(physical, dict) and isinstance(planning, dict) and bool(physical) and set(physical) == set(planning) and all(
                        _finite(value) for value in (*physical.values(), *planning.values()))
                    certificates &= minima_ok
                    if minima_ok:
                        certificates &= (certificate["physical_min_clearance_m"] <= min(physical.values()) - rounding + 1e-15 and
                            math.isclose(certificate["physical_min_clearance_m"], min(physical.values()) - rounding, rel_tol=0., abs_tol=1e-12) and
                            certificate["minimum_planning_clearance_m"] <= min(planning.values()) - rounding + 1e-15 and
                            math.isclose(certificate["minimum_planning_clearance_m"], min(planning.values()) - rounding, rel_tol=0., abs_tol=1e-12))
                ball = certificate.get("arrival_ball_certificate")
                ball_ok = isinstance(ball, dict)
                if ball_ok:
                    ball_ok = (ball.get("valid") is True and ball.get("rejection_reasons") == [] and
                        ball.get("radius_m") == .067 and ball.get("center_xy_m") == certificate.get("rest_first_xy_m") and
                        all(_finite(ball.get(key)) for key in ("minimum_occupied_cell_distance_m", "map_boundary_distance_m",
                            "grid_voronoi_half_width_m", "minimum_planning_clearance_m")))
                if ball_ok:
                    ball_ok = (ball["minimum_occupied_cell_distance_m"] > .067 and ball["map_boundary_distance_m"] > .067 and
                        ball["grid_voronoi_half_width_m"] > 0 and ball["minimum_planning_clearance_m"] >= .04 and
                        ball.get("grid_voronoi_cells_closed_for_conservative_rounding_ties") is True and
                        ball.get("all_grid_cells_free") is True and ball.get("full_planning_protection_maintained") is True and
                        ball.get("full_dynamic_planning_radii_retained") is True and ball.get("planning_extra_margin_m") == .04 and
                        ball.get("rounding_allowance_m") == 1e-12 and certificate.get("arrival_ball_radius_m") == ball["radius_m"] and
                        certificate.get("arrival_ball_all_grid_cells_free") is ball["all_grid_cells_free"] and
                        certificate.get("arrival_ball_full_planning_protection_maintained") is ball["full_planning_protection_maintained"])
                certificates &= ball_ok
        elif certificate is not None:
            # Rejected candidates may retain their failed certificate as evidence.
            certificates &= isinstance(certificate, dict)
        route = event.get("parent_route_validation", {})
        status = route.get("status") if isinstance(route, dict) else None
        full = route.get("full_mechanics_accepted") if isinstance(route, dict) else None
        route_status &= status in {"not_evaluated_by_geometry_helper", "accepted_by_parent_full_gate", "rejected_by_parent_full_gate",
            "accepted_by_parent_load_only_gate", "rejected_by_parent_load_only_gate", "geometry_reference_not_selected_as_returned_bridge"}
        route_status &= isinstance(route, dict) and route.get("mechanics_gate_bypassed") is False
        if status in {"accepted_by_parent_full_gate", "rejected_by_parent_full_gate"}:
            route_status &= full is (status == "accepted_by_parent_full_gate")
        else:
            route_status &= full is None
        if accepted is not True:
            route_status &= status == "not_evaluated_by_geometry_helper" and full is None
    input_rejections = summary.get("input_rejections")
    input_count = summary.get("input_rejection_count")
    return {"R5_navigation_enabled_and_detached": summary.get("enabled") is True and summary.get("detached") is True,
        "R5_geometry_and_parent_gate_scopes_preserved": summary.get("geometry_candidate_is_not_full_action_acceptance") is True and summary.get("mechanics_and_safety_thresholds_changed") is False,
        "R5_rejected_input_records_not_hidden": type(input_count) is int and isinstance(input_rejections, list) and input_count == len(input_rejections),
        "R5_fixed_navigation_policy": summary.get("policy") == NAVIGATION_POLICY,
        "R5_navigation_count_identity": bool(shape) and count_returned == returned,
        "R5_navigation_event_identity": bool(shape) and all(isinstance(event, dict) and type(event.get("event_id")) is int and
            event["event_id"] == index for index, event in enumerate(events, 1)),
        "R5_refined_search_work_within_fixed_budget": bool(budgets),
        "R5_returned_geometry_has_valid_certificate": bool(certificates),
        "R5_geometry_not_misreported_as_full_mechanics_acceptance": bool(route_status)}


def refined_exit_execution_checks(summary, navigation=None):
    """Reject forged success; an explicit stopped checkpoint may recover later.

    Geometry/full-gate acceptance and measured execution remain separate facts.
    A rejected pre-motion binding is retained, never counted as a verified exit.
    """
    if not isinstance(summary, dict):
        return {"R5_protected_exit_execution_report_available": False}
    events, count, verified = (summary.get(key) for key in ("events", "checkpoint_count", "verified_exit_count"))
    shape = (isinstance(events, list) and type(count) is int and count >= 0 and len(events) == count and
        type(verified) is int and 0 <= verified <= count)
    event_contract = bool(shape)
    nav_events = navigation.get("events") if isinstance(navigation, dict) else None
    navigation_by_id = {event.get("event_id"): event for event in nav_events
        if isinstance(event, dict) and type(event.get("event_id")) is int} if isinstance(nav_events, list) else {}
    actual_verified = 0
    for event in events if isinstance(events, list) else []:
        if not isinstance(event, dict):
            event_contract = False
            continue
        binding, motion, actual = (event.get(key) for key in ("binding_valid", "motion_invoked", "actual_exit_verified"))
        event_contract &= (event.get("event") == "protected_refined_exit_checkpoint" and
            all(type(value) is bool for value in (binding, motion, actual, event.get("inherited_drive_returned_success"))) and
            event.get("fresh_plan_required") is True and event.get("direct_tail_execution_permitted") is False and
            event.get("parent_three_round_budget_changed") is False and event.get("task_navigation_terminal_abort") is not True)
        actual_verified += actual is True
        if motion is True:
            points = [event.get(key) for key in ("start_xy_m", "target_xy_m")]
            event_contract &= binding is True and all(isinstance(point, (list, tuple)) and len(point) == 2 and
                all(_finite(value) for value in point) for point in points)
            path_sha = event.get("source_path_sha256")
            event_contract &= isinstance(path_sha, str) and len(path_sha) == 64 and all(character in "0123456789abcdef" for character in path_sha)
            event_contract &= _finite(event.get("start_time_s")) and event["start_time_s"] >= 0
            linked = navigation_by_id.get(event.get("navigation_event_id"))
            event_contract &= isinstance(linked, dict)
            if isinstance(linked, dict):
                route = linked.get("parent_route_validation", {})
                certificate = linked.get("certificate", {})
                event_contract &= (linked.get("geometry_candidate_returned") is True and
                    route.get("status") == "accepted_by_parent_full_gate" and route.get("full_mechanics_accepted") is True and
                    event.get("start_xy_m") == certificate.get("start_xy_m") and event.get("target_xy_m") == certificate.get("rest_first_xy_m"))
            speed = event.get("route_speed_contract")
            event_contract &= (event.get("full_mechanics_accepted") is True and event.get("constraint_mode") == "full" and
                isinstance(speed, dict) and bool(speed))
            if isinstance(speed, dict):
                numeric = ("profile_linear_limit_mps", "profile_angular_limit_rps", "recommendation", "feedback_scale", "transport_scale",
                    "evaluated_linear_limit_mps", "evaluated_angular_limit_rps")
                speed_ok = (type(speed.get("index")) is int and speed["index"] >= 1 and type(speed.get("holding")) is bool and
                    all(_finite(speed.get(key)) and speed[key] > 0 for key in numeric))
                event_contract &= speed_ok
                if speed_ok:
                    event_contract &= (all(speed[key] <= 1. for key in ("recommendation", "feedback_scale", "transport_scale")) and
                        math.isclose(speed["evaluated_linear_limit_mps"], speed["profile_linear_limit_mps"] * speed["recommendation"], rel_tol=0., abs_tol=1e-12) and
                        math.isclose(speed["evaluated_angular_limit_rps"], speed["profile_angular_limit_rps"] * speed["recommendation"], rel_tol=0., abs_tol=1e-12))
        elif actual is True or event.get("inherited_drive_returned_success") is True:
            event_contract = False
        if actual is True:
            final, target = event.get("final_xy_m"), event.get("target_xy_m")
            points_ok = all(isinstance(point, (list, tuple)) and len(point) == 2 and all(_finite(value) for value in point)
                for point in (final, target))
            distance, clearance = event.get("final_distance_to_checkpoint_m"), event.get("final_physical_clearance_m")
            event_contract &= (binding is True and motion is True and event.get("inherited_drive_returned_success") is True and
                points_ok and _finite(distance) and 0 <= distance <= .067 and _finite(clearance) and clearance >= .012 and
                event.get("final_grid_free") is True and event.get("geometry_unchanged") is True and
                event.get("inherited_abort_latch_active") is False and event.get("failure_reason") is None and
                event.get("outcome") == "exit_verified_requires_fresh_plan" and _finite(event.get("finished_time_s")))
            if points_ok and _finite(distance):
                event_contract &= math.isclose(distance, math.dist(final, target), rel_tol=0., abs_tol=1e-9)
            if _finite(event.get("finished_time_s")) and _finite(event.get("start_time_s")):
                event_contract &= event["finished_time_s"] >= event["start_time_s"]
        else:
            event_contract &= isinstance(event.get("failure_reason"), str) and bool(event["failure_reason"])
            if "inherited_abort_latch_active" in event:
                event_contract &= event["inherited_abort_latch_active"] is False
            if motion is True and event.get("failure_reason") != "invalid_execution_bridge_or_postcondition":
                event_contract &= event.get("outcome") == "exit_unverified_stop_and_parent_bounded_replan"
    nav_count = navigation.get("fallback_invoked_count") if isinstance(navigation, dict) else None
    return {"R5_inherited_protected_execution_guard_chain": (summary.get("enabled") is True and summary.get("detached") is True and
            summary.get("guard_chain") == "inherited_frozen_R4_R2_R1" and
            summary.get("policy") == "query_bound_bridge_checkpoint_then_measured_exit_and_parent_fresh_plan" and
            summary.get("all_trackers_intercepted_before_lookahead_or_waypoint_skipping") is True and
            summary.get("original_empty_or_loaded_arrival_tolerances_preserved") is True and
            summary.get("parent_three_round_budget_changed") is False),
        "R5_no_terminal_bridge_abort_reclassified_as_recoverable": summary.get("terminal_bridge_abort_latched") is False and summary.get("terminal_bridge_abort_reason") is None,
        "R5_execution_checkpoint_counts_not_hidden": bool(shape) and actual_verified == verified,
        "R5_actual_exit_claims_have_measured_postconditions": bool(event_contract),
        "R5_no_checkpoint_without_geometric_fallback": type(nav_count) is int and nav_count >= 0 and (nav_count > 0 or count == 0)}


def report_checks(report, mode, expected_targets=3, implementation="r2"):
    # Both methods inherit the strict R4 RGB provenance and manipulation guards;
    # alias r2 is R4, never the older R2 report contract.
    candidate = implementation in ("r3", "r5")
    if candidate:
        checks = _original_R3_report_checks(report, mode, expected_targets, "r3")
        inherited = report.get("ub4_r4_component_configuration")
        checks["R4_both_declared_recovery_components_active"] = (isinstance(inherited, dict) and
            inherited.get("nominal_recovery_active") is True and inherited.get("final_failure_recovery_active") is True)
    else:
        checks = _parent_report_checks(report, mode, expected_targets, "r3")
    release, variant, schema = ("U-B4.9-R5", "ub4_9_r5_certified_refined_navigation_recovery", 20) if candidate else (
        "U-B4.9-R4", "ub4_9_r4_nominal_recovery_and_empty_hand_retraction", 19)
    block = report.get("ub4_v9_release")
    checks["actual_R5_candidate_or_R4_baseline_release"] = (report.get("report_schema_version") == schema and
        report.get("software_variant") == variant and isinstance(block, dict) and block.get("version") == release)
    if candidate:
        configuration = report.get("ub4_r5_component_configuration")
        checks["R5_navigation_component_active_and_R4_runtime_preserved"] = isinstance(configuration, dict) and all(
            configuration.get(key) is True for key in ("certified_refined_navigation_active", "R4_controller_preserved",
                "R4_driver_guard_chain_preserved", "protected_refined_exit_execution_active"))
        checks.update(navigation_checks(report.get("ub4_r5_navigation_recovery")))
        checks.update(refined_exit_execution_checks((report.get("planning") or {}).get("refined_exit_execution"), report.get("ub4_r5_navigation_recovery")))
    return checks


def semantic_payload(report):
    return {**_parent_semantic_payload(report), **{key: parent._semantic_clean(report.get(key)) for key in
        ("ub4_r5_navigation_recovery", "ub4_r5_component_configuration")}}


def decision_physics_payload(report):
    omitted = {"ub4_r5_navigation_recovery", "ub4_r5_component_configuration", "refined_exit_execution", "layout_cache_status"}
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if key not in omitted}
        return [clean(item) for item in value] if isinstance(value, list) else value
    # R4 telemetry is common to both versions and is deliberately retained.
    return clean(semantic_payload(report))


def run_case(spec, out, **kwargs):
    spec = {**spec, "implementation": PUBLIC_TO_ENGINE.get(spec["implementation"], spec["implementation"])}
    result = _process_run_case(spec, out, **kwargs)
    try:
        raw = read_json(project_path(out) / (spec["label"] + ".json")) if result.get("report_present") else None
        result["navigation_recovery"] = raw.get("ub4_r5_navigation_recovery") if isinstance(raw, dict) else None
        result["refined_exit_execution"] = (raw.get("planning") or {}).get("refined_exit_execution") if isinstance(raw, dict) else None
        result["R5_annotation_valid"] = True
    except (ValueError, OSError, TypeError) as exc:
        result["R5_annotation_valid"] = False
        result["R5_annotation_error"] = str(exc)
        result["passed"] = result["safety_checks_passed"] = False
    save(project_path(out) / (spec["label"] + ".result.json"), result, exclusive=False)
    return result


def aggregate(protocol, rows, identity):
    expected = {spec["label"]: spec for spec in protocol["cases"]}
    by_label = {row["spec"]["label"]: row for row in rows}
    complete_rows = len(expected) == len(protocol["cases"]) == len(rows) == len(by_label) and all(
        expected.get(row["spec"]["label"]) == row["spec"] for row in rows)
    grouped = {}
    for row in rows:
        grouped.setdefault((row["spec"]["mode"], row["spec"]["seed"]), {})[row["spec"]["implementation"]] = row
    baseline = [row for row in rows if row["spec"]["implementation"] == "r2"]
    candidate = [row for row in rows if row["spec"]["implementation"] == "r3"]
    completed = lambda values: sum(row.get("task_complete") is True for row in values)
    def object_count(values):
        known = [(row.get("summary") or {}).get("successes") for row in values]
        valid = all(type(value) is int and 0 <= value <= 3 for value in known)
        return sum(value for value in known if type(value) is int), valid
    objects4, known4 = object_count(baseline)
    objects5, known5 = object_count(candidate)
    paired = []
    for (mode, seed), methods in grouped.items():
        r4, r5 = methods.get("r2", {}), methods.get("r3", {})
        invoked = (r5.get("navigation_recovery") or {}).get("fallback_invoked_count")
        require_equal = mode == "truth_assisted" and invoked == 0
        common_equal = bool(r4.get("decision_physics_sha256")) and r4.get("decision_physics_sha256") == r5.get("decision_physics_sha256")
        paired.append({"mode": mode, "seed": seed, "R4_complete": r4.get("task_complete") is True,
            "R5_complete": r5.get("task_complete") is True, "R5_fallback_invoked_count": invoked,
            "truth_common_equality_required": require_equal, "same_recorded_decisions_work_and_physics": common_equal,
            "same_initial_layout_cache": bool(r4.get("initial_layout_cache", {}).get("sha256")) and
                r4.get("initial_layout_cache", {}).get("sha256") == r5.get("initial_layout_cache", {}).get("sha256"),
            "R4_task_planning_wall_s": (r4.get("summary") or {}).get("task_planning_wall_time_s"),
            "R5_task_planning_wall_s": (r5.get("summary") or {}).get("task_planning_wall_time_s")})
    checks = {"frozen_identity": identity["passed"], "all_registered_cases_exactly_recorded": complete_rows,
        "all_R5_cases_complete": len(candidate) == len(grouped) and all(row.get("task_complete") is True and
            (row.get("summary") or {}).get("successes") == (row.get("summary") or {}).get("trials") == 3 for row in candidate),
        "all_R5_process_and_source_qualification_pass": len(candidate) == len(grouped) and all(row.get("passed") is True and
            row.get("R5_annotation_valid") is True and row.get("returncode") == 0 and row.get("timed_out") is False and
            row.get("source_unchanged") is True and row.get("report_processing_valid") is True and row.get("cleanup_unconfirmed") is False and
            bool(row.get("checks")) and all(value is True for value in row["checks"].values()) for row in candidate),
        "all_R5_physical_and_report_safety_checks_pass": bool(candidate) and all(row.get("safety_checks_passed") is True for row in candidate),
        "all_R5_navigation_certificates_counts_and_fixed_budgets_pass": bool(candidate) and all(
            all(navigation_checks(row.get("navigation_recovery")).values()) for row in candidate),
        "all_R5_protected_bridge_execution_contracts_pass": bool(candidate) and all(all(refined_exit_execution_checks(
            row.get("refined_exit_execution"), row.get("navigation_recovery")).values()) for row in candidate),
        "R5_complete_layouts_not_below_R4": completed(candidate) >= completed(baseline),
        "R5_completed_objects_not_below_R4": known4 and known5 and objects5 >= objects4,
        "every_pair_has_both_registered_versions": len(grouped) * 2 == len(rows) and all(set(methods) == {"r2", "r3"} for methods in grouped.values()),
        "every_pair_same_initial_layout_cache": all(row["same_initial_layout_cache"] for row in paired),
        "truth_no_fallback_pairs_preserve_complete_common_records": all(not row["truth_common_equality_required"] or
            row["same_recorded_decisions_work_and_physics"] for row in paired)}
    return {"created_at": now(), "release": RELEASE, "role": protocol["role"], "checks": checks, "passed": all(checks.values()),
        "implementation_mapping": IMPLEMENTATION_MAPPING, "candidate_engine_alias": "r3", "baseline_engine_alias": "r2",
        "case_count": len(rows), "unique_layout_count": len(grouped), "R4_complete_layouts": completed(baseline), "R5_complete_layouts": completed(candidate),
        "R4_completed_objects_known_sum": objects4, "R5_completed_objects_known_sum": objects5,
        "R4_all_object_counts_known": known4, "R5_all_object_counts_known": known5,
        "paired_layouts": paired, "cases": rows, "external_independent_reproduction_completed": False,
        "interpretation_limits": ["Small same-generator sample is not generalization or superiority proof",
            "A geometric certificate is not parent full-mechanics acceptance",
            "Invoked fallback pairs retain actual new paths, work and physical actions; equality is not asserted",
            "Failed and timed-out registered cases are never dropped or replaced"]}


def worker(args):
    binding = {key: getattr(args, key) for key in ("role", "implementation", "seed", "mode", "single", "label", "hash_seed", "query_delay_ms", "protocol_sha256")}
    handshake = engine.emit_worker_handshake(args.handshake, args.run_token, binding)
    module = importlib.import_module(IMPLEMENTATION_MAPPING[args.implementation])
    if args.query_delay_ms:
        session = importlib.import_module("task_search_ub4_9_r3").R3TaskSession
        original = session.plan
        def delayed(self, *a, **kw):
            time.sleep(args.query_delay_ms / 1000.)
            return original(self, *a, **kw)
        session.plan = delayed
    arguments = [str(Path(__file__)), "--random", "--seed", str(args.seed), "--planner", "ustable", "--tracking", "stopgo",
        "--task-planner", "full", "--carry-mode", "physical" if args.mode.endswith("_physical") else "assisted",
        "--operation-hold", "brake", "--retries", "1", "--v2-experiment-label", args.label, "--report", str(args.report)]
    if args.mode.startswith("truth_"):
        arguments.append("--no-render")
    arguments += ["--instruction", "move red block to green zone"] if args.single else ["--auto"]
    sys.argv = arguments
    try:
        module.main_v2._configure_v2_cli()
        module.frozen_main.main()
    finally:
        if args.report.is_file():
            report = read_json(args.report)
            report["r3_validation_identity"] = {**binding, **{key: handshake[key] for key in
                ("worker_pid", "worker_parent_pid", "python_executable", "python_prefix")},
                "run_token": args.run_token, "handshake_sha256": sha(args.handshake), "implementation_file": module.__file__,
                "arguments": arguments[1:], "versions": {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "opencv-python")},
                "initial_layout_cache": engine.layout_input(args.seed)}
            save(args.report, report, exclusive=False)


def verify(path):
    path = project_path(path)
    protocol = read_json(path)
    parent_identity = preserved_R4_identity()
    mismatches = [name for name, value in protocol["source_sha256"].items() if not (ROOT / name).is_file() or sha(ROOT / name) != value]
    checks = {"source_identity": not mismatches, "protocol_sidecar": path.with_suffix(".sha256").read_text(encoding="ascii").strip() == sha(path),
        "source_bundle": sha(project_path(protocol["source_bundle"])) == protocol["source_bundle_sha256"],
        "all_frozen_R1_R2_R3_R4_preserved": parent_identity["passed"],
        "explicit_R4_R5_alias_mapping": protocol.get("release") == RELEASE and protocol.get("implementation_mapping") == IMPLEMENTATION_MAPPING,
        "fixed_R4_parent_protocol_and_completed_graph": protocol.get("parent_R4_protocol_sha256") == R4_PROTOCOL_SHA256 and
            protocol.get("parent_R4_artifact_graph_sha256") == R4_ARTIFACT_GRAPH_SHA256 and R4_ARTIFACT_GRAPH_SHA256 is not None}
    return {"passed": all(checks.values()), "checks": checks, "source_mismatches": mismatches, "protocol_sha256": sha(path),
        "parent_R4_identity": {key: value for key, value in parent_identity.items() if key != "artifact_sha256"}}


def freeze(args):
    preserved = preserved_R4_identity()
    if not preserved["passed"]:
        raise RuntimeError(preserved)
    out = project_path(args.output_root)
    if out.exists():
        raise FileExistsError("Use a new protocol directory; preserved failures are immutable")
    sources = source_snapshot()
    observed, scanned = engine.historical_seeds()
    observed.update(args.development_seeds)
    generator, selected, cases = random.SystemRandom(), set(), []
    for mode, count in (("truth_assisted", args.truth_layouts), ("rgb_physical", args.rgb_physical_layouts)):
        for index in range(count):
            while True:
                seed = generator.randrange(1_000_000_000, 2_000_000_000)
                if seed not in observed | selected and not engine.layout_input(seed)["present"]:
                    break
            selected.add(seed)
            order = ["r2", "r3"]
            generator.shuffle(order)
            for method in order:
                cases.append({"label": f"{mode}_{index+1:02d}_{'r4' if method == 'r2' else 'r5'}", "implementation": method,
                    "seed": seed, "mode": mode, "single": False, "hash_seed": 0, "query_delay_ms": 0.})
    if sources != source_snapshot():
        raise RuntimeError("Source changed during preregistration; no protocol written")
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "frozen_source_bundle.zip"
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            archive.write(ROOT / name, name)
    protocol = {"schema_version": 3, "release": RELEASE, "frozen_at": now(), "implementation_mapping": IMPLEMENTATION_MAPPING,
        "candidate_engine_alias": "r3", "baseline_engine_alias": "r2", "role": "new_preregistered_R4_R5_paired_layout_evaluation_not_external_reproduction",
        "sources_frozen_before_seed_sampling": True, "physical_layouts_observed_at_freeze": False,
        "source_sha256": sources, "source_bundle": bundle.relative_to(ROOT).as_posix(), "source_bundle_sha256": sha(bundle),
        "parent_R4_protocol_sha256": R4_PROTOCOL_SHA256, "parent_R4_artifact_graph_sha256": R4_ARTIFACT_GRAPH_SHA256,
        "parent_identity_at_freeze": {key: value for key, value in preserved.items() if key != "artifact_sha256"},
        "development_seeds": args.development_seeds, "historical_seed_count_excluded": len(observed), "historical_records_scanned": scanned,
        "cases": cases, "timeout_s_per_case": args.timeout_s, "navigation_policy": NAVIGATION_POLICY,
        "comparison_controls": ["same frozen R4 RGB, cache, controller, final-empty-hand recovery and task-search budget",
            "same original physical thresholds, retry budget, scene, perception/transport and verified initial layout",
            "the intended changes are bounded certified refined geometric navigation recovery and guarded measured exit handoff",
            "new local geometric/certification work has a fixed explicit additional budget; total compute work need not be equal"],
        "acceptance": {"all_R5_complete_and_physically_process_source_safe": True, "R5_complete_layouts_and_objects_not_below_R4": True,
            "same_verified_initial_layout_in_every_pair": True,
            "truth_common_records_equal_if_R5_fallback_was_never_invoked": True,
            "invoked_fallback_pairs_keep_actual_paths_work_and_physics_and_must_satisfy_fixed_certification_budget": True},
        "rules": ["This conditional equality rule is declared before any test seed is sampled, not waived after seeing outcomes",
            "Only added R5 telemetry/configuration (including planning.refined_exit_execution), nonphysical layout-loading status and wall-clock telemetry are omitted from common comparison; actual bridge motion and work remain",
            "A geometry candidate is not a claim that the original full mechanics gate accepted it",
            "Keep all original R4 failures; no seed replacement, threshold/budget tuning or candidate edits after opening",
            "New same-generator layouts do not establish out-of-domain generalization or external reproduction"]}
    path = out / "protocol.json"
    save(path, protocol)
    with path.with_suffix(".sha256").open("x", encoding="ascii") as handle:
        handle.write(sha(path) + "\n")
    return {"protocol": str(path), "protocol_sha256": sha(path), "case_count": len(cases), "unique_layouts": len(selected), "executed": False}


engine.source_snapshot, engine.report_checks = source_snapshot, report_checks
engine.semantic_payload, engine.decision_physics_payload = semantic_payload, decision_physics_payload
engine.run_case, engine.aggregate, engine.verify = run_case, aggregate, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("develop")
    dev.add_argument("--implementation", choices=("r4", "r5"), default="r5")
    for name, options in (("seed", {"type": int, "required": True}), ("mode", {"choices": MODES, "required": True}),
        ("label", {"required": True}), ("output-root", {"type": Path, "required": True}), ("hash-seed", {"type": int, "default": 0}),
        ("query-delay-ms", {"type": float, "default": 0.}), ("timeout-s", {"type": float, "default": 1800})):
        dev.add_argument("--" + name, **options)
    dev.add_argument("--single", action="store_true")
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--output-root", type=Path, required=True)
    frozen.add_argument("--development-seeds", type=int, nargs="+", required=True)
    frozen.add_argument("--truth-layouts", type=int, default=8)
    frozen.add_argument("--rgb-physical-layouts", type=int, default=4)
    frozen.add_argument("--timeout-s", type=float, default=1800)
    checked = sub.add_parser("verify")
    checked.add_argument("--protocol", type=Path, required=True)
    for name in ("holdout", "replay"):
        command = sub.add_parser(name)
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--resume", action="store_true")
        if name == "replay":
            command.add_argument("--output-root", type=Path, required=True)
    hidden = sub.add_parser("_worker")
    for name in ("implementation", "seed", "mode", "label", "hash-seed", "query-delay-ms"):
        source = next(action for action in dev._actions if action.dest == name.replace("-", "_"))
        hidden.add_argument("--" + name, type=source.type, default=source.default, required=name in ("implementation", "seed", "mode", "label"))
    for name in ("report", "handshake"):
        hidden.add_argument("--" + name, type=Path, required=True)
    for name in ("role", "run-token"):
        hidden.add_argument("--" + name, required=True)
    hidden.add_argument("--single", action="store_true")
    hidden.add_argument("--protocol-sha256")
    arguments = sys.argv[1:]
    if arguments and arguments[0] in {"--develop", "--freeze", "--verify", "--holdout", "--replay"}:
        arguments[0] = arguments[0][2:]
    args = parser.parse_args(arguments)
    if hasattr(args, "query_delay_ms") and not (math.isfinite(args.query_delay_ms) and 0 <= args.query_delay_ms < 1000):
        parser.error("Delay must be finite and within [0,1000) ms")
    if hasattr(args, "timeout_s") and not (math.isfinite(args.timeout_s) and 1 <= args.timeout_s <= 7200):
        parser.error("Timeout must be finite and within [1,7200] s")
    if args.command == "_worker":
        worker(args)
        return
    if args.command == "develop":
        spec = {key: getattr(args, key) for key in ("implementation", "seed", "mode", "label", "hash_seed", "query_delay_ms", "single")}
        row = run_case(spec, args.output_root, role="R5_observed_case_development_not_new_test", timeout_s=args.timeout_s)
        result = {key: row.get(key) for key in ("passed", "checks", "wall_s", "cleanup_unconfirmed")}
        result["navigation_counts"] = {key: (row.get("navigation_recovery") or {}).get(key) for key in
            ("fallback_invoked_count", "geometry_candidate_returned_count", "input_rejection_count")}
        result["execution_counts"] = {key: (row.get("refined_exit_execution") or {}).get(key) for key in
            ("checkpoint_count", "verified_exit_count", "terminal_bridge_abort_latched")}
    elif args.command == "freeze":
        if not (1 <= args.truth_layouts <= 100 and 1 <= args.rgb_physical_layouts <= 100):
            parser.error("Both layout counts must be within [1,100]")
        result = freeze(args)
    elif args.command == "verify":
        result = verify(args.protocol)
    else:
        result = engine.holdout(args)
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
