"""Necessary post-release navigation clearance, never a route certificate.

All geometry is the original navigation circle oracle. Forecasts of the
requested OBJECT drop point are kept outside the live RGB map. Unknown or
unready post-release feedback stops future navigation; this candidate does
not implement a new empty-hand escape or automatically clear that stop.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real

import numpy as np

import nav
from nav_ub4_9_r5 import POLICY as R5_NAVIGATION_POLICY
from manipulation_observation_r6 import COLORS, MAXIMUM_AGE_S, validated_observed_positions
from execution_safety_ub4_9_r2 import ExecutionInterrupted


DEPARTURE_POLICY = {
    "version": "actual_base_object_drop_original_navigation_clearance_v1",
    "navigation_oracle": "nav.GridMap.physical_clearance",
    "navigation_circle_radius_m": .30,
    "navigation_minimum_clearance_m": .012,
    "native_block_obstacle_radius_m": .05,
    "end_effector_distance_gate_used_as_navigation_gate": False,
    "candidate_limit": 8, "new_route_limit": 2, "resumed_place_limit": 1,
    "extra_fine_operations": 0, "ordinary_loaded_arrival_tolerance_changed": False,
    "postrelease_feedback": "same_committed_new_RGB_measurement_and_complete_original_20s_scene",
    "necessary_clearance_is_complete_route_certificate": False,
    "predicted_drop_is_guaranteed_landed_position": False,
    "automatic_postrelease_pending_acknowledgement_implemented": False,
}


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Finite explicit navigation geometry required")
    return float(value)


def _xy(value):
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError("Two navigation coordinates required")
    return [_number(item) for item in value]


def _row(row, now, *, expected_source):
    if not isinstance(row, dict) or row.get("source") != expected_source:
        raise ValueError("Departure requires the declared task observation source")
    point, stamp = _xy(row.get("xy_m")), _number(row.get("timestamp_s"))
    if not 0. <= now - stamp <= MAXIMUM_AGE_S:
        raise ValueError("Departure neighbor observation is stale or future")
    return {**deepcopy(row), "xy_m": point, "original_measurement_age_s": now - stamp}


def navigation_clearance_certificate(*, base_xy, object_xy, color, observed_records,
                                     now_s, block_radius_m, expected_source,
                                     prediction):
    """Read only original nav geometry; no IK, mechanics, motion or sensing.

    `prediction=True` replaces only this held color by its requested object
    drop XY. Neighbors must still have actual qualified observations. The
    resulting private map is never installed on the executing driver.
    """
    now, radius = _number(now_s), _number(block_radius_m)
    base, target = _xy(base_xy), _xy(object_xy)
    if (color not in COLORS or type(prediction) is not bool or now < 0.
            or expected_source not in {"fixed_rgb", "ground_truth", "recorded_fixture"}
            or radius != .05 or nav.ROBOT_RADIUS != .30 or nav.OBS_INFLATE != .04
            or R5_NAVIGATION_POLICY["physical_clearance_min_m"] != .012
            or not isinstance(observed_records, dict)):
        raise ValueError("Unsupported original navigation/provenance contract")
    required = set(COLORS) - ({color} if prediction else set())
    if not required <= set(observed_records):
        raise ValueError("Complete neighboring-object scene is required")
    records = {c: _row(observed_records[c], now, expected_source=expected_source)
               for c in sorted(required)}
    if not prediction and records[color]["xy_m"] != target:
        raise ValueError("Post-release target is not the exact new measurement")
    oracle = nav.GridMap(mechanics=None)
    obstacles = [(row["xy_m"][0], row["xy_m"][1], radius, c)
                 for c, row in records.items() if c != color]
    obstacles.append((*target, radius, color))
    oracle.add_obstacles(obstacles)
    clearance = _number(oracle.physical_clearance(*base))
    if not (oracle.xmin <= base[0] <= oracle.xmax and oracle.ymin <= base[1] <= oracle.ymax):
        raise ValueError("Departure base is outside the original map")
    passed = clearance >= R5_NAVIGATION_POLICY["physical_clearance_min_m"]
    return {"passed": passed, "ready": passed,
        "reason": "necessary_navigation_clearance_passed" if passed else "post_release_navigation_clearance_below_original_12mm",
        "base_xy_m": base, "object_xy_m": target, "target_color": color,
        "object_position_source": "requested_object_drop_forecast" if prediction else "qualified_postplacement_measurement",
        "is_prediction": prediction, "timestamp_s": now,
        "physical_clearance_proxy_m": clearance, "minimum_navigation_clearance_m": .012,
        "post_release_grid_free": bool(oracle.free(*base)),
        "native_block_obstacle_radius_m": radius,
        "navigation_circle_radius_m": float(nav.ROBOT_RADIUS),
        "neighbor_observation_records": records,
        "private_navigation_oracle": True, "executing_map_modified": False,
        "complete_route_or_arrival_ball_certificate": False,
        "actual_collision_or_wheel_unloading_inferred": False,
        "end_effector_geometry_gate_changed": False}


def record_departure(env, event, **fields):
    events = getattr(env, "r6_departure_events", None)
    if events is None:
        events = []
        env.r6_departure_events = events
    row = {"event": event, "time_s": _number(env.data.time), **deepcopy(fields)}
    events.append(row)
    del events[:-128]
    return row


def observed_operation(env, operation, function):
    """Count bounded observation-bearing calls, not frames or measurements."""
    counts = getattr(env, "r6_departure_observation_operations", None)
    if counts is None:
        counts = {"requests": 0, "completed": 0, "failed": 0, "by_operation": {}}
        env.r6_departure_observation_operations = counts
    counts["requests"] += 1
    counts["by_operation"][operation] = counts["by_operation"].get(operation, 0) + 1
    try:
        result = function()
    except BaseException:
        counts["failed"] += 1
        raise
    counts["completed"] += 1
    return result


def source_for_task(env):
    context = getattr(env, "r6_task_context", None)
    options = context.get("args") if isinstance(context, dict) else None
    if options is None or type(getattr(options, "no_render", None)) is not bool:
        raise ValueError("Departure requires the current task perception mode")
    return "ground_truth" if options.no_render else "fixed_rgb"


def require_departure_execution_clear(controller, *, expected_replan=None):
    controller._r2_check_execution_event()
    env, driver = controller.env, getattr(controller.env, "r6_driver", None)
    # Check faults BEFORE any new planning call could reset a driver-local
    # latch. Never clear the same-drop request to reuse an empty-hand guard.
    flags = [(env, key) for key in ("arm_tracking_abort_request", "payload_abort_request",
        "state_confidence_abort_request", "state_estimation_abort_request",
        "r2_numerical_abort_request", "r4_final_failure_recovery_abort_request")]
    flags += [(driver, key) for key in ("_speed_contract_fault", "_r5_bridge_abort_reason")]
    active = [key for owner, key in flags if getattr(owner, key, None) is not None]
    if (active or getattr(driver, "_terminal_numerical_abort", False)
            or getattr(env, "r6_navigation_blocked", False)
            or getattr(env, "r6_post_release_departure_request", None) is not None):
        latch = getattr(controller, "_r6_latch", None)
        if callable(latch):
            latch("departure_existing_execution_protection", existing_fault_fields=active)
            controller._r2_check_execution_event()
        raise ExecutionInterrupted("Existing execution protection blocks departure/reparking")
    if getattr(env, "r6_replan_request", None) is not expected_replan:
        raise ValueError("Departure same-drop request identity changed")


def forecast_departure(controller, place_xy, color, *, block_radius_m,
                       base_xy=None, refresh=False, expected_replan=None,
                       release_forecast=None):
    # Original controller numeric/state/payload/contact checks execute FIRST.
    # A pending same-drop task request is not cleared or waived here; only
    # the existing parent place-recovery code can authorize its own route.
    require_departure_execution_clear(controller, expected_replan=expected_replan)
    env = controller.env
    carry = getattr(env, "_carry", None)
    if (carry is None or carry[0] != color or getattr(env, "holding", None) is not True
            or getattr(env, "r6_replan_request", None) is not expected_replan):
        raise ValueError("Forecast requires unchanged registered load and task request")
    grip = np.asarray(env.data.ctrl[env.ctrl_grip])
    if grip.shape != () or not math.isfinite(float(grip)) or float(grip) <= 0.:
        raise ValueError("Forecast must preserve a finite closed gripper command")
    records = (observed_operation(env, "departure_forecast_refresh_true",
        lambda: validated_observed_positions(env, refresh=True)) if refresh else
        validated_observed_positions(env, refresh=False))
    actual = env.chassis_xy() if base_xy is None else base_xy
    target = place_xy
    if release_forecast is not None:
        row = release_forecast
        if (not isinstance(row, dict) or row.get("color") != color
                or row.get("source") != "registered_release_forecast" or row.get("is_prediction") is not True
                or row.get("held_pose_source") != "simulation_current_relative_pose_telemetry"
                or type(row.get("carry_generation")) is not int or row["carry_generation"] < 1
                or not 0. <= _number(env.data.time) - _number(row.get("held_pose_measurement_timestamp_s")) <= .020
                or _number(row.get("timestamp_s")) != _number(env.data.time)):
            raise ValueError("Late release lacks current registered relative-pose forecast")
        target = _xy(row.get("xy_m"))
    result = navigation_clearance_certificate(base_xy=actual, object_xy=target,
        color=color, observed_records=records, now_s=env.data.time,
        block_radius_m=block_radius_m, expected_source=source_for_task(env), prediction=True)
    result["requested_object_drop_xy_m"] = _xy(place_xy)
    if release_forecast is not None:
        result.update(object_position_source="current_registered_relative_pose_and_robot_tool_release_forecast",
            release_pose_forecast=deepcopy(release_forecast),
            relative_pose_source_is_simulation_telemetry=True,
            settling_or_future_release_motion_is_guaranteed=False)
    require_departure_execution_clear(controller, expected_replan=expected_replan)
    if getattr(env, "_carry", None) is not carry or getattr(env, "r6_replan_request", None) is not expected_replan:
        raise ValueError("Load or task request changed during departure forecast")
    return result


def ineffective_loaded_candidate(current_xy, candidate_xy, current_certificate):
    """Avoid spending an existing route on an unchanged known-bad stop.

    Ordinary loaded drive_to accepts an arrival ball of at least67mm. This
    filter does not change its tolerance or claim the whole ball is safe.
    """
    return bool(current_certificate.get("passed") is not True
                and math.dist(_xy(current_xy), _xy(candidate_xy)) <= .067)


LOADED_DIRECTION_SLOT_POLICY = {
    "version": "existing_complete_pool_object_drop_direction_round_robin8_then_far_priority_v1",
    "trigger": "current_full_EE_explicitly_false_and_current_navigation_true",
    "group_center": "requested_object_drop_not_compensated_tool_xy",
    "representative_separation_rad": math.radians(8.),
    "group_rule": "first_original_score_order_representative_with_wrapped_distance_strictly_less_than8deg",
    "family_members_are_not_claimed_pairwise_within8deg": True,
    "candidate_full_EE_limit": 8, "route_limit": 2, "extra_fine_operations": 0,
    "additional_current_EE_preflight_limit": 1,
    "additional_candidate_Astar_IK_or_EE_scans": 0,
    "native_loaded_arrival_radius_m": .067,
    "selection_is_not_original_first8": True,
    "coordinates_scores_or_original_row_objects_changed": False,
    "sorting_or_distance_is_execution_qualification": False,
}


def allocate_loaded_recovery_slots(candidates, object_drop_xy, actual_base_xy,
                                   current_EE, current_navigation):
    """Allocate8 slots from the already generated pool, without new search.

    Representatives and family members retain original generator score order.
    This is an explicit new finite search allocation. Different directions or
    distance>67mm do not certify IK, hand clearance, tracking, or actual arrival.
    All original live full gates remain the caller's responsibility.
    """
    pool = list(candidates)
    base, drop = _xy(actual_base_xy), _xy(object_drop_xy)
    current_EE = current_EE if isinstance(current_EE, dict) else {}
    current_navigation = current_navigation if isinstance(current_navigation, dict) else {}
    triggered = bool(current_EE.get("passed") is False and current_navigation.get("passed") is True)
    metadata = {"policy": deepcopy(LOADED_DIRECTION_SLOT_POLICY), "triggered": triggered,
        "full_existing_pool_count": len(pool), "requested_object_drop_xy_m": drop,
        "ordering_base_xy_m": base, "current_full_EE_passed": current_EE.get("passed"),
        "current_full_EE_reason": current_EE.get("reason"),
        "current_navigation_passed": current_navigation.get("passed"),
        "original_first8_indices": list(range(min(8, len(pool)))),
        "same_original_coordinates_scores_and_row_objects": True,
        "new_Astar_IK_or_candidate_EE_queries": 0,
        "all_original_full_gates_still_required": True}
    if not triggered:
        metadata.update(selected_round_robin_indices=metadata["original_first8_indices"],
            ordered_selected_indices=metadata["original_first8_indices"],
            selected_rows=[], direction_families=[], original_first8_unchanged=True)
        return pool[:8], metadata
    groups, entries = [], []
    for index, row in enumerate(pool):
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ValueError("Original scored parking row required")
        score, point = _number(row[0]), _xy(row[1])
        delta = [point[i] - drop[i] for i in range(2)]
        if math.hypot(*delta) <= 1e-12:
            raise ValueError("Parking direction at the object drop is undefined")
        bearing = math.atan2(delta[1], delta[0])
        family = next((i for i, group in enumerate(groups)
            if abs(math.atan2(math.sin(bearing-group["representative_bearing_rad"]),
                math.cos(bearing-group["representative_bearing_rad"]))) < math.radians(8.)), None)
        if family is None:
            family = len(groups)
            groups.append({"representative_bearing_rad": bearing, "original_pool_indices": []})
        groups[family]["original_pool_indices"].append(index)
        entries.append({"original_pool_index": index, "original_score": score,
            "parking_xy_m": point, "around_object_drop_bearing_rad": bearing,
            "direction_family_index": family, "distance_from_ordering_base_m": math.dist(point, base)})
    rr = [group["original_pool_indices"][rank]
        for rank in range(max((len(group["original_pool_indices"]) for group in groups), default=0))
        for group in groups if rank < len(group["original_pool_indices"])]
    selected = rr[:8]
    ordered = sorted(selected, key=lambda index: entries[index]["distance_from_ordering_base_m"] <= .067)
    metadata.update(direction_families=groups, selected_round_robin_indices=selected,
        ordered_selected_indices=ordered, selected_rows=[entries[index] for index in ordered],
        original_first8_unchanged=ordered == list(range(min(8, len(pool)))),
        selected_set_may_differ_from_original_first8=True,
        far_priority_only_within_selected_eight=True,
        native_arrival_control_or_geometry_threshold_changed=False)
    return [pool[index] for index in ordered], metadata


def completed_rgb_departure_feedback(env, *, target, mission_context, record,
                                     epoch_result, block_radius_m):
    """No extra sensing; preserve native placement success and all timestamps.

    Unknown/full-scene failure is an explicit navigation stop, not a failed
    placement or a fabricated carry. This candidate has no automatic unlock
    from that stop: a separate fresh-scene/full-plan recovery is still needed.
    """
    result = {"passed": False, "ready": None, "reason": None,
        "placement_success_preserved": True, "extra_sense_calls": 0,
        "automatic_recovery_or_clear_pending": False}
    try:
        if (getattr(env, "r6_task_context", None) is not mission_context
                or not isinstance(record, dict) or record.get("success") is not True
                or record.get("target_color") != target
                or getattr(env, "_carry", None) is not None
                or getattr(env, "holding", None) is not False):
            raise ValueError("Post-release feedback lacks completed empty task identity")
        applied = getattr(env, "r6_departure_last_applied_release", None)
        if (getattr(env, "_r6_departure_applied_mission_context", None) is not mission_context
                or not isinstance(applied, dict) or applied.get("target_color") != target
                or type(applied.get("release_serial")) is not int or applied["release_serial"] < 1
                or applied.get("trial_seq") != record.get("trial")
                or applied.get("original_carry_off_returned_normally") is not True
                or applied.get("registered_carry_observed_cleared") is not True):
            raise ValueError("Post-release feedback lacks this trial's actually applied registered release")
        if (type(applied.get("carry_generation")) is not int or applied["carry_generation"] < 1
                or type(getattr(env, "_r6_payload_geometry_generation", None)) is not int
                or env._r6_payload_geometry_generation != applied["carry_generation"]
                or type(getattr(env, "r6_departure_release_serial", None)) is not int
                or env.r6_departure_release_serial != applied["release_serial"]):
            raise ValueError("Post-release feedback cannot borrow an earlier carry generation or release serial")
        if (not isinstance(epoch_result, dict) or epoch_result.get("passed") is not True
                or epoch_result.get("reference_committed") is not True):
            raise ValueError("No newly committed postplacement RGB measurement")
        measured = epoch_result.get("observation_record")
        live = getattr(env, "r6_observation_records", {}).get(target)
        if (not isinstance(measured, dict) or measured != live
                or measured.get("color") != target
                or measured.get("source") != "fixed_rgb"
                or measured.get("is_new_measurement") is not True
                or not isinstance(measured.get("measurement_id"), str)
                or not measured["measurement_id"]):
            raise ValueError("Post-release feedback must use the identical new RGB record")
        if _number(measured.get("timestamp_s")) < _number(applied.get("time_s")):
            raise ValueError("Post-release RGB measurement predates the applied release")
        records = validated_observed_positions(env, refresh=False)
        certificate = navigation_clearance_certificate(base_xy=env.chassis_xy(),
            object_xy=measured["xy_m"], color=target, observed_records=records,
            now_s=env.data.time, block_radius_m=block_radius_m,
            expected_source="fixed_rgb", prediction=False)
        result.update(certificate, measurement_id=measured["measurement_id"],
            qualified_postplacement_observation=deepcopy(measured),
            release_serial=applied["release_serial"], late_check_serial=applied["late_check_serial"],
            carry_generation=applied["carry_generation"],
            global_fresh_scene_available=True, placement_success_preserved=True,
            necessary_condition_only=True)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        result.update(reason=type(exc).__name__ + ":" + str(exc),
            global_fresh_scene_available=False, necessary_condition_only=True)
    if result.get("passed") is not True:
        # Never clear an older stop on a later result. No field here writes
        # holding, carry, qpos, controls, RGB XY or measurement timestamps.
        if getattr(env, "r6_post_release_departure_request", None) is None:
            env.r6_post_release_departure_request = deepcopy(result)
        env.stop_wheels()
    record_departure(env, "postrelease_RGB_navigation_readiness", **{**result,
        "target_color": target, "trial_seq": record.get("trial") if isinstance(record, dict) else None})
    return result


def departure_summary(env):
    return {"policy": deepcopy(DEPARTURE_POLICY),
        "events": deepcopy(getattr(env, "r6_departure_events", [])),
        "observation_operations": deepcopy(getattr(env, "r6_departure_observation_operations",
            {"requests": 0, "completed": 0, "failed": 0, "by_operation": {}})),
        "observation_count_scope": "known departure forecast/repark observation-bearing requests only; not all native observations",
        "actual_additional_RGB_render_count": None,
        "observation_requests_are_not_render_or_measurement_totals": True,
        "postrelease_navigation_pending": deepcopy(getattr(env, "r6_post_release_departure_request", None)),
        "pending_stop_has_automatic_fresh_plan_recovery": False,
        "global_readiness_not_inferred_from_one_color": True,
        "original_placement_success_not_relabelled": True,
        "original_safety_thresholds_changed": False}


def departure_report_checks(report, *, rgb):
    summary = report.get("ub4_r6_departure_readiness")
    if not isinstance(summary, dict):
        summary = {}
    events = summary.get("events")
    events = events if isinstance(events, list) else []
    trials = report.get("trials")
    successful = [(t.get("trial"), t.get("target_color")) for t in trials
                  if isinstance(t, dict) and t.get("success") is True] if isinstance(trials, list) else None
    epochs = (report.get("ub4_r6_postplacement_rgb_reference") or {}).get("events", [])
    epochs = epochs if isinstance(epochs, list) else []
    def real_time(value):
        return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value) and value >= 0.
    def measured_feedback(row, seq, color, release_time):
        measured = row.get("qualified_postplacement_observation")
        if (not isinstance(measured, dict) or measured.get("source") != "fixed_rgb"
                or measured.get("color") != color
                or measured.get("is_new_measurement") is not True
                or not real_time(measured.get("timestamp_s"))
                or measured["timestamp_s"] != row.get("time_s")
                or measured["timestamp_s"] < release_time
                or measured.get("measurement_id") != row.get("measurement_id")
                or not isinstance(measured.get("measurement_id"), str) or not measured["measurement_id"]
                or measured.get("xy_m") != row.get("object_xy_m")
                or row.get("is_prediction") is not False):
            return False
        try:
            _number(row.get("physical_clearance_proxy_m"))
            recomputed = navigation_clearance_certificate(base_xy=row["base_xy_m"], object_xy=measured["xy_m"],
                color=color, observed_records=row["neighbor_observation_records"], now_s=row["time_s"],
                block_radius_m=row["native_block_obstacle_radius_m"], expected_source="fixed_rgb", prediction=False)
        except (KeyError, TypeError, ValueError):
            return False
        own = row["neighbor_observation_records"].get(color)
        if (not recomputed["passed"] or recomputed["physical_clearance_proxy_m"] != row.get("physical_clearance_proxy_m")
                or not isinstance(own, dict) or own.get("cached_estimate") is not False
                or own.get("original_measurement_age_s") != 0.
                or any(own.get(key) != value for key, value in measured.items())):
            return False
        return len([e for e in epochs if isinstance(e, dict) and e.get("target_color") == color
            and e.get("passed") is True and e.get("reference_committed") is True
            and e.get("measurement_id") == measured["measurement_id"]
            and real_time(e.get("time_s")) and e["time_s"] == measured["timestamp_s"]]) == 1
    def certified_late(row, release, color, release_time):
        cert = row.get("certificate")
        forecast = cert.get("release_pose_forecast") if isinstance(cert, dict) else None
        if (not isinstance(forecast, dict) or forecast.get("source") != "registered_release_forecast"
                or forecast.get("held_pose_source") != "simulation_current_relative_pose_telemetry"
                or forecast.get("color") != color or forecast.get("is_prediction") is not True
                or cert.get("target_color") != color
                or not real_time(forecast.get("timestamp_s")) or forecast["timestamp_s"] != release_time
                or not real_time(cert.get("timestamp_s")) or cert["timestamp_s"] != release_time
                or forecast.get("xy_m") != cert.get("object_xy_m")
                or cert.get("object_position_source") != "current_registered_relative_pose_and_robot_tool_release_forecast"
                or cert.get("requested_object_drop_xy_m") != release.get("requested_object_drop_xy_m")):
            return False
        try:
            _number(cert.get("physical_clearance_proxy_m"))
            _xy(release["requested_object_drop_xy_m"])
            recomputed = navigation_clearance_certificate(base_xy=cert["base_xy_m"], object_xy=forecast["xy_m"],
                color=color, observed_records=cert["neighbor_observation_records"], now_s=release_time,
                block_radius_m=cert["native_block_obstacle_radius_m"],
                expected_source="fixed_rgb" if rgb else "ground_truth", prediction=True)
        except (KeyError, TypeError, ValueError):
            return False
        return (recomputed["passed"] is True and cert.get("physical_clearance_proxy_m") == recomputed["physical_clearance_proxy_m"]
            and cert.get("minimum_navigation_clearance_m") == recomputed["minimum_navigation_clearance_m"])
    def matches(seq, color):
        if type(seq) is not int or seq < 1 or color not in COLORS:
            return False
        applied = [row for row in events if isinstance(row, dict) and row.get("event") == "native_carry_off_completed"
            and type(row.get("trial_seq")) is int and row["trial_seq"] == seq and row.get("target_color") == color
            and type(row.get("release_serial")) is int and row["release_serial"] > 0
            and type(row.get("late_check_serial")) is int and row["late_check_serial"] > 0
            and type(row.get("carry_generation")) is int and row["carry_generation"] > 0
            and row.get("original_carry_off_returned_normally") is True
            and row.get("registered_carry_observed_cleared") is True and row.get("late_certificate_passed") is True]
        for release in applied:
            applied_index = next(i for i, row in enumerate(events) if row is release)
            release_time = release.get("time_s")
            if isinstance(release_time, bool) or not isinstance(release_time, Real) or not math.isfinite(release_time) or release_time < 0.:
                continue
            late = [row for index, row in enumerate(events) if index < applied_index and isinstance(row, dict)
                and row.get("event") == "late_prerelease_navigation_clearance"
                and type(row.get("trial_seq")) is int and row["trial_seq"] == seq and row.get("target_color") == color
                and type(row.get("late_check_serial")) is int
                and row.get("late_check_serial") == release["late_check_serial"]
                and isinstance(row.get("certificate"), dict)
                and row["certificate"].get("passed") is True and row["certificate"].get("is_prediction") is True
                and not isinstance(row.get("time_s"), bool) and isinstance(row.get("time_s"), Real)
                and math.isfinite(row["time_s"]) and row["time_s"] == release_time
                and type((row["certificate"].get("release_pose_forecast") or {}).get("carry_generation")) is int
                and (row["certificate"].get("release_pose_forecast") or {}).get("carry_generation") == release["carry_generation"]
                and (row["certificate"].get("release_pose_forecast") or {}).get("timestamp_s") == release_time
                and real_time((row["certificate"].get("release_pose_forecast") or {}).get("held_pose_measurement_timestamp_s"))
                and 0. <= release_time - row["certificate"]["release_pose_forecast"]["held_pose_measurement_timestamp_s"] <= .020]
            if len(late) != 1 or not certified_late(late[0], release, color, release_time):
                continue
            if not rgb:
                return True
            feedback = [row for index, row in enumerate(events) if index > applied_index and isinstance(row, dict)
                and row.get("event") == "postrelease_RGB_navigation_readiness"
                and type(row.get("trial_seq")) is int and row["trial_seq"] == seq and row.get("target_color") == color
                and type(row.get("release_serial")) is int and row["release_serial"] == release["release_serial"]
                and type(row.get("late_check_serial")) is int and row["late_check_serial"] == release["late_check_serial"]
                and type(row.get("carry_generation")) is int and row["carry_generation"] == release["carry_generation"]
                and row.get("passed") is True and row.get("ready") is True
                and row.get("global_fresh_scene_available") is True
                and not isinstance(row.get("time_s"), bool) and isinstance(row.get("time_s"), Real)
                and math.isfinite(row["time_s"]) and row["time_s"] >= release_time
                and isinstance(row.get("measurement_id"), str) and row["measurement_id"]]
            if len(feedback) == 1 and measured_feedback(feedback[0], seq, color, release_time):
                return True
        return False
    all_serials = [row.get("release_serial") for row in events
                   if isinstance(row, dict) and row.get("event") == "native_carry_off_completed"]
    used_late_serials = [row.get("late_check_serial") for row in events
                   if isinstance(row, dict) and row.get("event") == "native_carry_off_completed"]
    return {
        "departure_prevention_contract_declared": summary.get("policy") == DEPARTURE_POLICY
            and summary.get("global_readiness_not_inferred_from_one_color") is True
            and summary.get("original_safety_thresholds_changed") is False,
        "postrelease_navigation_readiness_not_pending": "postrelease_navigation_pending" in summary
            and summary["postrelease_navigation_pending"] is None,
        "applied_release_serials_are_unique_positive_integers": all(type(x) is int and x > 0 for x in all_serials)
            and len(all_serials) == len(set(all_serials)),
        "one_late_check_cannot_cover_two_carry_off_applications": all(type(x) is int and x > 0 for x in used_late_serials)
            and len(used_late_serials) == len(set(used_late_serials)),
        "each_completed_target_had_applied_release_and_late_navigation_check": successful is not None
            and len(successful) == len(set(successful))
            and all(matches(seq, color) for seq, color in successful),
        "completed_RGB_targets_have_same_trial_new_fresh_scene_feedback": not rgb or (
            successful is not None and all(matches(seq, color) for seq, color in successful)),
    }
