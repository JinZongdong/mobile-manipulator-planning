"""Actual empty-hand legacy escape: bounded body-axis rays and step guards.

This is not an R5 refined bridge. The inherited uncertainty route assessment,
speed search, native resampling/tracker, wheel control and physical model stay
authoritative. No simulator pose, payload registration or observation is set.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
from numbers import Real

import numpy as np
import nav
from nav_ub4_9_r3 import R3GridMap
from nav_ub4_9_r5 import R5GridMap, POLICY as R5_POLICY
from nav_ub4_9_r2 import RouteSpeedContract
from execution_navigation_ub4_9_r5 import R5KinematicDriver
from execution_safety_ub4_9_r2 import numerical_abort_reason
from pick_navigation_recovery_r6 import require_empty, require_higher_clear, robot_state
from task_search_ub4_9_r2 import exact_key
from manipulation_observation_r6 import validated_observed_positions
from main import _block_obstacle_radius
from config import LIFT_Z, CARRY_FRONT
from strict_parking_precision_r6 import StrictPrecisionTurnMixin


POLICY = {
    "version": "typed_empty_checkpoint_original67_priority_or_continuous_body_strict20_v4",
    "scope": "actual_driver_only; stopgo; empty_open; blocked_original_grid; physical_proxy_12_to_original40mm",
    "original_direction_count": 8, "replaced_direction_count": 2,
    "maximum_distance_samples_per_ray": 40, "distance_step_m": .01,
    "maximum_rest_Astar_calls": 8, "geometric_rest_expanded_node_cap": None,
    "geometric_rest_expanded_nodes_observed": None,
    "geometric_budget": "unchanged_original_self_astar; at_most_one_call_per_ray_and_eight_calls_total",
    "mechanics_state_Astar_node_budget": "inherited_original_released_80000_not_a_new_geometric_node_counter",
    "original_native_stopgo_tolerance_m": .05, "original_native_reverse_domain_m": .14,
    "original_native_alignment_trigger_rad": .150,
    "original_navigation_minimum_m": .012, "original_navigation_drawdown_m": .003,
    "original_legacy_sampled_drawdown_m": .002,
    "endpoint_arrival_ball_m": .067,
    "full_original_mechanics_speed_search_required": True,
    "refined40mm_bridge_gate_changed": False,
    "actual_native_calls_observed_not_inferred_from_metadata": True,
    "step_guard": "complete_original_super_step1_then_original_higher_priority_then_same_Nav12mm_3mm",
    "new_model_or_feedback_state_queries": False,
    "physical_or_budget_thresholds_relaxed": False,
    "execution": "one_original_native_no_pivot_forward_or_reverse_checkpoint_then_actual_stop_fresh_scene_parent_bounded_replan",
    "forward_motion_has_no_extra14cm_restriction": True,
    "reverse_selection_remains_the_original_native_below14cm_and_above135deg_rule": True,
    "both_signs_require_their_typed_ball_and_original_physical12mm_2mm_bridge": True,
    "maximum_extra_scene_refreshes_per_accepted_checkpoint": 1,
    "fresh_scene_proof": "callable_original_refresh_and_all_native_measurements_new_by_timestamp_or_explicit_id; unknown_same_clock_receipts_remain_blocked",
    "complete_navigation_success_returned_by_checkpoint": False,
}
# Original R5 POLICY is never changed. The tighter radius belongs only to a
# different empty checkpoint executor with tighter actual drive inputs and an
# independently measured final-position postcondition after native braking.
ORIGINAL67 = {"kind": "original_native67mm", "native_tol_m": .05, "acceptance_radius_m": .067}
STRICT20 = {"kind": "strict_empty20mm", "native_tol_m": .005, "acceptance_radius_m": .020}
POLICY.update(original67_class_has_absolute_priority=True,
    typed_strict20_control_primitive=deepcopy(STRICT20),
    strict20_endpoint_selection="continuous_point_on_the_existing_first_two_body_axis_rays",
    strict20_continuous_to_original_rest_connector_requires_original_full40mm_certificate=True,
    selected_typed_ball_and_original_physical12mm_2mm_bridge_always_required=True,
    original_R5_arrival_ball_policy_modified=False,
    smaller_ball_is_not_valid_without_tighter_native_call_and_actual_postbraking_acceptance=True)
ORIGINAL_R5_ESCAPE = R5GridMap._escape_blocked_start
ORIGINAL_R5_RESAMPLE = R5GridMap._resample_path
ORIGINAL_R5_FOLLOW = R5KinematicDriver.follow_path
_NO_EXECUTION_CONTRACT = object()
_NATIVE_DRIVE_SIGNATURE = inspect.signature(nav.KinematicDriver.drive_to)


class LegacyExitStop(RuntimeError):
    """Own ordinary navigation stop, never a numeric/payload exception."""


def _real(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("Explicit finite real required")
    value = float(value)
    if not math.isfinite(value): raise ValueError("Explicit finite real required")
    return value


def _point(value):
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2:
        raise ValueError("Explicit planar point required")
    return tuple(_real(x) for x in value)


def _path_hash(path):
    return hashlib.sha256(json.dumps([_point(x) for x in path], separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


def _facts_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _query_snapshot(query):
    gate = query.event.get("original_full_route_result", {})
    fields = {"query_serial": query.event["query_serial"],
        "trial_seq": query.mission.get("trial_seq"), "target_color": query.mission.get("target_color"),
        "start_xy_m": list(query.start), "goal_xy_m": list(query.goal), "actual_start_yaw_rad": query.yaw,
        "stable_action": {key: deepcopy((query.mission.get("mission_plan") or {}).get(key))
            for key in ("color", "pick_spot", "drop_spot", "drop_xy", "transport_profile", "transport")},
        "original_full_route_result": {key: deepcopy(gate.get(key)) for key in
            ("planner", "accepted", "route_mechanics", "recommended_speed_scale")},
        "original_resample_spacing_m": .18,
        "source_path_sha256": query.candidate["source_path_sha256"],
        "resampled_path_sha256": query.candidate["resampled_path_sha256"],
        "checkpoint_primitive": deepcopy(query.candidate["checkpoint_primitive"]),
        "geometry": {"static_rectangles": [list(row) for row in nav.OBS],
            "dynamic_obstacles": [list(row) for row in query.grid.dynamic_obstacles],
            "robot_radius_m": nav.ROBOT_RADIUS, "inflate_m": nav.OBS_INFLATE,
            "res_m": query.grid.res, "xmin": query.grid.xmin, "xmax": query.grid.xmax,
            "ymin": query.grid.ymin, "ymax": query.grid.ymax,
            "grid_sha256": hashlib.sha256(query.grid.grid.tobytes()).hexdigest()}}
    return {**fields, "query_id": _facts_hash(fields)}


def _pose(env):
    point, yaw = env.chassis_pose()
    return _point(point[:2]), _real(yaw)


def _mission(env):
    context = getattr(env, "r6_task_context", None)
    if not isinstance(context, dict) or context.get("target_color") not in ("red", "blue", "yellow"):
        raise ValueError("Actual current mission is required")
    return context, exact_key({key: context.get(key) for key in ("trial_seq", "target_color", "mission_plan")})


def _scene(env):
    # No fresh sensing or object pose query. Protect this query's exact source
    # records against replacement/mutation; original observation admission and
    # all actual stopping checks remain outside this module.
    return exact_key(getattr(env, "r6_observation_records", None))


def _primitive(certificate):
    value = certificate.get("checkpoint_primitive") if isinstance(certificate, dict) else None
    if value not in (ORIGINAL67, STRICT20):
        raise LegacyExitStop("unknown_or_changed_checkpoint_primitive")
    return value


def strict_empty20_arrival_ball(grid, center, geometry):
    """Same closed-cell/full40mm oracle, separately typed fixed20mm ball."""
    radius = STRICT20["acceptance_radius_m"]
    occupied = np.argwhere(grid.grid)
    if len(occupied):
        centres = np.column_stack((grid.xmin + occupied[:, 0] * grid.res,
                                   grid.ymin + occupied[:, 1] * grid.res))
        delta = np.maximum(np.abs(centres - np.asarray(center)) - grid.res / 2., 0.)
        nearest = float(np.min(np.linalg.norm(delta, axis=1))) - 1e-12
    else:
        nearest = math.hypot(grid.xmax-grid.xmin, grid.ymax-grid.ymin)
    boundary = min(center[0]-grid.xmin, grid.xmax-center[0],
                   center[1]-grid.ymin, grid.ymax-center[1]) - 1e-12
    planning = geometry.certificate(center, center)["minimum_planning_clearance_m"] - radius
    reasons = []
    if nearest <= radius: reasons.append("arrival_ball_intersects_closed_occupied_grid_Voronoi_square")
    if boundary <= radius: reasons.append("arrival_ball_not_strictly_inside_map")
    if planning < R5_POLICY["planning_extra_margin_m"]: reasons.append("arrival_ball_loses_full_protection_plus40mm")
    return {"valid": not reasons, "rejection_reasons": reasons, "radius_m": radius,
        "center_xy_m": list(center), "minimum_occupied_cell_distance_m": nearest,
        "map_boundary_distance_m": boundary, "grid_voronoi_half_width_m": grid.res/2.,
        "grid_voronoi_cells_closed_for_conservative_rounding_ties": True,
        "all_grid_cells_free": nearest > radius and boundary > radius,
        "minimum_planning_clearance_m": planning,
        "full_planning_protection_maintained": planning >= R5_POLICY["planning_extra_margin_m"],
        "full_dynamic_planning_radii_retained": True,
        "planning_extra_margin_m": R5_POLICY["planning_extra_margin_m"], "rounding_allowance_m": 1e-12,
        "producer": "typed_strict_empty20_not_original_R5_POLICY"}


def _check_token_certificate(token):
    certificate = token.get("certificate")
    _primitive(certificate)
    if (exact_key(certificate) != token.get("certificate_key")
            or token["query"].candidate is not certificate):
        raise LegacyExitStop("checkpoint_certificate_or_primitive_changed")


def _measurement_receipts(env):
    """Native observation identities only; unrelated metadata is not freshness."""
    rows = getattr(env, "r6_observation_records", None)
    if not isinstance(rows, dict): return {}
    result = {}
    for color, row in rows.items():
        if color not in ("red", "blue", "yellow") or not isinstance(row, dict): continue
        try:
            result[color] = {"source": row.get("source"), "timestamp_s": _real(row.get("timestamp_s")),
                "measurement_id": row.get("measurement_id"), "xy_m": list(_point(row.get("xy_m"))),
                "is_new_measurement": row.get("is_new_measurement")}
        except (TypeError, ValueError, OverflowError): continue
    return result


def _fresh_measurements_since(env, before, not_before):
    current = _measurement_receipts(env)
    if set(current) != {"red", "blue", "yellow"}: return False
    for color, row in current.items():
        old = before.get(color, {})
        receipt_id = row["measurement_id"]
        changed_id = (isinstance(receipt_id, str) and bool(receipt_id)
            and receipt_id != old.get("measurement_id"))
        changed_stamp = row["timestamp_s"] > old.get("timestamp_s", math.inf)
        if (row["source"] not in ("fixed_rgb", "ground_truth") or row["source"] != old.get("source")
                or row["is_new_measurement"] is not True or row["timestamp_s"] < not_before
                or not (changed_id or changed_stamp)):
            return False
    return True


def _remember_failed_scene(driver, *, before=None):
    driver._legacy_last_failed_scene = {"time_s": _real(driver.env.data.time),
        "measurements": deepcopy(_measurement_receipts(driver.env) if before is None else before)}


def native_first_dispatch(waypoints, start, yaw):
    """Literal original stopgo/drive_to admission, not execution evidence."""
    start, yaw = _point(start), _real(yaw)
    skipped = 0
    for index, waypoint in enumerate(waypoints[1:], start=1):
        point = _point(waypoint)
        distance = math.dist(point, start)
        if distance <= nav.STOPGO_PATH_TOL:
            skipped += 1
            continue
        bearing = math.atan2(point[1] - start[1], point[0] - start[0])
        error = nav._wrap_angle(bearing - yaw)
        sign = -1 if distance < .14 and abs(error) > 3. * np.pi / 4. else 1
        desired = bearing if sign > 0 else nav._wrap_angle(bearing + np.pi)
        turn = nav._wrap_angle(desired - yaw)
        return {"passed": distance > .05 and abs(turn) <= .150,
            "first_index": index, "first_xy_m": list(point), "distance_m": distance,
            "motion_sign": sign, "desired_yaw_rad": desired, "initial_turn_rad": turn,
            "skipped_original_waypoints": skipped,
            "scope": "original_native_dispatch_prediction_not_an_observed_call"}
    return {"passed": False, "reason": "all_original_waypoints_would_be_skipped"}


def replacement_directions(yaw):
    """Replace two nearest opposite cardinal slots; never append extra rays."""
    yaw = nav._wrap_angle(_real(yaw))
    values = [float(index * np.pi / 4.) for index in range(8)]
    first = min(range(8), key=lambda i: (abs(nav._wrap_angle(values[i] - yaw)), i))
    second = (first + 4) % 8
    return [nav._wrap_angle(yaw + np.pi), yaw] + [value for i, value in enumerate(values) if i not in (first, second)]


@dataclass
class _Query:
    driver: object
    grid: object
    start: tuple
    goal: tuple
    yaw: float
    robot: object
    mission: object
    mission_key: object
    scene: object
    geometry: object
    profile: object
    profile_key: object
    event: dict
    candidate: object = None


def _original_higher(driver):
    controller = getattr(driver.env, "execution_safety_controller", None)
    if controller is None:
        raise ValueError("Original execution safety controller required")
    # Both are the existing software guards; no dynamics/grasp/contact producer
    # is sampled a second time and no healthy feedback window is appended.
    require_higher_clear(controller, numerical_abort_reason)
    if driver._r2_motion_entry_rejected():
        raise LegacyExitStop("original_driver_motion_entry_rejected")
    require_empty(controller, numerical_abort_reason)


def _actual_admission(driver):
    """Existing complete scene and compact empty posture, no extra observation."""
    _original_higher(driver)
    env, grid = driver.env, driver.gmap
    mission, _ = _mission(env)
    no_render = getattr(mission.get("args"), "no_render", None)
    if type(no_render) is not bool: raise LegacyExitStop("legacy_exit_unknown_perception_mode")
    rows = validated_observed_positions(env, refresh=False)
    expected_source = "ground_truth" if no_render else "fixed_rgb"
    if set(rows) != {"red", "blue", "yellow"} or any(row.get("source") != expected_source for row in rows.values()):
        raise LegacyExitStop("legacy_exit_incomplete_or_unknown_current_scene")
    zone = mission.get("zone_xy")
    expected = sorted((*_point(row["xy_m"]), _block_obstacle_radius(row["xy_m"], zone)) for row in rows.values())
    if sorted(tuple(row) for row in grid.dynamic_obstacles) != expected:
        raise LegacyExitStop("legacy_exit_execution_map_differs_from_qualified_scene")
    tool, base = np.asarray(env.tool_pos(), float), np.asarray(env.arm_base_world(), float)
    if (tool.shape != (3,) or base.shape != (3,) or not np.all(np.isfinite(tool)) or not np.all(np.isfinite(base))
            or tool[2] < LIFT_Z - .02 or np.linalg.norm(tool[:2] - base[:2]) > CARRY_FRONT + .035):
        raise LegacyExitStop("legacy_exit_original_empty_compact_posture_not_verified")
    return {"tool_z_m": float(tool[2]), "planar_reach_m": float(np.linalg.norm(tool[:2] - base[:2])),
        "source": "original_compact_empty_posture_and_existing_complete_20s_scene_no_extra_query"}


def _query_unchanged(query, *, require_pose):
    driver, grid, env = query.driver, query.grid, query.driver.env
    _original_higher(driver)
    mission, key = _mission(env)
    if (driver.gmap is not grid or getattr(grid, "_legacy_actual_driver", None) is not driver
            or mission is not query.mission or key != query.mission_key
            or _scene(env) != query.scene or grid._geometry_signature() != query.geometry
            or grid.mechanics is not query.profile or exact_key(grid.mechanics.signature) != query.profile_key):
        raise LegacyExitStop("legacy_exit_query_or_actual_context_changed")
    if require_pose and (_pose(env) != (query.start, query.yaw) or robot_state(env) != query.robot):
        raise LegacyExitStop("legacy_exit_initial_robot_pose_changed")


class BodyAxisLegacyEscapeMixin:
    """Opt-in actual-query geometry. Nominal/task/loaded paths stay inherited."""

    def plan(self, start_xy, goal_xy, start_yaw=0., planner="astar", goal_yaw=None):
        self._legacy_exit_token = None
        owner = getattr(self, "_legacy_actual_driver", None)
        if owner is not None and (getattr(owner, "_legacy_scene_refresh_failed", False)
                                  or getattr(owner, "_legacy_call_abort", False)):
            self.last_plan_info = {"accepted": False, "path_found": False,
                "failure_reason": "legacy_exit_reobserve_required"}
            return None
        if (owner is None or owner.gmap is not self or planner != "ustable"
                or getattr(owner, "tracking_mode", None) != "stopgo"
                or getattr(owner.env, "holding", None) is not False
                or getattr(owner.env, "_carry", object()) is not None):
            return super().plan(start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)
        if numerical_abort_reason(owner.env) is not None:
            _original_higher(owner)  # Preserve the original failure before any geometry query.
        try:
            start, goal, yaw = _point(start_xy), _point(goal_xy), _real(start_yaw)
        except (TypeError, ValueError, OverflowError):
            return super().plan(start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)
        clearance = float(self.physical_clearance(*start))
        profile = self.mechanics
        # At >=the original40mm protection, retain R5's ordinary/refined logic.
        # The new ray set is solely the weak legacy narrow-band domain where
        # its stronger refined bridge's start40mm condition cannot hold.
        if (self.free(*start) or not .012 <= clearance < nav.OBS_INFLATE
                or profile is None or getattr(profile, "v6_payload_mass_kg", None) != 0.):
            return super().plan(start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)
        _original_higher(owner)
        compact = _actual_admission(owner)
        if getattr(self, "_legacy_query", None) is not None:
            raise LegacyExitStop("nested_legacy_exit_geometry_query")
        mission, mission_key = _mission(owner.env)
        event = {"event": "bounded_actual_empty_legacy_body_axis_query", "time_s": float(owner.env.data.time),
            "start_xy_m": list(start), "goal_xy_m": list(goal), "actual_start_yaw_rad": yaw,
            "start_physical_proxy_m": clearance, "accepted_by_original_full_route_gate": False,
            "work": {"rays": 0, "distance_samples": 0, "rest_Astar_calls": 0, "geometric_expanded_nodes": None},
            "mechanics_state_node_budget": "unchanged_original80000", "refined_bridge_claimed": False}
        serial = getattr(owner, "_legacy_query_serial", 0) + 1
        owner._legacy_query_serial = serial
        event["query_serial"] = serial
        event["original_empty_posture_and_scene_admission"] = compact
        query = _Query(owner, self, start, goal, yaw, robot_state(owner.env), mission, mission_key,
            _scene(owner.env), self._geometry_signature(), profile, exact_key(profile.signature), event)
        _query_unchanged(query, require_pose=True)
        previous_cache = self._plan_cache
        self._plan_cache = {}  # Never publish a scope-specific path into the parent cache.
        self._legacy_query = query
        try:
            path = super().plan(start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)
            _query_unchanged(query, require_pose=True)
            if path is not None and query.candidate is not None:
                if _path_hash(path) != query.candidate["source_path_sha256"] or self.last_plan_info.get("accepted") is not True:
                    raise LegacyExitStop("legacy_exit_full_gate_path_binding_failed")
                event["accepted_by_original_full_route_gate"] = True
                event["original_full_route_result"] = deepcopy(self.last_plan_info)
                event["query_snapshot"] = _query_snapshot(query)
                self._legacy_exit_token = {"query": query, "certificate": query.candidate,
                    "certificate_key": exact_key(query.candidate), "consumed": False}
                self.last_plan_info = {**self.last_plan_info, "actual_empty_body_axis_legacy_exit": deepcopy(query.candidate),
                    "legacy_exit_work": deepcopy(event["work"])}
            return path
        finally:
            self._plan_cache = previous_cache
            self._legacy_query = None
            events = getattr(self, "legacy_exit_queries", [])
            events.append(deepcopy(event)); del events[:-128]
            self.legacy_exit_queries = events

    def _escape_blocked_start(self, start_xy, goal_xy):
        query = getattr(self, "_legacy_query", None)
        if query is None or (_point(start_xy), _point(goal_xy)) != (query.start, query.goal):
            return super()._escape_blocked_start(start_xy, goal_xy)
        _query_unchanged(query, require_pose=True)
        geometry, _ = self._r5_snapshot()
        # A single sampling pass stores each ray's first original67 candidate
        # and, only for fallback, its first independently eligible strict20.
        # Searches are deferred so no strict20 Astar call runs when any original
        # geometry option is usable. Each ray still owns at most one rest call.
        rays = []
        for ray_index, angle in enumerate(replacement_directions(query.yaw)):
            query.event["work"]["rays"] += 1
            previous = float(self.physical_clearance(*query.start))
            original_candidate = strict_candidate = None
            for index in range(1, 41):
                query.event["work"]["distance_samples"] += 1
                distance = index * .01
                xy = tuple(query.start[k] + distance * (math.cos(angle), math.sin(angle))[k] for k in (0, 1))
                clearance = float(self.physical_clearance(*xy))
                if clearance < .012 or clearance < previous - .002: break
                previous = max(previous, clearance)
                if not self.free(*xy): continue
                rounded = self.to_xy(*self.to_idx(*xy))
                first = native_first_dispatch([query.start, rounded], query.start, query.yaw)
                ball = self._r5_arrival_ball_certificate(rounded, geometry)
                if first["passed"] and ball["valid"]:
                    original_candidate = (xy, rounded, distance, index, ray_index)
                    break  # Preserve exactly the old original67 sampling stop.
                if (ray_index < 2 and strict_candidate is None
                        and native_first_dispatch([query.start, xy], query.start, query.yaw)["passed"]
                        and strict_empty20_arrival_ball(self, xy, geometry)["valid"]):
                    strict_candidate = (xy, rounded, distance, index, ray_index)
            rays.append({"original": original_candidate, "strict": strict_candidate, "searched": False})
        def evaluated(candidate, primitive):
            xy, rounded, distance, sample_index, ray_index = candidate
            query.event["work"]["rest_Astar_calls"] += 1
            rest = self.astar(xy, query.goal)  # Same original implementation, once per ray.
            if rest is None: return None
            if list(rest[0]) != list(rounded): return None
            endpoint = rounded if primitive == ORIGINAL67 else xy
            connector = None
            if primitive == STRICT20:
                connector = geometry.certificate(endpoint, rest[0])
                if connector["valid"] is not True: return None
                path = [query.start, endpoint] + (rest[1:] if tuple(rest[0]) == tuple(endpoint) else rest)
            else:
                path = [query.start] + rest  # Original67 full path remains exactly unchanged.
            sampled = self._resample_path(path, spacing=.18)
            first = native_first_dispatch(sampled, query.start, query.yaw)
            if not first["passed"] or first.get("first_xy_m") != list(endpoint):
                return None  # Never borrow a certificate for a skipped/different endpoint.
            bridge = geometry.certificate(query.start, endpoint)
            original_ball = self._r5_arrival_ball_certificate(endpoint, geometry)
            selected_ball = (original_ball if primitive == ORIGINAL67 else
                strict_empty20_arrival_ball(self, endpoint, geometry))
            if (bridge["physical_min_clearance_m"] < .012 or bridge["drawdown_upper_bound_m"] > .002
                    or not selected_ball["valid"] or selected_ball["center_xy_m"] != first["first_xy_m"]
                    or (primitive == STRICT20 and (original_ball["valid"] or bridge["valid"]))):
                return None
            length = distance + float(np.linalg.norm(np.diff(np.asarray(rest), axis=0), axis=1).sum())
            if primitive == STRICT20: length += math.dist(endpoint, rest[0])
            certificate = {"version": POLICY["version"], "start_xy_m": list(query.start),
                "goal_xy_m": list(query.goal), "source_path_sha256": _path_hash(path),
                "source_path_xy_m": [list(point) for point in path], "resampled_path_sha256": _path_hash(sampled),
                "native_dispatch_prediction": first, "resampled_path_xy_m": [list(point) for point in sampled],
                "endpoint_original67mm_arrival_ball": original_ball,
                "selected_endpoint_arrival_ball": selected_ball, "checkpoint_primitive": deepcopy(primitive),
                "original_refined40mm_bridge_certificate": bridge, "refined_bridge_claimed": False,
                "legacy_physical12mm_and_monotone_2mm_bound_passed": True}
            if primitive == STRICT20:
                certificate["continuous_checkpoint"] = {"body_ray_index": ray_index, "sample_index": sample_index,
                    "sample_distance_m": distance, "continuous_endpoint_xy_m": list(endpoint),
                    "original_rest_first_xy_m": list(rest[0]),
                    "original_full40mm_rest_connector": connector}
            return length, path, certificate
        options = []
        for ray in rays:
            if ray["original"] is not None:
                ray["searched"] = True
                result = evaluated(ray["original"], ORIGINAL67)
                if result is not None: options.append(result)
        if not options:
            for ray in rays:
                if not ray["searched"] and ray["strict"] is not None:
                    ray["searched"] = True
                    result = evaluated(ray["strict"], STRICT20)
                    if result is not None: options.append(result)
        _query_unchanged(query, require_pose=True)
        if not options:
            query.event["reason"] = "no_budgeted_body_axis_exit_with_native_no_pivot_dispatch"
            return None
        _, path, certificate = min(options, key=lambda row: row[0])
        query.candidate = certificate
        query.event["selected_geometry_certificate"] = deepcopy(certificate)
        return path

    def _resample_path(self, path, spacing=.25):
        result = super()._resample_path(path, spacing=spacing)
        token = getattr(self, "_legacy_exit_token", None)
        if token is not None and _path_hash(path) == token["certificate"]["source_path_sha256"]:
            query = token["query"]
            _check_token_certificate(token)
            _query_unchanged(query, require_pose=True)
            if spacing != .18 or _path_hash(result) != token["certificate"]["resampled_path_sha256"]:
                raise LegacyExitStop("legacy_exit_original_resample_changed")
            # This resample is called AFTER the original R2 wrapper creates
            # its actual contract. Do not invent one in the earlier geometry
            # query. Bind the now-existing object before native follow entry.
            contract = query.driver.route_speed_contract
            if not isinstance(contract, RouteSpeedContract) or not query.driver._r5_current_speed_contract_matches():
                raise LegacyExitStop("legacy_exit_resample_has_no_current_original_speed_contract")
            token["execution_contract"] = contract
            token["execution_contract_value"] = asdict(contract)
        return result


@dataclass
class _Execution:
    driver: object
    token: dict
    contract: object
    contract_value: dict
    event: dict
    peak: float
    escaped: bool = False
    failed: bool = False
    translated: bool = False
    drive_claimed: bool = False


def _execution_check(scope):
    driver, env = scope.driver, scope.driver.env
    _query_unchanged(scope.token["query"], require_pose=False)
    _check_token_certificate(scope.token)
    if (getattr(env, "_legacy_exit_execution", None) is not scope
            or driver.route_speed_contract is not scope.contract
            or asdict(scope.contract) != scope.contract_value
            or not driver._r5_current_speed_contract_matches()):
        raise LegacyExitStop("legacy_exit_execution_contract_or_scope_changed")
    xy = tuple(float(value) for value in env.data.qpos[env.chassis_qpos.start:env.chassis_qpos.start + 2])
    clearance, free = float(driver.gmap.physical_clearance(*xy)), bool(driver.gmap.free(*xy))
    scope.event["guard_check_count"] += 1
    scope.event["minimum_navigation_proxy_m"] = min(scope.event["minimum_navigation_proxy_m"], clearance)
    if not free and (clearance < .012 or (not scope.escaped and clearance < scope.peak - .003)):
        scope.failed = True
        scope.event["stop"] = {"reason": "original_Nav12mm_or3mm_drawdown", "time_s": float(env.data.time),
            "base_xy_m": list(xy), "physical_proxy_m": clearance, "prefix_peak_proxy_m": scope.peak}
        env.stop_wheels()
        raise LegacyExitStop("original_Nav12mm_or3mm_drawdown")
    if free:
        if not scope.escaped:
            scope.event["first_observed_free_grid_pose"] = {"time_s": float(env.data.time), "base_xy_m": list(xy)}
        scope.escaped = True
    else: scope.peak = max(scope.peak, clearance)


class LegacyExitEnvMixin:
    def step(self, n=1):
        scope = getattr(self, "_legacy_exit_execution", None)
        if scope is None: return super().step(n)
        result = None
        for _ in range(int(n)):  # Same input normalization as the inherited V2 step.
            _execution_check(scope)
            result = super().step(1)  # Finish all original contact/payload/path accounting first.
            scope.event["completed_original_single_step_calls"] += 1
            _execution_check(scope)
        return result

    def set_wheel_vel(self, v_lin, v_ang):
        scope = getattr(self, "_legacy_exit_execution", None)
        if scope is None: return super().set_wheel_vel(v_lin, v_ang)
        _execution_check(scope)
        linear, angular = _real(v_lin), _real(v_ang)
        if linear != 0. and not scope.translated:
            observation = {"time_s": float(self.data.time), "requested_linear_mps": linear,
                "requested_angular_rps": angular, "translation_sign": -1 if linear < 0. else 1,
                "source": "actual_original_native_set_wheel_vel_call_not_measured_velocity"}
            scope.event["first_nonzero_native_translation_request"] = observation
            expected_sign = scope.token["certificate"]["native_dispatch_prediction"]["motion_sign"]
            if observation["translation_sign"] != expected_sign:
                scope.failed = True; self.stop_wheels()
                raise LegacyExitStop("native_first_translation_did_not_match_certified_native_sign")
            scope.translated = True
        return super().set_wheel_vel(v_lin, v_ang)


class LegacyExitDriverMixin:
    def drive_to(self, *args, **kwargs):
        scope = getattr(self.env, "_legacy_exit_execution", None)
        if scope is None:
            return super().drive_to(*args, **kwargs)
        _original_higher(self)
        if not isinstance(scope, _Execution) or scope.driver is not self:
            self.env.stop_wheels()
            raise LegacyExitStop("foreign_or_unknown_checkpoint_drive_scope")
        _execution_check(scope)
        primitive = _primitive(scope.token["certificate"])
        try:
            bound = _NATIVE_DRIVE_SIGNATURE.bind(self, *args, **kwargs)
            goal = bound.arguments.get("goal_xy")
            endpoint = scope.token["certificate"]["native_dispatch_prediction"]["first_xy_m"]
            timeout = _real(bound.arguments.get("timeout"))
            expected_timeout = max(45., math.dist(_pose(self.env)[0], endpoint) / .050 + 25.)
            if (scope.drive_claimed or list(_point(goal)) != endpoint
                    or bound.arguments.get("goal_yaw") is not None
                    or _real(bound.arguments.get("tol")) != .05 or timeout != expected_timeout):
                raise ValueError("Actual native first-waypoint arguments differ from the certified original call")
        except (TypeError, ValueError, OverflowError) as exc:
            self.env.stop_wheels()
            raise LegacyExitStop("invalid_checkpoint_native_drive_arguments") from exc
        scope.drive_claimed = True
        record = {"time_s": float(self.env.data.time), "goal_xy_m": list(endpoint), "goal_yaw_rad": None,
            "checkpoint_primitive": deepcopy(primitive), "original_tol_argument_m": .05,
            "effective_tol_argument_m": primitive["native_tol_m"], "timeout_argument_s": timeout,
            "original_single_native_call_preserved": True, "returned_true": None}
        scope.event["native_drive_calls"].append(record)
        if primitive == STRICT20:
            bound.arguments["tol"] = STRICT20["native_tol_m"]
            result = super().drive_to(*bound.args[1:], **bound.kwargs)
        else:
            result = super().drive_to(*args, **kwargs)  # Original67 call objects and arguments unchanged.
        record["returned_true"] = result is True
        record["returned_false"] = result is False
        _execution_check(scope)  # Original higher guards run before new post-braking geometry.
        stopped = _pose(self.env)[0]
        distance = math.dist(stopped, endpoint)
        zero_commands = bool(np.all(np.asarray(self.env.data.ctrl[self.env.ctrl_wheels]) == 0.))
        free = bool(self.gmap.free(*stopped))
        clearance = _real(self.gmap.physical_clearance(*stopped))
        verified = (result is True and distance <= primitive["acceptance_radius_m"] and free
            and clearance >= .012 and zero_commands)
        scope.event["post_native_braking_checkpoint"] = {"time_s": float(self.env.data.time),
            "checkpoint_primitive": deepcopy(primitive), "measured_xy_m": list(stopped), "endpoint_xy_m": list(endpoint),
            "actual_distance_m": distance, "required_max_distance_m": primitive["acceptance_radius_m"],
            "actual_grid_free": free, "physical_proxy_m": clearance, "wheel_commands_zero": zero_commands,
            "native_drive_returned_true": result is True, "verified": bool(verified),
            "sample_is_after_all_parent_native_braking_steps": True,
            "zero_velocity_or_future_drift_bound_claimed": False}
        if result is True and not verified:
            self._legacy_call_abort = True
            _remember_failed_scene(self)
            self.env.stop_wheels()
            raise LegacyExitStop("native_true_failed_actual_typed_checkpoint_postcondition")
        return result  # Original False never becomes a successful checkpoint.

    def plan_and_drive(self, *args, **kwargs):
        grid = self.gmap
        failed_scene = getattr(self, "_legacy_last_failed_scene", None)
        if failed_scene is not None:
            _original_higher(self)
            try:
                _actual_admission(self)
                if (not _fresh_measurements_since(self.env, failed_scene["measurements"], failed_scene["time_s"]) or
                        grid.physical_clearance(*self.env.chassis_xy()) < .012):
                    raise ValueError("New complete qualified scene and original12mm stop required")
            except (KeyError, TypeError, ValueError, LegacyExitStop) as exc:
                self.env.stop_wheels()
                grid.last_plan_info = {"accepted": False, "path_found": False,
                    "failure_reason": "legacy_exit_reobserve_required", "reason": str(exc)}
                return False, None
            # A new scene is necessary, never a substitute for the original
            # full mechanics/model/speed/path gate executed below. No original
            # physical/numeric/payload/contract fault is cleared here.
            self._legacy_last_failed_scene = None
        previous = getattr(grid, "_legacy_actual_driver", None)
        if previous is not None:
            raise LegacyExitStop("nested_actual_legacy_exit_driver")
        grid._legacy_actual_driver = self
        previous_failure = getattr(self, "_legacy_scene_refresh_failed", False)
        previous_abort = getattr(self, "_legacy_call_abort", False)
        self._legacy_scene_refresh_failed = False
        self._legacy_call_abort = False
        before_events = len(getattr(self, "legacy_exit_executions", []))
        try:
            result = super().plan_and_drive(*args, **kwargs)
            for event in getattr(self, "legacy_exit_executions", [])[before_events:]:
                event["parent_plan_and_drive_returned_true"] = bool(isinstance(result, tuple) and result[0] is True)
                event["replan_completion_verified"] = bool(event["parent_plan_and_drive_returned_true"] and
                    event["checkpoint_verified"] and event.get("fresh_complete_scene_verified") is True)
                event["replan_status"] = "parent_complete" if event["replan_completion_verified"] else "parent_false_checkpoint_or_stop_retained"
            return result
        except LegacyExitStop as exc:
            self._legacy_call_abort = True
            _remember_failed_scene(self)
            self.env.stop_wheels()
            self.gmap.last_plan_info = {**self.gmap.last_plan_info, "accepted": False,
                "legacy_exit_binding_or_geometry_stop": str(exc)}
            return False, None
        finally:
            grid._legacy_actual_driver = previous
            self._legacy_scene_refresh_failed = previous_failure
            self._legacy_call_abort = previous_abort

    def follow_path(self, waypoints, goal_yaw=None):
        token = getattr(self.gmap, "_legacy_exit_token", None)
        if token is None: return super().follow_path(waypoints, goal_yaw=goal_yaw)
        if token["consumed"]: raise LegacyExitStop("legacy_exit_certificate_already_consumed")
        _query_unchanged(token["query"], require_pose=True)
        _check_token_certificate(token)
        _actual_admission(self)
        primitive = _primitive(token["certificate"])
        contract = self.route_speed_contract
        if (not isinstance(contract, RouteSpeedContract) or contract.holding is not False
                or token.get("execution_contract") is not contract
                or token.get("execution_contract_value") != asdict(contract)
                or not self._r5_current_speed_contract_matches()
                or _path_hash(waypoints) != token["certificate"]["resampled_path_sha256"]
                or getattr(self.env, "_legacy_exit_execution", None) is not None):
            raise LegacyExitStop("legacy_exit_actual_follow_contract_or_path_changed")
        token["consumed"] = True
        start_proxy = float(self.gmap.physical_clearance(*self.env.chassis_xy()))
        event = {"event": "actual_native_legacy_exit_execution", "time_s": float(self.env.data.time),
            "query_snapshot": deepcopy(token["query"].event["query_snapshot"]),
            "certificate": deepcopy(token["certificate"]), "speed_contract": asdict(contract),
            "checkpoint_primitive": deepcopy(primitive), "native_drive_calls": [],
            "post_native_braking_checkpoint": None,
            "checkpoint_speed_contract_binding": {"checkpoint_primitive": deepcopy(primitive),
                "endpoint_xy_m": deepcopy(token["certificate"]["native_dispatch_prediction"]["first_xy_m"]),
                "original_route_speed_contract": asdict(contract)},
            "native_turn_requests": [], "first_nonzero_native_translation_request": None,
            "guard_check_count": 0, "completed_original_single_step_calls": 0,
            "original_step_count_at_entry": int(self.env._step_count),
            "minimum_navigation_proxy_m": start_proxy,
            "parent_follow_returned_true": False, "final_component_returned_true": False, "stop": None,
            "first_observed_free_grid_pose": None,
            "fresh_plan_required": True, "old_tail_direct_execution_permitted": False,
            "checkpoint_component_return_is_false": True, "parent_plan_and_drive_returned_true": None,
            "replan_completion_verified": False, "replan_status": "parent_result_not_yet_observed",
            "checkpoint_verified": False, "scene_refresh_requests": 0, "scene_refresh_completed": 0,
            "actual_additional_render_count": None,
            "higher_priority_exceptions_translated": False}
        scope = _Execution(self, token, contract, asdict(contract), event, start_proxy)
        self.env._legacy_exit_execution = scope
        try:
            _execution_check(scope)
            # The unchanged parent executes exactly its original skipped prefix
            # plus the first genuine waypoint. No additional drive/fine call.
            index = token["certificate"]["native_dispatch_prediction"]["first_index"]
            prefix = list(waypoints[:index + 1])
            result = super().follow_path(prefix, goal_yaw=None)
            _execution_check(scope)
            event["parent_follow_returned_true"] = result is True
            if result is True and not scope.translated:
                raise LegacyExitStop("native_exit_had_no_observed_certified_translation")
            stopped = tuple(float(x) for x in self.env.chassis_xy())
            zero_commands = bool(np.all(np.asarray(self.env.data.ctrl[self.env.ctrl_wheels]) == 0.))
            endpoint = token["certificate"]["native_dispatch_prediction"]["first_xy_m"]
            verified = (result is True and zero_commands and scope.escaped and bool(self.gmap.free(*stopped))
                and float(self.gmap.physical_clearance(*stopped)) >= .012
                and math.dist(stopped, endpoint) <= primitive["acceptance_radius_m"]
                and isinstance(event["post_native_braking_checkpoint"], dict)
                and event["post_native_braking_checkpoint"]["verified"] is True)
            event["checkpoint_verified"] = bool(verified)
            if not verified:
                self._legacy_call_abort = True
                _remember_failed_scene(self)
            event["actual_checkpoint_xy_m"] = list(stopped)
            event["actual_checkpoint_grid_free"] = bool(self.gmap.free(*stopped))
            event["actual_checkpoint_wheel_commands_zero"] = zero_commands
            event["zero_velocity_or_mechanical_static_proven"] = False
            event["actual_checkpoint_physical_proxy_m"] = float(self.gmap.physical_clearance(*stopped))
            # A verified checkpoint must receive a NEW full route/model/speed
            # contract from its measured state, within the parent's same3rounds.
            # An old tail's initial model approval is not a splice permission.
            return False
        except LegacyExitStop as exc:
            scope.failed = True; event["ordinary_stop_reason"] = str(exc)
            self._legacy_call_abort = True
            _remember_failed_scene(self)
            self.env.stop_wheels()
            return False
        finally:
            now = float(self.env.data.time)
            event["finished_time_s"] = now if math.isfinite(now) else None
            event["observed_original_step_count_delta"] = int(self.env._step_count) - event["original_step_count_at_entry"]
            # Never re-enter a geometry/cache getter while unwinding an
            # original numeric/state/payload exception (the pose may be NaN).
            event["final_follow_grid_free"] = None
            event["geometry_requeried_in_exception_cleanup"] = False
            self.env._legacy_exit_execution = None
            events = getattr(self, "legacy_exit_executions", [])
            events.append(event); del events[:-128]
            self.legacy_exit_executions = events
            if event["checkpoint_verified"]:
                event["scene_refresh_requests"] += 1
                refresh_before = _measurement_receipts(self.env)
                refresh_not_before = _real(self.env.data.time)
                try:
                    _original_higher(self)
                    _actual_admission(self)
                    if not np.all(np.asarray(self.env.data.ctrl[self.env.ctrl_wheels]) == 0.):
                        raise ValueError("Original checkpoint left nonzero wheel commands")
                    mission, key = _mission(self.env)
                    if mission is not token["query"].mission or key != token["query"].mission_key:
                        raise LegacyExitStop("legacy_exit_mission_changed_before_fresh_scene")
                    pose_before = _pose(self.env)
                    if not callable(getattr(self.env, "r6_observation_refresh_callback", None)):
                        raise ValueError("Original new-measurement refresh callback is unavailable")
                    records = validated_observed_positions(self.env, refresh=True)
                    _original_higher(self)
                    event["observation_robot_pose_changed"] = _pose(self.env) != pose_before
                    event["fresh_scene_time_s"] = float(self.env.data.time)
                    mission_after, key_after = _mission(self.env)
                    if (set(records) != {"red", "blue", "yellow"}
                            or not _fresh_measurements_since(self.env, refresh_before, refresh_not_before)
                            or mission_after is not mission or key_after != key
                            or not np.all(np.asarray(self.env.data.ctrl[self.env.ctrl_wheels]) == 0.)
                            or self.route_speed_contract is not contract):
                        raise ValueError("Fresh complete scene or stopped current mission is unavailable")
                    zone = mission.get("zone_xy")
                    if zone is None: raise ValueError("Original task zone is unavailable")
                    self.gmap.clear_dynamic()
                    self.gmap.add_obstacles([(*row["xy_m"], _block_obstacle_radius(row["xy_m"], zone), color)
                        for color, row in records.items()])
                    if not self.gmap.free(*self.env.chassis_xy()) or self.gmap.physical_clearance(*self.env.chassis_xy()) < .012:
                        raise ValueError("Fresh full scene does not verify the measured exit")
                    event["scene_refresh_completed"] += 1
                    event["fresh_complete_scene_verified"] = True
                except (KeyError, TypeError, ValueError, LegacyExitStop) as exc:
                    self._legacy_scene_refresh_failed = True
                    self._legacy_call_abort = True
                    _remember_failed_scene(self, before=refresh_before)
                    event["fresh_complete_scene_verified"] = False
                    event["fresh_scene_failure_reason"] = str(exc)
                    self.env.stop_wheels()

    def turn_to(self, *args, **kwargs):
        scope = getattr(self.env, "_legacy_exit_execution", None)
        if scope is not None:
            _execution_check(scope)
            target = args[0] if args else kwargs.get("target_yaw")
            error = nav._wrap_angle(_real(target) - _pose(self.env)[1])
            scope.event["native_turn_requests"].append({"time_s": float(self.env.data.time),
                "target_yaw_rad": float(target), "entry_error_rad": error,
                "before_first_translation": not scope.translated,
                "before_first_observed_free_grid": not scope.escaped})
            if not scope.escaped and abs(error) > .150:
                self.env.stop_wheels()
                raise LegacyExitStop("unexpected_native_pivot_before_observed_free_exit")
        return super().turn_to(*args, **kwargs)

    def _recover_from_safety_replan(self):
        if getattr(self, "_legacy_call_abort", False):
            self.env.stop_wheels()
            return None
        return super()._recover_from_safety_replan()


def legacy_exit_summary(driver):
    return {"policy": deepcopy(POLICY), "planning_queries": deepcopy(getattr(getattr(driver, "gmap", None), "legacy_exit_queries", [])),
        "planning_query_scope": "last_driver_map_only_not_complete_history",
        "executions": deepcopy(getattr(driver, "legacy_exit_executions", [])),
        "body_axis_geometry_is_not_refined40mm_bridge_acceptance": True,
        "native_observations_are_commands_not_guaranteed_physical_trajectory": True,
        "original_physics_thresholds_or_operation_budgets_increased": False}


def known_legacy_exit_bindings(grid_class, driver_class, env_class, *,
        escape=BodyAxisLegacyEscapeMixin._escape_blocked_start,
        resample=BodyAxisLegacyEscapeMixin._resample_path,
        follow=LegacyExitDriverMixin.follow_path, step=LegacyExitEnvMixin.step,
        parent_escape=ORIGINAL_R5_ESCAPE, parent_follow=ORIGINAL_R5_FOLLOW,
        parent_resample=ORIGINAL_R5_RESAMPLE,
        turn=LegacyExitDriverMixin.turn_to,
        drive=LegacyExitDriverMixin.drive_to,
        strict_turn=StrictPrecisionTurnMixin.turn_to,
        strict_drive=StrictPrecisionTurnMixin.drive_to):
    """Function-object anchors, including rejection of an unknown wrapper."""
    try:
        immediate_turn = super(LegacyExitDriverMixin, driver_class).turn_to
        immediate_drive = super(LegacyExitDriverMixin, driver_class).drive_to
    except (AttributeError, TypeError):
        immediate_turn = immediate_drive = None
    return {"grid_wrapper_known": grid_class._escape_blocked_start is escape,
        "driver_wrapper_known": driver_class.follow_path is follow and driver_class.drive_to is drive,
        "resample_wrapper_known": grid_class._resample_path is resample,
        "env_step_wrapper_known": env_class.step is step,
        "R5_escape_anchor_preserved": R5GridMap._escape_blocked_start is parent_escape,
        "R5_resample_anchor_preserved": R5GridMap._resample_path is parent_resample,
        "R5_follow_anchor_preserved": R5KinematicDriver.follow_path is parent_follow,
        "strict_turn_known_outer_wrapper": driver_class.turn_to is turn,
        "strict_turn_original_immediate_parent": immediate_turn is strict_turn and StrictPrecisionTurnMixin.turn_to is strict_turn,
        "strict_drive_known_outer_wrapper": driver_class.drive_to is drive,
        "strict_drive_original_immediate_parent": immediate_drive is strict_drive and StrictPrecisionTurnMixin.drive_to is strict_drive,
        "strict_drive_original_anchor": driver_class.drive_to is drive and immediate_drive is strict_drive
            and StrictPrecisionTurnMixin.drive_to is strict_drive}


def legacy_exit_report_checks(report):
    """Required D provenance, while original task/physics gates remain separate."""
    section = report.get("ub4_r6_legacy_empty_exit") if isinstance(report, dict) else None
    declared = (isinstance(section, dict) and section.get("policy") == POLICY
        and section.get("planning_query_scope") == "last_driver_map_only_not_complete_history"
        and section.get("body_axis_geometry_is_not_refined40mm_bridge_acceptance") is True
        and section.get("native_observations_are_commands_not_guaranteed_physical_trajectory") is True
        and section.get("original_physics_thresholds_or_operation_budgets_increased") is False)
    queries = section.get("planning_queries") if declared else None
    executions = section.get("executions") if declared else None
    work_ok, bindings_ok, native_ok = isinstance(queries, list), isinstance(queries, list), isinstance(executions, list)
    for query in queries if isinstance(queries, list) else ():
        if not isinstance(query, dict): work_ok = bindings_ok = False; continue
        work = query.get("work")
        if not isinstance(work, dict): work_ok = bindings_ok = False; continue
        valid = all(type(work.get(key)) is int and 0 <= work[key] <= limit for key, limit in
            (("rays", 8), ("distance_samples", 320), ("rest_Astar_calls", 8)))
        work_ok = work_ok and valid and work.get("geometric_expanded_nodes", "missing") is None
        work_ok = work_ok and valid and work["rest_Astar_calls"] <= work["rays"] and work["distance_samples"] <= 40 * work["rays"]
        if query.get("accepted_by_original_full_route_gate") is not True: continue
        work_ok = work_ok and work["rays"] == 8 and 1 <= work["rest_Astar_calls"] <= 8 and work["distance_samples"] >= 8
        bindings_ok = bindings_ok and _reported_certificate_valid(query.get("selected_geometry_certificate"), query.get("query_snapshot"))
    for event in executions if isinstance(executions, list) else ():
        if not isinstance(event, dict): native_ok = False; continue
        bindings_ok = bindings_ok and _reported_certificate_valid(event.get("certificate"), event.get("query_snapshot"), event.get("speed_contract"))
        try:
            primitive = _primitive(event.get("certificate"))
            binding = event.get("checkpoint_speed_contract_binding")
            bindings_ok = bindings_ok and event.get("checkpoint_primitive") == primitive and isinstance(binding, dict) and binding == {
                "checkpoint_primitive": primitive,
                "endpoint_xy_m": event["certificate"]["native_dispatch_prediction"]["first_xy_m"],
                "original_route_speed_contract": event.get("speed_contract")}
        except (LegacyExitStop, KeyError, TypeError, ValueError):
            bindings_ok = False
            primitive = None
        count = event.get("completed_original_single_step_calls")
        delta = event.get("observed_original_step_count_delta")
        native_ok = native_ok and (type(count) is int and type(delta) is int and count == delta and count >= 0
            and type(event.get("guard_check_count")) is int and event["guard_check_count"] >= 2 * count
            and event.get("checkpoint_component_return_is_false") is True
            and event.get("old_tail_direct_execution_permitted") is False
            and type(event.get("scene_refresh_requests")) is int and 0 <= event["scene_refresh_requests"] <= 1
            and type(event.get("scene_refresh_completed")) is int and 0 <= event["scene_refresh_completed"] <= event["scene_refresh_requests"])
        checkpoint = event.get("checkpoint_verified")
        parent_true = event.get("parent_plan_and_drive_returned_true") is True
        completion = bool(checkpoint is True and parent_true and event.get("fresh_complete_scene_verified") is True
            and event.get("scene_refresh_requests") == event.get("scene_refresh_completed") == 1)
        native_ok = native_ok and type(checkpoint) is bool and event.get("replan_completion_verified") is completion
        if parent_true: native_ok = native_ok and completion
        if checkpoint is not True: continue
        drives = event.get("native_drive_calls")
        post = event.get("post_native_braking_checkpoint")
        try:
            endpoint = event["certificate"]["native_dispatch_prediction"]["first_xy_m"]
            native_ok = native_ok and isinstance(drives, list) and len(drives) == 1 and isinstance(drives[0], dict)
            drive = drives[0] if isinstance(drives, list) and len(drives) == 1 else {}
            native_ok = native_ok and primitive is not None and drive.get("checkpoint_primitive") == primitive
            native_ok = native_ok and (drive.get("goal_xy_m") == endpoint and drive.get("goal_yaw_rad") is None
                and drive.get("original_tol_argument_m") == .05 and drive.get("effective_tol_argument_m") == primitive["native_tol_m"]
                and drive.get("timeout_argument_s") == max(45., math.dist(_point(event["certificate"]["start_xy_m"]), _point(endpoint)) / .05 + 25.)
                and drive.get("returned_true") is True and drive.get("returned_false") is False
                and drive.get("original_single_native_call_preserved") is True)
            actual_distance = math.dist(_point(event["actual_checkpoint_xy_m"]), _point(endpoint))
            native_ok = native_ok and isinstance(post, dict) and (post.get("checkpoint_primitive") == primitive
                and post.get("measured_xy_m") == event["actual_checkpoint_xy_m"] and post.get("endpoint_xy_m") == endpoint
                and _real(post.get("actual_distance_m")) == actual_distance
                and post.get("required_max_distance_m") == primitive["acceptance_radius_m"]
                and actual_distance <= primitive["acceptance_radius_m"]
                and post.get("actual_grid_free") is True and _real(post.get("physical_proxy_m")) >= .012
                and post.get("wheel_commands_zero") is True and post.get("native_drive_returned_true") is True
                and post.get("verified") is True and post.get("sample_is_after_all_parent_native_braking_steps") is True)
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            native_ok = False
        observed = event.get("first_nonzero_native_translation_request")
        try: linear = _real(observed.get("requested_linear_mps")) if isinstance(observed, dict) else 0.
        except (ValueError, TypeError, OverflowError): linear = 0.
        try: checkpoint_proxy = _real(event.get("actual_checkpoint_physical_proxy_m"))
        except (ValueError, TypeError, OverflowError): checkpoint_proxy = -1.
        event_certificate = event.get("certificate")
        prediction = event_certificate.get("native_dispatch_prediction") if isinstance(event_certificate, dict) else None
        expected_sign = prediction.get("motion_sign") if isinstance(prediction, dict) else None
        native_ok = native_ok and (isinstance(observed, dict) and type(observed.get("translation_sign")) is int
            and type(expected_sign) is int and expected_sign in (-1, 1)
            and observed["translation_sign"] == expected_sign and linear * expected_sign > 0. and count > 0
            and event.get("parent_follow_returned_true") is True and event.get("actual_checkpoint_grid_free") is True
            and checkpoint_proxy >= .012
            and event.get("actual_checkpoint_wheel_commands_zero") is True
            and event.get("first_observed_free_grid_pose") is not None)
        try:
            native_ok = native_ok and math.dist(_point(event["actual_checkpoint_xy_m"]),
                _point(event["certificate"]["native_dispatch_prediction"]["first_xy_m"])) <= primitive["acceptance_radius_m"]
            turns = event.get("native_turn_requests")
            native_ok = native_ok and isinstance(turns, list) and all(isinstance(row, dict) and
                (row.get("before_first_observed_free_grid") is False or abs(_real(row["entry_error_rad"])) <= .150)
                for row in turns)
        except (KeyError, ValueError, TypeError, OverflowError): native_ok = False
    return {"legacy_empty_exit_policy_and_scope_explicit": declared,
        "legacy_empty_exit_original_work_budget_retained": bool(declared and work_ok),
        "legacy_empty_exit_full_gate_and_dispatch_bindings": bool(declared and bindings_ok),
        "legacy_empty_exit_observed_native_and_complete_step_provenance": bool(declared and native_ok)}


def _reported_certificate_valid(cert, snapshot, contract=_NO_EXECUTION_CONTRACT):
    """Rebuild the native occupancy/resample/geometry evidence, not the model."""
    try:
        if not isinstance(cert, dict) or not isinstance(snapshot, dict): return False
        facts = {key: value for key, value in snapshot.items() if key != "query_id"}
        if (snapshot.get("query_id") != _facts_hash(facts) or type(snapshot.get("query_serial")) is not int
                or snapshot["query_serial"] < 1 or type(snapshot.get("trial_seq")) is not int
                or snapshot["trial_seq"] < 1 or snapshot.get("target_color") not in ("red", "blue", "yellow")
                or snapshot.get("original_resample_spacing_m") != .18): return False
        geometry = snapshot["geometry"]
        grid = R5GridMap()
        if (geometry["static_rectangles"] != [list(row) for row in nav.OBS]
                or geometry["robot_radius_m"] != nav.ROBOT_RADIUS or geometry["inflate_m"] != nav.OBS_INFLATE
                or any(geometry[name] != getattr(grid, attr) for name, attr in
                    (("res_m", "res"), ("xmin", "xmin"), ("xmax", "xmax"), ("ymin", "ymin"), ("ymax", "ymax")))): return False
        rows = [[_real(v) for v in row] for row in geometry["dynamic_obstacles"]]
        if any(len(row) != 3 or row[2] < 0. for row in rows): return False
        grid.add_obstacles(rows)
        if hashlib.sha256(grid.grid.tobytes()).hexdigest() != geometry["grid_sha256"]: return False
        raw, sampled = cert["source_path_xy_m"], cert["resampled_path_xy_m"]
        primitive = _primitive(cert)
        if (_path_hash(raw) != cert["source_path_sha256"] or _path_hash(sampled) != cert["resampled_path_sha256"]
                or snapshot.get("checkpoint_primitive") != primitive
                or snapshot.get("source_path_sha256") != cert["source_path_sha256"]
                or snapshot.get("resampled_path_sha256") != cert["resampled_path_sha256"]
                or _path_hash(grid._resample_path(raw, spacing=.18)) != cert["resampled_path_sha256"]
                or cert["start_xy_m"] != snapshot["start_xy_m"] or cert["goal_xy_m"] != snapshot["goal_xy_m"]
                or list(_point(raw[0])) != cert["start_xy_m"]): return False
        # The unchanged rest Astar returns fine-grid quantized goal nodes.
        rounding_bound = _real(geometry["res_m"]) * math.sqrt(2.) / 2.
        rounding_noise = 16. * np.finfo(float).eps * max(1., *map(abs, _point(cert["goal_xy_m"])))
        if math.dist(_point(raw[-1]), _point(cert["goal_xy_m"])) > rounding_bound + rounding_noise: return False
        dispatch = native_first_dispatch(sampled, cert["start_xy_m"], snapshot["actual_start_yaw_rad"])
        if dispatch != cert["native_dispatch_prediction"] or dispatch["passed"] is not True: return False
        ball, bridge = cert["endpoint_original67mm_arrival_ball"], cert["original_refined40mm_bridge_certificate"]
        selected = cert["selected_endpoint_arrival_ball"]
        endpoint = dispatch["first_xy_m"]
        if ball.get("center_xy_m") != endpoint or selected.get("center_xy_m") != endpoint or bridge.get("rest_first_xy_m") != endpoint: return False
        producer, _ = grid._r5_snapshot()
        if (ball != grid._r5_arrival_ball_certificate(endpoint, producer)
                or bridge != producer.certificate(cert["start_xy_m"], endpoint)
                or ball.get("radius_m") != .067
                or bridge.get("physical_min_clearance_m", -1.) < .012
                or bridge.get("drawdown_upper_bound_m", 1.) > .002 or cert.get("refined_bridge_claimed") is not False): return False
        if primitive == ORIGINAL67:
            if ball.get("valid") is not True or selected != ball: return False
        elif (ball.get("valid") is not False or bridge.get("valid") is not False
                or selected != strict_empty20_arrival_ball(grid, endpoint, producer)):
            return False
        if primitive == STRICT20:
            continuous = cert.get("continuous_checkpoint")
            if (not isinstance(continuous, dict) or type(continuous.get("body_ray_index")) is not int
                    or continuous["body_ray_index"] not in (0, 1)
                    or type(continuous.get("sample_index")) is not int
                    or not 1 <= continuous["sample_index"] <= 40): return False
            distance = continuous["sample_index"] * .01
            angle = replacement_directions(snapshot["actual_start_yaw_rad"])[continuous["body_ray_index"]]
            predicted = [cert["start_xy_m"][i] + distance * (math.cos(angle), math.sin(angle))[i] for i in (0, 1)]
            rest_first = list(grid.to_xy(*grid.to_idx(*endpoint)))
            connector = producer.certificate(endpoint, rest_first)
            rest_index = 1 if endpoint == rest_first else 2
            if (continuous.get("sample_distance_m") != distance or endpoint != predicted
                    or continuous.get("continuous_endpoint_xy_m") != endpoint or list(_point(raw[1])) != endpoint
                    or continuous.get("original_rest_first_xy_m") != rest_first
                    or list(_point(raw[rest_index])) != rest_first
                    or continuous.get("original_full40mm_rest_connector") != connector
                    or connector["valid"] is not True): return False
        if (selected.get("valid") is not True or selected.get("radius_m") != primitive["acceptance_radius_m"]
                or selected.get("all_grid_cells_free") is not True or selected.get("full_planning_protection_maintained") is not True): return False
        gate = snapshot["original_full_route_result"]
        scale = _real(gate.get("recommended_speed_scale"))
        if (gate.get("planner") != "ustable_escape" or gate.get("accepted") is not True
                or not isinstance(gate.get("route_mechanics"), dict) or gate["route_mechanics"].get("feasible") is not True
                or scale not in (1., .85, .70, .55, .40)): return False
        if contract is not _NO_EXECUTION_CONTRACT:
            if (not isinstance(contract, dict) or type(contract.get("index")) is not int or contract["index"] <= 0
                    or contract.get("holding") is not False or _real(contract.get("recommendation")) != scale): return False
            for name in ("profile_linear_limit_mps", "profile_angular_limit_rps", "evaluated_linear_limit_mps", "evaluated_angular_limit_rps"):
                if _real(contract.get(name)) <= 0.: return False
            for name in ("recommendation", "feedback_scale", "transport_scale"):
                if not 0. < _real(contract.get(name)) <= 1.: return False
            if (contract["evaluated_linear_limit_mps"] != contract["profile_linear_limit_mps"] * scale
                    or contract["evaluated_angular_limit_rps"] != contract["profile_angular_limit_rps"] * scale): return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, IndexError, LegacyExitStop):
        return False
