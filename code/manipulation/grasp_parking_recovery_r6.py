"""Bounded, explicitly revalidated parking after a safely reset failed probe.

This policy changes the next approach, never the original probe verdict or a
safety threshold. It uses the current RGB/declared observation map and robot
proprioception. It does not infer object yaw from simulation truth.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from manipulation_geometry_r6 import GRASP_TOOL_Z, evaluate_manipulation
from manipulation_observation_r6 import validated_observed_positions
from task_search_ub4_9_r2 import exact_key


MAXIMUM_CANDIDATES = 8
MAXIMUM_ROUTE_EXECUTIONS = 2
MINIMUM_NEW_APPROACH_RAD = math.radians(8.)


def planning_positions(observations):
    """Adapt validated provenance records to the legacy planner's XY API."""
    result = {}
    for color, record in observations.items():
        if not isinstance(record, dict):
            raise ValueError("Retry planning requires validated observation records")
        xy = np.asarray(record.get("xy_m"), dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("Retry planning requires finite observed XY")
        result[color] = tuple(float(value) for value in xy)
    return result


def remaining_action_matches(original, checked):
    """The legacy caller will consume these original fields after pick.

    Recovery may change pick parking only. Any change to the remaining drop,
    transport posture/speed or forced delivery yaw must be refused, rather
    than validating a plan that the legacy caller will not actually execute.
    Each actual navigation leg still creates its current speed contract.
    """
    if not isinstance(original, dict) or not isinstance(checked, dict):
        return False
    for name in ("color", "drop_spot", "drop_xy", "transport", "transport_profile", "adaptive_drop_offset"):
        if exact_key(original.get(name)) != exact_key(checked.get(name)):
            return False
    before = (original.get("execution_route_check") or {}).get("delivery_goal_yaw_rad")
    after = (checked.get("execution_route_check") or {}).get("delivery_goal_yaw_rad")
    return (isinstance(before, (int, float)) and not isinstance(before, bool) and math.isfinite(before)
        and isinstance(after, (int, float)) and not isinstance(after, bool) and math.isfinite(after)
        and before == after)


def bearing_from_base(base, target):
    delta = np.asarray(target, dtype=float) - np.asarray(base, dtype=float)[:2]
    if delta.shape != (2,) or not np.all(np.isfinite(delta)) or np.linalg.norm(delta) < 1e-6:
        raise ValueError("Invalid grasp approach")
    return math.atan2(float(delta[1]), float(delta[0]))


def approach_is_new(bearing, failures):
    if not math.isfinite(float(bearing)) or not failures:
        return False
    return all(abs(math.atan2(math.sin(bearing - float(row["approach_bearing_rad"])),
                              math.cos(bearing - float(row["approach_bearing_rad"]))))
               >= MINIMUM_NEW_APPROACH_RAD for row in failures)


def diverse_approaches(rows):
    """Try different directions before nearby standoffs on one direction."""
    groups = []
    for row in rows:
        bearing = row[3]
        group = next((values for values in groups if abs(math.atan2(
            math.sin(bearing - values[0][3]), math.cos(bearing - values[0][3]))) < MINIMUM_NEW_APPROACH_RAD), None)
        if group is None:
            groups.append([row])
        else:
            group.append(row)
    return [group[index] for index in range(max((len(values) for values in groups), default=0))
            for group in groups if index < len(group)]


def remember_verified_failed_probe(controller, color, target_xy, before_serial, entry_time):
    """Consume only a new, same-call verified low-release/reset producer."""
    env = controller.env
    reset = getattr(env, "r6_failed_probe_reset_success", None)
    request = getattr(controller, "_r6_last_completed_grasp_request", None)
    if (not isinstance(reset, dict) or reset.get("verified") is not True or reset.get("color") != color
            or type(reset.get("reset_serial")) is not int or reset["reset_serial"] <= before_serial
            or reset.get("original_probe_passed") is not False
            or reset.get("original_probe_result_preserved") is not True
            or request is None or getattr(env, "_r6_failed_probe_reset_success_request", None) is not request
            or not entry_time <= float(reset.get("time_s", -1.)) <= float(env.data.time)
            or getattr(env, "_carry", None) is not None or bool(env.holding)
            or getattr(env, "r6_manipulation_abort_request", None) is not None
            or getattr(env, "r6_navigation_blocked", False)):
        return False
    failures = getattr(controller, "_r6_failed_probe_approaches", {})
    rows = failures.setdefault(color, [])
    chassis, yaw = env.chassis_pose()
    rows.append({"reset_serial": reset["reset_serial"], "time_s": float(env.data.time),
        "base_xy_m": np.asarray(chassis[:2]).tolist(), "base_yaw_rad": float(yaw),
        "approach_bearing_rad": bearing_from_base(env.arm_base_world(), target_xy),
        "target_xy_source": "current_task_observation", "original_probe_passed": False})
    controller._r6_failed_probe_approaches = failures
    controller._r6_failed_probe_replan_required = color
    return True


def replan_after_failed_probe(controller, color, target_xy, *, main, v2, observe, numerical, validate_action):
    """At most two new routes, after the inherited compact empty-hand reset."""
    env = controller.env
    context, driver = getattr(env, "r6_task_context", None), getattr(env, "r6_driver", None)
    failures = getattr(controller, "_r6_failed_probe_approaches", {}).get(color, [])
    if not context or driver is None or not failures or numerical(env) is not None:
        return False
    if (getattr(env, "_carry", None) is not None or bool(env.holding)
            or driver._r6_blocked() or controller._r2_abort_reason() is not None):
        return False
    tool, base = np.asarray(env.tool_pos()), np.asarray(env.arm_base_world())
    if not (tool[2] >= main.LIFT_Z - .02 and np.linalg.norm(tool[:2] - base[:2]) <= main.CARRY_FRONT + .035):
        return False
    obstacles, missing = observe(env, context["per"], context["args"])
    if missing:
        return False
    driver.gmap.clear_dynamic()
    driver.gmap.add_obstacles(obstacles)
    chassis, yaw = env.chassis_pose()
    candidates = v2._frozen_parking_candidates(env, driver.gmap, target_xy,
        start_xy=chassis[:2], start_yaw=yaw, arm_limit_deg=60., planner_mode="astar",
        full_collision_check=True, fast_search=False)
    events = getattr(controller, "_r6_pick_recovery_events", [])
    controller._r6_pick_recovery_events = events
    alternatives = []
    for score, spot in candidates:
        goal_yaw = v2._best_parking_yaw(env, spot, target_xy, yaw)
        if goal_yaw is None:
            continue
        c, s = math.cos(goal_yaw), math.sin(goal_yaw)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        proposed_base = np.array([*spot, chassis[2]]) + rotation @ np.asarray(main.ARM_OFFSET)
        bearing = bearing_from_base(proposed_base, target_xy)
        if approach_is_new(bearing, failures):
            alternatives.append((score, spot, float(goal_yaw), bearing))
    motions = 0
    for _, spot, goal_yaw, bearing in diverse_approaches(alternatives)[:MAXIMUM_CANDIDATES]:
        if not v2._parking_pose_robust(
                env, spot, target_xy, goal_yaw, carried=False):
            continue
        arguments = controller._r6_geometry_arguments()
        assessment = evaluate_manipulation(env, base_xy=spot, base_yaw=goal_yaw,
            target_xy=target_xy, stage="pick", obstacles=arguments["observed_obstacles"],
            target_color=color, low_tool_z=GRASP_TOOL_Z, geometry=controller._r6_geometry(),
            gripper_qpos=np.asarray(env.data.qpos[env.gripper_qpos_idx]).copy(), held_payload=None)
        if assessment.get("passed") is not True:
            continue
        checked, reason = validate_action(spot, float(goal_yaw), target_xy)
        if checked is None:
            events.append({"event": "failed_probe_alternative_action_rejected", "color": color,
                "parking_xy_m": list(spot), "reason": reason})
            continue
        if motions >= MAXIMUM_ROUTE_EXECUTIONS:
            break
        motions += 1
        event = {"event": "failed_probe_new_pick_parking", "color": color,
            "started_time_s": float(env.data.time), "parking_xy_m": list(spot),
            "goal_yaw_rad": float(goal_yaw), "planned_approach_bearing_rad": bearing,
            "failed_approaches": deepcopy(failures), "geometry": assessment,
            "complete_action_revalidation": deepcopy(checked),
            "route_executed": False, "postcondition_verified": False,
            "original_probe_and_retry_limits_changed": False}
        events.append(event)
        ok, _ = driver.plan_and_drive(tuple(env.chassis_xy()), spot, goal_yaw=float(goal_yaw))
        event["route_executed"] = bool(ok)
        if not ok:
            if driver._r6_blocked() or numerical(env) is not None:
                return False
            continue
        chassis_actual, yaw_actual = env.chassis_pose()
        actual_bearing = bearing_from_base(env.arm_base_world(), target_xy)
        event["actual_approach_bearing_rad"] = actual_bearing
        event["actual_chassis_xyz_m"] = np.asarray(chassis_actual).tolist()
        event["actual_chassis_yaw_rad"] = float(yaw_actual)
        if not approach_is_new(actual_bearing, failures):
            event["actual_complete_action_rejection"] = "actual_approach_repeated_failed_direction"
            continue
        if not v2._parking_pose_robust(env, chassis_actual[:2], target_xy, yaw_actual, carried=False):
            event["actual_complete_action_rejection"] = "actual_stop_not_robust_to_original_tracking_envelope"
            continue
        current_target = planning_positions(validated_observed_positions(env, refresh=True))[color]
        event["post_route_observed_target_xy_m"] = list(current_target)
        if np.linalg.norm(np.asarray(current_target) - np.asarray(target_xy)) > .08:
            event["actual_complete_action_rejection"] = "target_moved_beyond_original_80mm_gate"
            return False
        if not approach_is_new(bearing_from_base(env.arm_base_world(), current_target), failures):
            continue
        actual = evaluate_manipulation(env, base_xy=chassis_actual[:2], base_yaw=yaw_actual,
            target_xy=current_target, stage="pick", obstacles=controller._r6_geometry_arguments()["observed_obstacles"],
            target_color=color, low_tool_z=GRASP_TOOL_Z, geometry=controller._r6_geometry(),
            gripper_qpos=np.asarray(env.data.qpos[env.gripper_qpos_idx]).copy(), held_payload=None)
        event["actual_stopping_geometry"] = actual
        event["finished_time_s"] = float(env.data.time)
        contract = getattr(driver, "route_speed_contract", None)
        if actual.get("passed") is not True or (driver.planner_mode in ("stable", "ustable", "zmp") and contract is None):
            continue
        arrived_action, reason = validate_action(chassis_actual[:2], float(yaw_actual), current_target)
        event["actual_complete_action_revalidation"] = deepcopy(arrived_action)
        event["actual_complete_action_rejection"] = reason
        if arrived_action is None:
            continue
        event["postcondition_verified"] = True
        event["remaining_action_binding"] = "original_drop_transport_speed_and_delivery_yaw_locked_and_revalidated"
        controller._r6_failed_probe_replan_required = None
        controller._r6_replanned_pick_target_xy_m = current_target
        return True
    return False
