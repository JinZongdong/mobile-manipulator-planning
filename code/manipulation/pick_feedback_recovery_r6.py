"""Isolated bounded feedback recovery after a verified empty pick retreat.

This file is not installed by importing an ordinary R6 entry. It never clears
or acknowledges a pending event, changes a mission/holding state, releases a
load, or declares a failed probe successful. Returned actions are proposals
whose execution/acknowledgement must be explicitly committed by the caller.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import math

import numpy as np


MAXIMUM_PARKING_CANDIDATES = 8
MAXIMUM_NEW_ROUTE_EXECUTIONS = 2
MAXIMUM_POST_ROUTE_TARGET_SHIFT_M = .08  # Retain the existing retry movement gate.
MAXIMUM_PRECISION_ADJUSTMENTS_PER_ROUTE = 1
PRECISION_POSITION_TOLERANCE_M = .02
PRECISION_TIMEOUT_S = 20.
PRECISION_ELIGIBLE_REJECTIONS = frozenset(("actual_stop_not_robust",
    "pick_parking_not_robust", "pick_parking_not_robust_to_tracking_tolerance"))


class RecoveryRefused(ValueError):
    pass


def _vector(value, size, name):
    item = np.asarray(value, dtype=float)
    if item.shape != (size,) or not np.all(np.isfinite(item)):
        raise RecoveryRefused(name + " must be finite")
    return item.copy()


def _same_remaining(original, checked):
    from grasp_parking_recovery_r6 import remaining_action_matches
    return remaining_action_matches(original, checked)


def _exact(value):
    from task_search_ub4_9_r2 import exact_key
    return exact_key(value)


def _new_session(engine, controller, context, request):
    from recovery_task_session_r6 import VerifiedEmptyPickRecoverySession
    return VerifiedEmptyPickRecoverySession(engine, controller.env, context["per"], context["args"],
        set(), set(), recovery_authorization=request)


@contextmanager
def _leaf_scope():
    import task_search_ub4_9_r3 as parent
    scope = parent.LeafCacheScope()
    token = parent._ACTIVE_SCOPE.set(scope)
    try:
        yield scope
    finally:
        parent._ACTIVE_SCOPE.reset(token)


def _positions(env):
    from manipulation_observation_r6 import validated_observed_positions
    from grasp_parking_recovery_r6 import planning_positions
    return planning_positions(validated_observed_positions(env, refresh=False))


def _rank_diverse(rows):
    from grasp_parking_recovery_r6 import diverse_approaches
    return diverse_approaches(rows)


def _assert_idle_manipulation_scope(controller):
    # This entry belongs before the parent's legacy retry reset. An operation
    # label such as pick_replan is fine; an active physical/recovery/reveal
    # context or a retraction authorization is not an idle consumption point.
    for name in ("_r2_operation_depth", "_r2_recovery_depth", "_r4_reveal_depth"):
        depth = getattr(controller, name, 0)
        if isinstance(depth, (bool, np.bool_)) or not isinstance(depth, (int, np.integer)) or int(depth) != 0:
            raise RecoveryRefused("empty pick feedback recovery cannot be nested in " + name)
    if getattr(controller, "_r6_retraction_token", None) is not None:
        raise RecoveryRefused("an active retraction token cannot authorize task recovery")


def _live_preconditions(controller, color, request, signature, numerical):
    _assert_idle_manipulation_scope(controller)
    env = controller.env
    if getattr(env, "r6_replan_request", None) is not request or _exact(request) != signature:
        raise RecoveryRefused("the exact pending request or its contents changed")
    if (not isinstance(request, dict) or request.get("target_color") != color
            or request.get("interrupted_operation") != "pick" or request.get("retraction_verified") is not True):
        raise RecoveryRefused("only this target's verified empty pick retreat is eligible")
    if (getattr(env, "execution_safety_controller", None) is not controller
            or not hasattr(env, "_carry") or env._carry is not None or getattr(env, "holding", None) is not False
            or getattr(env, "r6_manipulation_abort_request", None) is not None
            or getattr(env, "r6_navigation_blocked", False)
            or getattr(env, "arm_tracking_abort_request", None) is not None
            or getattr(controller, "_r6_provisional_context", None) is not None
            or getattr(controller, "_r6_provisional_retreat_pending", None) is not None
            or getattr(env, "r6_failed_probe_reset_scope", None) is not None
            or (request.get("interrupted_request") or {}).get("provisional_unregistered_payload")
            or numerical(env) is not None or controller._r2_abort_reason() is not None):
        raise RecoveryRefused("payload/provisional/numerical/execution protection does not permit empty-hand recovery")
    grip = _vector(env.data.qpos[env.gripper_qpos_idx], 2, "measured gripper slides")
    command = np.asarray(env.data.ctrl[env.ctrl_grip], dtype=float)
    if command.shape != () or not np.isfinite(command) or float(command) != 0. or np.max(np.abs(grip)) > .002:
        raise RecoveryRefused("an unknown, closing or nonempty gripper cannot use this scope")


def _compact_postcondition(env, main):
    point, base = _vector(env.tool_pos(), 3, "actual tool pose"), _vector(env.arm_base_world(), 3, "arm base")
    return bool(point[2] >= main.LIFT_Z - .02 and
                np.linalg.norm(point[:2] - base[:2]) <= main.CARRY_FRONT + .035)


def _validate_action(controller, color, *, context, engine, request, template,
                     positions, spot, goal_yaw):
    action = deepcopy(template)
    action["pick_spot"] = _vector(spot, 2, "pick parking").tolist()
    delivery_yaw = (template.get("execution_route_check") or {}).get("delivery_goal_yaw_rad")
    if isinstance(delivery_yaw, bool) or not isinstance(delivery_yaw, (int, float)) or not math.isfinite(delivery_yaw):
        raise RecoveryRefused("the original remaining delivery yaw is not bound")
    with _leaf_scope() as scope:
        session = _new_session(engine, controller, context, request)
        session.ensure_control_ready("pick_feedback_complete_action")
        checked, reason = session.validate(positions, context["zone_xy"], tuple(controller.env.chassis_xy()),
            float(controller.env.chassis_pose()[1]), action, {"pick": float(goal_yaw), "delivery": float(delivery_yaw)})
        session.assert_snapshot("pick_feedback_complete_action")
        scope.assert_immutable()
    if checked is None:
        return None, reason
    if (not _same_remaining(template, checked) or checked.get("color") != color
            or not np.array_equal(_vector(checked.get("pick_spot"), 2, "validated parking"), np.asarray(spot))
            or (checked.get("execution_route_check") or {}).get("pick_goal_yaw_rad") != float(goal_yaw)):
        return None, "checked action changed an uncommitted parking/yaw or original remaining fields"
    return checked, reason


def consume_verified_empty_pick_recovery(controller, color, *, context, engine, main, v2, observe, numerical):
    """Return a full revalidated proposal while leaving its event pending.

    Prefer reobserving and revalidating the current stop. Otherwise assess at
    most eight parking candidates and execute at most two full guarded routes.
    A distinct snapshot/session is created after any actual motion. Route
    permission is temporary, exact-request-only and granted only after a full
    candidate action passes. The caller must acknowledge and commit success.
    """
    env, events = controller.env, []
    request = getattr(env, "r6_replan_request", None)
    template = deepcopy((context or {}).get("mission_plan"))
    signature = _exact(deepcopy(request))
    previous = getattr(controller, "_r6_target_color", None), getattr(controller, "_r6_operation", None)
    driver = getattr(env, "r6_driver", None)
    result = {"passed": False, "checked_action": None, "observed_target_xy": None,
        "evidence": None, "events": events, "pending_acknowledged_by_helper": False,
        "attempted_new_route_count": 0, "attempted_precision_adjustment_count": 0,
        "mission_or_holding_changed_by_helper": False, "probe_success_or_reset_serial_created": False}
    try:
        if (color not in ("red", "blue", "yellow") or not context or context.get("zone_xy") is None
                or "per" not in context or "args" not in context or driver is None
                or not isinstance(template, dict) or template.get("color") != color
                or any(name not in template for name in ("pick_spot", "drop_spot", "drop_xy", "transport"))):
            raise RecoveryRefused("complete same-target task context and remaining action are required")
        if getattr(driver, "_r6_recovery_request_authorized", None) is not None:
            raise RecoveryRefused("another route authorization is already active")
        _assert_idle_manipulation_scope(controller)
        controller._r6_target_color, controller._r6_operation = color, "pick_feedback_recovery"
        _live_preconditions(controller, color, request, signature, numerical)
        # The real session's narrow admission gate also retains every shared
        # observation, payload, numerical and higher-priority parent check.
        initial = _new_session(engine, controller, context, request)
        initial.ensure_control_ready("pick_feedback_entry")
        if not _compact_postcondition(env, main):
            point = _vector(env.tool_pos(), 3, "tool pose before compact recovery")
            if not controller.move_tool([*point[:2], max(float(point[2]), main.LIFT_Z)]):
                raise RecoveryRefused("guarded empty-hand vertical retreat failed")
            _live_preconditions(controller, color, request, signature, numerical)
            point, base = _vector(env.tool_pos(), 3, "tool pose after vertical retreat"), _vector(env.arm_base_world(), 3, "arm base")
            yaw = float(env.chassis_pose()[1])
            target = base[:2] + main.CARRY_FRONT*np.asarray([math.cos(yaw), math.sin(yaw)])
            if not controller.move_xy(*point[:2], *target, main.LIFT_Z):
                raise RecoveryRefused("guarded empty-hand compact motion failed")
        _live_preconditions(controller, color, request, signature, numerical)
        if not _compact_postcondition(env, main):
            raise RecoveryRefused("actual empty-hand compact postcondition failed")
        events.append({"event": "verified_empty_pick_compact_pose", "time_s": float(env.data.time),
            "tool_xyz_m": _vector(env.tool_pos(), 3, "compact tool").tolist(),
            "pending_request_preserved": True, "base_motion_executed": False})

        def fresh():
            _live_preconditions(controller, color, request, signature, numerical)
            obstacles, missing = observe(env, context["per"], context["args"])
            if missing:
                raise RecoveryRefused("new observation is missing a scene object: " + str(missing))
            positions = _positions(env)
            if color not in positions:
                raise RecoveryRefused("new target observation is missing")
            target = _vector(positions[color], 2, "fresh observed target")
            driver.gmap.clear_dynamic()
            driver.gmap.add_obstacles(obstacles)
            _live_preconditions(controller, color, request, signature, numerical)
            return positions, target

        positions, target = fresh()
        chassis, yaw = env.chassis_pose()
        current_spot = _vector(chassis, 3, "current chassis")[:2]
        if v2._parking_pose_robust(env, current_spot, target, yaw, carried=False):
            checked, reason = _validate_action(controller, color, context=context, engine=engine, request=request,
                template=template, positions=positions, spot=current_spot, goal_yaw=yaw)
            _live_preconditions(controller, color, request, signature, numerical)
            events.append({"event": "fresh_observation_current_parking_full_validation", "passed": checked is not None,
                "reason": reason, "base_motion_not_required": True})
            if checked is not None:
                return {**result, "passed": True, "checked_action": checked,
                    "observed_target_xy": target.tolist(), "evidence": {
                        "recovery_kind": "fresh_observation_and_current_stop_full_action_revalidation",
                        "base_motion_not_required": True, "new_route_executed": False,
                        "new_speed_contract_created_or_claimed": False,
                        "complete_action_revalidated": True, "actual_stopping_pose_revalidated": True,
                        "remaining_action_binding": "original_drop_transport_speed_and_delivery_yaw_locked_and_revalidated",
                        "pending_request_still_requires_caller_acknowledgement": True}}
        candidates = v2._frozen_parking_candidates(env, driver.gmap, target,
            start_xy=current_spot, start_yaw=yaw, arm_limit_deg=60., planner_mode="astar",
            full_collision_check=True, fast_search=False)
        alternatives = []
        for score, spot in candidates:
            goal = v2._best_parking_yaw(env, spot, target, yaw)
            if goal is None:
                continue
            c, s = math.cos(goal), math.sin(goal)
            proposed_base = np.asarray([*spot, chassis[2]]) + np.asarray([[c,-s,0.],[s,c,0.],[0.,0.,1.]]) @ np.asarray(main.ARM_OFFSET)
            delta = target - proposed_base[:2]
            alternatives.append((score, spot, float(goal), math.atan2(float(delta[1]), float(delta[0]))))
        routes, precision_adjustments = 0, 0
        for _, spot, goal_yaw, _ in _rank_diverse(alternatives)[:MAXIMUM_PARKING_CANDIDATES]:
            _live_preconditions(controller, color, request, signature, numerical)
            if not v2._parking_pose_robust(env, spot, target, goal_yaw, carried=False):
                continue
            checked, reason = _validate_action(controller, color, context=context, engine=engine, request=request,
                template=template, positions=positions, spot=spot, goal_yaw=goal_yaw)
            event = {"event": "empty_pick_new_parking_candidate", "parking_xy_m": list(spot),
                "goal_yaw_rad": goal_yaw, "candidate_complete_action_passed": checked is not None,
                "candidate_reason": reason, "actual_route_executed": False, "actual_complete_action_passed": False}
            events.append(event)
            if checked is None:
                continue
            if routes >= MAXIMUM_NEW_ROUTE_EXECUTIONS:
                break
            _live_preconditions(controller, color, request, signature, numerical)
            if not _compact_postcondition(env, main):
                raise RecoveryRefused("compact arm was lost before base motion")
            previous_contract = getattr(driver, "route_speed_contract", None)
            routes += 1
            result["attempted_new_route_count"] = routes
            driver._r6_recovery_request_authorized = request
            try:
                ok, _ = driver.plan_and_drive(tuple(env.chassis_xy()), spot, goal_yaw=goal_yaw)
            finally:
                driver._r6_recovery_request_authorized = None
            _live_preconditions(controller, color, request, signature, numerical)
            event["actual_route_executed"] = bool(ok)
            if not ok:
                continue
            contract = getattr(driver, "route_speed_contract", None)
            captured_route_contract = contract
            required_contract = driver.planner_mode in ("stable", "ustable", "zmp")
            if required_contract and (contract is None or contract is previous_contract):
                event["actual_rejection"] = "new guarded route did not retain its own new speed contract"
                continue
            actual, current_target = None, None
            for adjustment_index in range(MAXIMUM_PRECISION_ADJUSTMENTS_PER_ROUTE + 1):
                positions, current_target = fresh()
                if np.linalg.norm(current_target-target) > MAXIMUM_POST_ROUTE_TARGET_SHIFT_M:
                    raise RecoveryRefused("target moved beyond the original 80mm retry gate after the new route")
                actual_chassis, actual_yaw = env.chassis_pose()
                actual_spot = _vector(actual_chassis, 3, "actual stopping chassis")[:2]
                # Ask the complete parent validator first. Its real first
                # rejection, rather than a guessed geometric diagnosis, decides
                # whether the one precision adjustment is eligible.
                actual, reason = _validate_action(controller, color, context=context, engine=engine, request=request,
                    template=template, positions=positions, spot=actual_spot, goal_yaw=actual_yaw)
                if actual is not None and not v2._parking_pose_robust(env, actual_spot, current_target, actual_yaw, carried=False):
                    actual, reason = None, "actual_stop_not_robust"
                _live_preconditions(controller, color, request, signature, numerical)
                event["actual_complete_action_passed"], event["actual_rejection"] = actual is not None, reason
                if actual is not None:
                    break
                if (adjustment_index >= MAXIMUM_PRECISION_ADJUSTMENTS_PER_ROUTE
                        or reason not in PRECISION_ELIGIBLE_REJECTIONS):
                    break
                if not _compact_postcondition(env, main):
                    raise RecoveryRefused("empty-hand compact pose is required for precision parking")
                _live_preconditions(controller, color, request, signature, numerical)
                precision_adjustments += 1
                result["attempted_precision_adjustment_count"] = precision_adjustments
                event["precision_adjustment"] = {"attempted": True, "position_tolerance_m": PRECISION_POSITION_TOLERANCE_M,
                    "timeout_s": PRECISION_TIMEOUT_S, "trigger": reason, "maximum_per_route": 1,
                    "parent_public_motion_and_feedback_guards_preserved": True}
                driver._r6_recovery_request_authorized = request
                try:
                    precise = driver.drive_to(spot, goal_yaw=goal_yaw,
                        tol=PRECISION_POSITION_TOLERANCE_M, timeout=PRECISION_TIMEOUT_S)
                finally:
                    driver._r6_recovery_request_authorized = None
                _live_preconditions(controller, color, request, signature, numerical)
                event["precision_adjustment"]["parent_returned_true"] = precise is True
                if precise is not True:
                    break
            if actual is None:
                continue
            contract = getattr(driver, "route_speed_contract", None)
            if required_contract and (contract is None or contract is not captured_route_contract):
                event["actual_rejection"] = "the exact new route speed contract changed during precision/arrival verification"
                continue
            event["postcondition_verified"] = True
            return {**result, "passed": True, "checked_action": actual,
                "observed_target_xy": current_target.tolist(), "evidence": {
                    "recovery_kind": "same_target_new_guarded_parking_and_actual_full_action_revalidation",
                    "base_motion_not_required": False, "new_route_executed": True,
                    "new_speed_contract_required": required_contract,
                    "new_speed_contract_index": getattr(contract, "index", None),
                    "complete_action_revalidated": True, "actual_stopping_pose_revalidated": True,
                    "remaining_action_binding": "original_drop_transport_speed_and_delivery_yaw_locked_and_revalidated",
                    "actual_route_count": routes, "actual_precision_adjustment_count": precision_adjustments,
                    "maximum_precision_adjustments_per_route": MAXIMUM_PRECISION_ADJUSTMENTS_PER_ROUTE,
                    "pending_request_still_requires_caller_acknowledgement": True}}
        raise RecoveryRefused("bounded complete-action parking recovery exhausted")
    except Exception as exc:
        return {**result, "reason": type(exc).__name__ + ":" + str(exc)}
    finally:
        controller._r6_target_color, controller._r6_operation = previous
