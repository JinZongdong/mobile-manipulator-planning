"""Pure tool-reference calculation for the SAME intended payload-center drop.

The caller supplies current registered tool-relative 6D geometry and a proposed
tool rotation from private FK. Object target XY never changes. This module
queries no environment/object, moves nothing, authorizes no release, and does
not replace IK/FK, complete swept geometry, tracking or physical guards.
"""
from __future__ import annotations

from contextlib import contextmanager
import numpy as np

from config import LIFT_Z
from release_pose_r6 import compute_release_pose, verify_release_pose, MINIMUM_TOOL_Z_M


RELEASE_CENTER_POLICY = "same_payload_center_target_current_relative6D_compensated_tool_reference_v1"
# Existing FK-reference identity scale, not a new physical safety tolerance.
REFERENCE_XY_TOLERANCE_M = 1e-6


def _vector(value, count):
    if any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat):
        raise ValueError("Boolean coordinates are not release references")
    result = np.asarray(value, dtype=float)
    if result.shape != (count,) or not np.all(np.isfinite(result)):
        raise ValueError("Finite payload-center/tool-reference coordinates required")
    return result


def compute_release_center_goal(held_payload, *, object_target_xy_m,
        tool_rotation_world, minimum_tool_z_m=MINIMUM_TOOL_Z_M, expected_color=None):
    height = compute_release_pose(held_payload, tool_rotation_world=tool_rotation_world,
        minimum_tool_z_m=minimum_tool_z_m, expected_color=expected_color)
    if height.get("passed") is not True:
        return {"passed": False, "reason": "invalid_release_center_input", "release_geometry": height,
                "release_authorization_granted": False}
    try:
        target = _vector(object_target_xy_m, 2)
        rotation = np.asarray(height["tool_rotation_world"], float)
        offset_world = rotation @ _vector(held_payload["offset_tool_m"], 3)
        tool_xy = target - offset_world[:2]
        return {"passed": True, "reason": "same_object_goal_tool_reference_computed_requires_IK_FK_and_full_gates",
            "policy": RELEASE_CENTER_POLICY, "object_target_xy_m": target.tolist(),
            "resolved_tool_xy_m": tool_xy.tolist(), "tool_z_m": height["tool_z_m"],
            "tool_target_xyz_m": [*tool_xy.tolist(), height["tool_z_m"]],
            "payload_offset_world_m": offset_world.tolist(), "tool_rotation_world": rotation.tolist(),
            "predicted_payload_center_xy_m": (tool_xy + offset_world[:2]).tolist(),
            "same_object_target_preserved": True, "reference_xy_tolerance_m": REFERENCE_XY_TOLERANCE_M,
            "payload_pose_source": height["payload_pose_source"], "release_geometry": height,
            "release_authorization_granted": False, "object_world_pose_queries": 0,
            "full_state_sensor_estimated": False}
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {"passed": False, "reason": "invalid_release_center_input", "detail": str(exc),
            "release_authorization_granted": False}


def verify_release_center_goal(held_payload, *, object_target_xy_m, tool_position_m,
        tool_rotation_world, minimum_tool_z_m=MINIMUM_TOOL_Z_M, expected_color=None):
    result = compute_release_center_goal(held_payload, object_target_xy_m=object_target_xy_m,
        tool_rotation_world=tool_rotation_world, minimum_tool_z_m=minimum_tool_z_m,
        expected_color=expected_color)
    if result.get("passed") is not True:
        return result
    try:
        point = _vector(tool_position_m, 3)
        target = _vector(object_target_xy_m, 2)
        offset = _vector(result["payload_offset_world_m"], 3)
        center = point[:2] + offset[:2]
        error = float(np.linalg.norm(center - target))
        height = verify_release_pose(held_payload, tool_z_m=float(point[2]),
            tool_rotation_world=tool_rotation_world,
            minimum_tool_z_m=minimum_tool_z_m, expected_color=expected_color)
        checks = {"original_release_height_geometry_preserved": height.get("passed") is True,
            "same_payload_center_target_reference_verified": error <= REFERENCE_XY_TOLERANCE_M}
        return {**result, "passed": all(checks.values()), "reason": "same_object_goal_private_FK_reference_verified"
            if all(checks.values()) else "tool_reference_requires_further_IK_FK_iteration",
            "verified_tool_position_m": point.tolist(), "predicted_payload_center_xy_m": center.tolist(),
            "object_center_reference_error_m": error, "verification_checks": checks,
            "release_geometry": height, "release_authorization_granted": False}
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {**result, "passed": False, "reason": "invalid_release_center_input", "detail": str(exc),
            "release_authorization_granted": False}


def clear_placement_motion_scope(controller):
    old = getattr(controller, "_r6_release_motion_scope", None)
    if isinstance(old, dict):
        old["valid"] = False
    controller._r6_release_motion_scope = None


class PlacementReferenceError(ValueError):
    """Only this component's reference/scope admission failed."""


def _start_placement_motion_scope(controller, target):
    """Bind ONLY one native post-release vertical withdrawal, then revoke.

    Payload compensation applies while registered. After release it stops.
    The frozen native withdrawal still names object XY, so its one movement
    instead retains the robot's ACTUAL XY at this entry. That column is fixed
    through all move/wait layers and is never revived by a retry or new action.

    Native ``control.place`` clears transport registration before opening,
    but its legacy ``holding`` Boolean can remain True until the outer task
    returns. Neither Boolean value proves a successful grasp or registration:
    this scope separately requires the same recorded release and open jaws.
    """
    from manipulation_guard_r6 import validated_place_request
    clear_placement_motion_scope(controller)
    scope = None
    request = validated_place_request(controller)
    point = _vector(target, 3)
    env = controller.env
    if (request is not None and getattr(env, "_carry", None) is None
            and np.array_equal(point[:2], np.asarray(request["place_xy_m"], float))
            and abs(float(point[2]) - LIFT_Z) < 1e-10):
        if request.get("post_release_withdrawal_attempted") is True:
            raise ValueError("Native post-release withdrawal may not be reopened under the same request")
        forecast = getattr(env, "r6_release_forecast", None)
        grip = np.asarray(env.data.qpos[env.gripper_qpos_idx], float)
        command = float(env.data.ctrl[env.ctrl_grip])
        driver = getattr(env, "r6_driver", None)
        native_holding_flag = getattr(env, "holding", None)
        if (type(native_holding_flag) is not bool or grip.shape != (2,)
                or not np.all(np.isfinite(grip)) or not np.isfinite(command)
                or command != 0. or np.max(np.abs(grip)) > .002
                or not isinstance(forecast, dict) or forecast.get("color") != request["color"]
                or forecast.get("source") != "registered_release_forecast"
                or forecast.get("is_prediction") is not True
                or forecast.get("held_pose_source") != "simulation_current_relative_pose_telemetry"
                or forecast.get("carry_generation") != request.get("carry_generation")
                or type(request.get("carry_generation")) is not int or request["carry_generation"] < 1
                or getattr(controller, "_r6_place_request_mission_context", None) is None
                or getattr(controller, "_r6_place_request_mission_context", None) is not getattr(env, "r6_task_context", None)
                or not isinstance(env.r6_task_context, dict) or env.r6_task_context.get("target_color") != request["color"]
                or getattr(env, "r6_active_manipulation_color", None) != request["color"]
                or any(getattr(controller, field, None) is not None for field in
                    ("_r6_provisional_context", "_r6_provisional_retreat_pending", "_r6_retraction_token"))
                or getattr(env, "r6_failed_probe_reset_scope", None) is not None
                or not isinstance(forecast.get("timestamp_s"), (int, float))
                or not np.isfinite(forecast["timestamp_s"])
                or not request["created_time_s"] <= forecast["timestamp_s"] <= float(env.data.time)
                or controller._r2_abort_reason() is not None
                or any(getattr(env, field, None) is not None for field in
                    ("r6_manipulation_abort_request", "arm_tracking_abort_request", "r6_replan_request",
                     "payload_abort_request", "state_confidence_abort_request", "state_estimation_abort_request",
                     "r4_final_failure_recovery_abort_request"))
                or getattr(env, "r6_navigation_blocked", False)
                or getattr(driver, "_terminal_numerical_abort", False)
                or getattr(driver, "_r5_bridge_abort_reason", None) is not None
                or getattr(driver, "_speed_contract_fault", None) is not None):
            raise ValueError("Native post-release withdrawal lacks its same-release open/empty/clear boundary")
        column = _vector(env.tool_pos(), 3)[:2]
        request["post_release_withdrawal_attempted"] = True
        scope = {"request": request, "color": request["color"], "valid": True,
            "mode": "same_native_post_release_vertical_robot_column",
            "column_xy_m": column.tolist(), "target_z_m": float(LIFT_Z),
            "object_goal_xy_m": list(request["place_xy_m"]), "started_time_s": float(env.data.time),
            "native_holding_flag_at_entry": native_holding_flag,
            "holding_flag_is_transport_registration_or_grasp_success_proof": False,
            "same_release_open_unregistered_transport_boundary_verified": True,
            "mission_context": env.r6_task_context}
        controller._r6_release_motion_scope = scope
        record = getattr(controller, "_r6_record", None)
        if callable(record):
            record("native_post_release_withdrawal_admitted",
                native_holding_flag_at_entry=native_holding_flag,
                holding_flag_is_grasp_registration_or_support_proof=False,
                transport_registration_absent=True, measured_jaws_open=True,
                gripper_command_zero=True, same_release_generation=request["carry_generation"],
                holding_flag_rewritten=False, actual_robot_withdrawal_column_xy_m=column.tolist())
    return scope


@contextmanager
def placement_motion_scope(controller, target):
    try:
        scope = _start_placement_motion_scope(controller, target)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise PlacementReferenceError(str(exc)) from exc
    try:
        yield scope
    finally:
        if scope is not None:
            scope["valid"] = False
        if getattr(controller, "_r6_release_motion_scope", None) is scope:
            controller._r6_release_motion_scope = None
