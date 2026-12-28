"""Bounded gravity feedforward for the unchanged R6 arm position actuators.

MuJoCo's affine position servo has p=kp*(ctrl-gear*q)-kv*gear*qdot
and joint torque gear*p. Therefore ctrl=gear*q_des+bias/(kp*gear).
This release deliberately supports only the verified unit-gear joint servos.
It writes control references only: no model, external force or state reset.
Primary reference: https://mujoco.readthedocs.io/en/latest/computation/
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

import mujoco
import numpy as np

from control import ARM_LIMITS, MOVE_TIMEOUT, MOVE_TOL
from execution_safety_ub4_9_r2 import ExecutionInterrupted, numerical_abort_reason


MAXIMUM_BIAS_OFFSET_RAD = .05
MAXIMUM_TRACKING_EXAMPLES = 16
CRITICAL_TRACKING_TOLERANCE_M = .0015


def _finite(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(name + " must be finite with the expected shape")
    return result.copy()


def actuator_metadata(env):
    """Validate the exact class of transmission for which the formula holds."""
    model = env.model
    actuators = np.asarray(env.ctrl_arm, dtype=int)
    joints = np.asarray(env.arm_joint_ids, dtype=int)
    if actuators.shape != (4,) or joints.shape != (4,) or len(set(actuators)) != 4 or len(set(joints)) != 4:
        raise ValueError("Expected four independent arm position servos")
    kp = _finite(model.actuator_gainprm[actuators, 0], (4,), "position gains")
    bias = _finite(model.actuator_biasprm[actuators, :3], (4, 3), "position bias")
    gear = _finite(model.actuator_gear[actuators], (4, 6), "joint transmissions")
    if (not np.all(kp > 0.) or not np.allclose(bias[:, 0], 0., rtol=0., atol=1e-12)
            or not np.allclose(bias[:, 1], -kp, rtol=0., atol=1e-12) or np.any(bias[:, 2] > 0.)):
        raise ValueError("Actuators are not the validated affine PD position servos")
    if (not np.allclose(gear[:, 0], 1., rtol=0., atol=1e-12)
            or not np.allclose(gear[:, 1:], 0., rtol=0., atol=1e-12)):
        raise ValueError("Only the frozen unit-gear arm transmission is supported")
    declarations = (
        (model.actuator_trntype[actuators], int(mujoco.mjtTrn.mjTRN_JOINT), "joint transmission"),
        (model.actuator_gaintype[actuators], int(mujoco.mjtGain.mjGAIN_FIXED), "fixed gain"),
        (model.actuator_biastype[actuators], int(mujoco.mjtBias.mjBIAS_AFFINE), "affine bias"),
        (model.actuator_dyntype[actuators], int(mujoco.mjtDyn.mjDYN_NONE), "no activation dynamics"),
        (model.jnt_type[joints], int(mujoco.mjtJoint.mjJNT_HINGE), "hinge joints"))
    for values, expected, label in declarations:
        if not np.all(np.asarray(values) == expected):
            raise ValueError("Expected " + label)
    if not np.array_equal(model.actuator_trnid[actuators, 0], joints):
        raise ValueError("Arm actuator/joint mapping changed")
    if (not np.all(model.actuator_ctrllimited[actuators]) or
            not np.all(model.actuator_forcelimited[actuators]) or not np.all(model.jnt_limited[joints])):
        raise ValueError("Arm joint/control/force limits must stay enabled")
    control = _finite(model.actuator_ctrlrange[actuators], (4, 2), "control ranges")
    force = _finite(model.actuator_forcerange[actuators], (4, 2), "force ranges")
    joint = _finite(model.jnt_range[joints], (4, 2), "joint ranges")
    limits = np.asarray(ARM_LIMITS, dtype=float)
    lower = np.maximum.reduce([control[:, 0], joint[:, 0], limits[:, 0]])
    upper = np.minimum.reduce([control[:, 1], joint[:, 1], limits[:, 1]])
    if np.any(lower >= upper) or np.any(force[:, 0] >= force[:, 1]):
        raise ValueError("No legal actuator budget")
    return {"actuator_ids": actuators.tolist(), "joint_ids": joints.tolist(),
        "qpos_indices": np.asarray(model.jnt_qposadr[joints], int).tolist(),
        "dof_indices": np.asarray(model.jnt_dofadr[joints], int).tolist(),
        "kp": kp.tolist(), "kv": (-bias[:, 2]).tolist(),
        "gear": gear.tolist(), "control_range": control.tolist(), "joint_range": joint.tolist(),
        "force_range": force.tolist(), "legal_lower": lower.tolist(), "legal_upper": upper.tolist()}


def metadata_sha256(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def compensated_reference(metadata, q_desired, q_actual, q_velocity, q_bias):
    """Pure bounded control calculation; the old physical force caps remain."""
    desired = _finite(q_desired, (4,), "desired arm joints")
    actual = _finite(q_actual, (4,), "actual arm joints")
    velocity = _finite(q_velocity, (4,), "actual arm velocity")
    bias = _finite(q_bias, (4,), "arm bias force")
    kp, kv = np.asarray(metadata["kp"]), np.asarray(metadata["kv"])
    lower, upper = np.asarray(metadata["legal_lower"]), np.asarray(metadata["legal_upper"])
    force = np.asarray(metadata["force_range"])
    nominal = np.clip(desired, lower, upper)
    raw_offset = bias / kp
    offset = np.clip(raw_offset, -MAXIMUM_BIAS_OFFSET_RAD, MAXIMUM_BIAS_OFFSET_RAD)
    requested = nominal + offset
    # Position servos also include their existing velocity damping. The
    # intersection bounds the current predicted servo force, not just bias.
    force_lower = actual + (force[:, 0] + kv * velocity) / kp
    force_upper = actual + (force[:, 1] + kv * velocity) / kp
    feasible_lower, feasible_upper = np.maximum(lower, force_lower), np.minimum(upper, force_upper)
    if np.any(feasible_lower > feasible_upper):
        raise ValueError("No control reference satisfies current joint/control/force budget")
    control = np.clip(requested, feasible_lower, feasible_upper)
    predicted = kp * (control - actual) - kv * velocity
    return {"control": control, "nominal": nominal, "raw_offset_rad": raw_offset,
        "bounded_offset_rad": offset, "effective_offset_rad": control - nominal,
        "predicted_actuator_force_Nm": predicted,
        "desired_clipped": np.abs(nominal - desired) > 1e-12,
        "bias_offset_clipped": np.abs(raw_offset - offset) > 1e-12,
        "control_or_force_clipped": np.abs(requested - control) > 1e-12}


class GravityCompensatedArmMixin:
    """Mix before the R6 controller, preserving all inherited guard layers."""

    def __init__(self, env, *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self._arm_tracking = {"control_calls": 0, "desired_clip_count": [0] * 4,
            "bias_offset_clip_count": [0] * 4, "control_or_force_clip_count": [0] * 4,
            "maximum_abs_requested_bias_offset_rad": [0.] * 4,
            "maximum_abs_effective_bias_offset_rad": [0.] * 4,
            "maximum_abs_predicted_actuator_force_Nm": [0.] * 4,
            "move_observations": 0, "successful_move_observations": 0,
            "successful_low_pose_observations": 0, "maximum_successful_tool_error_m": 0.,
            "maximum_successful_low_tool_error_m": 0., "tracking_examples": [], "abort_events": []}
        self._arm_tracking.update(critical_pose_checks=0, critical_pose_passes=0, critical_pose_examples=[])
        try:
            self._arm_metadata = actuator_metadata(env)
            self._arm_metadata_hash = metadata_sha256(self._arm_metadata)
        except (AttributeError, ValueError, TypeError, IndexError) as exc:
            self._arm_metadata = None
            self._arm_metadata_hash = None
            self._arm_tracking_latch("invalid_arm_actuator_configuration", str(exc))

    def _arm_tracking_latch(self, reason, detail):
        if getattr(self.env, "arm_tracking_abort_request", None) is None:
            event = {"reason": reason, "detail": str(detail), "time_s": float(self.env.data.time)}
            self.env.arm_tracking_abort_request = event
            self.env.r6_navigation_blocked = True
            if hasattr(self, "_arm_tracking"):
                self._arm_tracking["abort_events"].append(event)
            shared_latch = getattr(self, "_r6_latch", None)
            if callable(shared_latch):
                shared_latch("arm_tracking_abort", tracking_reason=reason, tracking_detail=str(detail))

    def _r2_abort_reason(self):
        inherited = super()._r2_abort_reason()
        if inherited is not None:
            return inherited
        request = getattr(self.env, "arm_tracking_abort_request", None)
        return None if request is None else ("arm_tracking_abort", request["reason"])

    def _r2_stop_normal_motion(self):
        if numerical_abort_reason(self.env) is not None or self._arm_metadata is None or getattr(self.env, "arm_tracking_abort_request", None) is not None:
            # Never recursively request a compensated hold from corrupt data.
            self.env.stop_wheels()
            return
        return super()._r2_stop_normal_motion()

    def _set_arm_ctrl(self, q):
        numerical = numerical_abort_reason(self.env)
        if numerical is not None:
            raise ExecutionInterrupted("numerical_state_abort: " + numerical)
        request = getattr(self.env, "arm_tracking_abort_request", None)
        if request is not None or self._arm_metadata is None:
            raise ExecutionInterrupted("arm_tracking_abort: invalid or latched configuration")
        try:
            current_metadata = actuator_metadata(self.env)
            if current_metadata != self._arm_metadata:
                raise ValueError("Arm actuator metadata changed during execution")
            data, meta = self.env.data, self._arm_metadata
            result = compensated_reference(meta, q, np.asarray(data.qpos)[meta["qpos_indices"]],
                np.asarray(data.qvel)[meta["dof_indices"]], np.asarray(data.qfrc_bias)[meta["dof_indices"]])
        except (AttributeError, ValueError, TypeError, IndexError) as exc:
            self._arm_tracking_latch("arm_compensation_unavailable", str(exc))
            raise ExecutionInterrupted("arm_tracking_abort: " + str(exc)) from exc
        self.env.data.ctrl[self.env.ctrl_arm] = result["control"]
        stats = self._arm_tracking
        stats["control_calls"] += 1
        for name, values in (("desired_clip_count", result["desired_clipped"]),
                ("bias_offset_clip_count", result["bias_offset_clipped"]),
                ("control_or_force_clip_count", result["control_or_force_clipped"])):
            stats[name] = (np.asarray(stats[name], int) + values.astype(int)).tolist()
        for name, values in (("maximum_abs_requested_bias_offset_rad", result["raw_offset_rad"]),
                ("maximum_abs_effective_bias_offset_rad", result["effective_offset_rad"]),
                ("maximum_abs_predicted_actuator_force_Nm", result["predicted_actuator_force_Nm"])):
            stats[name] = np.maximum(np.asarray(stats[name]), np.abs(values)).tolist()

    def move_tool(self, target, *args, **kwargs):
        desired = _finite(target, (3,), "tool target")
        from manipulation_guard_r6 import resolved_placement_target
        try:
            desired = resolved_placement_target(self, desired)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_latch("invalid_placement_height_request", detail=str(exc))
            self._r2_check_execution_event()
            raise ExecutionInterrupted("Invalid placement-height request") from exc
        request = getattr(self, "_r6_grasp_request", None)
        if request is not None and getattr(self, "_r4_pick_context", None) is not None:
            if abs(desired[2] - request["original_z_m"]) < 1e-10:
                desired[2] = request["resolved_z_m"]
            elif abs(desired[2] - request["original_probe_z_m"]) < 1e-10:
                desired[2] = request["resolved_probe_z_m"]
        started = float(self.env.data.time)
        result = super().move_tool(target, *args, **kwargs)
        actual = np.asarray(self.env.tool_pos(), dtype=float)
        if actual.shape == (3,) and np.all(np.isfinite(actual)):
            error = float(np.linalg.norm(actual - desired))
            stats = self._arm_tracking
            stats["move_observations"] += 1
            if result is True:
                stats["successful_move_observations"] += 1
                stats["maximum_successful_tool_error_m"] = max(stats["maximum_successful_tool_error_m"], error)
                if desired[2] <= .10:
                    stats["successful_low_pose_observations"] += 1
                    stats["maximum_successful_low_tool_error_m"] = max(stats["maximum_successful_low_tool_error_m"], error)
            row = {"started_time_s": started, "finished_time_s": float(self.env.data.time),
                "requested_tool_target_m": np.asarray(target, float).tolist(),
                "nominal_tool_target_m": desired.tolist(), "actual_tool_xyz_m": actual.tolist(),
                "nominal_minus_actual_m": (desired - actual).tolist(), "tracking_error_m": error,
                "motion_returned_true": result is True, "low_pose": bool(desired[2] <= .10)}
            stats["tracking_examples"].append(row)
            stats["tracking_examples"].sort(key=lambda item: (item["motion_returned_true"], item["tracking_error_m"]), reverse=True)
            del stats["tracking_examples"][MAXIMUM_TRACKING_EXAMPLES:]
        return result

    def _wait_reach(self, target, timeout=MOVE_TIMEOUT, tol=MOVE_TOL):
        point = _finite(target, (3,), "resolved tool target")
        request = getattr(self, "_r6_grasp_request", None)
        grasp = bool(request is not None and abs(point[2] - request["resolved_z_m"]) < 1e-10)
        operation = str(getattr(self, "_r6_operation", ""))
        from manipulation_guard_r6 import validated_place_request, resolved_placement_target
        try:
            placement = validated_place_request(self)
            resolved = resolved_placement_target(self, point)
            if not np.array_equal(resolved, point):
                raise ValueError("Critical wait received the frozen height instead of its resolved reference")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_latch("invalid_placement_height_request", detail=str(exc))
            self._r2_check_execution_event()
            raise ExecutionInterrupted("Invalid placement-height wait") from exc
        place = bool(placement is not None and operation.startswith("place")
            and abs(point[2] - placement["resolved_z_m"]) < 1e-10
            and np.array_equal(point[:2], np.asarray(placement.get("resolved_tool_xy_m", placement["place_xy_m"]), float)))
        if not (grasp or place):
            return super()._wait_reach(target, timeout=timeout, tol=tol)
        # The real resolved request reaches this method, including the R6
        # grasp height and pose-dependent placement height. The frozen input
        # heights were already resolved by the guarded move_tool boundary.
        effective_tol = min(float(tol), CRITICAL_TRACKING_TOLERANCE_M)
        reached = super()._wait_reach(target, timeout=timeout, tol=effective_tol)
        actual = _finite(self.env.tool_pos(), (3,), "actual critical tool pose")
        try:
            arguments = self._r6_geometry_arguments()
            inspection = self._r6_geometry().inspect(q=np.asarray(self.env.qpos_arm(), dtype=float),
                gripper_qpos=np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx], dtype=float), **arguments)
        except (AttributeError, ValueError, TypeError, IndexError) as exc:
            inspection = {"passed": False, "reason": "critical_geometry_unavailable", "detail": str(exc)}
        error = float(np.linalg.norm(point - actual))
        passed = bool(reached is True and error < effective_tol and inspection.get("passed") is True)
        row = {"time_s": float(self.env.data.time), "stage": "grasp" if grasp else "place",
            "nominal_target_m": point.tolist(), "actual_tool_xyz_m": actual.tolist(),
            "tracking_error_m": error, "tracking_tolerance_m": effective_tol,
            "geometry_passed": inspection.get("passed") is True,
            "geometry_reason": inspection.get("reason"), "floor_gap_m": inspection.get("floor_gap_m"),
            "minimum_slack_m": inspection.get("minimum_slack_m"),
            "closest_pair": inspection.get("closest_pair"), "passed": passed}
        self._arm_tracking["critical_pose_checks"] += 1
        self._arm_tracking["critical_pose_passes"] += int(passed)
        examples = self._arm_tracking["critical_pose_examples"]
        examples.append(row)
        del examples[MAXIMUM_TRACKING_EXAMPLES:]
        if not passed:
            # False alone would let frozen coarse descent continue toward
            # closing. Reuse the known whole-action interruption mechanism.
            self._r6_latch("critical_arm_tracking_or_geometry_failed", critical_pose=row)
            self._r2_check_execution_event()
        return reached

    def arm_tracking_summary(self):
        try:
            unchanged = self._arm_metadata is not None and actuator_metadata(self.env) == self._arm_metadata
        except (AttributeError, ValueError, TypeError, IndexError):
            unchanged = False
        force_unchanged = bool(self._arm_metadata is not None and np.array_equal(
            np.asarray(self.env.model.actuator_forcerange)[self._arm_metadata["actuator_ids"]],
            np.asarray(self._arm_metadata["force_range"])))
        return {"policy": "bounded_bias_feedforward_in_unchanged_unit_gear_position_servos",
            "bias_source": "existing_MuJoCo_qfrc_bias_of_robot_arm_dofs",
            "bias_includes_coriolis_centrifugal_and_gravity": True,
            "held_object_gravity_not_implicitly_added_to_robot_bias": True,
            "actuator_equation": "p=kp*(ctrl-gear*q)-kv*gear*qdot; tau=gear*p",
            "control_equation": "ctrl=gear*q_des+bias/(kp*gear); verified gear=1 only",
            "model_parameters_changed": not unchanged, "force_caps_changed": not force_unchanged,
            "model_parameter_writes_used": False,
            "grasp_target_and_old_safety_criteria_changed": False,
            "state_or_external_force_write_used": False,
            "maximum_requested_bias_offset_rad": MAXIMUM_BIAS_OFFSET_RAD,
            "critical_tracking_tolerance_m": CRITICAL_TRACKING_TOLERANCE_M,
            "actuator_configuration_passed": self._arm_metadata is not None,
            "actuator_metadata_sha256": self._arm_metadata_hash,
            "actuator_metadata": deepcopy(self._arm_metadata),
            "actuator_metadata_unchanged": unchanged,
            "terminal_abort_latched": getattr(self.env, "arm_tracking_abort_request", None) is not None,
            **deepcopy(self._arm_tracking)}
