"""R4 development: recover the current grasp's nominal Cartesian request.

The frozen R3 implementation remains untouched. The copied reveal body keeps
its original gates; only the validated nominal return point replaces the
measured (possibly tracking-biased) point. This is a development hypothesis,
not a claim that the observed R3 failure has already been causally explained.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Real
from types import SimpleNamespace

import numpy as np

from config import AUTO_DROP_OFFSETS, BLOCK_HALF, GRASP_CLEARANCE, GRIPPER_MAX_TRAVEL
from control import APPROACH_HEIGHT, GRASP_MOVE_TOL
from observation_ub4_9_r3 import _observation_contract_problem


def _finite_vector(value, size):
    try:
        array = np.asarray(value)
        if array.shape != (size,) or array.dtype.kind not in "fiu":
            return None
        array = array.astype(float)
        return array.copy() if np.all(np.isfinite(array)) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _json_diagnostic(value):
    if isinstance(value, dict):
        return {str(key): _json_diagnostic(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_diagnostic(value.tolist())
    if isinstance(value, (set, frozenset)):
        return [_json_diagnostic(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [_json_diagnostic(item) for item in value]
    if isinstance(value, np.generic):
        return _json_diagnostic(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _finite_clock(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


class R4NominalRecoveryMixin:
    """Mix before R3Controller, retaining its physical-step safety guards."""

    def _r4_record(self, event, **details):
        if not hasattr(self, "_r4_events"):
            self._r4_events = []
        self._r4_events.append(_json_diagnostic({"event": event,
            "time_s": float(self.env.data.time), **details}))

    def _r4_pose_snapshot(self, color):
        """Diagnostics only. No returned reference value controls an action.

        The measured tool and joint positions are proprioceptive state. Any
        object-relative pose/contact values from MuJoCo are explicitly kept
        in an independent evaluation-only subrecord and are never used to
        choose the nominal request or authorize recovery.
        """
        snapshot = {"tool_xyz_measured_m": np.asarray(self.env.tool_pos(), float).tolist()}
        getters = {
            "arm_joints_measured_rad": lambda: self.env.qpos_arm(),
            "arm_joint_control_targets_rad": lambda: self.env.data.ctrl[self.env.ctrl_arm],
            "gripper_joints_measured_m": lambda: self.env.data.qpos[self.env.gripper_qpos_idx],
            "gripper_command_m": lambda: self.env.data.ctrl[self.env.ctrl_grip],
        }
        unavailable = []
        for name, getter in getters.items():
            try:
                snapshot[name] = np.asarray(getter(), float).tolist()
            except (AttributeError, IndexError, TypeError, ValueError):
                unavailable.append(name)
        try:
            state = self.env.grasp_state(color)
            snapshot["reference_evaluation_only"] = {
                "source": "MuJoCo_grasp_state_not_RGB_control",
                "used_to_choose_or_authorize_recovery": False,
                **{name: state.get(name) for name in (
                    "relative_pos", "relative_quat", "contacts", "touch", "floor_contact")},
            }
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            unavailable.append("reference_evaluation_only")
        if unavailable:
            snapshot["unavailable_diagnostics"] = unavailable
        return _json_diagnostic(snapshot)

    def nominal_recovery_summary(self):
        events = deepcopy(getattr(self, "_r4_events", []))
        return {"policy": "restore_current_pick_successful_nominal_grasp_request",
            "nominal_target_source": "commanded_Cartesian_request_not_object_truth",
            "camera_configuration_changed": False,
            "physical_and_observation_safety_thresholds_changed": False,
            "pick_session_and_request_identity_required": True,
            "internal_reveal_commands_cannot_replace_frozen_reference": True,
            "maximum_nominal_reference_age_s": 20.0,
            "maximum_pre_recovery_tracking_error_m": GRASP_MOVE_TOL,
            "object_relative_telemetry_is_evaluation_only": True,
            "reference_accepted_count": sum(e["event"] == "nominal_reference_accepted" for e in events),
            "reference_rejected_count": sum(e["event"] == "nominal_reference_rejected" for e in events),
            "nominal_resume_count": sum(e["event"] == "nominal_recovery_completed" and
                                        e.get("resumed") for e in events),
            "events": events}

    def pick(self, target_xy, target_color, block_top_z, lift_z=None):
        xy = _finite_vector(target_xy, 2)
        try:
            top = float(block_top_z)
        except (TypeError, ValueError, OverflowError):
            top = float("nan")
        started = self.env.data.time
        if (not isinstance(target_color, str) or target_color not in AUTO_DROP_OFFSETS or
                xy is None or not math.isfinite(top) or
                not _finite_clock(started) or started < 0. or
                getattr(self, "_r4_pick_context", None) is not None):
            self._r4_record("nominal_context_rejected", color=target_color,
                reason="unknown_target_invalid_geometry_or_nested_pick")
            return False, ["[observation] 无有效当前抓取目标上下文，拒绝执行"]
        session = int(getattr(self, "_r4_session_counter", 0)) + 1
        self._r4_session_counter = session
        self._r4_pick_context = {"session_id": session, "color": target_color,
            "target_xy_m": xy.tolist(), "nominal_grasp_z_m": top - BLOCK_HALF + GRASP_CLEARANCE,
            "authorized_target_xy_m": xy.tolist(),
            "authorized_RGB_control_observation": None,
            "started_time_s": float(started), "last_attempt": None, "last_success": None}
        self._r4_record("pick_nominal_context_started", **deepcopy(self._r4_pick_context))
        try:
            return super().pick(target_xy, target_color, block_top_z, lift_z=lift_z)
        finally:
            self._r4_record("pick_nominal_context_closed", session_id=session, color=target_color)
            self._r4_pick_context = None

    def _r4_valid_RGB_authorization(self, reading, context, now):
        if not isinstance(reading, dict) or reading.get("purpose") != "near_grasp_realign":
            return False
        if _observation_contract_problem(SimpleNamespace(**reading), context["color"], now,
                allow_cached=True) is not None:
            return False
        requested, measured, timestamp = (reading.get("request_timestamp_s"),
            reading.get("measurement_timestamp_s"), reading["timestamp_s"])
        if (not _finite_clock(requested) or not _finite_clock(measured) or
                not context["started_time_s"] <= requested <= now or measured != timestamp or
                not 0. <= now - timestamp <= 20. or reading["confidence"] < .35):
            return False
        return reading["source"] != "fixed_rgb" or requested == timestamp

    def _r4_descent_authorization(self, nominal, context):
        """Bind a descent to this target, including the frozen RGB realignment.

        This consumes only an already-produced RGB control observation; it
        does not observe, move or query an object's simulated position.
        An arbitrary low arm request does not become an authorized grasp.
        """
        if nominal is None or abs(nominal[2] - context["nominal_grasp_z_m"]) > 1e-12:
            return None
        previous = np.asarray(context["authorized_target_xy_m"], float)
        if np.allclose(nominal[:2], previous, rtol=0., atol=1e-12):
            previous_reading = context.get("authorized_RGB_control_observation")
            if previous_reading is None:
                return {"source": "current_pick_authorized_target", "xy_m": previous.tolist()}
            if self._r4_valid_RGB_authorization(previous_reading, context, float(self.env.data.time)):
                return {"source": "current_pick_validated_RGB_realign", "xy_m": previous.tolist(),
                    "RGB_control_observation": deepcopy(previous_reading)}
            return None
        observer = getattr(self.env, "execution_observer", None)
        history = getattr(observer, "control_observations", [])
        if not history:
            return None
        reading = history[-1]
        now = float(self.env.data.time)
        if not self._r4_valid_RGB_authorization(reading, context, now):
            return None
        observed = np.asarray(reading["xy_m"], float)
        if (not np.allclose(nominal[:2], observed, rtol=0., atol=1e-12) or
                float(np.linalg.norm(observed - previous)) > .15):
            return None
        return {"source": "current_pick_validated_RGB_realign", "xy_m": observed.tolist(),
            "RGB_control_observation": deepcopy(reading)}

    def move_tool(self, target, *args, **kwargs):
        context = getattr(self, "_r4_pick_context", None)
        internal = int(getattr(self, "_r4_reveal_depth", 0)) > 0
        request_id = int(getattr(self, "_r4_request_counter", 0)) + 1
        self._r4_request_counter = request_id
        nominal = _finite_vector(target, 3)
        authorization = (self._r4_descent_authorization(nominal, context)
            if context is not None and not internal else None)
        result = False
        try:
            result = super().move_tool(target, *args, **kwargs)
            return result
        finally:
            # Record failed and exceptional attempts as well, so an older
            # successful high approach cannot impersonate the latest descent.
            if context is not None and not internal and context is getattr(self, "_r4_pick_context", None):
                stage = ("current_pick_grasp_descent" if authorization is not None
                    else "other_arm_request")
                record = {"session_id": context["session_id"], "request_id": request_id,
                    "color": context["color"], "stage": stage,
                    "request_xyz_m": None if nominal is None else nominal.tolist(),
                    "target_authorization": authorization,
                    "successful": result is True,
                    "completed_time_s": float(self.env.data.time)}
                context["last_attempt"] = record
                if result is True:
                    context["last_success"] = deepcopy(record)
                    if authorization is not None:
                        context["authorized_target_xy_m"] = list(authorization["xy_m"])
                        context["authorized_RGB_control_observation"] = deepcopy(
                            authorization.get("RGB_control_observation"))
                self._r4_record("Cartesian_request_completed", **record)

    def set_gripper(self, ratio, *args, **kwargs):
        context = getattr(self, "_r4_pick_context", None)
        if context is not None:
            self._r4_record("gripper_action_before", session_id=context["session_id"],
                color=context["color"], requested_ratio=ratio,
                snapshot=self._r4_pose_snapshot(context["color"]))
        try:
            return super().set_gripper(ratio, *args, **kwargs)
        finally:
            if context is not None:
                self._r4_record("gripper_action_after", session_id=context["session_id"],
                    color=context["color"], requested_ratio=ratio,
                    snapshot=self._r4_pose_snapshot(context["color"]))

    def _r4_nominal_reference(self, color):
        context = getattr(self, "_r4_pick_context", None)
        reason, reference = None, None
        if context is None or context.get("color") != color:
            reason = "no_matching_current_pick_session"
        else:
            attempt, success = context.get("last_attempt"), context.get("last_success")
            if (not attempt or not success or attempt.get("successful") is not True or
                    success.get("successful") is not True or attempt != success):
                reason = "latest_request_failed_or_has_no_successful_reference"
            elif (success.get("session_id") != context["session_id"] or success.get("color") != color or
                    success.get("stage") != "current_pick_grasp_descent"):
                reason = "nominal_reference_is_not_current_target_descent"
            else:
                point = _finite_vector(success.get("request_xyz_m"), 3)
                expected = np.asarray([*context["authorized_target_xy_m"], context["nominal_grasp_z_m"]])
                now, finished = self.env.data.time, success.get("completed_time_s")
                measured = _finite_vector(self.env.tool_pos(), 3)
                authorization = success.get("target_authorization")
                reading = authorization.get("RGB_control_observation") if isinstance(authorization, dict) else None
                authorized_xy = _finite_vector(authorization.get("xy_m"), 2) if isinstance(authorization, dict) else None
                if point is None or not np.allclose(point, expected, rtol=0., atol=1e-12):
                    reason = "nominal_reference_geometry_mismatch"
                elif not (_finite_clock(now) and _finite_clock(finished) and
                        _finite_clock(context["started_time_s"]) and
                        0. <= context["started_time_s"] <= finished <= now and 0. <= now-finished <= 20.):
                    reason = "nominal_reference_clock_invalid_or_stale"
                elif authorized_xy is None or not np.allclose(authorized_xy, point[:2], rtol=0., atol=1e-12):
                    reason = "nominal_target_authorization_missing_or_mismatched"
                elif reading is not None and not self._r4_valid_RGB_authorization(reading, context, now):
                    reason = "nominal_RGB_authorization_expired_or_invalid"
                elif measured is None or np.linalg.norm(measured-point) > GRASP_MOVE_TOL:
                    reason = "successful_descent_no_longer_within_original_grasp_tracking_tolerance"
                else:
                    reference = deepcopy(success)
                    reference["pre_recovery_measured_tool_xyz_m"] = measured.tolist()
                    reference["pre_recovery_nominal_minus_measured_m"] = (point-measured).tolist()
                    reference["age_at_recovery_entry_s"] = now-finished
        if reason is not None:
            self._r4_record("nominal_reference_rejected", color=color, reason=reason)
        return reference

    def _r3_reveal_observe_return(self, color, observer):
        reference = self._r4_nominal_reference(color)
        if reference is None:
            return None
        nominal = np.asarray(reference["request_xyz_m"], float)
        nominal.setflags(write=False)
        self._r4_record("nominal_reference_accepted", reference=reference,
            before=self._r4_pose_snapshot(color))
        depth = int(getattr(self, "_r4_reveal_depth", 0))
        self._r4_reveal_depth = depth + 1
        result = None
        try:
            result = self._r4_reveal_from_reference(color, observer, nominal)
            return result
        finally:
            self._r4_reveal_depth = depth
            after = self._r4_pose_snapshot(color)
            actual = _finite_vector(after.get("tool_xyz_measured_m"), 3)
            self._r4_record("nominal_recovery_completed", color=color,
                session_id=reference["session_id"], request_id=reference["request_id"],
                resumed=result is not None, return_request_xyz_m=nominal.tolist(),
                after=after, return_nominal_minus_measured_m=(
                    None if actual is None else (nominal-actual).tolist()))

    def _r4_reveal_from_reference(self, color, observer, nominal):
        # This body is AST-tested against frozen R3. Only its return point is
        # replaced; withdrawal, observation and all failure gates are retained.
        grip_command = float(np.max(np.atleast_1d(self.env.data.ctrl[self.env.ctrl_grip])))
        if grip_command > .25 * GRIPPER_MAX_TRAVEL or self.env.holding:
            self._r3_rgb_record("active_reobserve_refused_closed_gripper", color=color)
            return None
        current = np.asarray(self.env.tool_pos(), float)
        if not np.all(np.isfinite(current)):
            return None
        base = np.asarray(self.env.arm_base_world(), float)
        radial = current[:2] - base[:2]
        norm = float(np.linalg.norm(radial))
        if norm < 1e-6:
            return None
        direction = radial / norm
        tangent = np.asarray([-direction[1], direction[0]])
        raised = np.asarray([*current[:2], max(float(current[2]), APPROACH_HEIGHT)])
        radial_reveal = base[:2] + .28 * direction
        candidates = [radial_reveal, radial_reveal + .15 * tangent,
                      radial_reveal - .15 * tangent]
        self._r3_rgb_record("active_reobserve_started", color=color,
            original_tool_xyz_m=current.tolist(), camera="unchanged_fixed_RGB")
        for index, xy in enumerate(candidates, 1):
            destination = np.asarray([*xy, raised[2]])
            begin = np.asarray(self.env.tool_pos(), float)
            intermediate = np.asarray([*begin[:2], raised[2]])
            if not (self._r3_segment_clear(begin, intermediate, current[:2]) and
                    self._r3_segment_clear(intermediate, destination, current[:2])):
                self._r3_rgb_record("withdraw_candidate_rejected", color=color,
                    candidate=index, reason="IK_or_original_arm_sweep_gate")
                continue
            if not self.move_tool(intermediate, n_seg=6) or not self.move_tool(destination, n_seg=6):
                self._r3_rgb_record("withdraw_motion_failed", color=color, candidate=index)
                return None
            fresh = observer.observe_block(color, "active_reobserve_after_lateral_withdrawal")
            problem = _observation_contract_problem(fresh, color,
                float(self.env.data.time), require_valid=False)
            if problem is not None:
                self._r3_rgb_record("reobserve_contract_rejected", color=color, reason=problem)
                return None
            self._r3_rgb_record("withdraw_view_sample", color=color, candidate=index,
                valid=fresh.valid, xy_m=fresh.xy_m, measurement_timestamp_s=fresh.timestamp_s)
            if not fresh.valid or fresh.xy_m is None:
                continue
            shift = float(np.linalg.norm(np.asarray(fresh.xy_m) - current[:2]))
            if shift > .15:
                self._r3_rgb_record("target_movement_requires_replan", color=color,
                    shift_m=shift, unchanged_maximum_realign_m=.15)
                return None
            actual = np.asarray(self.env.tool_pos(), float)
            above = np.asarray([*nominal[:2], max(float(actual[2]), float(nominal[2]))])
            if not (self._r3_segment_clear(actual, above, fresh.xy_m) and
                    self._r3_segment_clear(above, nominal, fresh.xy_m)):
                self._r3_rgb_record("return_path_rejected", color=color,
                    reason="IK_or_original_arm_sweep_gate")
                return None
            if not self.move_tool(above, n_seg=6) or not self.move_tool(nominal, n_seg=6):
                self._r3_rgb_record("return_motion_failed", color=color)
                return None
            cached = observer.reuse_observation(fresh, "active_reobserve_resume_check")
            if _observation_contract_problem(cached, color, float(self.env.data.time),
                    allow_cached=True) is not None:
                self._r3_rgb_record("return_observation_expired", color=color,
                    original_measurement_timestamp_s=fresh.timestamp_s)
                return None
            self._r3_rgb_record("active_reobserve_resumed", color=color,
                original_measurement_timestamp_s=fresh.timestamp_s,
                age_after_return_s=float(self.env.data.time) - fresh.timestamp_s,
                fresh_target_shift_m=shift)
            return fresh
        self._r3_rgb_record("no_clear_reobservation_view", color=color)
        return None
