"""R6 manipulation protection; all frozen releases remain untouched.

Object coordinates used for geometric decisions come from the observation
map. MuJoCo contacts are explicitly simulated contact-sensor feedback. No
position, velocity, contact parameter or old scientific safety gate is reset.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

import mujoco
import numpy as np

from config import BLOCK_HALF, GRASP_CLEARANCE, GRIPPER_MAX_TRAVEL, LIFT_Z
from control import (GRASP_MOVE_TOL, PROBE_LIFT_M, PROBE_HOLD_S, PROBE_MIN_BLOCK_RISE_M,
    GRASP_RATIO, TOUCH_THRESHOLD_N, MOVE_TIMEOUT, MIN_MOVE_DURATION)
from execution_safety_ub4_9_r2 import ExecutionInterrupted
from nav_v6 import LOAD_LIMIT


FLOOR_WARNING_M = .002
CONTACT_FORCE_TRIGGER_N = .1
LOW_LOAD_DURATION_S = .010
MAX_RETRACTION_S = 4.
MAX_RETRACTIONS_PER_EVENT = 1
MAX_PROVISIONAL_RESET_S = 4.
PROVISIONAL_LOW_CENTER_M = .042
PROVISIONAL_RELATIVE_DRIFT_M = .002
# Reference identity only, based on analytic IK/private-FK residuals. This is
# separate from every physical clearance and the 1.5mm actual tracking gate.
FK_REFERENCE_NUMERICAL_TOLERANCE_M = 1e-6
POSTCLOSE_SETTLE_POLICY = "same_authorized_target_floor_partial_pad_once_before_original_probe_v1"
POSTCLOSE_SETTLE_TOLERANCE_M = .0005
POSTCLOSE_SETTLE_MAXIMUM_ERROR_M = .003
POSTCLOSE_SETTLE_MAXIMUM_CONTROL_QUERIES = 2
POSTCLOSE_SETTLE_MAXIMUM_MOVES = 1


def _postclose_signature(value):
    def array(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError("Unknown object in post-close scope identity")
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        allow_nan=False, default=array).encode()).hexdigest()


class R6ManipulationBlocked(RuntimeError):
    """A known manipulation failure requires task replanning or safe stop."""


def _finite_vector(value, size):
    try:
        array = np.asarray(value, dtype=float)
        return array.copy() if array.shape == (size,) and np.all(np.isfinite(array)) else None
    except (TypeError, ValueError, OverflowError):
        return None


def validated_place_request(controller, *, place_xy=None):
    """Consume only the current placement's explicit, FK-verified height.

    A lingering token has no meaning outside placement. During placement a
    missing/invalid token is an error, never permission to silently use 52mm.
    This validates a computed reference; it does not authorize releasing.
    """
    if not str(getattr(controller, "_r6_operation", "")).startswith("place"):
        return None
    request = getattr(controller, "_r6_place_request", None)
    if not isinstance(request, dict):
        raise ValueError("Active placement lacks its verified release-height request")
    geometry = request.get("release_geometry")
    if (not isinstance(geometry, dict) or geometry.get("passed") is not True
            or request.get("color") != getattr(controller, "_r6_target_color", None)
            or geometry.get("color") != request.get("color")):
        raise ValueError("Release-height identity or geometry verification is invalid")
    xy = _finite_vector(request.get("place_xy_m"), 2)
    if xy is None or (place_xy is not None and not np.array_equal(xy, _finite_vector(place_xy, 2))):
        raise ValueError("Release-height request belongs to another drop point")
    def number(mapping, name):
        value = mapping.get(name)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Boolean release-height field: " + name)
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Nonfinite release-height field: " + name)
        return result
    from config import PLACE_DISC_TOP, PLACE_RELEASE_CLEARANCE
    from manipulation_geometry_r6 import PLACE_TOOL_Z
    original, resolved = number(request, "original_z_m"), number(request, "resolved_z_m")
    created = number(request, "created_time_s")
    checks = geometry.get("verification_checks")
    if (abs(original - PLACE_TOOL_Z) > 1e-12
            or created < 0. or created > float(controller.env.data.time) + 1e-12
            or not isinstance(checks, dict) or not checks or any(value is not True for value in checks.values())
            or resolved < max(original, number(geometry, "tool_z_m"), number(geometry, "required_tool_z_m")) - 1e-12
            or abs(number(request, "selected_goal_tool_z_m") - resolved) > 1e-12
            or abs(number(geometry, "verified_tool_z_m") - resolved) > FK_REFERENCE_NUMERICAL_TOLERANCE_M
            or number(geometry, "support_z_m") < PLACE_DISC_TOP - 1e-12
            or number(geometry, "original_release_clearance_m") < PLACE_RELEASE_CLEARANCE - 1e-12
            or number(geometry, "payload_model_padding_m") < .002 - 1e-12
            or number(geometry, "required_payload_bottom_z_m") < (
                number(geometry, "support_z_m") + number(geometry, "original_release_clearance_m")
                + number(geometry, "payload_model_padding_m")) - 1e-12
            or number(geometry, "predicted_payload_bottom_z_m") < number(geometry, "required_payload_bottom_z_m") - 1e-12
            or abs(number(request, "goal_FK_payload_bottom_z_m") - number(geometry, "predicted_payload_bottom_z_m")) > 1e-10):
        raise ValueError("Release-height request fails its unchanged clearance or FK identity checks")
    center_fields = {"payload_xy_compensation_active", "object_target_xy_m", "resolved_tool_xy_m", "release_center_geometry"}
    if center_fields & set(request):
        center = request.get("release_center_geometry")
        tool_xy = _finite_vector(request.get("resolved_tool_xy_m"), 2)
        object_xy = _finite_vector(request.get("object_target_xy_m"), 2)
        fk_tool = _finite_vector(request.get("goal_FK_tool_position_m"), 3)
        predicted = _finite_vector(request.get("goal_FK_payload_center_xy_m"), 2)
        if (request.get("payload_xy_compensation_active") is not True
                or not isinstance(center, dict) or center.get("passed") is not True
                or tool_xy is None or object_xy is None or fk_tool is None or predicted is None
                or not np.array_equal(object_xy, xy)
                or center.get("same_object_target_preserved") is not True
                or not np.array_equal(_finite_vector(center.get("object_target_xy_m"), 2), xy)
                or not isinstance(center.get("verification_checks"), dict)
                or not center["verification_checks"] or any(value is not True for value in center["verification_checks"].values())
                or abs(number(center, "reference_xy_tolerance_m") - FK_REFERENCE_NUMERICAL_TOLERANCE_M) > 1e-15
                or number(center, "object_center_reference_error_m") > FK_REFERENCE_NUMERICAL_TOLERANCE_M
                or np.linalg.norm(fk_tool[:2] - tool_xy) > FK_REFERENCE_NUMERICAL_TOLERANCE_M
                or np.linalg.norm(predicted - xy) > FK_REFERENCE_NUMERICAL_TOLERANCE_M
                or not np.array_equal(_finite_vector(center.get("verified_tool_position_m"), 3), fk_tool)
                or not np.array_equal(_finite_vector(center.get("predicted_payload_center_xy_m"), 2), predicted)
                or center.get("release_geometry") != geometry):
            raise ValueError("Release-center tool XY lacks its same-object target and private-FK proof")
    return request


def resolved_placement_target(controller, target):
    point = _finite_vector(target, 3)
    if point is None:
        raise ValueError("Invalid placement motion target")
    request = validated_place_request(controller)
    if request is None:
        return point
    original_xy = np.asarray(request["place_xy_m"], float)
    if request.get("payload_xy_compensation_active") is True:
        tool_xy = np.asarray(request["resolved_tool_xy_m"], float)
        carry = getattr(controller.env, "_carry", None)
        held = isinstance(carry, (tuple, list)) and bool(carry) and carry[0] == request["color"]
        scope = getattr(controller, "_r6_release_motion_scope", None)
        if isinstance(scope, dict) and scope.get("valid") is True:
            # Native place can retain its legacy holding=True after carry_off.
            # Only the admitted same-release scope owns this one withdrawal;
            # the flag itself proves neither registration nor a held payload.
            if (scope.get("request") is not request
                    or scope.get("mode") != "same_native_post_release_vertical_robot_column"
                    or scope.get("same_release_open_unregistered_transport_boundary_verified") is not True
                    or carry is not None or type(scope.get("native_holding_flag_at_entry")) is not bool
                    or getattr(controller.env, "holding", None) is not scope["native_holding_flag_at_entry"]
                    or scope.get("mission_context") is not getattr(controller.env, "r6_task_context", None)
                    or scope.get("mission_context") is not getattr(controller, "_r6_place_request_mission_context", None)):
                raise ValueError("Admitted native post-release withdrawal scope changed its release state or identity")
            if (abs(float(point[2]) - scope["target_z_m"]) < 1e-10
                    and (np.array_equal(point[:2], original_xy)
                         or np.array_equal(point[:2], np.asarray(scope["column_xy_m"], float)))):
                point[:2] = scope["column_xy_m"]
                return point
        matches = np.array_equal(point[:2], original_xy) or np.array_equal(point[:2], tool_xy)
        if held:
            if getattr(controller.env, "holding", None) is not True:
                raise ValueError("Compensated placement lost its current registered holding state")
            if matches:
                point[:2] = tool_xy
                if abs(point[2] - request["original_z_m"]) < 1e-10 or abs(point[2] - request["resolved_z_m"]) < 1e-10:
                    point[2] = request["resolved_z_m"]
        elif matches and point[2] < LIFT_Z - .02:
            raise ValueError("Released payload cannot reuse the registered descent reference")
        return point
    # Preserved height-only numerical-helper interface; production R6 resolves
    # the explicit center fields above before every placement.
    if abs(point[2] - request["original_z_m"]) < 1e-10 or abs(point[2] - request["resolved_z_m"]) < 1e-10:
        validated_place_request(controller, place_xy=point[:2])
        point[2] = request["resolved_z_m"]
    return point


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def contact_is_forbidden(*, robot1, robot2, floor1, floor2, wheel1, wheel2,
                         block1, block2, gripper1, gripper2, target_color):
    """Allow wheel-floor and intended target-pad contact, not external jacks."""
    if floor1 or floor2:
        return bool((robot1 and not wheel1) or (robot2 and not wheel2))
    if block1 is not None and block2 is not None:
        return target_color in (block1, block2)
    if robot1 and block2 is not None:
        return not (gripper1 and block2 == target_color)
    if robot2 and block1 is not None:
        return not (gripper2 and block1 == target_color)
    # Only contact pairs actually emitted by the model reach this branch;
    # MuJoCo's configured exclusions/adjacent-body filtering stay in force.
    return bool(robot1 or robot2)


def gripper_sweep_target(env, ratio):
    """Map actuator tendon length onto both physical slide coordinates."""
    model = env.model
    joints = list(map(int, env.gripper_ids))
    tendon = int(model.actuator_trnid[int(env.ctrl_grip), 0])
    begin, count = int(model.tendon_adr[tendon]), int(model.tendon_num[tendon])
    coefficients = {int(model.wrap_objid[index]): float(model.wrap_prm[index])
                    for index in range(begin, begin + count)}
    if set(coefficients) != set(joints) or any(coefficients[joint] <= 0. for joint in joints):
        raise ValueError("Unknown gripper tendon coupling")
    bounds = np.asarray(model.jnt_range[joints], dtype=float)
    if bounds.shape != (2, 2) or not np.allclose(bounds[:, 0], 0., rtol=0., atol=1e-12):
        raise ValueError("Unknown gripper physical stroke")
    maximum_tendon = sum(coefficients[joint] * bounds[index, 1] for index, joint in enumerate(joints))
    if not math.isclose(maximum_tendon, GRIPPER_MAX_TRAVEL, rel_tol=0., abs_tol=1e-9):
        raise ValueError("Actuator tendon stroke and slide ranges disagree")
    return bounds[:, 1] * float(np.clip(ratio, 0., 1.))


def registered_release_forecast(env, color):
    """Predict release from the latest existing relative-state measurement."""
    from payload_geometry_state_r6 import latest_payload_geometry
    carry = getattr(env, "_carry", None)
    if carry is None or carry[0] != color:
        raise ValueError("Release forecast requires the same current payload")
    pose = latest_payload_geometry(env)
    offset = _finite_vector(pose.get("offset_tool_m"), 3)
    relative_rotation = np.asarray(pose["rotation_tool"], dtype=float).reshape(3, 3)
    tool = _finite_vector(env.tool_pos(), 3)
    if offset is None or tool is None or not np.all(np.isfinite(relative_rotation)):
        raise ValueError("Release forecast has invalid current relative pose")
    rotation = np.asarray(env.data.site_xmat[env.grip_site_id], dtype=float).reshape(3, 3)
    if not np.all(np.isfinite(rotation)):
        raise ValueError("Release forecast has invalid robot tool pose")
    center = tool + rotation @ offset
    return {"color": color, "xy_m": center[:2].tolist(), "center_z_m": float(center[2]),
        "rotation_world": (rotation @ relative_rotation).tolist(),
        "source": "registered_release_forecast", "timestamp_s": float(env.data.time),
        "held_pose_source": pose["source"],
        "held_pose_measurement_timestamp_s": pose["measurement_timestamp_s"],
        "held_pose_age_s_at_forecast": pose["age_s"],
        "carry_generation": pose["carry_generation"],
        "full_state_sensor_estimated": False,
        "is_prediction": True, "uncertainty_m": pose["uncertainty_m"],
        "uncertainty_kind": pose["uncertainty_kind"],
        "future_release_motion_not_guaranteed": True}


def sample_manipulation_state(env, target_color):
    """Read contact feedback into private buffers without updating summaries."""
    names = getattr(env, "_r6_geom_names", None)
    if names is None:
        names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, index) or f"geom_{index}"
                 for index in range(env.model.ngeom)]
        env._r6_geom_names = names
    robot_bodies = set(map(int, env.robot_body_ids))
    block_bodies = {int(body): color for color, body in env.block_ids.items()}
    wheel_geoms = set(map(int, env.wheel_geom_ids))
    floor_id = int(env.floor_geom_id)
    contacts = {}
    for index in range(int(env.data.ncon)):
        item = env.data.contact[index]
        first, second = int(item.geom1), int(item.geom2)
        body1, body2 = int(env.model.geom_bodyid[first]), int(env.model.geom_bodyid[second])
        name1, name2 = names[first], names[second]
        forbidden = contact_is_forbidden(robot1=body1 in robot_bodies, robot2=body2 in robot_bodies,
            floor1=first == floor_id, floor2=second == floor_id,
            wheel1=first in wheel_geoms, wheel2=second in wheel_geoms,
            block1=block_bodies.get(body1), block2=block_bodies.get(body2),
            gripper1="finger" in name1 or "pad" in name1,
            gripper2="finger" in name2 or "pad" in name2, target_color=target_color)
        if not forbidden:
            continue
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(env.model, env.data, index, force)
        normal = max(0., float(force[0]))
        if normal <= CONTACT_FORCE_TRIGGER_N:
            continue
        key = "|".join(sorted((name1, name2)))
        row = contacts.setdefault(key, {"pair": sorted((name1, name2)),
            "normal_force_N": 0., "minimum_distance_m": float(item.dist)})
        row["normal_force_N"] += normal
        row["minimum_distance_m"] = min(row["minimum_distance_m"], float(item.dist))
    floor_gaps = {}
    for index, name in enumerate(names):
        if not any(part in name for part in ("finger", "palm", "wrist")):
            continue
        if not (int(env.model.geom_contype[index]) or int(env.model.geom_conaffinity[index])):
            continue
        axes = np.asarray(env.model.geom_size[index], dtype=float)
        rotation = np.asarray(env.data.geom_xmat[index], dtype=float).reshape(3, 3)
        kind = int(env.model.geom_type[index])
        if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            half_height = float(np.abs(rotation[2]) @ axes)
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            half_height = float(axes[0])
        elif kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            half_height = float(np.linalg.norm(rotation[2] * axes))
        elif kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            half_height = float(axes[0] + abs(rotation[2, 2]) * axes[1])
        else:
            continue
        floor_gaps[name] = float(env.data.geom_xpos[index, 2]) - half_height
    loads, counts, _, _ = env.wheel_contact_state()
    mass = float(sum(env.model.body_mass[index] for index in env.robot_body_ids))
    carry = getattr(env, "_carry", None)
    if carry is not None:
        mass += float(env.model.body_mass[env.block_ids[carry[0]]])
    weight = mass * float(np.linalg.norm(env.model.opt.gravity))
    return {"time_s": float(env.data.time), "contacts": contacts,
        "floor_gaps_m": floor_gaps, "minimum_floor_gap_m": min(floor_gaps.values(), default=float("inf")),
        "wheel_contacts": {str(k): int(v) for k, v in counts.items()},
        "minimum_wheel_load_fraction": min(float(value) for value in loads.values()) / max(weight, 1e-9)}


class R6ManipulationEnvMixin:
    """Observe physical steps of an active guarded manipulation only."""

    def _reset_dynamics_summary(self):
        result = super()._reset_dynamics_summary()
        self.r6_manipulation_abort_request = None
        self.r6_navigation_blocked = False
        self.r6_replan_request = None
        self.r6_manipulation_events = []
        self._r6_last_sample_time = None
        self._r6_low_load_started = None
        self.r6_precarry_grasp_feedback = None
        self._r6_precarry_request_token = None
        self.r6_precarry_feedback_history = []
        self.r6_precarry_feedback_original_count = 0
        self.r6_precarry_feedback_extra_count = 0
        self.r6_failed_probe_reset_scope = None
        self.r6_failed_probe_reset_success = None
        self._r6_failed_probe_reset_success_request = None
        self.r6_precarry_close_snapshot = None
        self.r6_original_probe_evidence = None
        self._r6_original_probe_request_token = None
        return result

    def grasp_state(self, color):
        state = super().grasp_state(color)
        controller = getattr(self, "execution_safety_controller", None)
        if (controller is not None and getattr(controller, "_r6_operation", None) == "pick"
                and getattr(controller, "_r6_target_color", None) == color and getattr(self, "_carry", None) is None):
            # Reuse this exact existing measurement; do not query object
            # position again and do not put its world XY into the control map.
            extra = int(getattr(controller, "_r6_extra_grasp_query_depth", 0)) > 0
            phase = ("provisional_reset" if getattr(controller, "_r6_provisional_context", None) is not None
                else getattr(controller, "_r6_feedback_stage", None) or
                ("probe" if float(state["grip_pos"][2]) >= float((getattr(controller, "_r6_grasp_request", None) or {}).get("resolved_z_m", .044)) + .018
                else "closure" if float(self.data.ctrl[self.ctrl_grip]) > 0. else "open_approach"))
            settle = getattr(controller, "_r6_postclose_settle_scope", None)
            kind = (getattr(controller, "_r6_extra_grasp_query_kind", None) or "extra_provisional_reset") if extra else "reused_existing_grasp_state"
            if isinstance(settle, dict) and phase == "postclose_settle":
                if extra:
                    category = "control_queries_observed"
                elif int(getattr(controller, "_r6_r4_snapshot_depth", 0)) > 0:
                    category, kind = "existing_R4_diagnostic_queries", "existing_R4_diagnostic_during_postclose_settle"
                else:
                    category, kind = "other_existing_native_queries", "existing_native_during_postclose_settle"
                settle[category] += 1
            self.r6_precarry_grasp_feedback = _plain({"color": color, "timestamp_s": float(self.data.time),
                "relative_pos": state["relative_pos"], "relative_quat": state["relative_quat"],
                "contacts": sorted(state["contacts"]), "touch": state["touch"],
                "floor_contact": bool(state["floor_contact"]), "grip_z_m": float(state["grip_pos"][2]),
                "block_z_m": float(state["block_pos"][2]),
                "source": "simulation_existing_grasp_state_feedback", "additional_object_queries": int(extra),
                "measurement_kind": kind,
                "phase": phase})
            self._r6_precarry_request_token = getattr(controller, "_r6_grasp_request", None)
            if phase == "closed_before_probe" and not extra:
                self.r6_precarry_close_snapshot = deepcopy(self.r6_precarry_grasp_feedback)
            samples = int(getattr(controller, "_r6_probe_samples", 0))
            frozen_probe = getattr(self, "r6_original_probe_evidence", None)
            probe_frozen = bool(isinstance(frozen_probe, dict) and frozen_probe.get("complete_original_probe")
                and getattr(self, "_r6_original_probe_request_token", None) is getattr(controller, "_r6_grasp_request", None))
            if phase == "probe_hold" and not extra and not probe_frozen and samples > 0 and getattr(self, "r6_precarry_close_snapshot", None):
                close = self.r6_precarry_close_snapshot
                current = self.r6_precarry_grasp_feedback
                relative = np.asarray(current["relative_pos"], dtype=float)
                ratio = int(getattr(controller, "_r6_probe_bilateral_samples", 0)) / samples
                rise = current["block_z_m"] - close["block_z_m"]
                tool_rise = current["grip_z_m"] - close["grip_z_m"]
                drift = float(np.linalg.norm(relative - np.asarray(close["relative_pos"], dtype=float)))
                centered = bool(np.linalg.norm(relative[:2]) < .015 and abs(relative[2]) < .015)
                expected = max(1, int(round(PROBE_HOLD_S / float(self.model.opt.timestep))))
                self.r6_original_probe_evidence = {"color": color, "time_s": float(self.data.time),
                    "sample_count": samples, "expected_sample_count": expected,
                    "complete_original_probe": samples >= expected,
                    "bilateral_samples": int(getattr(controller, "_r6_probe_bilateral_samples", 0)),
                    "bilateral_ratio": ratio, "block_rise_m": rise, "tool_rise_m": tool_rise,
                    "relative_drift_m": drift, "relative_pos_m": relative.tolist(),
                    "centered": centered, "floor_contact": current["floor_contact"],
                    "all_original_conditions_passed": bool(samples >= expected and tool_rise >= .020
                        and rise >= PROBE_MIN_BLOCK_RISE_M and not current["floor_contact"]
                        and drift < .008 and centered and ratio >= .50),
                    "source": "same_parent_grasp_measurements_and_original_contact_flag_calls",
                    "changes_probe_acceptance": False}
                self._r6_original_probe_request_token = getattr(controller, "_r6_grasp_request", None)
            name = "r6_precarry_feedback_extra_count" if extra else "r6_precarry_feedback_original_count"
            setattr(self, name, int(getattr(self, name, 0)) + 1)
            history = getattr(self, "r6_precarry_feedback_history", [])
            row = deepcopy(self.r6_precarry_grasp_feedback)
            if history and history[-1]["phase"] == phase and row["timestamp_s"] - history[-1]["timestamp_s"] < .020:
                history[-1] = row
            else:
                history.append(row)
            del history[:-96]
            self.r6_precarry_feedback_history = history
        return state

    def _update_contact_diagnostics(self):
        result = super()._update_contact_diagnostics()
        controller = getattr(self, "execution_safety_controller", None)
        if controller is not None and getattr(controller, "_r2_operation_depth", 0) > 0:
            controller._r6_after_physical_step()
        return result

    def carry_off(self):
        controller = getattr(self, "execution_safety_controller", None)
        carry_before = getattr(self, "_carry", None)
        guarded_place = bool(controller is not None and getattr(controller, "_r2_operation_depth", 0) > 0
                             and getattr(controller, "_r6_operation", None) == "place")
        if controller is not None and getattr(controller, "_r2_operation_depth", 0) > 0:
            controller._r2_check_execution_event()
            if getattr(controller, "_r6_operation", None) == "place":
                # The frozen place releases its transport registration before
                # opening. Certify the real opening before either change.
                controller._r6_verify_actual_release_height()
                departure_check = getattr(controller, "_r6_check_departure_before_release", None)
                if not callable(departure_check):
                    raise ExecutionInterrupted("R6 registered release lacks the navigation-clearance preflight")
                departure_check()
                controller._r6_check_gripper_preflight(0.)
                color = getattr(controller, "_r6_target_color", None)
                if getattr(self, "r6_active_manipulation_color", None) != color:
                    raise ExecutionInterrupted("Release forecast lacks the current placement context")
                self.r6_release_forecast = registered_release_forecast(self, color)
        result = super().carry_off()
        if guarded_place:
            applied = getattr(controller, "_r6_record_applied_release", None)
            if not callable(applied):
                raise ExecutionInterrupted("R6 registered release lacks applied-release provenance")
            applied(carry_before)
        return result


class R6ManipulationControllerMixin:
    """Extend the inherited physical-step abort chain, not its release gates."""

    def __init__(self, env, *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self._r6_target_color = None
        self._r6_operation = None
        self._r6_retraction_token = None
        self._r6_retraction_attempts = set()
        self._r6_grasp_request = None
        self._r6_place_request = None
        self._r6_provisional_context = None
        self._r6_provisional_retreat_pending = None
        self._r6_extra_grasp_query_depth = 0
        self._r6_extra_grasp_query_kind = None
        self._r6_postclose_settle_scope = None
        self._r6_postclose_consumed_request = None
        self._r6_r4_snapshot_depth = 0
        self._r6_provisional_reset_serial = 0
        self._r6_provisional_query_attempts = 0
        self._r6_feedback_stage = None
        self._r6_probe_samples = 0
        self._r6_probe_bilateral_samples = 0

    def _finger_contact_flags(self, state):
        result = super()._finger_contact_flags(state)
        if (self._r6_operation == "pick" and self._r6_feedback_stage == "probe_hold"
                and self._r6_provisional_context is None and getattr(self.env, "_carry", None) is None):
            self._r6_probe_samples += 1
            self._r6_probe_bilateral_samples += int(bool(result[0] and result[1]))
        return result

    def _r6_record(self, event, **details):
        if not hasattr(self.env, "r6_manipulation_events"):
            self.env.r6_manipulation_events = []
        self.env.r6_manipulation_events.append(_plain({"event": event,
            "time_s": float(self.env.data.time), "target_color": self._r6_target_color, **details}))

    def _r6_sample(self):
        carry = getattr(self.env, "_carry", None)
        target = self._r6_target_color or (None if carry is None else carry[0])
        return sample_manipulation_state(self.env, target)

    def _r6_latch(self, reason, sample=None, **details):
        old = getattr(self.env, "r6_manipulation_abort_request", None)
        if old is None:
            old = {"reason": reason, "target_color": self._r6_target_color,
                "interrupted_operation": self._r6_operation or getattr(self, "_r2_operation", None),
                "time_s": float(self.env.data.time), "sample": _plain(sample),
                "provisional_unregistered_payload": self._r6_provisional_context is not None,
                **_plain(details)}
            if getattr(self, "_r6_postclose_settle_scope", None) is not None and getattr(self.env, "_carry", None) is None:
                old["unverified_closed_postclose_settle"] = True
            self.env.r6_manipulation_abort_request = old
            self.env.r6_navigation_blocked = True
            self._r6_record("manipulation_guard_latched", request=old)
        return old

    def _r6_after_physical_step(self):
        # Numerical/state/payload priority remains authoritative; do not query
        # geometric caches after a terminal numerical state.
        if super()._r2_abort_reason() is not None:
            return
        now = float(self.env.data.time)
        if getattr(self.env, "_r6_last_sample_time", None) == now:
            return
        self.env._r6_last_sample_time = now
        sample = self._r6_sample()
        self._r6_latest_sample = sample
        if self._r6_provisional_context is not None:
            self._r6_observe_provisional_reset()
        if self._r6_retraction_token is not None:
            return
        if sample["contacts"]:
            self._r6_latch("unexpected_manipulator_contact", sample)
        elif sample["minimum_floor_gap_m"] < FLOOR_WARNING_M:
            self._r6_latch("manipulator_floor_clearance_warning", sample)
        low = sample["minimum_wheel_load_fraction"] < LOAD_LIMIT
        started = getattr(self.env, "_r6_low_load_started", None)
        if not low:
            self.env._r6_low_load_started = None
        elif started is None:
            self.env._r6_low_load_started = now
        elif now - started + 1e-12 >= LOW_LOAD_DURATION_S:
            self._r6_latch("persistent_manipulation_wheel_unloading", sample,
                minimum_load_fraction_limit=LOAD_LIMIT, persistence_s=LOW_LOAD_DURATION_S)

    def _r6_retraction_violation(self, request):
        token = self._r6_retraction_token
        if token is None or token["request"] is not request:
            return "no_exact_retraction_authorization"
        if float(self.env.data.time) - token["started_time_s"] > MAX_RETRACTION_S:
            return "bounded_retraction_time_exhausted"
        if float(self.env.data.ctrl[self.env.ctrl_grip]) != token["gripper_command_m"]:
            return "gripper_command_changed_during_retraction"
        if getattr(self.env, "_carry", None) is not token["carry_registration"]:
            return "payload_registration_changed_during_retraction"
        sample = self._r6_sample()
        for key, contact in sample["contacts"].items():
            entry = token["entry_contacts"].get(key)
            if entry is None:
                return "new_forbidden_contact_during_retraction"
            if contact["minimum_distance_m"] < entry["minimum_distance_m"] - .0001:
                return "contact_penetration_increased_during_retraction"
            if contact["normal_force_N"] > entry["normal_force_N"] + 1.:
                return "contact_force_increased_during_retraction"
        initial_gap = token["entry_floor_gap_m"]
        if sample["minimum_floor_gap_m"] < min(FLOOR_WARNING_M, initial_gap) - .0001:
            return "floor_clearance_decreased_during_retraction"
        if sample["minimum_wheel_load_fraction"] < LOAD_LIMIT:
            started = token.get("low_load_started")
            if started is None:
                token["low_load_started"] = float(self.env.data.time)
            elif float(self.env.data.time) - started + 1e-12 >= LOW_LOAD_DURATION_S:
                return "persistent_wheel_unloading_during_retraction"
        else:
            token["low_load_started"] = None
        return None

    def _r2_abort_reason(self):
        original = super()._r2_abort_reason()
        if original is not None:
            return original
        request = getattr(self.env, "r6_manipulation_abort_request", None)
        if request is None:
            return None
        if self._r6_retraction_token is not None:
            violation = self._r6_retraction_violation(request)
            return None if violation is None else ("r6_retraction_abort", violation)
        return "r6_manipulation_abort", request["reason"]

    def _r6_geometry(self):
        if not hasattr(self, "_r6_geometry_instance"):
            from manipulation_geometry_r6 import ManipulatorGeometry
            self._r6_geometry_instance = ManipulatorGeometry(self.env.model)
        return self._r6_geometry_instance

    def _r6_geometry_arguments(self):
        from manipulation_geometry_r6 import observed_obstacles_from_positions, snapshot_proprioception
        from manipulation_observation_r6 import validated_observed_positions
        # This helper may reobserve at a preflight boundary. It is never used
        # by _r6_sample or the per-physical-step contact/load observer.
        positions = validated_observed_positions(self.env)
        payload = None
        carry = getattr(self.env, "_carry", None)
        if self._r6_provisional_context is not None:
            payload = self._r6_provisional_descriptor(require_bilateral=self._r6_provisional_context.get("phase") == "lowering")
        elif carry is not None:
            from payload_geometry_state_r6 import latest_payload_geometry
            payload = latest_payload_geometry(self.env)
        return {"proprioception": snapshot_proprioception(self.env),
            "observed_obstacles": observed_obstacles_from_positions(positions),
            "allowed_target": self._r6_target_color or (None if carry is None else carry[0]), "held_payload": payload,
            "clearance_m": .012, "floor_clearance_m": FLOOR_WARNING_M,
            "commanded_target_pad_contact": bool(self._r6_operation == "pick" and carry is None
                and float(self.env.data.ctrl[self.env.ctrl_grip]) > 0.)}

    def _r6_placement_certificate(self, place_xy):
        request = validated_place_request(self, place_xy=place_xy)
        if request is None:
            return {"passed": False, "reason": "placement_height_request_outside_active_placement"}
        low_z = float(request["resolved_z_m"])
        tool_xy = np.asarray(request.get("resolved_tool_xy_m", place_xy), float)
        arguments = self._r6_geometry_arguments()
        grip = np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx], dtype=float).copy()
        count = max(17, 1 + int(math.ceil(abs(LIFT_Z - low_z) / .010)))
        qs = [self.ik([float(tool_xy[0]), float(tool_xy[1]), float(z)])
              for z in np.linspace(LIFT_Z, low_z, count)]
        if any(q is None for q in qs):
            return {"passed": False, "reason": "placement_vertical_descent_IK_unavailable"}
        descent = self._r6_geometry().check_path(qs, [grip] * count, **arguments)
        if descent.get("passed") is not True:
            return descent
        opening_grips = [grip + float(alpha) * (np.zeros_like(grip) - grip)
                         for alpha in np.linspace(0., 1., max(2, 1 + int(math.ceil(float(np.max(np.abs(grip))) / .002))))]
        opening = self._r6_geometry().check_path([qs[-1]] * len(opening_grips), opening_grips, **arguments)
        return {"passed": opening.get("passed") is True, "reason": "actual_payload_descent_and_release_envelope",
            "stages": [descent, opening], "resolved_tool_z_m": low_z,
            "object_target_xy_m": list(place_xy), "resolved_tool_xy_m": tool_xy.tolist(),
            "original_tool_z_m": request["original_z_m"],
            "runtime_payload_floor_clearance_changed": False,
            "transfer_segments_are_checked_before_each_actual_move_tool": True}

    def _r6_verify_actual_release_height(self):
        """Recheck fresh relative telemetry before clearing a real carry.

        The target reserves 2mm; actual tracking may consume this reserve but
        never the original support+18mm release clearance. Full geometry's
        independent 2mm runtime floor gate is still checked afterward.
        """
        try:
            request = validated_place_request(self)
            if request is None or getattr(self.env, "_carry", None) is None:
                raise ValueError("Actual release check lacks the active registered payload")
            from payload_geometry_state_r6 import latest_payload_geometry
            from release_pose_r6 import compute_release_pose
            payload = latest_payload_geometry(self.env)
            point = _finite_vector(self.env.tool_pos(), 3)
            if point is None:
                raise ValueError("Nonfinite actual tool pose")
            rotation = np.asarray(self.env.data.site_xmat[self.env.grip_site_id], float).reshape(3, 3)
            geometry = compute_release_pose(payload, tool_rotation_world=rotation,
                minimum_tool_z_m=request["original_z_m"], expected_color=request["color"])
            if geometry.get("passed") is not True:
                raise ValueError("Current relative-payload release geometry is invalid")
            bottom = float(point[2] + geometry["offset_world_z_m"] - geometry["payload_half_extent_world_z_m"])
            required = float(geometry["support_z_m"] + geometry["original_release_clearance_m"])
            passed = bool(bottom >= required - 1e-12)
            evidence = {"passed": passed, "payload_pose_source": payload["source"],
                "payload_measurement_timestamp_s": payload["measurement_timestamp_s"],
                "actual_tool_z_m": float(point[2]), "resolved_tool_z_m": request["resolved_z_m"],
                "predicted_entity_bottom_z_m": bottom, "required_entity_bottom_z_m": required,
                "remaining_model_padding_reserve_m": bottom - required,
                "target_model_padding_m": geometry["payload_model_padding_m"],
                "entity_bottom_is_not_padding_subtracted_geometry_gap": True,
                "runtime_payload_floor_clearance_changed": False,
                "original_release_clearance_m": geometry["original_release_clearance_m"]}
            self._r6_record("actual_payload_release_height_checked", **evidence)
            if not passed:
                raise ValueError("Actual entity bottom no longer preserves the original release clearance")
            return evidence
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_latch("actual_release_height_unverified", detail=str(exc))
            self._r2_check_execution_event()
            raise ExecutionInterrupted("Actual release height is not verified") from exc

    def _r6_path_certificate(self, target, *, escape=False):
        q_start = _finite_vector(self.env.qpos_arm(), 4)
        start = _finite_vector(self.env.tool_pos(), 3)
        finish = _finite_vector(target, 3)
        if q_start is None or start is None or finish is None:
            return {"passed": False, "reason": "retreat_or_action_IK_unavailable"}
        # Certify the Cartesian line that control.move_tool actually follows;
        # a two-endpoint joint interpolation is a different physical sweep.
        samples = max(17, 1 + int(math.ceil(float(np.linalg.norm(finish - start)) / .010)))
        q_path = [q_start]
        for alpha in np.linspace(0., 1., samples):
            q = self.ik(start + float(alpha) * (finish - start))
            if q is None:
                return {"passed": False, "reason": "Cartesian_line_IK_unavailable"}
            q_path.append(np.asarray(q, dtype=float))
        grip = np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx], dtype=float).copy()
        arguments = self._r6_geometry_arguments()
        if escape:
            inspection = self._r6_geometry().inspect(q=q_start, gripper_qpos=grip, **arguments)
            arguments["escape_pairs"] = [row["pair"] for row in inspection.get("violations", [])]
        return self._r6_geometry().check_path(q_path, [grip] * len(q_path), **arguments)

    def _r6_check_gripper_preflight(self, ratio):
        if self._r6_retraction_token is not None:
            raise ExecutionInterrupted("R6 retreat must preserve the current gripper command")
        if float(ratio) <= 0.:
            self._r6_unregistered_release_precondition()
        try:
            q = np.asarray(self.env.qpos_arm(), dtype=float)
            start = np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx], dtype=float).copy()
            finish = gripper_sweep_target(self.env, ratio)
            count = max(2, 1 + int(math.ceil(float(np.max(np.abs(finish - start))) / .002)))
            grips = [start + float(alpha) * (finish - start) for alpha in np.linspace(0., 1., count)]
            arguments = self._r6_geometry_arguments()
            # A tendon command sweeps up to the mechanical stop, but a cube
            # physically stops the pads earlier. Do not pretend the full
            # commanded closure is an actually penetrated grasp. Only this
            # intended target/pad pair gets the explicit command exemption.
            arguments["commanded_target_pad_contact"] = bool(float(ratio) > 0.)
            opening_pairs = []
            initial_gaps = {}
            if float(ratio) <= 0.:
                current = self._r6_geometry().inspect(q=q, gripper_qpos=start, **arguments)
                sensed = self._r6_intended_pad_contacts()
                target_geom = "block_" + str(self._r6_target_color) + "_g"
                for row in current.get("violations", []):
                    pair = row.get("pair") or {}
                    key = (pair.get("moving_geom"), pair.get("obstacle"))
                    if (pair.get("moving_geom") in {"finger_left_pad_g", "finger_right_pad_g"}
                            and pair.get("obstacle") == target_geom and key in sensed
                            and row.get("category") == "explicit_target_pad_contact"):
                        opening_pairs.append(dict(pair))
                        initial_gaps[key] = float(row["gap_m"])
                if opening_pairs:
                    arguments["escape_pairs"] = opening_pairs
            certificate = self._r6_geometry().check_path([q] * count, grips, **arguments)
            if certificate.get("passed") is True and opening_pairs:
                final_arguments = {name: value for name, value in arguments.items() if name != "escape_pairs"}
                final = self._r6_geometry().inspect(q=q, gripper_qpos=finish, **final_arguments)
                final_gaps = {(row["pair"]["moving_geom"], row["pair"]["obstacle"]): float(row["gap_m"])
                              for row in final.get("pairs", [])}
                escape = certificate.get("escape_certificate") or {}
                exited = bool(final.get("passed") is True
                    and escape.get("separation_nondecreasing_at_samples") is True
                    and escape.get("new_deficient_pairs_allowed") is False
                    and all(key in final_gaps and final_gaps[key] >= 0.
                            and final_gaps[key] > gap for key, gap in initial_gaps.items()))
                certificate = {**certificate, "passed": exited,
                    "opening_egress": {"pairs": opening_pairs, "actual_target_pad_contact_required": True,
                        "sampled_monotone_to_nonpenetrating_full_open_verified": exited,
                        "neighbor_palm_wrist_and_floor_exemptions": False,
                        "full_open_joint_positions_m": finish.tolist()}}
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            certificate = {"passed": False, "reason": "opening_sweep_certificate_unavailable", "detail": str(exc)}
        if certificate.get("passed") is True and self._r6_provisional_context is not None and float(ratio) <= 0.:
            scope = self._r6_provisional_context
            if scope.get("phase") != "supported_before_open":
                self._r6_latch("provisional_opening_not_supported")
                self._r2_check_execution_event()
            scope["phase"] = "opening"
        if certificate.get("passed") is not True:
            self._r6_latch("unsafe_gripper_sweep", certificate=certificate)
            self._r2_check_execution_event()
        return certificate

    def _r6_unregistered_release_precondition(self):
        if self._r6_operation != "pick" or getattr(self.env, "_carry", None) is not None:
            return
        gripper = np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx], dtype=float)
        if float(self.env.data.ctrl[self.env.ctrl_grip]) <= 0. and np.max(np.abs(gripper)) <= .001:
            return  # Already-open empty-hand start/reobservation, no release.
        state = getattr(self.env, "r6_precarry_grasp_feedback", None)
        now = float(self.env.data.time)
        stamp = state.get("timestamp_s") if isinstance(state, dict) else None
        height = state.get("block_z_m") if isinstance(state, dict) else None
        low_support = bool(isinstance(state, dict) and (state.get("floor_contact") is True or
            isinstance(height, (int, float)) and not isinstance(height, bool) and math.isfinite(height)
            and height <= BLOCK_HALF + .015))
        verified = bool(isinstance(state, dict) and state.get("color") == self._r6_target_color
            and self._r6_grasp_request is not None
            and getattr(self.env, "_r6_precarry_request_token", None) is self._r6_grasp_request
            and isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and math.isfinite(stamp)
            and 0. <= now - stamp <= .020 and low_support)
        if not verified and self._r6_provisional_context is None:
            if self._r6_try_provisional_low_reset():
                # The reset refreshed feedback and verified the unchanged
                # low-release criterion. Opening still needs its own sweep.
                return self._r6_unregistered_release_precondition()
        self._r6_record("unregistered_release_support_precondition", verified=verified,
            feedback=state, maximum_feedback_age_s=.020,
            maximum_low_release_center_z_m=BLOCK_HALF + .015,
            exact_current_grasp_request_required=True,
            registered_transport_or_probe_success_claimed=False)
        if not verified:
            self._r6_latch("unsupported_unregistered_release", precarry_feedback=state,
                response="keep_gripper_command_and_safe_stop_without_transport_registration")
            self._r2_check_execution_event()

    def _r6_query_provisional_grasp(self):
        self._r6_provisional_query_attempts += 1
        self._r6_extra_grasp_query_depth += 1
        try:
            self.env.grasp_state(self._r6_target_color)
        finally:
            self._r6_extra_grasp_query_depth -= 1
        return getattr(self.env, "r6_precarry_grasp_feedback", None)

    def _r6_provisional_descriptor(self, *, require_bilateral=True):
        from payload_geometry_state_r6 import provisional_payload_descriptor
        scope = self._r6_provisional_context
        now = float(self.env.data.time)
        if (scope is None or getattr(self.env, "r6_failed_probe_reset_scope", None) is not scope
                or scope.get("purpose") != "failed_probe_vertical_low_support_reset"
                or scope.get("pick_request") is not self._r6_grasp_request
                or scope.get("color") != self._r6_target_color or self._r6_operation != "pick"
                or getattr(self.env, "_carry", None) is not None
                or not 0. <= now - scope["started_time_s"] <= MAX_PROVISIONAL_RESET_S):
            raise ValueError("No valid bounded failed-probe reset scope")
        return provisional_payload_descriptor(getattr(self.env, "r6_precarry_grasp_feedback", None),
            expected_color=self._r6_target_color,
            observation_pick_token=getattr(self.env, "_r6_precarry_request_token", None),
            expected_pick_token=self._r6_grasp_request, now=now, require_bilateral=require_bilateral)

    def _r6_observe_provisional_reset(self):
        scope = self._r6_provisional_context
        if scope is None:
            return
        try:
            if float(self.env.data.time) - scope["started_time_s"] > MAX_PROVISIONAL_RESET_S:
                raise ValueError("bounded low-reset time exhausted")
            state = self._r6_query_provisional_grasp()
            supported = bool(state and (state.get("floor_contact") is True or state.get("block_z_m", float("inf")) <= BLOCK_HALF + .015))
            if scope["phase"] == "opening":
                if not supported:
                    raise ValueError("low released object became unsupported above the release limit")
                return
            if float(self.env.data.ctrl[self.env.ctrl_grip]) != scope["gripper_command_m"]:
                raise ValueError("gripper command changed before verified low support")
            descriptor = self._r6_provisional_descriptor(require_bilateral=not supported)
            initial = scope.get("initial_descriptor")
            if initial is not None:
                translation = float(np.linalg.norm(np.asarray(descriptor["offset_tool_m"]) - np.asarray(initial["offset_tool_m"])))
                first, second = np.asarray(initial["rotation_tool"]), np.asarray(descriptor["rotation_tool"])
                cosine = float(np.clip((np.trace(first.T @ second) - 1.) / 2., -1., 1.))
                point_drift = translation + 2. * math.sqrt(3.) * BLOCK_HALF * math.sin(.5 * math.acos(cosine))
                if point_drift > PROVISIONAL_RELATIVE_DRIFT_M:
                    raise ValueError("relative-payload geometry moved beyond retained 2mm prediction padding")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_latch("provisional_low_reset_feedback_failed", detail=str(exc))

    def _r6_try_provisional_low_reset(self):
        # No event/guard is waived: this is a new bounded action before any
        # opening, not an acknowledgement of an unsafe transport or probe.
        if self._r6_grasp_request is None or self._r2_abort_reason() is not None or getattr(self.env, "r6_navigation_blocked", False):
            return False
        try:
            from payload_geometry_state_r6 import provisional_payload_descriptor
            evidence = getattr(self.env, "r6_original_probe_evidence", None)
            if (not isinstance(evidence, dict) or evidence.get("color") != self._r6_target_color
                    or getattr(self.env, "_r6_original_probe_request_token", None) is not self._r6_grasp_request
                    or evidence.get("all_original_conditions_passed") is not False
                    or evidence.get("sample_count", 0) < evidence.get("expected_sample_count", 1)):
                raise ValueError("No completed original failed-probe evidence")
            provisional_payload_descriptor(getattr(self.env, "r6_precarry_grasp_feedback", None),
                expected_color=self._r6_target_color,
                observation_pick_token=getattr(self.env, "_r6_precarry_request_token", None),
                expected_pick_token=self._r6_grasp_request, now=float(self.env.data.time), require_bilateral=True)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_record("failed_probe_reset_rejected", reason="insufficient_current_grasp_evidence", detail=str(exc))
            return False
        self._r6_provisional_reset_serial += 1
        scope = {"purpose": "failed_probe_vertical_low_support_reset", "pick_request": self._r6_grasp_request,
            "color": self._r6_target_color, "started_time_s": float(self.env.data.time),
            "maximum_duration_s": MAX_PROVISIONAL_RESET_S, "phase": "lowering",
            "gripper_command_m": float(self.env.data.ctrl[self.env.ctrl_grip]),
            "reset_serial": self._r6_provisional_reset_serial}
        self._r6_provisional_context = scope
        self.env.r6_failed_probe_reset_scope = scope
        self.env.r6_navigation_blocked = True
        try:
            self._r6_query_provisional_grasp()
            descriptor = self._r6_provisional_descriptor(require_bilateral=True)
            scope["initial_descriptor"] = deepcopy(descriptor)
            state = self.env.r6_precarry_grasp_feedback
            current = _finite_vector(self.env.tool_pos(), 3)
            if current is None or state["block_z_m"] <= PROVISIONAL_LOW_CENTER_M:
                raise ValueError("No valid descending reset target")
            target = current.copy()
            target[2] += PROVISIONAL_LOW_CENTER_M - float(state["block_z_m"])
            if target[2] >= current[2]:
                raise ValueError("Failed-probe reset must be vertical lowering only")
            certificate = self._r6_path_certificate(target)
            if certificate.get("passed") is not True:
                raise ValueError("Provisional low-reset geometry rejected: " + str(certificate.get("reason")))
            self._r6_record("failed_probe_low_reset_started", reset_serial=scope["reset_serial"],
                target_tool_xyz_m=target, target_block_center_z_m=PROVISIONAL_LOW_CENTER_M,
                original_probe_passed=False, original_probe_result_preserved=True,
                transport_registered=False, maximum_duration_s=MAX_PROVISIONAL_RESET_S,
                pose_source=descriptor["source"])
            if not self.move_tool(target, n_seg=6, tol=.0015):
                raise ValueError("Provisional low-reset motion failed")
            self._r6_query_provisional_grasp()
            state = self.env.r6_precarry_grasp_feedback
            supported = bool(state["floor_contact"] or state["block_z_m"] <= BLOCK_HALF + .015)
            if not supported or self._r2_abort_reason() is not None:
                raise ValueError("Low support was not verified after the descending motion")
            scope["phase"] = "supported_before_open"
            self._r6_record("failed_probe_low_support_verified", reset_serial=scope["reset_serial"],
                block_z_m=state["block_z_m"], floor_contact=state["floor_contact"],
                measurement_source=state["source"], transport_registered=False)
            return True
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_latch("provisional_low_reset_failed", detail=str(exc))
            self._r2_check_execution_event()
        return False

    def _r6_intended_pad_contacts(self):
        """Contact identity/force feedback only; never query object world XY."""
        target = self._r6_target_color
        if target not in {"red", "blue", "yellow"}:
            return set()
        model, data = self.env.model, self.env.data
        target_id = int(model.geom("block_" + target + "_g").id)
        pads = {int(model.geom(name).id): name for name in ("finger_left_pad_g", "finger_right_pad_g")}
        found = set()
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            pad = second if first == target_id else first if second == target_id else None
            if pad in pads:
                force = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, index, force)
                if float(force[0]) > 0.:
                    found.add((pads[pad], "block_" + target + "_g"))
        return found

    def _r6_publish_replan(self, reason, **details):
        request = {"reason": reason, "target_color": self._r6_target_color,
            "interrupted_operation": self._r6_operation, "time_s": float(self.env.data.time), **_plain(details)}
        self.env.r6_replan_request = request
        self._r6_record("task_replan_required", request=request)
        return request

    def r6_acknowledge_replan(self, target_color, evidence):
        request = getattr(self.env, "r6_replan_request", None)
        if (not isinstance(request, dict) or request.get("target_color") != target_color
                or not isinstance(evidence, dict) or not evidence
                or getattr(self.env, "r6_manipulation_abort_request", None) is not None
                or self._r2_abort_reason() is not None
                or getattr(self.env, "r6_navigation_blocked", False)):
            raise R6ManipulationBlocked("R6 replan acknowledgement lacks a safe matching action")
        self._r6_record("task_replan_acknowledged", request=request, evidence=evidence)
        self.env.r6_replan_request = None
        return True

    def _r6_retract_once(self, request):
        key = id(request)
        if key in self._r6_retraction_attempts:
            return False
        self._r6_retraction_attempts.add(key)
        if (request.get("reason") == "unsupported_unregistered_release" or request.get("provisional_unregistered_payload")
                or self._r6_provisional_context is not None or request.get("unverified_closed_postclose_settle")
                or getattr(self, "_r6_postclose_settle_scope", None) is not None):
            self._r6_record("retraction_rejected", reason="unregistered_load_requires_verified_support_before_release")
            return False
        # A new numeric/state/payload failure cannot be waived for retreat.
        if super()._r2_abort_reason() is not None:
            self._r6_record("retraction_rejected", reason="higher_priority_abort")
            return False
        current = _finite_vector(self.env.tool_pos(), 3)
        if current is None:
            return False
        destination = current.copy()
        destination[2] = max(LIFT_Z, float(current[2]) + .08)
        try:
            certificate = self._r6_path_certificate(destination, escape=True)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_record("retraction_rejected", reason="geometry_certificate_unavailable", detail=str(exc))
            return False
        if certificate.get("passed") is not True:
            self._r6_record("retraction_rejected", reason="geometry_certificate_failed", certificate=certificate)
            return False
        sample = self._r6_sample()
        token = {"request": request, "started_time_s": float(self.env.data.time),
            "gripper_command_m": float(self.env.data.ctrl[self.env.ctrl_grip]),
            "carry_registration": getattr(self.env, "_carry", None),
            "entry_contacts": deepcopy(sample["contacts"]),
            "entry_floor_gap_m": sample["minimum_floor_gap_m"], "low_load_started": None}
        self._r6_retraction_token = token
        self._r6_record("verified_retraction_started", destination_xyz_m=destination, certificate=certificate,
            maximum_duration_s=MAX_RETRACTION_S, release_or_registration_changes_allowed=False)
        result = False
        try:
            # The inherited public method still installs its physical-step
            # proxy and keeps all higher-priority and new-contact aborts.
            result = super().move_tool(destination, n_seg=6, tol=GRASP_MOVE_TOL)
            final = self._r6_sample()
            actual = _finite_vector(self.env.tool_pos(), 3)
            verified = bool(result is True and actual is not None
                and np.linalg.norm(actual - destination) < GRASP_MOVE_TOL
                and final["minimum_floor_gap_m"] >= FLOOR_WARNING_M and not final["contacts"]
                and final["minimum_wheel_load_fraction"] >= LOAD_LIMIT
                and all(value > 0 for value in final["wheel_contacts"].values())
                and super()._r2_abort_reason() is None
                and self._r6_retraction_violation(request) is None)
        except ExecutionInterrupted:
            verified = False
        finally:
            self._r6_retraction_token = None
        self._r6_record("verified_retraction_finished", verified=verified, parent_motion_returned=result)
        if verified and getattr(self.env, "r6_manipulation_abort_request", None) is request:
            self.env.r6_manipulation_abort_request = None
            self.env.r6_navigation_blocked = False
            self._r6_publish_replan(request["reason"], retraction_verified=True,
                interrupted_request=request, new_complete_route_and_speed_validation_required=True)
            return True
        self.env.r6_navigation_blocked = True
        return False

    def _r2_run_guarded(self, operation, function, failure):
        outer = getattr(self, "_r2_operation_depth", 0) == 0
        result = super()._r2_run_guarded(operation, function, failure)
        request = getattr(self.env, "r6_manipulation_abort_request", None)
        if outer and request is not None and self._r6_retraction_token is None:
            self._r6_retract_once(request)
        return result

    def move_tool(self, target, *args, **kwargs):
        point = _finite_vector(target, 3)
        if point is None:
            return super().move_tool(target, *args, **kwargs)
        request = self._r6_grasp_request
        context = getattr(self, "_r4_pick_context", None)
        if request is not None and context is not None:
            if abs(point[2] - request["original_z_m"]) < 1e-10:
                point[2] = request["resolved_z_m"]
                context["nominal_grasp_z_m"] = float(point[2])
                self._r6_record("grasp_height_resolved", original_xyz_m=target, resolved_xyz_m=point,
                    nominal_context_session=context.get("session_id"),
                    original_grasp_acceptance_criteria_unchanged=True)
            elif abs(point[2] - request["original_probe_z_m"]) < 1e-10:
                point[2] = request["resolved_probe_z_m"]
        method = super().move_tool
        def execute():
            nonlocal point
            try:
                resolved = resolved_placement_target(self, point)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                self._r6_latch("invalid_placement_height_request", detail=str(exc))
                self._r2_check_execution_event()
            else:
                if not np.array_equal(resolved, point):
                    self._r6_record("place_height_resolved", original_xyz_m=point,
                        resolved_xyz_m=resolved, same_drop_xy_preserved=True,
                        original_release_and_runtime_floor_clearance_unchanged=True)
                point = resolved
            is_probe = bool(self._r6_operation == "pick" and self._r6_grasp_request is not None
                and self._r6_provisional_context is None and getattr(self.env, "_carry", None) is None
                and abs(point[2] - self._r6_grasp_request["resolved_probe_z_m"]) < 1e-10)
            if is_probe:
                self._r6_feedback_stage = "probe_motion"
            if self._r6_retraction_token is None and getattr(self.env, "r6_manipulation_abort_request", None) is None:
                try:
                    certificate = self._r6_path_certificate(point)
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    certificate = {"passed": False, "reason": "geometry_certificate_unavailable", "detail": str(exc)}
                if certificate.get("passed") is not True:
                    self._r6_latch("unsafe_manipulation_segment", certificate=certificate)
                    # False is insufficient: frozen pick can tolerate a coarse
                    # descent failure and otherwise continue to close fingers.
                    self._r2_check_execution_event()
            result = method(point, *args, **kwargs)
            if is_probe:
                self._r6_feedback_stage = "probe_hold"
                self._r6_probe_samples = 0
                self._r6_probe_bilateral_samples = 0
            pending = self._r6_provisional_retreat_pending
            if pending is not None and point[2] >= LIFT_Z - .02:
                actual = _finite_vector(self.env.tool_pos(), 3)
                try:
                    inspection = self._r6_geometry().inspect(q=self.env.qpos_arm(),
                        gripper_qpos=np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx]), **self._r6_geometry_arguments())
                except (AttributeError, KeyError, TypeError, ValueError):
                    inspection = {"passed": False}
                verified = bool(result is True and actual is not None and actual[2] >= LIFT_Z - .02
                    and np.max(np.abs(self.env.data.qpos[self.env.gripper_qpos_idx])) <= .002
                    and float(self.env.data.ctrl[self.env.ctrl_grip]) == 0.
                    and getattr(self.env, "_carry", None) is None and inspection.get("passed") is True)
                if not verified:
                    self._r6_latch("failed_probe_reset_retreat_failed")
                    self._r2_check_execution_event()
                self.env.r6_failed_probe_reset_success = {"color": self._r6_target_color,
                    "time_s": float(self.env.data.time), "verified": True, "reset_serial": pending["reset_serial"],
                    "original_probe_passed": False, "original_probe_result_preserved": True}
                self.env._r6_failed_probe_reset_success_request = pending["pick_request"]
                self.env.r6_navigation_blocked = False
                self._r6_provisional_retreat_pending = None
                self._r6_record("failed_probe_reset_retreat_verified", **self.env.r6_failed_probe_reset_success)
            return result
        return self._r2_run_guarded("r6_move_tool", execute, False)

    def pick(self, target_xy, target_color, block_top_z, lift_z=None):
        if (getattr(self.env, "r6_manipulation_abort_request", None) is not None
                or getattr(self.env, "r6_replan_request", None) is not None):
            raise R6ManipulationBlocked("A new pick cannot bypass pending R6 recovery/replanning")
        from manipulation_geometry_r6 import GRASP_TOOL_Z
        previous = (self._r6_target_color, self._r6_operation, self._r6_grasp_request)
        self._r6_target_color, self._r6_operation = target_color, "pick"
        original_z = float(block_top_z) - BLOCK_HALF + GRASP_CLEARANCE
        resolved_z = max(original_z, float(GRASP_TOOL_Z) + float(block_top_z) - 2. * BLOCK_HALF)
        lift = float(LIFT_Z if lift_z is None else lift_z)
        self._r6_grasp_request = {"original_z_m": original_z, "resolved_z_m": resolved_z,
            "original_probe_z_m": min(lift, original_z + PROBE_LIFT_M),
            "resolved_probe_z_m": min(lift, resolved_z + PROBE_LIFT_M)}
        self._r6_feedback_stage = "open_approach"
        self._r6_probe_samples = self._r6_probe_bilateral_samples = 0
        self.env.r6_precarry_close_snapshot = None
        self.env.r6_original_probe_evidence = None
        self.env._r6_original_probe_request_token = None
        try:
            return super().pick(target_xy, target_color, block_top_z, lift_z=lift_z)
        finally:
            self._r6_last_completed_grasp_request = self._r6_grasp_request
            if self._r6_provisional_context is not None:
                self.env.r6_failed_probe_reset_scope = None
                self._r6_provisional_context = None
            self._r6_target_color, self._r6_operation, self._r6_grasp_request = previous

    def place(self, place_xy, target_color):
        previous = self._r6_target_color, self._r6_operation
        previous_active = getattr(self.env, "r6_active_manipulation_color", None)
        self.env.r6_active_manipulation_color = target_color
        self._r6_target_color, self._r6_operation = target_color, "place"
        try:
            if getattr(self.env, "r6_manipulation_abort_request", None) is not None:
                raise R6ManipulationBlocked("R6 unresolved manipulation abort blocks placement")
            if getattr(self.env, "r6_replan_request", None) is not None:
                raise R6ManipulationBlocked("R6 placement requires explicit acknowledgement of a new validated plan")
            try:
                certificate = self._r6_placement_certificate(place_xy)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                certificate = {"passed": False, "reason": "geometry_certificate_unavailable", "detail": str(exc)}
            if certificate.get("passed") is not True:
                self._r6_publish_replan("placement_geometry_rejected", retraction_required=False,
                    retraction_verified=False, requested_drop_xy_m=list(place_xy), certificate=certificate)
                return False, ["[R6] 完整夹爪放置轨迹未通过，保持载荷并请求重新规划停车位"]
            return super().place(place_xy, target_color)
        finally:
            self.env.r6_release_forecast = None
            self.env.r6_active_manipulation_color = previous_active
            self._r6_target_color, self._r6_operation = previous
            from release_center_r6 import clear_placement_motion_scope
            clear_placement_motion_scope(self)

    def _r4_pose_snapshot(self, color):
        # Count an existing diagnostic only when its existing producer runs;
        # never add a query merely to account for it.
        self._r6_r4_snapshot_depth += 1
        try:
            return super()._r4_pose_snapshot(color)
        finally:
            self._r6_r4_snapshot_depth -= 1

    def _r6_postclose_boundary(self, scope, *, gripper_command=None):
        self._r2_check_execution_event()
        if (not isinstance(scope["context"], dict) or not isinstance(scope["mission"], dict)
                or self._r6_operation != "pick" or self._r6_target_color != scope["color"]
                or self._r6_grasp_request is not scope["request"]
                or getattr(self, "_r4_pick_context", None) is not scope["context"]
                or getattr(self.env, "r6_task_context", None) is not scope["mission"]
                or getattr(self.env, "_carry", None) is not None
                or getattr(self.env, "holding", None) is not False
                or self._r6_provisional_context is not None or self._r6_retraction_token is not None
                or int(getattr(self, "_r2_recovery_depth", 0)) != 0
                or int(getattr(self, "_r4_reveal_depth", 0)) != 0
                or getattr(self.env, "r6_replan_request", None) is not None
                or getattr(self.env, "arm_tracking_abort_request", None) is not None
                or getattr(self.env, "r6_navigation_blocked", False)):
            raise ValueError("Post-close request/context/mission or safety boundary changed")
        mission, context = scope["mission"], scope["context"]
        now = float(self.env.data.time)
        if (not math.isfinite(now) or now < scope["last_boundary_time_s"]
                or mission.get("target_color") != scope["color"]
                or getattr(self, "_r6_task_pick_calls", None) != scope["task_pick_call"]
                or mission.get("mission_plan") is not scope["plan"]
                or _postclose_signature(mission.get("mission_plan")) != scope["plan_signature"]
                or _postclose_signature(scope["request"]) != scope["request_signature"]
                or _postclose_signature({name: mission.get(name) for name in ("target_color", "trial_seq", "zone_xy")}) != scope["mission_signature"]
                or _postclose_signature({name: context.get(name) for name in
                    ("session_id", "color", "started_time_s", "nominal_grasp_z_m", "authorized_target_xy_m", "authorized_RGB_control_observation")}) != scope["context_signature"]):
            raise ValueError("Post-close clock or immutable request/mission/target contents changed")
        scope["last_boundary_time_s"] = now
        command = float(self.env.data.ctrl[self.env.ctrl_grip])
        if not math.isfinite(command) or command <= 0. or (gripper_command is not None and command != gripper_command):
            raise ValueError("Post-close gripper command changed or is unknown")
        return command

    def _r6_postclose_pin_token(self, token):
        mission, context = token["mission"], token["context"]
        now = float(self.env.data.time)
        if (not isinstance(mission, dict) or not isinstance(context, dict)
                or mission.get("target_color") != token["color"]
                or not isinstance(mission.get("mission_plan"), dict)
                or mission["mission_plan"].get("color") != token["color"]
                or context.get("color") != token["color"]
                or getattr(self.env, "holding", None) is not False
                or getattr(self.env, "_carry", None) is not None
                or type(mission.get("trial_seq")) is not int
                or type(getattr(self, "_r6_task_pick_calls", None)) is not int
                or self._r6_task_pick_calls < 1
                or type(context.get("session_id")) is not int
                or not isinstance(context.get("started_time_s"), (int, float))
                or isinstance(context.get("started_time_s"), bool)
                or not math.isfinite(context["started_time_s"])
                or not 0. <= context["started_time_s"] <= now
                or not math.isfinite(now) or now < 0.):
            raise ValueError("Recognized closure lacks a finite same-color mission/plan scope")
        token.update(plan=mission["mission_plan"], last_boundary_time_s=now,
            trial_seq=mission["trial_seq"], task_pick_call=self._r6_task_pick_calls,
            pick_started_time_s=context["started_time_s"], R4_session_id=context["session_id"],
            request_signature=_postclose_signature(token["request"]),
            plan_signature=_postclose_signature(mission["mission_plan"]),
            mission_signature=_postclose_signature({name: mission.get(name) for name in ("target_color", "trial_seq", "zone_xy")}),
            context_signature=_postclose_signature({name: context.get(name) for name in
                ("session_id", "color", "started_time_s", "nominal_grasp_z_m", "authorized_target_xy_m", "authorized_RGB_control_observation")}))

    def _r6_postclose_feedback(self, scope, kind):
        if scope["control_query_attempts"] >= POSTCLOSE_SETTLE_MAXIMUM_CONTROL_QUERIES:
            raise ValueError("Post-close control feedback budget exhausted")
        self._r6_postclose_boundary(scope, gripper_command=scope["gripper_command_m"])
        scope["control_query_attempts"] += 1
        previous_kind = self._r6_extra_grasp_query_kind
        self._r6_extra_grasp_query_depth += 1
        self._r6_extra_grasp_query_kind = kind
        try:
            try:
                state = self.env.grasp_state(scope["color"])
            except BaseException:
                scope["original_exception_raised"] = True
                raise
        finally:
            self._r6_extra_grasp_query_depth -= 1
            self._r6_extra_grasp_query_kind = previous_kind
        self._r6_postclose_boundary(scope, gripper_command=scope["gripper_command_m"])
        relative, quaternion = _finite_vector(state.get("relative_pos"), 3), _finite_vector(state.get("relative_quat"), 4)
        grip = _finite_vector(state.get("grip_pos"), 3)
        # Only the existing native height is consumed, never its world XY.
        block_z = float(state["block_pos"][2])
        touch, contacts = state.get("touch"), state.get("contacts")
        if (relative is None or quaternion is None or abs(float(np.linalg.norm(quaternion)) - 1.) > 1e-6
                or grip is None or not math.isfinite(block_z) or type(state.get("floor_contact")) is not bool
                or not isinstance(touch, dict) or not isinstance(contacts, (tuple, list, set))
                or not all(isinstance(name, str) for name in contacts)
                or not all(isinstance(touch.get(side), (int, float, np.number))
                    and not isinstance(touch.get(side), (bool, np.bool_))
                    and math.isfinite(float(touch[side])) and float(touch[side]) >= 0. for side in ("left", "right"))):
            raise ValueError("Post-close relative telemetry/contact state is invalid")
        feedback = getattr(self.env, "r6_precarry_grasp_feedback", None)
        now = float(self.env.data.time)
        if (not math.isfinite(now) or not isinstance(feedback, dict)
                or getattr(self.env, "_r6_precarry_request_token", None) is not scope["request"]
                or feedback.get("color") != scope["color"] or feedback.get("timestamp_s") != now
                or feedback.get("measurement_kind") != kind or feedback.get("additional_object_queries") != 1):
            raise ValueError("Post-close feedback is not this exact current control measurement")
        # Retain relative pose and height only; never use block world XY as a
        # replacement RGB localization or to choose a new target.
        return {**deepcopy(feedback), "tool_xyz_m": grip.tolist()}

    def _r6_maybe_settle_after_close(self, token):
        if self._r6_postclose_consumed_request is token["request"]:
            return
        self._r6_postclose_consumed_request = token["request"]
        if self._r6_postclose_settle_scope is not None:
            raise ExecutionInterrupted("Nested post-close settle is not authorized")
        scope = {**token, "purpose": POSTCLOSE_SETTLE_POLICY, "started_time_s": float(self.env.data.time),
            "control_query_attempts": 0, "control_queries_observed": 0,
            "existing_R4_diagnostic_queries": 0, "other_existing_native_queries": 0,
            "move_attempts": 0, "settle_applied": False, "settle_passed": None}
        previous_stage = self._r6_feedback_stage
        self._r6_postclose_settle_scope = scope
        self._r6_feedback_stage = "postclose_settle"
        steps_before = int(getattr(self, "_r2_guarded_physical_steps", 0))
        try:
            scope["gripper_command_m"] = self._r6_postclose_boundary(scope)
            context = token["context"]
            reference = self._r4_nominal_reference(token["color"])
            target = _finite_vector(reference.get("request_xyz_m"), 3) if isinstance(reference, dict) else None
            if (target is None or context.get("color") != token["color"]
                    or context.get("last_attempt") != context.get("last_success")
                    or abs(target[2] - token["request"]["resolved_z_m"]) > 1e-12):
                raise ValueError("No latest successful authorized resolved grasp descent")
            scope["authorized_descent_reference"] = deepcopy(reference)
            scope["target_xyz_m"] = target.tolist()
            pre = self._r6_postclose_feedback(scope, "extra_postclose_settle_pre")
            scope["pre_settle_feedback"] = pre
            actual = np.asarray(pre["tool_xyz_m"], float)
            error = float(np.linalg.norm(actual - target))
            upward = float(actual[2] - target[2])
            partial_pad = any(name in pre["contacts"] and pre["touch"][side] > TOUCH_THRESHOLD_N
                for name, side in (("finger_left_pad_g", "left"), ("finger_right_pad_g", "right")))
            admission = {"floor_contact": pre["floor_contact"] is True,
                "at_least_one_actual_target_pad": partial_pad,
                "close_center_z_outside_original_15mm": abs(pre["relative_pos"][2]) >= .015,
                "upward_reaction_exceeds_tight_tolerance": upward > POSTCLOSE_SETTLE_TOLERANCE_M,
                "within_preregistered_3mm_correction_domain": error <= POSTCLOSE_SETTLE_MAXIMUM_ERROR_M}
            scope.update(admission_checks=admission, pre_error_m=error, pre_upward_error_m=upward)
            if not all(admission.values()):
                scope["reason"] = "known_outside_postclose_settle_domain_original_probe_path_unchanged"
                return
            self._r6_postclose_boundary(scope, gripper_command=scope["gripper_command_m"])
            scope["move_attempts"] = 1
            scope["settle_applied"] = True
            try:
                result = self.move_tool(target.copy(), n_seg=6, tol=POSTCLOSE_SETTLE_TOLERANCE_M)
            except BaseException:
                scope["original_exception_raised"] = True
                raise
            scope["native_move_returned_true"] = result is True
            self._r6_postclose_boundary(scope, gripper_command=scope["gripper_command_m"])
            if result is not True:
                raise ValueError("Post-close tight move returned false/unknown; original probe must not start")
            # R4 naturally replaces last_attempt/last_success with this exact
            # successful same-target move. Do not require the old row object.
            after = self._r4_nominal_reference(token["color"])
            if (not isinstance(after, dict) or context.get("last_attempt") != context.get("last_success")
                    or not np.array_equal(_finite_vector(after.get("request_xyz_m"), 3), target)):
                raise ValueError("Post-close move did not leave its own same-target authorized R4 record")
            scope["post_settle_authorized_reference"] = deepcopy(after)
            post = self._r6_postclose_feedback(scope, "extra_postclose_settle_post")
            scope["post_settle_feedback"] = post
            post_error = float(np.linalg.norm(np.asarray(post["tool_xyz_m"]) - target))
            scope["post_error_m"] = post_error
            if post["floor_contact"] is not True or not post_error < POSTCLOSE_SETTLE_TOLERANCE_M:
                raise ValueError("Post-close floor contact or tight actual arrival is not verified")
            scope.update(settle_passed=True, reason="same_authorized_target_restored_before_original_probe")
        except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            if scope.get("original_exception_raised"):
                scope.update(settle_passed=False, reason="original_exception_preserved", exception_type=type(exc).__name__)
                raise
            scope.update(settle_passed=False, reason="postclose_settle_input_or_tracking_unverified", detail=str(exc))
            self._r6_latch("postclose_tracking_or_input_unverified", detail=str(exc),
                physical_safety_violation_observed=False,
                response="keep_actual_gripper_and_registration_safe_stop_no_unverified_retraction")
            raise ExecutionInterrupted("Post-close settle unverified; keep closed command and stop this pick") from exc
        except BaseException as exc:
            scope.update(settle_passed=False, reason="original_exception_preserved", exception_type=type(exc).__name__)
            raise
        finally:
            self._r6_feedback_stage = previous_stage
            self._r6_postclose_settle_scope = None
            self._r6_record("postclose_settle_checked", **{name: value for name, value in scope.items()
                if name not in ("request", "context", "mission", "plan")},
                additional_guarded_physical_steps=int(getattr(self, "_r2_guarded_physical_steps", 0)) - steps_before,
                maximum_moves=POSTCLOSE_SETTLE_MAXIMUM_MOVES,
                maximum_control_queries=POSTCLOSE_SETTLE_MAXIMUM_CONTROL_QUERIES,
                control_query_budget_does_not_include_existing_R4_or_other_native_diagnostics=True,
                tight_tracking_tolerance_m=POSTCLOSE_SETTLE_TOLERANCE_M,
                original_native_wait_timeout_s=MOVE_TIMEOUT, original_minimum_motion_duration_s=MIN_MOVE_DURATION,
                original_probe_lift_hold_and_acceptance_unchanged=True,
                payload_registered_or_grasp_success_claimed=False,
                relative_telemetry_is_simulation_truth_not_RGB_or_hardware_estimation=True)

    def set_gripper(self, ratio, *args, **kwargs):
        method = super().set_gripper
        def execute():
            if self._r6_postclose_settle_scope is not None:
                raise ExecutionInterrupted("A post-close settle cannot recursively close the gripper")
            self._r6_check_gripper_preflight(ratio)
            # Evaluate numeric arguments only inside the original guarded
            # priority chain, after its original preflight has accepted them.
            wait = args[0] if args else kwargs.get("wait_steps", 60)
            closure = bool(self._r6_operation == "pick" and self._r6_grasp_request is not None
                and self._r6_provisional_context is None and float(ratio) == GRASP_RATIO
                and type(wait) is int and wait == 150)
            token = ({"request": self._r6_grasp_request, "context": getattr(self, "_r4_pick_context", None),
                "mission": getattr(self.env, "r6_task_context", None), "color": self._r6_target_color} if closure else None)
            if token is not None:
                try:
                    self._r6_postclose_pin_token(token)
                except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
                    raise ExecutionInterrupted("Recognized closure lacks its exact post-close scope") from exc
            result = method(ratio, *args, **kwargs)
            if float(ratio) > 0. and self._r6_operation == "pick" and self._r6_provisional_context is None:
                self._r6_feedback_stage = "closed_before_probe"
            if token is not None:
                self._r6_maybe_settle_after_close(token)
            scope = self._r6_provisional_context
            if scope is not None and scope.get("phase") == "opening":
                self._r6_query_provisional_grasp()
                state = self.env.r6_precarry_grasp_feedback
                verified = bool((state["floor_contact"] or state["block_z_m"] <= BLOCK_HALF + .015)
                    and float(self.env.data.ctrl[self.env.ctrl_grip]) == 0.
                    and np.max(np.abs(self.env.data.qpos[self.env.gripper_qpos_idx])) <= .002
                    and getattr(self.env, "_carry", None) is None)
                if not verified:
                    self._r6_latch("provisional_low_open_postcondition_failed")
                    self._r2_check_execution_event()
                self._r6_provisional_retreat_pending = {"reset_serial": scope["reset_serial"],
                    "pick_request": scope["pick_request"]}
                self._r6_record("failed_probe_reset_low_open_verified", reset_serial=scope["reset_serial"],
                    block_z_m=state["block_z_m"], floor_contact=state["floor_contact"],
                    original_probe_passed=False, original_probe_result_preserved=True, transport_registered=False)
                self.env.r6_failed_probe_reset_scope = None
                self._r6_provisional_context = None
            return result
        return self._r2_run_guarded("r6_gripper_sweep", execute, False)

    def recover_for_retry(self, target_color, block_top_z):
        if (getattr(self.env, "r6_manipulation_abort_request", None) is not None
                or getattr(self.env, "r6_replan_request", None) is not None):
            raise R6ManipulationBlocked("R6 recovery/replanning must finish before any legacy reset or release")
        result = super().recover_for_retry(target_color, block_top_z)
        if (getattr(self.env, "r6_manipulation_abort_request", None) is not None
                or getattr(self.env, "r6_replan_request", None) is not None):
            # The frozen caller unconditionally marks holding=False after a
            # normal return. A newly interrupted reset must not reach it.
            raise R6ManipulationBlocked("New R6 interruption during legacy recovery requires safe terminal handling")
        return result

    def r6_manipulation_summary(self):
        return _plain({"policy": "full_end_effector_preflight_and_per_physical_step_contact_load_guard",
            "state_source": "proprioception_and_simulated_contact_sensors; object_geometry_from_observation_map",
            "held_payload_pose_source": "simulation_current_relative_pose_telemetry",
            "payload_geometry_uses_sim_relative_truth": True,
            "legacy_no_truth_xy_field_scope": "RGB_target_localization_only; payload_geometry_uses_simulation_relative_truth",
            "no_truth_xy_in_RGB_control": True,
            "truth_free_claim_scope": "RGB target localization and correction only; not all feedback state",
            "no_truth_xy_in_RGB_target_localization": True,
            "all_state_is_sensor_estimated": False,
            "original_safety_thresholds_changed": False,
            "physical_safety_thresholds_changed": False,
            "old_mechanics_grasp_drop_and_numerical_gates_changed": False,
            "postclose_settle_policy": POSTCLOSE_SETTLE_POLICY,
            "postclose_settle_is_additional_bounded_control_not_probe_success": True,
            "postclose_settle_maximum_moves_per_exact_request": POSTCLOSE_SETTLE_MAXIMUM_MOVES,
            "postclose_settle_maximum_extra_control_queries": POSTCLOSE_SETTLE_MAXIMUM_CONTROL_QUERIES,
            "postclose_settle_tight_tolerance_m": POSTCLOSE_SETTLE_TOLERANCE_M,
            "postclose_settle_correction_domain_m": POSTCLOSE_SETTLE_MAXIMUM_ERROR_M,
            "floor_warning_m": FLOOR_WARNING_M, "minimum_wheel_load_fraction": LOAD_LIMIT,
            "low_load_duration_s": LOW_LOAD_DURATION_S, "maximum_retraction_s": MAX_RETRACTION_S,
            "maximum_retractions_per_event": MAX_RETRACTIONS_PER_EVENT,
            "provisional_reset_maximum_duration_s": MAX_PROVISIONAL_RESET_S,
            "provisional_reset_target_center_z_m": PROVISIONAL_LOW_CENTER_M,
            "provisional_extra_grasp_query_attempts": self._r6_provisional_query_attempts,
            "precarry_original_grasp_feedback_count": int(getattr(self.env, "r6_precarry_feedback_original_count", 0)),
            "precarry_extra_grasp_feedback_count": int(getattr(self.env, "r6_precarry_feedback_extra_count", 0)),
            "precarry_feedback_history": deepcopy(getattr(self.env, "r6_precarry_feedback_history", [])),
            "original_probe_evidence": deepcopy(getattr(self.env, "r6_original_probe_evidence", None)),
            "failed_probe_reset_success": deepcopy(getattr(self.env, "r6_failed_probe_reset_success", None)),
            "abort_latched": getattr(self.env, "r6_manipulation_abort_request", None) is not None,
            "terminal_abort_latched": bool(getattr(self.env, "r6_manipulation_abort_request", None) is not None
                or getattr(self.env, "r6_navigation_blocked", False)
                or getattr(self.env, "r6_replan_request", None) is not None),
            "navigation_blocked": bool(getattr(self.env, "r6_navigation_blocked", False)),
            "pending_replan": getattr(self.env, "r6_replan_request", None),
            "events": deepcopy(getattr(self.env, "r6_manipulation_events", []))})
