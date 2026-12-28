"""Current payload-relative geometry from existing simulation telemetry.

The mixin observes the SAME return of an inherited grasp_state call. It never
requests a new object/world observation. These are simulation-relative truth
measurements, not RGB measurements or a validated hardware state estimator.
Twenty milliseconds is a software freshness rule; the small padding below is
numerical clearance, not a bound on arbitrary slip, future motion or noise.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from config import BLOCK_HALF

SOURCE = "simulation_current_relative_pose_telemetry"
MAXIMUM_AGE_S = .020
NUMERICAL_PADDING_M = .002
COLORS = ("red", "blue", "yellow")
PROVISIONAL_SOURCE = "simulation_unregistered_probe_relative_telemetry"
PROVISIONAL_FEEDBACK_SOURCE = "simulation_existing_grasp_state_feedback"
MAXIMUM_PROVISIONAL_RESET_S = 4.0
MAXIMUM_LOW_RELEASE_CENTER_Z_M = BLOCK_HALF + .015


class PayloadGeometryUnavailable(ValueError):
    pass


def _vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise PayloadGeometryUnavailable(name + " must be finite")
    return result.copy()


def _clock(value):
    if isinstance(value, (bool, np.bool_)):
        raise PayloadGeometryUnavailable("invalid payload observation clock")
    result = float(value)
    if not math.isfinite(result) or result < 0.:
        raise PayloadGeometryUnavailable("invalid payload observation clock")
    return result


def _quaternion(value):
    result = _vector(value, 4, "relative quaternion")
    norm = float(np.linalg.norm(result))
    if norm < 1e-12:
        raise PayloadGeometryUnavailable("zero relative quaternion")
    return result / norm


def _rotation(quaternion):
    w, x, y, z = quaternion
    return [[1.-2.*(y*y+z*z), 2.*(x*y-w*z), 2.*(x*z+w*y)],
            [2.*(x*y+w*z), 1.-2.*(x*x+z*z), 2.*(y*z-w*x)],
            [2.*(x*z-w*y), 2.*(y*z+w*x), 1.-2.*(x*x+y*y)]]


def _stats(env):
    if not isinstance(getattr(env, "r6_payload_geometry_counters", None), dict):
        env.r6_payload_geometry_counters = {"same_return_observations": 0,
            "invalid_same_return_observations": 0, "carry_generations": 0,
            "maximum_observed_step_translation_m": 0.,
            "maximum_observed_step_rotation_deg": 0.}
    return env.r6_payload_geometry_counters


def record_existing_grasp_state(env, color, state):
    """Copy only relative/contact fields from an already produced state.

    Returns False outside the matching registered carry. It never invokes
    grasp_state, block_pos, a renderer, FK, a sensor read or a physical step.
    """
    carry = getattr(env, "_carry", None)
    if not isinstance(carry, (tuple, list)) or not carry or carry[0] != color:
        return False
    stats = _stats(env)
    try:
        if color not in COLORS or not isinstance(state, dict):
            raise PayloadGeometryUnavailable("invalid payload observation identity")
        now = _clock(env.data.time)
        position = _vector(state.get("relative_pos"), 3, "relative position")
        quaternion = _quaternion(state.get("relative_quat"))
        contacts = state.get("contacts")
        touch = state.get("touch")
        if not isinstance(contacts, (tuple, list, set, frozenset)) or any(not isinstance(name, str) for name in contacts):
            raise PayloadGeometryUnavailable("invalid payload contact observation")
        if not isinstance(touch, dict):
            raise PayloadGeometryUnavailable("invalid payload touch observation")
        measured_touch = {side: float(touch[side]) for side in ("left", "right")}
        if any(not math.isfinite(value) or value < 0. for value in measured_touch.values()):
            raise PayloadGeometryUnavailable("invalid payload touch force")
        floor = state.get("floor_contact")
        if not isinstance(floor, (bool, np.bool_)):
            raise PayloadGeometryUnavailable("invalid payload support observation")
        previous = getattr(env, "r6_payload_geometry_observation", None)
        same = getattr(env, "_r6_payload_geometry_registration", None) is carry
        if not same:
            stats["carry_generations"] += 1
            env._r6_payload_geometry_generation = int(getattr(env, "_r6_payload_geometry_generation", 0)) + 1
            env._r6_payload_geometry_registration = carry
        elif isinstance(previous, dict):
            step = float(np.linalg.norm(position - np.asarray(previous["relative_pos_m"])))
            dot = min(1., abs(float(quaternion @ np.asarray(previous["relative_quat_wxyz"]))))
            angle = math.degrees(2. * math.acos(dot))
            stats["maximum_observed_step_translation_m"] = max(stats["maximum_observed_step_translation_m"], step)
            stats["maximum_observed_step_rotation_deg"] = max(stats["maximum_observed_step_rotation_deg"], angle)
        env.r6_payload_geometry_observation = {
            "schema_version": 1, "color": color,
            "carry_generation": int(env._r6_payload_geometry_generation),
            "measurement_timestamp_s": now,
            "physics_step": int(getattr(env, "_step_count", 0)),
            "relative_pos_m": position.tolist(), "relative_quat_wxyz": quaternion.tolist(),
            "contacts": sorted(contacts), "touch_N": measured_touch,
            "floor_contact": bool(floor), "source": SOURCE,
            "frame": "grip_site", "producer": "same_return_of_existing_grasp_state",
            "extra_object_queries": 0, "full_state_sensor_estimated": False,
            "pose_is_current_simulation_relative_truth": True,
        }
        env.r6_payload_geometry_invalid = None
        stats["same_return_observations"] += 1
        return True
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        env.r6_payload_geometry_observation = None
        env.r6_payload_geometry_invalid = str(exc)
        stats["invalid_same_return_observations"] += 1
        return False


def latest_payload_geometry(env, *, maximum_age_s=MAXIMUM_AGE_S):
    """Read the latest SAME-carry relative observation without refreshing it."""
    carry = getattr(env, "_carry", None)
    if not isinstance(carry, (tuple, list)) or not carry or carry[0] not in COLORS:
        raise PayloadGeometryUnavailable("no matching registered payload")
    if getattr(env, "_r6_payload_geometry_registration", None) is not carry:
        raise PayloadGeometryUnavailable("payload observation belongs to another carry registration")
    observation = getattr(env, "r6_payload_geometry_observation", None)
    if not isinstance(observation, dict) or observation.get("color") != carry[0]:
        raise PayloadGeometryUnavailable("current relative-payload observation is missing")
    if (observation.get("source") != SOURCE or observation.get("frame") != "grip_site" or
            observation.get("producer") != "same_return_of_existing_grasp_state" or
            observation.get("carry_generation") != getattr(env, "_r6_payload_geometry_generation", None)):
        raise PayloadGeometryUnavailable("payload relative-observation identity is invalid")
    now = _clock(env.data.time)
    stamp = _clock(observation.get("measurement_timestamp_s"))
    limit = float(maximum_age_s)
    if not math.isfinite(limit) or limit <= 0. or limit > MAXIMUM_AGE_S:
        raise PayloadGeometryUnavailable("payload freshness limit cannot exceed the declared 20 ms")
    age = now - stamp
    if age < 0. or age > limit + 1e-12:
        raise PayloadGeometryUnavailable(f"stale or future relative-payload observation: age={age}")
    position = _vector(observation.get("relative_pos_m"), 3, "cached relative position")
    quaternion = _quaternion(observation.get("relative_quat_wxyz"))
    return {"color": carry[0], "offset_tool_m": position.tolist(),
        "rotation_tool": _rotation(quaternion), "source": SOURCE,
        "uncertainty_m": NUMERICAL_PADDING_M,
        "uncertainty_kind": "retained_model_clearance_padding_not_a_calibrated_slip_or_noise_bound",
        "measurement_timestamp_s": stamp, "age_s": age,
        "maximum_age_s": limit, "carry_generation": observation["carry_generation"],
        "contact_observation": {key: deepcopy(observation[key]) for key in ("contacts", "touch_N", "floor_contact")},
        "pose_is_current_simulation_relative_truth": True, "full_state_sensor_estimated": False,
        "software_freshness_gate_is_not_statistical_coverage": True,
        "future_motion_and_intersample_slip_not_guaranteed": True}


def provisional_payload_descriptor(observation, *, expected_color,
        observation_pick_token, expected_pick_token, now,
        maximum_age_s=MAXIMUM_AGE_S, require_bilateral=True):
    """Construct geometry for a failed-probe reset, never a transport grasp.

    The caller must own a bounded vertical-reset scope for this exact active
    pick request. ``latest_provisional_payload_geometry`` enforces that scope
    when an env/controller is available. No query, registration or probe
    qualification occurs here; a failed 15 mm centering check stays failed.
    """
    from control import TOUCH_THRESHOLD_N
    if (expected_color not in COLORS or expected_pick_token is None or
            observation_pick_token is not expected_pick_token):
        raise PayloadGeometryUnavailable("provisional geometry requires the exact current pick request")
    if (not isinstance(observation, dict) or observation.get("color") != expected_color or
            observation.get("source") != PROVISIONAL_FEEDBACK_SOURCE):
        raise PayloadGeometryUnavailable("provisional feedback identity or source is invalid")
    if not isinstance(require_bilateral, (bool, np.bool_)):
        raise PayloadGeometryUnavailable("provisional contact rule must be boolean")
    current, stamp = _clock(now), _clock(observation.get("timestamp_s"))
    limit = float(maximum_age_s)
    if not math.isfinite(limit) or not 0. < limit <= MAXIMUM_AGE_S:
        raise PayloadGeometryUnavailable("provisional freshness cannot exceed 20 ms")
    age = current - stamp
    if age < 0. or age > limit + 1e-12:
        raise PayloadGeometryUnavailable("provisional relative observation is stale or from the future")
    position = _vector(observation.get("relative_pos"), 3, "provisional relative position")
    quaternion = _quaternion(observation.get("relative_quat"))
    grip_z, block_z = _clock(observation.get("grip_z_m")), _clock(observation.get("block_z_m"))
    contacts, touch, floor = observation.get("contacts"), observation.get("touch"), observation.get("floor_contact")
    if (not isinstance(contacts, (tuple, list, set, frozenset)) or
            any(not isinstance(name, str) for name in contacts) or not isinstance(touch, dict) or
            not isinstance(floor, (bool, np.bool_))):
        raise PayloadGeometryUnavailable("provisional contact/support feedback is invalid")
    try:
        if any(isinstance(touch[side], (bool, np.bool_)) for side in ("left", "right")):
            raise PayloadGeometryUnavailable("provisional touch force must be numeric, not boolean")
        measured_touch = {side: float(touch[side]) for side in ("left", "right")}
    except (KeyError, TypeError, ValueError) as exc:
        raise PayloadGeometryUnavailable("provisional touch force is missing or invalid") from exc
    if any(not math.isfinite(value) or value < 0. for value in measured_touch.values()):
        raise PayloadGeometryUnavailable("provisional touch force is invalid")
    pads = {"finger_left_pad_g", "finger_right_pad_g"}
    bilateral = pads <= set(contacts) and all(value > TOUCH_THRESHOLD_N for value in measured_touch.values())
    supported = bool(floor or block_z <= MAXIMUM_LOW_RELEASE_CENTER_Z_M)
    if not bilateral and (require_bilateral or not supported):
        raise PayloadGeometryUnavailable("unregistered load lacks bilateral contact for controlled lowering")
    return {"color": expected_color, "offset_tool_m": position.tolist(),
        "rotation_tool": _rotation(quaternion), "uncertainty_m": NUMERICAL_PADDING_M,
        "uncertainty_kind": "retained_model_clearance_padding_not_a_calibrated_slip_or_noise_bound",
        "source": PROVISIONAL_SOURCE, "measurement_timestamp_s": stamp,
        "age_s": age, "maximum_age_s": limit,
        "registered_transport": False, "grasp_verification_granted": False,
        "release_authorization_granted": False,
        "temporary_recovery_geometry_only": True,
        "recovery_use": "vertical_lower_then_verify_support" if bilateral else "supported_fixed_pose_opening_only",
        "bilateral_target_pad_contact": bool(bilateral),
        "support_feedback": {"grip_z_m": grip_z, "block_z_m": block_z, "floor_contact": bool(floor),
            "low_support_condition_satisfied": supported, "maximum_low_release_center_z_m": MAXIMUM_LOW_RELEASE_CENTER_Z_M,
            "contacts": sorted(contacts), "touch_N": measured_touch},
        "pick_token_binding": "same_active_pick_request_object",
        "additional_queries_by_this_helper": 0,
        "full_state_sensor_estimated": False, "pose_is_current_simulation_relative_truth": True,
        "future_motion_and_intersample_slip_not_guaranteed": True}


def latest_provisional_payload_geometry(env, color, *, reset_scope,
        maximum_age_s=MAXIMUM_AGE_S, require_bilateral=True):
    """Read provisional geometry only inside the same bounded pick reset."""
    controller = getattr(env, "execution_safety_controller", None)
    request = getattr(controller, "_r6_grasp_request", None)
    if (controller is None or getattr(env, "_carry", None) is not None or
            getattr(controller, "_r6_operation", None) != "pick" or
            getattr(controller, "_r6_target_color", None) != color or request is None):
        raise PayloadGeometryUnavailable("provisional geometry is not a registered transport or ordinary action")
    if (not isinstance(reset_scope, dict) or
            getattr(controller, "_r6_provisional_context", None) is not reset_scope or
            getattr(env, "r6_failed_probe_reset_scope", None) is not reset_scope or
            reset_scope.get("purpose") != "failed_probe_vertical_low_support_reset" or
            reset_scope.get("pick_request") is not request or reset_scope.get("color") != color):
        raise PayloadGeometryUnavailable("provisional geometry requires the exact dedicated reset scope")
    current, started = _clock(env.data.time), _clock(reset_scope.get("started_time_s"))
    maximum = float(reset_scope.get("maximum_duration_s"))
    if (not math.isfinite(maximum) or not 0. < maximum <= MAXIMUM_PROVISIONAL_RESET_S or
            current < started or current - started > maximum + 1e-12):
        raise PayloadGeometryUnavailable("provisional reset scope expired or exceeds its finite budget")
    return provisional_payload_descriptor(getattr(env, "r6_precarry_grasp_feedback", None),
        expected_color=color, observation_pick_token=getattr(env, "_r6_precarry_request_token", None),
        expected_pick_token=request, now=current, maximum_age_s=maximum_age_s,
        require_bilateral=require_bilateral)


def payload_geometry_summary(env):
    return {"source": SOURCE, "producer": "same_return_of_existing_grasp_state",
        "maximum_age_s": MAXIMUM_AGE_S, "numerical_padding_m": NUMERICAL_PADDING_M,
        "latest_observation": deepcopy(getattr(env, "r6_payload_geometry_observation", None)),
        "latest_invalid_reason": getattr(env, "r6_payload_geometry_invalid", None),
        "counters": deepcopy(_stats(env)), "extra_object_queries": 0,
        "extra_object_queries_scope": "this_passive_registered_cache_only; explicit_failed_probe_refreshes_are_counted_by_the_manipulation_guard",
        "provisional_recovery_pose_source": PROVISIONAL_SOURCE,
        "provisional_state_does_not_register_transport_or_pass_the_original_probe": True,
        "payload_geometry_uses_sim_relative_truth": True, "full_state_sensor_estimated": False,
        "observed_step_maxima_are_not_motion_or_statistical_bounds": True,
        "future_motion_and_intersample_slip_not_guaranteed": True}


class R6PayloadGeometryStateMixin:
    def _reset_dynamics_summary(self):
        result = super()._reset_dynamics_summary()
        self.r6_payload_geometry_observation = None
        self.r6_payload_geometry_invalid = None
        self._r6_payload_geometry_registration = None
        self._r6_payload_geometry_generation = 0
        self.r6_payload_geometry_counters = None
        return result

    def grasp_state(self, color):
        state = super().grasp_state(color)
        record_existing_grasp_state(self, color, state)
        return state

    def carry_off(self):
        result = super().carry_off()
        if getattr(self, "_carry", None) is None:
            self.r6_payload_geometry_observation = None
            self._r6_payload_geometry_registration = None
        return result
