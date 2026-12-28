"""Single-fixed-camera occlusion recovery for the independent R3 candidate.

No frozen source is edited. New RGB corrections never query object truth.
Missing RGB stays missing; a bounded cached estimate retains its ORIGINAL
measurement time and the inherited 20 s / 0.35 validity gates. Physical grasp
contact/probe checks remain in the unchanged manipulation controller.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import math
from numbers import Real

import numpy as np

from config import BLOCK_HALF, GRIPPER_MAX_TRAVEL
from control import APPROACH_HEIGHT, BASE_AVOID_RADIUS
from execution_observation_ub4_7 import (
    BlockObservation, ObservationControllerMixin, ObservationUnavailable)


def _finite_real(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


def _observation_contract_problem(observation, color, now, *, require_valid=True,
                                  allow_cached=False):
    """Validate RGB data at every consumer, not merely at its producer."""
    if getattr(observation, "color", None) != color:
        return "target_color_identity_mismatch"
    allowed = {"fixed_rgb"}
    if allow_cached:
        allowed.add("fixed_rgb_cached_estimate_after_active_reobserve")
    if getattr(observation, "source", None) not in allowed:
        return "unexpected_observation_source"
    timestamp = getattr(observation, "timestamp_s", None)
    if not _finite_real(timestamp) or not _finite_real(now):
        return "measurement_or_request_timestamp_not_finite_real"
    if float(timestamp) < 0. or float(now) < 0.:
        return "negative_measurement_or_request_timestamp"
    if float(timestamp) > float(now):
        return "measurement_timestamp_is_in_the_future"
    confidence = getattr(observation, "confidence", None)
    if not _finite_real(confidence) or not 0. <= float(confidence) <= 1.:
        return "confidence_not_finite_probability"
    if not isinstance(getattr(observation, "valid", None), (bool, np.bool_)):
        return "valid_flag_not_boolean"
    if str(getattr(observation, "detail", "")).startswith("invalid_RGB_observation_contract:"):
        return "producer_rejected_malformed_observation"
    if not observation.valid:
        return "observation_unavailable" if require_valid else None
    try:
        xy = np.asarray(observation.xy_m)
        valid_xy = (xy.shape == (2,) and xy.dtype.kind in "fiu" and
                    bool(np.all(np.isfinite(xy.astype(float)))))
    except (TypeError, ValueError, OverflowError):
        valid_xy = False
    if not valid_xy:
        return "coordinates_not_exactly_two_finite_real_numbers"
    return None


class R3PerceptionMixin:
    """Correct cached-observation provenance, without relaxing freshness."""

    def observe_block(self, color, purpose):
        observation = super().observe_block(color, purpose)
        now = float(self.env.data.time)
        if self.env.renderer is not None:
            problem = _observation_contract_problem(
                observation, color, now, require_valid=False)
            if problem is not None:
                # Never make an invalid time appear to be a new measurement.
                # None is explicit missing provenance and remains strict JSON.
                timestamp = (float(observation.timestamp_s)
                             if _finite_real(observation.timestamp_s) else None)
                observation = replace(observation, xy_m=None, confidence=0.,
                    timestamp_s=timestamp, valid=False,
                    detail=f"invalid_RGB_observation_contract: {problem}")
                self.control_observations[-1].update(asdict(observation))
                self.control_observations[-1]["contract_error"] = problem
        self.control_observations[-1].update({
            "request_timestamp_s": now if _finite_real(now) else None,
            "measurement_timestamp_s": (float(observation.timestamp_s)
                if _finite_real(observation.timestamp_s) else None),
            "is_current_RGB_measurement": observation.source == "fixed_rgb" and observation.valid,
            "is_cached_estimate": False,
        })
        return observation

    def reuse_observation(self, observation, purpose):
        now = float(self.env.data.time)
        problem = _observation_contract_problem(
            observation, getattr(observation, "color", None), now)
        timestamp = (float(observation.timestamp_s)
                     if _finite_real(getattr(observation, "timestamp_s", None)) else None)
        age = now - timestamp if timestamp is not None and _finite_real(now) else None
        if age is not None and not math.isfinite(age):
            age = None
        confidence = (float(observation.confidence * math.exp(
            -max(age, 0.) / max(self.maximum_cached_control_age_s, 1e-9)))
            if problem is None else 0.)
        valid = bool(problem is None and age is not None and
            0. <= age <= self.maximum_cached_control_age_s and
            confidence >= self.minimum_control_confidence)
        cached = BlockObservation(
            color=observation.color, purpose=purpose,
            source="fixed_rgb_cached_estimate_after_active_reobserve",
            # A cached coordinate is not a new measurement.
            timestamp_s=timestamp,
            xy_m=tuple(float(v) for v in observation.xy_m) if valid else None,
            confidence=confidence, valid=valid,
            detail=(f"original_measurement_age_s={age}; not a current visual measurement" +
                    (f"; rejected: {problem}" if problem else "")))
        self.control_observations.append({**asdict(cached),
            "request_timestamp_s": now if _finite_real(now) else None,
            "measurement_timestamp_s": timestamp,
            "is_current_RGB_measurement": False,
            "is_cached_estimate": True,
            "original_measurement_age_s": age,
        })
        return cached


class _SingleCameraBlockProxy:
    def __init__(self, env, observer, controller, color):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_observer", observer)
        object.__setattr__(self, "_controller", controller)
        object.__setattr__(self, "_color", color)
        object.__setattr__(self, "_fresh_fallback", None)
        object.__setattr__(self, "_active_recovery_attempted", False)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        if name.startswith("_") and name in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)

    def block_pos(self, color):
        if color != self._color:
            raise ObservationUnavailable("RGB correction requested a different target")
        observation = self._observer.observe_block(color, "near_grasp_realign")
        problem = _observation_contract_problem(
            observation, color, float(self._env.data.time), require_valid=False)
        if problem is not None:
            self._controller._r3_rgb_record("unresolved_observation", color=color,
                detail=problem)
            raise ObservationUnavailable(f"{color}: malformed RGB observation: {problem}")
        if observation.valid and observation.xy_m is not None:
            object.__setattr__(self, "_fresh_fallback", observation)
        else:
            fallback = self._fresh_fallback
            if fallback is None and not self._active_recovery_attempted:
                object.__setattr__(self, "_active_recovery_attempted", True)
                fallback = self._controller._r3_reveal_observe_return(color, self._observer)
                object.__setattr__(self, "_fresh_fallback", fallback)
            if fallback is not None:
                observation = self._observer.reuse_observation(fallback, "near_grasp_realign")
        problem = _observation_contract_problem(observation, color,
            float(self._env.data.time), allow_cached=True)
        if problem is not None:
            self._controller._r3_rgb_record("unresolved_observation", color=color,
                detail=problem + ": " + observation.detail)
            raise ObservationUnavailable(f"{color}: {problem}: {observation.detail}")
        return np.asarray([*observation.xy_m, BLOCK_HALF], dtype=float)


class R3ControllerMixin:
    """Reveal by safe arm withdrawal, then resume the paused grasp procedure.

    The camera never moves. The one active transaction returns to the same
    tool pose and then allows the frozen visual-servo logic to handle a fresh
    target displacement. There is no replay of the complete pick trajectory.
    """

    def _r3_rgb_record(self, event, **details):
        records = getattr(self, "_r3_rgb_events", None)
        if records is None:
            records = []
            self._r3_rgb_events = records
        records.append({"event": event, "time_s": float(self.env.data.time), **details})

    def rgb_recovery_summary(self):
        events = list(getattr(self, "_r3_rgb_events", []))
        return {"policy": "single_fixed_RGB_safe_withdraw_reobserve_resume",
            "camera_configuration_changed": False,
            "truth_used_for_RGB_correction": False,
            "maximum_cached_control_age_s": 20.0,
            "cached_timestamp_policy": "original_measurement_time_not_request_time",
            "active_recovery_count": sum(e["event"] == "active_reobserve_started" for e in events),
            "recovery_resume_count": sum(e["event"] == "active_reobserve_resumed" for e in events),
            "unresolved_observation_count": sum(e["event"] == "unresolved_observation" for e in events),
            "events": events}

    def _r3_segment_clear(self, start, finish, target_xy):
        """Apply the existing IK and 12 mm arm-sweep check before new motion."""
        gmap = getattr(self.env, "r3_execution_map", None)
        if gmap is None:
            return False
        import main as frozen_main
        start, finish = np.asarray(start, float), np.asarray(finish, float)
        base = self.env.arm_base_world()
        cxy, yaw = self.env.chassis_pose()
        delta = finish[:2] - start[:2]
        length2 = float(delta @ delta)
        if length2 > 1e-12:
            alpha = float(np.clip((base[:2] - start[:2]) @ delta / length2, 0., 1.))
            nearest = start[:2] + alpha * delta
            da, db = start[:2] - base[:2], finish[:2] - base[:2]
            angle = abs(float((math.atan2(db[1], db[0]) -
                              math.atan2(da[1], da[0]) + math.pi) % (2 * math.pi) - math.pi))
            if np.linalg.norm(nearest - base[:2]) < BASE_AVOID_RADIUS and angle >= math.radians(3):
                return False
        solutions = [np.asarray(self.env.qpos_arm(), float)]
        for t in np.linspace(0., 1., 17):
            q = self.ik(start + t * (finish - start))
            if q is None or not np.all(np.isfinite(q)):
                return False
            solutions.append(q)
        return bool(frozen_main._arm_sweep_clear(base, cxy[:2], yaw,
            solutions, gmap, target_xy))

    def _r3_reveal_observe_return(self, color, observer):
        # An unregistered object might already be clamped. Never withdraw or
        # release it just because a later diagnostic image is occluded.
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
            # Resume at the original tool pose, not a silently retargeted one;
            # the unchanged controller decides whether/where to realign.
            actual = np.asarray(self.env.tool_pos(), float)
            above = np.asarray([*current[:2], max(float(actual[2]), float(current[2]))])
            if not (self._r3_segment_clear(actual, above, fresh.xy_m) and
                    self._r3_segment_clear(above, current, fresh.xy_m)):
                self._r3_rgb_record("return_path_rejected", color=color,
                    reason="IK_or_original_arm_sweep_gate")
                return None
            if not self.move_tool(above, n_seg=6) or not self.move_tool(current, n_seg=6):
                self._r3_rgb_record("return_motion_failed", color=color)
                return None
            # Validate age after the physical return, not just before it.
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

    def pick(self, target_xy, target_color, block_top_z, lift_z=None):
        observer = getattr(self.env, "execution_observer", None)
        if observer is None or self.env.renderer is None:
            return super().pick(target_xy, target_color, block_top_z, lift_z=lift_z)
        # Skip only the old vertical-only occlusion wrapper. All underlying
        # gripper, contact, trial-lift, IK and R2 per-step guards remain active.
        method = super(ObservationControllerMixin, self).pick
        def execute():
            environment = self.env
            self.env = _SingleCameraBlockProxy(environment, observer, self, target_color)
            try:
                return method(target_xy, target_color, block_top_z, lift_z=lift_z)
            except ObservationUnavailable as exc:
                self._r2_stop_normal_motion()
                return False, [f"[observation] RGB观测不可用，停止抓取：{exc}"]
            finally:
                self.env = environment
        return self._r2_run_guarded("pick", execute,
            lambda reason: (False, [f"[execution-safety] 抓取中止：{reason}"]))
