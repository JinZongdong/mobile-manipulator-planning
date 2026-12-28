"""Post-freeze execution-feedback driver for the U-B4.7 candidate.

U-B4.6 remains immutable.  This driver closes two integration gaps found in
the code audit: every chassis motion uses the same feedback monitor, and a
feedback speed reduction persists into the mechanics snapshot used by the
next planning call.  A hard execution mismatch therefore causes a bounded
replan under the updated speed limit instead of silently restoring full speed.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from nav import KinematicDriver
from nav_v6 import FeedbackKinematicDriver, SafetyReplan, FEEDBACK_SCALES


SAFE_ROUTES_TO_RECOVER_ONE_LEVEL = 2


class ClosedLoopKinematicDriver(FeedbackKinematicDriver):
    """Feedback driver with route-persistent limits and explicit recovery state."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._feedback_scope_depth = 0
        self._pending_safety_replan = False
        self._recovery_episode_active = False
        self._terminal_numerical_abort = False
        self._payload_abort_active = False
        self._state_confidence_abort_active = False
        self._safe_route_streak = 0
        self.replan_request_count = 0
        self.replan_attempt_count = 0
        self.replan_plan_success_count = 0
        self.replan_execution_success_count = 0
        self.numerical_abort_count = 0
        self.payload_abort_stop_count = 0
        self.state_confidence_abort_stop_count = 0

    @contextmanager
    def _feedback_scope(self):
        """Enable monitoring for nested planned and direct chassis motions."""
        previous = self._feedback_route_active
        self._feedback_scope_depth += 1
        self._feedback_route_active = True
        if self._feedback_scope_depth == 1:
            self._clear_feedback_window()
        try:
            yield
        finally:
            self._feedback_scope_depth -= 1
            self._feedback_route_active = previous
            if self._feedback_scope_depth == 0:
                self._clear_feedback_window()

    def _observe_execution_state(self):
        state_request = getattr(
            self.env, "state_confidence_abort_request", None)
        if self._feedback_route_active and state_request is not None:
            if not self._state_confidence_abort_active:
                self.state_confidence_abort_stop_count += 1
                self.feedback_events.append({
                    "time_s": float(self.env.data.time),
                    "action": "abort_task_for_state_uncertainty",
                    "reason": state_request.get(
                        "reason", "state_confidence_exceeded"),
                    "state_source": state_request.get(
                        "state_source", "onboard_state_estimator"),
                    "position_std_m": state_request.get("position_std_m"),
                    "yaw_std_deg": state_request.get("yaw_std_deg"),
                })
            self._state_confidence_abort_active = True
            raise SafetyReplan(
                "state estimate uncertainty requires task-level recovery")
        payload_request = getattr(self.env, "payload_abort_request", None)
        if self._feedback_route_active and payload_request is not None:
            if not self._payload_abort_active:
                self.payload_abort_stop_count += 1
                self.feedback_events.append({
                    "time_s": float(self.env.data.time),
                    "action": "abort_task_for_payload_loss",
                    "reason": payload_request.get("reason", "payload_loss"),
                    "state_source": payload_request.get(
                        "state_source",
                        "gripper_contact_and_floor_contact_monitor"),
                    "color": payload_request.get("color"),
                })
            self._payload_abort_active = True
            raise SafetyReplan("payload loss requires task-level recovery")
        if (self._feedback_route_active and
                (not np.all(np.isfinite(self.env.data.qpos)) or
                 not np.all(np.isfinite(self.env.data.qvel)))):
            if not self._terminal_numerical_abort:
                self.numerical_abort_count += 1
                self.feedback_events.append({
                    "time_s": float(self.env.data.time),
                    "action": "numerical_abort",
                    "reason": "nonfinite_state",
                    "state_source": "mujoco_truth",
                })
            self._terminal_numerical_abort = True
            raise SafetyReplan("non-finite execution state")
        return super()._observe_execution_state()

    def _recover_from_safety_replan(self):
        self.env.stop_wheels()
        if self._state_confidence_abort_active:
            self._clear_feedback_window()
            return
        if self._payload_abort_active:
            self._clear_feedback_window()
            return
        if self._terminal_numerical_abort:
            self._clear_feedback_window()
            return
        self._pending_safety_replan = True
        self._recovery_episode_active = True
        self.replan_request_count += 1
        super()._recover_from_safety_replan()

    def _refresh_mechanics_for_current_limit(self):
        if self.planner_mode not in ("stable", "ustable", "zmp"):
            return
        linear, angular = self.nominal_motion_limits(
            bool(getattr(self.env, "holding", False)))
        self.gmap.set_mechanics(self.env.mechanics_profile(
            nominal_speed_mps=linear,
            nominal_turn_rate_rps=angular,
            uncertainty_enabled=self.planner_mode in ("ustable", "zmp"),
        ))

    @staticmethod
    def _higher_feedback_scale(current):
        values = tuple(float(value) for value in FEEDBACK_SCALES)
        for index, value in enumerate(values):
            if abs(value - float(current)) <= 1e-9:
                return values[max(0, index - 1)]
        higher = [value for value in values if value > float(current) + 1e-9]
        return min(higher) if higher else float(current)

    def _record_safe_route(self, event_count_before):
        if len(self.feedback_events) != event_count_before:
            self._safe_route_streak = 0
            return
        self._safe_route_streak += 1
        if (self._safe_route_streak < SAFE_ROUTES_TO_RECOVER_ONE_LEVEL or
                self.feedback_speed_scale >= 1.0 - 1e-12):
            return
        old = float(self.feedback_speed_scale)
        new = float(self._higher_feedback_scale(old))
        self.feedback_speed_scale = new
        self._safe_route_streak = 0
        self.feedback_events.append({
            "time_s": float(self.env.data.time),
            "action": "restore_speed",
            "reason": "two_safe_routes",
            "state_source": "mujoco_truth",
            "old_feedback_scale": old,
            "new_feedback_scale": new,
        })

    def plan_and_drive(self, start_xy, goal_xy, goal_yaw=None):
        """Plan and execute with one speed state shared by both phases."""
        if self._terminal_numerical_abort:
            return False, None
        if getattr(self.env, "payload_abort_request", None) is None:
            self._payload_abort_active = False
        if getattr(
                self.env, "state_confidence_abort_request", None) is None:
            self._state_confidence_abort_active = False
        event_count_before = len(self.feedback_events)
        original_plan = self.gmap.plan
        recovery_plan_found = False

        def plan_with_feedback(*args, **kwargs):
            nonlocal recovery_plan_found
            if (self._state_confidence_abort_active and getattr(
                    self.env, "state_confidence_abort_request", None)
                    is not None):
                self.gmap.last_plan_info = {
                    "planner": self.planner_mode,
                    "path_found": False,
                    "failure_reason": "state_confidence_abort",
                    "state_confidence_abort": True,
                }
                return None
            if (self._payload_abort_active and
                    getattr(self.env, "payload_abort_request", None) is not None):
                self.gmap.last_plan_info = {
                    "planner": self.planner_mode,
                    "path_found": False,
                    "failure_reason": "payload_loss_abort",
                    "payload_abort": True,
                }
                return None
            if self._terminal_numerical_abort:
                self.gmap.last_plan_info = {
                    "planner": self.planner_mode,
                    "path_found": False,
                    "failure_reason": "numerical_state_abort",
                    "feedback_terminal_abort": True,
                }
                return None
            # Keep the recovery episode active across the base driver's three
            # route attempts and across a subsequent alternative parking
            # candidate.  The episode closes only after a route executes.
            was_replan = bool(self._recovery_episode_active)
            if was_replan:
                self.replan_attempt_count += 1
            self._refresh_mechanics_for_current_limit()
            path = original_plan(*args, **kwargs)
            info = dict(getattr(self.gmap, "last_plan_info", {}) or {})
            info.update({
                "feedback_speed_scale_used_for_planning": float(
                    self.feedback_speed_scale),
                "feedback_replan": was_replan,
            })
            if was_replan:
                info["feedback_replan_request_index"] = int(
                    self.replan_request_count)
                self._pending_safety_replan = False
                if path is not None:
                    self.replan_plan_success_count += 1
                    recovery_plan_found = True
            self.gmap.last_plan_info = info
            return path

        self.gmap.plan = plan_with_feedback
        try:
            with self._feedback_scope():
                # Call the original navigation loop directly.  The U-B4.4
                # wrapper resets the feedback scale at this point; U-B4.7
                # deliberately keeps the scale used to build the route model.
                ok, path = KinematicDriver.plan_and_drive(
                    self, start_xy, goal_xy, goal_yaw=goal_yaw)
        finally:
            self.gmap.plan = original_plan
        if ok and self._recovery_episode_active and recovery_plan_found:
            self.replan_execution_success_count += 1
            self._recovery_episode_active = False
        if ok:
            self._record_safe_route(event_count_before)
        else:
            self._safe_route_streak = 0
        return ok, path

    def turn_to(self, *args, **kwargs):
        if self._terminal_numerical_abort:
            return False
        with self._feedback_scope():
            return super().turn_to(*args, **kwargs)

    def drive_to(self, *args, **kwargs):
        if self._terminal_numerical_abort:
            return False
        with self._feedback_scope():
            return super().drive_to(*args, **kwargs)

    def back_up(self, distance: float = 0.45, timeout: float = 8.0) -> bool:
        """Straight recovery motion with the same load/slip monitor."""
        if self._terminal_numerical_abort:
            return False
        start = self.env.chassis_xy().copy()
        dt = float(self.env.model.opt.timestep)
        n = 0
        try:
            with self._feedback_scope():
                while n < int(timeout / dt):
                    pos, _ = self.env.chassis_pose()
                    if float(np.linalg.norm(pos[:2] - start)) >= distance:
                        break
                    linear, _ = self.nominal_motion_limits(
                        bool(getattr(self.env, "holding", False)))
                    self.env.set_wheel_vel(-linear * 0.8, 0.0)
                    self.env.step(self.CTRL_EVERY)
                    n += self.CTRL_EVERY
                    self._observe_execution_state()
        except SafetyReplan:
            self._recover_from_safety_replan()
            return False
        self.env.stop_wheels()
        self.env.step(20)
        pos, _ = self.env.chassis_pose()
        return float(np.linalg.norm(pos[:2] - start)) >= min(
            0.10, distance * 0.6)

    def planning_summary(self):
        summary = super().planning_summary()
        feedback = summary.setdefault("execution_feedback", {})
        feedback.update({
            "coverage": "planned_routes_direct_drive_turn_and_reverse",
            "speed_state_policy": (
                "persistent_across_routes; restore_one_level_after_two_safe_routes"),
            "current_feedback_scale": float(self.feedback_speed_scale),
            "replan_request_count": int(self.replan_request_count),
            "replan_attempt_count": int(self.replan_attempt_count),
            "replan_plan_success_count": int(self.replan_plan_success_count),
            "replan_execution_success_count": int(
                self.replan_execution_success_count),
            "numerical_abort_count": int(self.numerical_abort_count),
            "terminal_numerical_abort": bool(self._terminal_numerical_abort),
            "payload_abort_stop_count": int(self.payload_abort_stop_count),
            "payload_abort_active": bool(self._payload_abort_active),
            "state_confidence_abort_stop_count": int(
                self.state_confidence_abort_stop_count),
            "state_confidence_abort_active": bool(
                self._state_confidence_abort_active),
            "recovery_episode_active": bool(self._recovery_episode_active),
        })
        return summary
