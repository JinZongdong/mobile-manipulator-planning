"""Execution-feedback driver for the U-B4.4 development candidate."""
from __future__ import annotations

from collections import deque

import numpy as np

from nav import KinematicDriver


LOAD_LIMIT = 0.025
SLIP_LIMIT_MPS = 0.10
WINDOW_S = 0.25
MIN_SAMPLES = 8
STREAK_TO_ACT = 3
FEEDBACK_SCALES = (1.00, 0.85, 0.70, 0.55, 0.40)


class SafetyReplan(RuntimeError):
    """Internal signal: stop the current segment and let the planner retry."""


class FeedbackKinematicDriver(KinematicDriver):
    """KinematicDriver with measured load/slip mismatch recovery.

    The current simulator exposes state truth.  This class deliberately labels
    that source in its report so it is not confused with a future onboard
    estimator.  A short rolling window prevents a one-step contact toggle from
    triggering a recovery action.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback_speed_scale = 1.0
        self._feedback_samples = deque()
        self._feedback_streak = 0
        self._feedback_cooldown_until = 0.0
        self._feedback_hard_stop = False
        self._feedback_route_active = False
        self.feedback_events = []
        self.feedback_replan_count = 0

    def _route_prediction(self):
        if not self.plan_records:
            return None
        route = self.plan_records[-1].get("route_mechanics")
        if not route:
            return None
        return {
            "lower_load_fraction": float(
                route.get("min_conservative_load_fraction", LOAD_LIMIT)),
            "upper_slip_mps": float(
                route.get("max_conservative_predicted_slip_mps",
                          SLIP_LIMIT_MPS)),
        }

    def _moving(self, snapshot):
        return bool(abs(float(snapshot["vx_body_mps"])) >= 0.02 or
                    abs(float(snapshot["yaw_rate_rps"])) >= 0.08)

    def _clear_feedback_window(self):
        self._feedback_samples.clear()
        self._feedback_streak = 0

    def _next_feedback_scale(self):
        current = float(self.feedback_speed_scale)
        for value in FEEDBACK_SCALES:
            if value < current - 1e-12:
                return float(value)
        return float(FEEDBACK_SCALES[-1])

    def _observe_execution_state(self):
        if (not self._feedback_route_active or
                self.planner_mode not in ("ustable", "zmp")):
            return
        if (not np.all(np.isfinite(self.env.data.qpos)) or
                not np.all(np.isfinite(self.env.data.qvel))):
            self._feedback_hard_stop = True
            self.feedback_events.append({
                "time_s": float(self.env.data.time),
                "action": "stop_and_replan", "reason": "nonfinite_state",
                "state_source": "mujoco_truth",
            })
            raise SafetyReplan("non-finite execution state")
        snapshot = self.env.dynamics_snapshot()
        now = float(snapshot["time_s"])
        if not self._moving(snapshot):
            return
        min_load = float(min(snapshot["wheel_load_fraction"].values()))
        max_slip = float(max(abs(value) for value in
                             snapshot["lateral_slip_proxy_mps"].values()))
        self._feedback_samples.append((now, min_load, max_slip))
        while (self._feedback_samples and
               now - self._feedback_samples[0][0] > WINDOW_S):
            self._feedback_samples.popleft()
        if (len(self._feedback_samples) < MIN_SAMPLES or
                now < self._feedback_cooldown_until):
            return
        loads = np.asarray([item[1] for item in self._feedback_samples])
        slips = np.asarray([item[2] for item in self._feedback_samples])
        observed_load = float(np.quantile(loads, 0.05))
        observed_slip = float(np.quantile(slips, 0.95))
        predicted = self._route_prediction()
        predicted_load = (LOAD_LIMIT if predicted is None else
                          predicted["lower_load_fraction"])
        predicted_slip = (SLIP_LIMIT_MPS if predicted is None else
                          predicted["upper_slip_mps"])
        hard_violation = bool(
            observed_load < LOAD_LIMIT or observed_slip > SLIP_LIMIT_MPS)
        mismatch = bool(
            observed_load < predicted_load - 0.010 or
            observed_slip > predicted_slip + 0.015)
        self._feedback_streak = (self._feedback_streak + 1
                                 if hard_violation or mismatch else 0)
        if self._feedback_streak < STREAK_TO_ACT:
            return
        old_scale = float(self.feedback_speed_scale)
        new_scale = self._next_feedback_scale()
        at_minimum = old_scale <= FEEDBACK_SCALES[-1] + 1e-12
        action = "stop_and_replan" if at_minimum else "slow_down"
        event = {
            "time_s": now, "action": action,
            "reason": ("physical_threshold" if hard_violation else
                       "prediction_mismatch"),
            "state_source": "mujoco_truth",
            "old_feedback_scale": old_scale,
            "new_feedback_scale": new_scale,
            "observed_window_p05_load_fraction": observed_load,
            "observed_window_p95_slip_mps": observed_slip,
            "predicted_lower_load_fraction": predicted_load,
            "predicted_upper_slip_mps": predicted_slip,
        }
        self.feedback_events.append(event)
        self.feedback_speed_scale = new_scale
        self._feedback_cooldown_until = now + WINDOW_S
        self._clear_feedback_window()
        if at_minimum:
            self._feedback_hard_stop = True
            raise SafetyReplan("execution remains unsafe at minimum speed")

    def nominal_motion_limits(self, holding=None):
        self._observe_execution_state()
        linear, angular = super().nominal_motion_limits(holding)
        linear *= self.feedback_speed_scale
        angular *= self.feedback_speed_scale
        if self.last_motion_limit_state is not None:
            self.last_motion_limit_state = {
                **self.last_motion_limit_state,
                "execution_feedback_scale": float(self.feedback_speed_scale),
                "feedback_adjusted_linear_limit_mps": float(linear),
                "feedback_adjusted_turn_limit_rps": float(angular),
            }
        return float(linear), float(angular)

    def _recover_from_safety_replan(self):
        self.env.stop_wheels()
        self.env.step(max(1, int(round(0.15 / self.env.model.opt.timestep))))
        self._feedback_hard_stop = False
        self._feedback_cooldown_until = float(self.env.data.time) + WINDOW_S
        self._clear_feedback_window()
        self.feedback_replan_count += 1

    def turn_to(self, *args, **kwargs):
        try:
            return super().turn_to(*args, **kwargs)
        except SafetyReplan:
            self._recover_from_safety_replan()
            return False

    def drive_to(self, *args, **kwargs):
        try:
            return super().drive_to(*args, **kwargs)
        except SafetyReplan:
            self._recover_from_safety_replan()
            return False

    def plan_and_drive(self, *args, **kwargs):
        self.feedback_speed_scale = 1.0
        self._feedback_route_active = True
        self._clear_feedback_window()
        try:
            return super().plan_and_drive(*args, **kwargs)
        finally:
            self._feedback_route_active = False
            self._clear_feedback_window()

    def planning_summary(self):
        summary = super().planning_summary()
        summary["execution_feedback"] = {
            "enabled": True,
            "state_source": "mujoco_truth",
            "window_s": WINDOW_S,
            "minimum_samples": MIN_SAMPLES,
            "slowdown_count": sum(
                event["action"] == "slow_down" for event in self.feedback_events),
            "stop_and_replan_count": sum(
                event["action"] == "stop_and_replan"
                for event in self.feedback_events),
            "replan_count": int(self.feedback_replan_count),
            "minimum_feedback_scale": float(min(
                (event.get("new_feedback_scale", 1.0)
                 for event in self.feedback_events), default=1.0)),
            "events": list(self.feedback_events),
        }
        return summary
