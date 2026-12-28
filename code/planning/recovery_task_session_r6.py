"""Isolated validation-only session for a verified empty pick retreat.

Importing this module does not install the class in any entry point. The
pending request remains latched: this scope only assesses complete actions
for its original color. It never drives, acknowledges, releases or resets.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

import task_search_ub4_9_r2 as r2
from task_manipulation_r6 import R6TaskSession


AUTHORIZATION_POLICY = "same_request_and_exact_contents_verified_empty_open_pick_validation_only"
EMPTY_SLIDE_TOLERANCE_M = .002  # Same open-jaw postcondition as R6 retreat.


class VerifiedEmptyPickRecoverySession(R6TaskSession):
    """Keep every parent gate, except this request's pending-only blockade."""

    def __init__(self, *args, recovery_authorization, **kwargs):
        self._recovery_authorization = recovery_authorization
        self._recovery_request_signature = r2.exact_key(deepcopy(recovery_authorization))
        self._recovery_color = (recovery_authorization.get("target_color")
            if isinstance(recovery_authorization, dict) else None)
        super().__init__(*args, **kwargs)
        self.record["recovery_authorization"] = {
            "policy": AUTHORIZATION_POLICY, "target_color": self._recovery_color,
            "pending_request_cleared_by_session": False,
            "routes_or_acknowledgement_executed_by_session": False,
            "ordinary_task_selection_allowed": False,
            "parent_work_budgets_and_safety_thresholds_changed": False,
        }
        self.ensure_control_ready("verified_empty_pick_recovery_entry")

    def live_snapshot_signature(self):
        # This method is also called during the parent's initialization. The
        # authorization attributes above are already available at that point.
        pending = getattr(self.env, "r6_replan_request", None)
        return r2.exact_key((super().live_snapshot_signature(), {
            "pending_request": deepcopy(pending),
            "same_authorized_request_object": pending is self._recovery_authorization,
            "authorized_color": self._recovery_color,
        }))

    def _authorization_problem(self):
        request = self._recovery_authorization
        if not isinstance(request, dict) or getattr(self.env, "r6_replan_request", None) is not request:
            return "recovery_authorization_is_not_current_pending_request_object"
        if r2.exact_key(request) != self._recovery_request_signature:
            return "recovery_request_contents_changed"
        if (self._recovery_color not in ("red", "blue", "yellow")
                or request.get("target_color") != self._recovery_color):
            return "recovery_request_target_color_is_invalid"
        if request.get("interrupted_operation") != "pick" or request.get("retraction_verified") is not True:
            return "only_verified_pick_retraction_has_this_scope"
        if (getattr(self.env, "r6_manipulation_abort_request", None) is not None
                or getattr(self.env, "r6_navigation_blocked", False)
                or getattr(self.env, "arm_tracking_abort_request", None) is not None):
            return "another_R6_abort_is_not_authorized"
        # Unknown holding/carry state is not evidence of empty hands.
        if not hasattr(self.env, "_carry") or self.env._carry is not None or getattr(self.env, "holding", None) is not False:
            return "recovery_requires_explicitly_empty_payload_state"
        controller = getattr(self.env, "execution_safety_controller", None)
        interrupted = request.get("interrupted_request") or {}
        if (controller is None or getattr(controller, "_r6_provisional_context", None) is not None
                or getattr(controller, "_r6_provisional_retreat_pending", None) is not None
                or getattr(self.env, "r6_failed_probe_reset_scope", None) is not None
                or (isinstance(interrupted, dict) and interrupted.get("provisional_unregistered_payload"))):
            return "provisional_or_unknown_load_recovery_has_no_empty_pick_scope"
        try:
            grip = np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx], dtype=float)
            command = np.asarray(self.env.data.ctrl[self.env.ctrl_grip], dtype=float)
            if (grip.shape != (2,) or command.shape != () or not np.all(np.isfinite(grip))
                    or not np.isfinite(command) or float(command) != 0.
                    or np.max(np.abs(grip)) > EMPTY_SLIDE_TOLERANCE_M):
                return "empty_pick_recovery_requires_measured_open_jaws_and_zero_open_command"
        except (AttributeError, IndexError, TypeError, ValueError):
            return "empty_pick_recovery_gripper_state_is_unknown"
        return None

    def ensure_control_ready(self, stage):
        try:
            super().ensure_control_ready(stage)
        except r2.PlanningSafetyAbort as exc:
            # The frozen/shared numerical, observation and payload exceptions
            # are never caught as permission. Only this exact R6 pending-only
            # exception can be considered, after rechecking every other flag.
            if (exc.category != "manipulation_recovery_required" or
                    exc.reason != "unresolved_R6_manipulation_event:" + stage):
                raise
            problem = self._authorization_problem()
            if problem is not None:
                raise r2.PlanningSafetyAbort("recovery_authorization_invalid", problem) from exc
        else:
            # A disappeared request is not a free authorization, even if its
            # removal makes the parent consider the ordinary state ready.
            problem = self._authorization_problem()
            if problem is not None:
                raise r2.PlanningSafetyAbort("recovery_authorization_invalid", problem)

    def _require_action_color(self, action, stage):
        self.ensure_control_ready(stage)
        if not isinstance(action, dict) or action.get("color") != self._recovery_color:
            raise r2.PlanningSafetyAbort("recovery_action_color_mismatch",
                "Only the original interrupted pick target can be validated in this scope")

    def validate(self, positions, zone, start, yaw, action, yaw_overrides=None):
        self._require_action_color(action, "verified_empty_pick.validate")
        return super().validate(positions, zone, start, yaw, action, yaw_overrides)

    def _validate(self, positions, zone, start, yaw, action, overrides):
        self._require_action_color(action, "verified_empty_pick.complete_validate")
        return super()._validate(positions, zone, start, yaw, action, overrides)

    def choose(self):
        self.ensure_control_ready("verified_empty_pick.choose_refused")
        raise r2.PlanningSafetyAbort("recovery_validation_only",
            "This recovery scope cannot select or execute an ordinary task")
