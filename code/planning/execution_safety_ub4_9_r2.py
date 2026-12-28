"""Release-only execution hardening; the frozen U-B4.9-R1 files are untouched.

The contact adapter synchronizes derived MuJoCo contacts after a parking-policy
change without advancing time.  The controller adapter runs the existing
trajectory under a per-physical-step abort guard, rather than changing its IK,
motion tolerances, grasp criteria, friction values, or safety thresholds.
"""
from __future__ import annotations

from contextlib import contextmanager

import mujoco
import numpy as np

from config import BLOCK_HALF, CARRY_FRONT, LIFT_Z
from execution_observation_ub4_7 import ObservationControllerMixin


class ExecutionInterrupted(RuntimeError):
    """An existing latched event invalidates the current normal action."""


def numerical_abort_reason(env):
    """Pure shared check for arm/base guards, including finite solver resets."""
    data = env.data
    for name in ("qpos", "qvel", "ctrl"):
        values = getattr(data, name, None)
        if values is not None and not np.all(np.isfinite(values)):
            return f"nonfinite_{name}"
    if not np.isfinite(float(getattr(data, "time", 0.0))):
        return "nonfinite_time"
    if getattr(env, "r2_numerical_abort_request", None) is not None:
        return "latched_numerical_abort"
    warnings = getattr(data, "warning", None)
    if warnings is not None:
        for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"):
            if int(warnings[int(getattr(mujoco.mjtWarning, name))].number) > 0:
                return name
    return None


class ContactSnapshotSyncEnvMixin:
    """Keep contact-derived mechanics snapshots synchronized with parking state."""

    def _reset_dynamics_summary(self):
        super()._reset_dynamics_summary()
        self.r2_contact_refresh_count = 0
        self.r2_contact_refresh_sources = {}
        self.r2_execution_events = []
        self.r2_numerical_abort_request = None

    def _r2_refresh_contact_snapshot(self, source):
        # A numerical failure is terminal; do not step or attempt to repair it
        # by forwarding a non-finite state.
        numerical = numerical_abort_reason(self)
        if numerical is not None:
            if getattr(self, "r2_numerical_abort_request", None) is None:
                self.r2_numerical_abort_request = {
                    "reason": numerical, "source": source,
                    "time_s": float(self.data.time)}
            return
        before_time = float(self.data.time)
        before_qpos = self.data.qpos.copy()
        before_qvel = self.data.qvel.copy()
        mujoco.mj_forward(self.model, self.data)
        if (float(self.data.time) != before_time or
                not np.array_equal(self.data.qpos, before_qpos) or
                not np.array_equal(self.data.qvel, before_qvel)):
            raise RuntimeError("contact refresh unexpectedly changed physical state")
        self.r2_contact_refresh_count = getattr(self, "r2_contact_refresh_count", 0) + 1
        sources = getattr(self, "r2_contact_refresh_sources", {})
        sources[source] = sources.get(source, 0) + 1
        self.r2_contact_refresh_sources = sources

    def hold_chassis(self):
        before = int(getattr(self, "_hold_depth", 0))
        result = super().hold_chassis()
        if before == 0 and int(self._hold_depth) == 1:
            self._r2_refresh_contact_snapshot("hold_chassis")
        return result

    def release_chassis(self):
        before = int(getattr(self, "_hold_depth", 0))
        result = super().release_chassis()
        if before > 0 and int(self._hold_depth) == 0:
            self._r2_refresh_contact_snapshot("release_chassis")
        return result

    def ensure_chassis_released(self):
        before = int(getattr(self, "r2_contact_refresh_count", 0))
        result = super().ensure_chassis_released()
        # The parent's defensive depth-zero/backup-present branch restores the
        # parameters without calling release_chassis().  Cover that branch too.
        if result and int(getattr(self, "r2_contact_refresh_count", 0)) == before:
            self._r2_refresh_contact_snapshot("ensure_chassis_released")
        return result

    def r2_execution_safety_summary(self):
        return {
            "contact_snapshot_refresh_count": int(getattr(self, "r2_contact_refresh_count", 0)),
            "refresh_advances_time_or_changes_qpos_qvel": False,
            "events": list(getattr(self, "r2_execution_events", [])),
            "numerical_abort_latched": getattr(self, "r2_numerical_abort_request", None) is not None,
        }

    def contact_snapshot_sync_summary(self):
        return {
            "refresh_count": int(getattr(self, "r2_contact_refresh_count", 0)),
            "refresh_sources": dict(getattr(self, "r2_contact_refresh_sources", {})),
            "policy": "mj_forward_after_parking_parameter_change_without_physics_step",
            "refresh_advances_time_or_changes_qpos_qvel": False,
        }

    def r2_numerical_abort_reason(self):
        return numerical_abort_reason(self)


class _GuardedStepEnvProxy:
    """Preserve environment access, interrupting batched waits after one step."""

    def __init__(self, env, controller):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_controller", controller)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        if name in {"_env", "_controller"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)

    def step(self, n=1):
        for _ in range(int(n)):
            self._controller._r2_check_execution_event()
            self._env.step(1)
            self._controller._r2_guarded_physical_steps = getattr(
                self._controller, "_r2_guarded_physical_steps", 0) + 1
            self._controller._r2_check_execution_event()

    def carry_off(self):
        self._controller._r2_check_execution_event()
        self._controller._r2_before_recovery_release()
        return self._env.carry_off()


class InterruptibleControllerMixin:
    """Guard existing arm actions; only explicit recovery may bypass old loss."""

    def _r2_record(self, event):
        records = getattr(self.env, "r2_execution_events", None)
        if records is None:
            self.env.r2_execution_events = []
            records = self.env.r2_execution_events
        records.append({"time_s": float(getattr(self.env.data, "time", 0.0)), **event})

    def _r2_abort_reason(self):
        # MuJoCo can reset an unstable state to finite values internally.  A
        # BAD* warning therefore remains terminal even when qpos is finite.
        numerical = numerical_abort_reason(self.env)
        if numerical is not None:
            return "numerical_state_abort", numerical
        for field in ("state_confidence_abort_request", "state_estimation_abort_request"):
            request = getattr(self.env, field, None)
            if request is not None:
                detail = request.get("reason", field) if isinstance(request, dict) else field
                return "state_confidence_abort", detail
        payload = getattr(self.env, "payload_abort_request", None)
        allowed = getattr(self, "_r2_recovery_payload_request", None)
        if payload is not None and not (
                getattr(self, "_r2_recovery_depth", 0) > 0 and payload is allowed):
            detail = payload.get("reason", "payload_loss") if isinstance(payload, dict) else "payload_loss"
            return "payload_loss_abort", detail
        return None

    def _r2_stop_normal_motion(self):
        stop = getattr(self.env, "stop_wheels", None)
        if stop is not None:
            stop()
        # Request hold at measured joint positions.  Never zero actual
        # velocities, teleport qpos, release the gripper, or advance time here.
        positions = getattr(self.env, "qpos_arm", None)
        if positions is not None:
            q = np.asarray(positions(), dtype=float)
            if np.all(np.isfinite(q)):
                self._set_arm_ctrl(q)

    def _r2_check_execution_event(self):
        reason = self._r2_abort_reason()
        if reason is None:
            return
        kind, detail = reason
        if getattr(self, "_r2_recovery_depth", 0) > 0:
            self._r2_recovery_interrupted = True
        if kind == "numerical_state_abort":
            self.env.r2_numerical_abort_request = {
                "reason": detail, "time_s": float(getattr(self.env.data, "time", 0.0))}
        detection_step = int(getattr(self.env, "_step_count", getattr(self.env, "steps", 0)))
        self._r2_stop_normal_motion()
        self._r2_record({
            "event": "arm_execution_interrupted", "reason": kind, "detail": detail,
            "operation": getattr(self, "_r2_operation", "unknown"),
            "controlled_recovery": bool(getattr(self, "_r2_recovery_depth", 0)),
            "additional_steps_after_detection": 0,
            "detected_at_physics_step": detection_step,
            "stop_command_at_physics_step": int(getattr(
                self.env, "_step_count", getattr(self.env, "steps", 0))),
            "response": "stop_wheels_and_hold_measured_arm_target",
        })
        raise ExecutionInterrupted(f"{kind}: {detail}")

    def _r2_required_recovery_result(self, operation, result):
        if (getattr(self, "_r2_recovery_depth", 0) > 0 and result is False and
                operation in {"move_tool", "move_xy", "wait_reach", "set_gripper"}):
            self._r2_recovery_interrupted = True
            self._r2_stop_normal_motion()
            self._r2_record({"event": "required_recovery_action_failed",
                "operation": operation, "reason": "required_action_returned_false",
                "response": "stop_reset_before_any_further_release_or_motion"})
            raise ExecutionInterrupted(f"required recovery action failed: {operation}")
        return result

    def _r2_before_recovery_release(self):
        if getattr(self, "_r2_recovery_depth", 0) <= 0:
            return
        target = getattr(self, "_r2_recovery_target_color", None)
        point = None if target is None else np.asarray(self.env.block_pos(target), dtype=float)
        safe = bool(point is not None and np.all(np.isfinite(point)) and
                    point[2] <= BLOCK_HALF + .015)
        self._r2_record({"event": "safe_release_precondition", "verified": safe,
                         "target_color": target,
                         "block_z_m": None if point is None else float(point[2]),
                         "maximum_low_release_center_z_m": BLOCK_HALF + .015})
        if not safe:
            self._r2_recovery_interrupted = True
            self._r2_stop_normal_motion()
            raise ExecutionInterrupted("safe reset must not release a high or unobserved payload")
        self._r2_recovery_release_checked = True

    def _r2_run_guarded(self, operation, function, failure):
        # The outermost public action catches the interruption.  Nested arm
        # calls propagate it, preventing a failed segment from being treated as
        # a tolerable tracking error by an enclosing pick/place sequence.
        if getattr(self, "_r2_operation_depth", 0) > 0:
            self._r2_check_execution_event()
            result = function()
            self._r2_check_execution_event()
            return self._r2_required_recovery_result(operation, result)
        original_env = self.env
        counts = getattr(self, "_r2_guarded_action_counts", {})
        counts[operation] = counts.get(operation, 0) + 1
        self._r2_guarded_action_counts = counts
        self._r2_operation_depth = 1
        self._r2_operation = operation
        self._r2_last_interruption = None
        self.env = _GuardedStepEnvProxy(original_env, self)
        try:
            self._r2_check_execution_event()
            result = function()
            self._r2_check_execution_event()
            return self._r2_required_recovery_result(operation, result)
        except ExecutionInterrupted as exc:
            self._r2_last_interruption = str(exc)
            return failure(str(exc)) if callable(failure) else failure
        finally:
            self.env = original_env
            self._r2_operation_depth = 0
            self._r2_operation = None

    def move_tool(self, *args, **kwargs):
        if getattr(self, "_r2_recovery_depth", 0) > 0 and isinstance(self, ObservationControllerMixin):
            # The old mixin checks the payload latch only after the full move.
            # During explicit recovery our per-step guard is authoritative;
            # retain the latch, bypass only that unconditional late check.
            method = super(ObservationControllerMixin, self).move_tool
        else:
            method = super().move_tool
        result = self._r2_run_guarded("move_tool", lambda: method(*args, **kwargs), False)
        if result is False and kwargs.get("log") is not None:
            message = getattr(self, "_r2_last_interruption", None)
            if message:
                kwargs["log"](f"[execution-safety] {message}")
        return result

    def move_xy(self, *args, **kwargs):
        method = super().move_xy
        return self._r2_run_guarded("move_xy", lambda: method(*args, **kwargs), False)

    def _wait_reach(self, *args, **kwargs):
        method = super()._wait_reach
        return self._r2_run_guarded("wait_reach", lambda: method(*args, **kwargs), False)

    def set_gripper(self, *args, **kwargs):
        method = super().set_gripper
        def execute():
            ratio = args[0] if args else kwargs.get("ratio", 0.)
            if float(ratio) <= 0.:
                self._r2_before_recovery_release()
            return method(*args, **kwargs)
        return self._r2_run_guarded("set_gripper", execute, False)

    def pick(self, *args, **kwargs):
        method = super().pick
        return self._r2_run_guarded("pick", lambda: method(*args, **kwargs),
            lambda reason: (False, [f"[execution-safety] 抓取中止：{reason}"]))

    def place(self, *args, **kwargs):
        method = super().place
        return self._r2_run_guarded("place", lambda: method(*args, **kwargs),
            lambda reason: (False, [f"[execution-safety] 放置中止：{reason}"]))

    @contextmanager
    def controlled_recovery(self, reason):
        """Explicitly allow only the existing payload-loss latch during reset.

        This never acknowledges/clears an event automatically.  A new payload
        latch, numerical failure, or state-confidence event still interrupts.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("controlled recovery requires an explicit reason")
        depth = getattr(self, "_r2_recovery_depth", 0)
        previous = getattr(self, "_r2_recovery_payload_request", None)
        if depth == 0:
            self._r2_recovery_interrupted = False
            self._r2_recovery_release_checked = False
            self._r2_recovery_payload_request = getattr(self.env, "payload_abort_request", None)
            self._r2_record({"event": "controlled_recovery_enter", "reason": reason,
                             "payload_latch_present": self._r2_recovery_payload_request is not None})
        self._r2_recovery_depth = depth + 1
        try:
            yield
        finally:
            self._r2_recovery_depth -= 1
            if depth == 0:
                self._r2_recovery_payload_request = previous
                self._r2_record({"event": "controlled_recovery_exit", "reason": reason,
                                 "interrupted": bool(self._r2_recovery_interrupted),
                                 "payload_latch_still_present": getattr(self.env, "payload_abort_request", None) is not None})

    def recover_for_retry(self, target_color, block_top_z):
        # Skip only the old ObservationControllerMixin's unconditional payload
        # clear.  Its next method retains V2 failure-policy logging and the
        # original physical safe-reset trajectory.
        if isinstance(self, ObservationControllerMixin):
            method = super(ObservationControllerMixin, self).recover_for_retry
        else:
            method = super().recover_for_retry
        previous_payload = getattr(self.env, "payload_abort_request", None)
        previous_target = getattr(self, "_r2_recovery_target_color", None)
        self._r2_recovery_target_color = target_color
        try:
            with self.controlled_recovery("safe_reset_reobserve_replan"):
                lines = self._r2_run_guarded("recover_for_retry",
                    lambda: method(target_color, block_top_z),
                    lambda reason: [f"[execution-safety] 安全恢复中止：{reason}"])
        finally:
            self._r2_recovery_target_color = previous_target
        lines = list(lines or [])
        # Verify the reset rather than treating an attempted recovery as a
        # successful one.  A loss latch is acknowledged only after safe retreat.
        tool = np.asarray(self.env.tool_pos(), dtype=float)
        base = np.asarray(self.env.arm_base_world(), dtype=float)
        block = np.asarray(self.env.block_pos(target_color), dtype=float)
        abort = self._r2_abort_reason()
        acceptable_latch = bool(abort is None or (
            previous_payload is not None and abort[0] == "payload_loss_abort" and
            getattr(self.env, "payload_abort_request", None) is previous_payload))
        verified = bool(
            not getattr(self, "_r2_recovery_interrupted", True) and
            getattr(self, "_r2_recovery_release_checked", False) and
            np.all(np.isfinite(tool)) and np.all(np.isfinite(block)) and
            acceptable_latch and
            self.env.carry_offset() is None and not self.env.holding and
            tool[2] >= LIFT_Z - 0.02 and
            np.linalg.norm(tool[:2] - base[:2]) <= CARRY_FRONT + 0.035 and
            block[2] <= BLOCK_HALF + 0.015)
        self._r2_record({"event": "safe_reset_postcondition", "verified": verified,
                         "target_color": target_color})
        if verified and previous_payload is not None and (
                getattr(self.env, "payload_abort_request", None) is previous_payload):
            clear = getattr(self.env, "clear_payload_abort", None)
            if clear is not None and clear():
                self._r2_record({"event": "payload_loss_acknowledged_after_verified_reset"})
                lines.append("[execution-safety] 安全复位后置条件通过，已显式确认载荷失效事件")
        elif previous_payload is not None:
            lines.append("[execution-safety] 安全复位后置条件未通过，保留载荷失效锁存")
        return lines

    def execution_safety_summary(self):
        events = list(getattr(self.env, "r2_execution_events", []))
        interruptions = [event for event in events if event.get("event") == "arm_execution_interrupted"]
        reasons = {}
        for event in interruptions:
            reason = event["reason"]
            reasons[reason] = reasons.get(reason, 0) + 1
        resets = [event for event in events if event.get("event") == "safe_reset_postcondition"]
        return {
            "policy": "per_physical_step_guard_of_frozen_arm_trajectories",
            "guarded_action_counts": dict(getattr(self, "_r2_guarded_action_counts", {})),
            "guarded_physical_steps": int(getattr(self, "_r2_guarded_physical_steps", 0)),
            "interruption_count": len(interruptions), "interruption_reasons": reasons,
            "controlled_reset_attempts": len(resets),
            "controlled_reset_postcondition_passes": sum(bool(event["verified"]) for event in resets),
            "events": events,
            "numerical_abort_latched": getattr(self.env, "r2_numerical_abort_request", None) is not None,
            "payload_abort_latched": getattr(self.env, "payload_abort_request", None) is not None,
            "state_confidence_abort_latched": getattr(self.env, "state_confidence_abort_request", None) is not None,
        }
