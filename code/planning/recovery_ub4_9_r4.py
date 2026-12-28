"""R4-only final empty-grasp reset, delegating every motion to frozen R2.

This adapter does not repeat grasp attempts, alter the trial result, change a
mechanics threshold, or use object truth to infer whether a payload is held.
It closes the previously uncovered final-failed-attempt/empty-carry branch.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import wraps
import math
import time

import numpy as np

from config import BLOCK_TOP, CARRY_FRONT, LIFT_Z
from execution_safety_ub4_9_r2 import numerical_abort_reason


_MISSING = object()
_LATCH = "r4_final_failure_recovery_abort_request"


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _steps(env):
    value = getattr(env, "_step_count", getattr(env, "steps", None))
    return None if value is None else int(value)


def _state_stop_reason(env, driver, record=None):
    """Read-only: unknown/nonfinite/terminal state never authorizes a reset."""
    data = getattr(env, "data", None)
    if data is None:
        return "unknown_simulation_data"
    for name in ("qpos", "qvel", "ctrl"):
        values = getattr(data, name, None)
        if values is None or np.asarray(values).size == 0:
            return f"unknown_{name}"
    if getattr(data, "time", None) is None:
        return "unknown_time"
    numerical = numerical_abort_reason(env)
    if numerical is not None:
        return f"numerical:{numerical}"
    if getattr(driver, "_terminal_numerical_abort", False):
        return "numerical:latched_driver_numerical_abort"
    for name in ("state_confidence_abort_request", "state_estimation_abort_request"):
        if getattr(env, name, None) is not None:
            return name
    if record is not None:
        if record.get("r2_terminal_execution"):
            return "terminal_execution_record"
        if record.get("r2_unknown_terminal_metrics"):
            return "unknown_terminal_metrics"
        if record.get("failure_stage") == "numerical_terminal":
            return "numerical_terminal_record"
        if "numerical_abort" in str(record.get("failure_code", "")):
            return "numerical_terminal_code"
        if record.get("attempt_count", _MISSING) in (_MISSING, None):
            return "unknown_terminal_attempt_count"
    return None


class FinalFailureRecoveryManager:
    """Append a measured reset result; never relabel a failed manipulation."""

    def __init__(self):
        self.events = []

    @staticmethod
    def _stop(controller, env):
        data = getattr(env, "data", None)
        qpos = getattr(data, "qpos", None)
        stop = getattr(controller, "_r2_stop_normal_motion", None)
        if callable(stop) and qpos is not None and np.all(np.isfinite(qpos)):
            stop()
        elif callable(getattr(env, "stop_wheels", None)):
            env.stop_wheels()

    def _block(self, event, env, controller, reason):
        event.update(status="blocked", verified=False, stop_reason=str(reason))
        setattr(env, _LATCH, {"reason": str(reason), "target_color": event["target_color"],
                             "time_s": _number(getattr(getattr(env, "data", None), "time", None))})
        self._stop(controller, env)

    @staticmethod
    def _postcondition(env, controller, driver, event_start, target):
        stop_reason = _state_stop_reason(env, driver)
        # Do not inspect derived poses after a terminal/unknown state.
        if stop_reason is not None:
            return {"verified": False, "stop_reason": stop_reason}
        tool = np.asarray(env.tool_pos(), dtype=float)
        base = np.asarray(env.arm_base_world(), dtype=float)
        finite_pose = bool(tool.shape == (3,) and base.shape == (3,) and
                           np.all(np.isfinite(tool)) and np.all(np.isfinite(base)))
        fresh_events = list(getattr(env, "r2_execution_events", []))[event_start:]
        reset_events = [row for row in fresh_events if
                        row.get("event") == "safe_reset_postcondition" and
                        row.get("target_color") == target]
        parent_verified = bool(reset_events and reset_events[-1].get("verified") is True)
        reach = float(np.linalg.norm(tool[:2] - base[:2])) if finite_pose else None
        height = float(tool[2]) if finite_pose else None
        holding = getattr(env, "holding", _MISSING)
        empty = bool(isinstance(holding, (bool, np.bool_)) and not holding and
                     env.carry_offset() is None)
        interrupted = bool(getattr(controller, "_r2_recovery_interrupted", True))
        abort = controller._r2_abort_reason()
        verified = bool(parent_verified and finite_pose and empty and not interrupted and
                        abort is None and height >= LIFT_Z - .02 and
                        reach <= CARRY_FRONT + .035)
        return {"verified": verified,
                "parent_safe_reset_postcondition_verified": parent_verified,
                "parent_postcondition_event_count": len(reset_events),
                "recovery_interrupted": interrupted, "empty_parent_carry_state": empty,
                "controller_abort_reason": None if abort is None else list(abort),
                "tool_z_m": height, "planar_arm_reach_m": reach,
                "minimum_tool_z_m": LIFT_Z - .02,
                "maximum_planar_arm_reach_m": CARRY_FRONT + .035,
                "finite_measured_poses": finite_pose}

    def wrap_run_single(self, function):
        @wraps(function)
        def run(*args, **kwargs):
            def arg(index, name):
                return args[index] if len(args) > index else kwargs[name]

            env, ctrl, driver = arg(0, "env"), arg(2, "ctrl"), arg(3, "driver")
            target = arg(5, "target_color")
            # Unexpected exceptions from the original mission are not a normal
            # failed-grasp signal: propagate them without attempting recovery.
            success, record = function(*args, **kwargs)
            event = {"event": "final_failure_recovery", "target_color": target,
                     "requested": False, "method_invoked": False, "verified": False,
                     "status": "not_required", "original_success": bool(success),
                     "original_failure_reason": record.get("failure_reason"),
                     "original_failure_code": record.get("failure_code"),
                     "original_attempt_count": record.get("attempt_count"),
                     "additional_grasp_attempts": 0,
                     "payload_state_source": "parent_holding_and_carry_offset_only"}
            self.events.append(event)
            if success:
                event["not_required_reason"] = "parent_mission_succeeded"
                return success, record
            before_steps = _steps(env)
            before_time = _number(getattr(getattr(env, "data", None), "time", None))
            event.update(requested=True, start_physics_step=before_steps,
                         start_time_s=before_time)
            started = time.perf_counter()
            try:
                reason = _state_stop_reason(env, driver, record)
                if reason is not None:
                    self._block(event, env, ctrl, reason)
                    return success, record
                holding = getattr(env, "holding", _MISSING)
                if not isinstance(holding, (bool, np.bool_)):
                    self._block(event, env, ctrl, "unknown_parent_holding_state")
                    return success, record
                # Never release or reset a still-held/registered payload here;
                # the original parent's existing loaded recovery remains intact.
                if holding or env.carry_offset() is not None:
                    event.update(requested=False, status="not_required",
                                 not_required_reason="parent_still_has_payload")
                    return success, record
                if getattr(env, _LATCH, None) is not None:
                    self._block(event, env, ctrl, "prior_final_failure_recovery_not_verified")
                    return success, record
                required = ("recover_for_retry", "_r2_abort_reason", "_r2_run_guarded")
                if any(not callable(getattr(ctrl, name, None)) for name in required):
                    self._block(event, env, ctrl, "unknown_or_unguarded_recovery_controller")
                    return success, record
                event_start = len(getattr(env, "r2_execution_events", []))
                event.update(method_invoked=True, status="executing")
                # The frozen R2 routine performs its existing step guards,
                # controlled low release and physical retraction. No new path,
                # tolerance, release policy or trial-lift rule is introduced.
                event["recovery_log"] = list(ctrl.recover_for_retry(target, BLOCK_TOP) or [])
                post = self._postcondition(env, ctrl, driver, event_start, target)
                event["postcondition"] = post
                if post["verified"]:
                    event.update(status="verified", verified=True)
                else:
                    self._block(event, env, ctrl,
                                post.get("stop_reason", "safe_reset_postcondition_not_verified"))
                return success, record
            except BaseException as exc:
                event["exception_type"] = type(exc).__name__
                try:
                    self._block(event, env, ctrl, "exception_during_final_failure_recovery")
                except BaseException as stop_exc:
                    event["stop_exception_type"] = type(stop_exc).__name__
                raise
            finally:
                # Successful trials and failed-but-still-loaded trials remain
                # byte-for-byte compatible with the parent's trial contract.
                # Only an actual request/blocked empty-reset adds trial data.
                if event["requested"]:
                    record["final_failure_recovery"] = event
                after_steps = _steps(env)
                after_time = _number(getattr(getattr(env, "data", None), "time", None))
                event.update(end_physics_step=after_steps, end_time_s=after_time,
                             wall_s=float(time.perf_counter() - started),
                             physical_steps=(None if before_steps is None or after_steps is None
                                             else after_steps - before_steps),
                             simulated_s=(None if before_time is None or after_time is None
                                          else after_time - before_time))
        return run

    def wrap_choose_target(self, function):
        @wraps(function)
        def choose(*args, **kwargs):
            env = args[0] if args else kwargs["env"]
            latch = getattr(env, _LATCH, None)
            if latch is not None:
                return None, {"_r4_final_failure_recovery_abort": deepcopy(latch),
                              "_terminal_category": "final_failure_recovery_not_verified",
                              "_normal_task_search_executed": False}
            return function(*args, **kwargs)
        return choose

    def summary(self):
        events = deepcopy(self.events)
        return {"policy": "guarded_parent_reset_after_final_normal_empty_grasp_failure",
                "parent_postcondition_event": "safe_reset_postcondition.verified",
                "parent_summary_key": "controlled_reset_postcondition_passes",
                "minimum_tool_z_m": LIFT_Z - .02,
                "maximum_planar_arm_reach_m": CARRY_FRONT + .035,
                "mechanics_and_safety_thresholds_changed": False,
                "additional_grasp_attempts": 0,
                "payload_state_inferred_from_object_truth": False,
                "events": events,
                "statuses": dict(Counter(row["status"] for row in events)),
                "requested_count": sum(row["requested"] for row in events),
                "method_invoked_count": sum(row["method_invoked"] for row in events),
                "verified_count": sum(row["verified"] for row in events)}


def install_final_failure_recovery(frozen_main):
    """Install after assembling R4 controller and the unchanged R3 selector."""
    existing = getattr(frozen_main, "_r4_final_failure_recovery_manager", None)
    if existing is not None:
        return existing
    manager = FinalFailureRecoveryManager()
    frozen_main._run_single = manager.wrap_run_single(frozen_main._run_single)
    frozen_main.choose_target = manager.wrap_choose_target(frozen_main.choose_target)
    frozen_main._r4_final_failure_recovery_manager = manager
    return manager
