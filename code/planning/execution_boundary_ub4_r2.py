"""Mission-level numerical abort boundaries, leaving frozen entry files intact.

The component API still returns False outside a mission.  Within one frozen
single-target call, a numerical fault is promoted to a distinct terminal signal
so that its ordinary retry loop cannot continue.  Only this known signal is
caught; unrelated programming errors still propagate.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import math
import time

import numpy as np

from execution_safety_ub4_9_r2 import numerical_abort_reason
from nav_v6 import SafetyReplan


_ACTIVE_MISSION = ContextVar("ub4_r2_active_mission", default=None)
_MISSING = object()
TERMINAL_CODE = "execution.numerical_abort"
SKIPPED_CODE = "execution.skipped_after_numerical_abort"


def _finite(value):
    number = float(value)
    return number if math.isfinite(number) else None


def _json_finite(value):
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return _finite(value)
    return value


class TerminalExecutionAbort(RuntimeError):
    """A known numerical fault terminates a mission, rather than retrying it."""

    def __init__(self, reason, where):
        self.reason, self.where = str(reason), str(where)
        super().__init__(f"{self.reason} at {self.where}")


@dataclass
class _MissionScope:
    env: object
    controller: object
    driver: object
    parent_entered: bool = False
    calls: list = field(default_factory=list)


class ExecutionBoundaryManager:
    """Install local wrappers around the current (R2) assembled entry stack."""

    def __init__(self):
        self.events = []

    def _check(self, env, driver, where):
        reason = numerical_abort_reason(env)
        if reason is None and getattr(driver, "_terminal_numerical_abort", False):
            reason = "latched_driver_numerical_abort"
        if reason is None:
            return None
        existing = getattr(env, "r2_numerical_abort_request", None)
        if isinstance(existing, dict):
            reason = existing.get("reason", reason)
        stop = getattr(env, "stop_wheels", None)
        if callable(stop):
            stop()
        if existing is None:
            env.r2_numerical_abort_request = {
                "reason": reason, "time_s": _finite(env.data.time)}
        checker = getattr(driver, "_r2_check_terminal_numerical_abort", None)
        if callable(checker):
            checker()
        scope = _ACTIVE_MISSION.get()
        if scope is not None and scope.env is env:
            raise TerminalExecutionAbort(reason, where)
        return reason

    def wrap_navigation(self, function):
        @wraps(function)
        def guarded_navigation(*args, **kwargs):
            env = args[0] if args else kwargs["env"]
            driver = args[1] if len(args) > 1 else kwargs["driver"]
            if self._check(env, driver, "navigate_to.before") is not None:
                return None, False
            try:
                result = function(*args, **kwargs)
            except SafetyReplan:
                # Covers nominal_motion_limits() in the frozen pre-planning
                # snapshot, before the driver's own route loop is entered.
                if self._check(env, driver, "navigate_to.safety_signal") is not None:
                    return None, False
                driver._recover_from_safety_replan()
                return None, False
            if self._check(env, driver, "navigate_to.after") is not None:
                return None, False
            return result
        return guarded_navigation

    @contextmanager
    def _guard_methods(self, scope):
        saved = []
        methods = (
            (scope.controller, ("pick", "place", "move_tool", "move_xy",
                                "set_gripper", "_wait_reach", "recover_for_retry")),
            (scope.driver, ("nominal_motion_limits", "plan_and_drive", "drive_to",
                            "turn_to", "back_up", "back_away_from", "move_to_clear_view")),
        )
        try:
            for obj, names in methods:
                for name in names:
                    original = getattr(obj, name, None)
                    if not callable(original):
                        continue
                    old_attribute = obj.__dict__.get(name, _MISSING)

                    def guarded(*args, _method=original, _name=name, **kwargs):
                        self._check(scope.env, scope.driver, f"{_name}.before")
                        scope.calls.append(_name)
                        result = _method(*args, **kwargs)
                        self._check(scope.env, scope.driver, f"{_name}.after")
                        return result

                    saved.append((obj, name, old_attribute))
                    setattr(obj, name, guarded)
            yield
        finally:
            for obj, name, old_attribute in reversed(saved):
                if old_attribute is _MISSING:
                    delattr(obj, name)
                else:
                    setattr(obj, name, old_attribute)

    def wrap_run_single(self, function):
        @wraps(function)
        def guarded_mission(*args, **kwargs):
            def argument(index, name, default=None):
                return args[index] if len(args) > index else kwargs.get(name, default)

            env, controller, driver = argument(0, "env"), argument(2, "ctrl"), argument(3, "driver")
            target, seq = argument(5, "target_color"), argument(7, "seq")
            mission_plan = argument(8, "mission_plan")
            scope = _MissionScope(env, controller, driver)
            started = time.perf_counter()
            before = {
                "simulated_task_s": _finite(env.data.time),
                "chassis_path_m": _finite(getattr(env, "chassis_distance_m", 0.)),
                "chassis_abs_turn_rad": _finite(getattr(env, "chassis_abs_turn_rad", 0.)),
            }
            token = _ACTIVE_MISSION.set(scope)
            try:
                with self._guard_methods(scope):
                    self._check(env, driver, "mission.before")
                    scope.parent_entered = True
                    result = function(*args, **kwargs)
                    self._check(env, driver, "mission.after")
                    return result
            except TerminalExecutionAbort as exc:
                event = {
                    "event": "mission_terminal_numerical_abort", "reason": exc.reason,
                    "where": exc.where, "time_s": _finite(env.data.time),
                    "target_color": target, "trial": seq,
                    "parent_mission_entered": scope.parent_entered,
                    "normal_action_calls_before_abort": list(scope.calls),
                    "ordinary_recovery_calls_before_abort": scope.calls.count("recover_for_retry"),
                    "ordinary_retry_after_abort": False,
                    "no_physics_step_or_payload_release_in_abort_handler": True,
                }
                self.events.append(event)
                metrics, unknown = {}, []
                after = {
                    "simulated_task_s": _finite(env.data.time),
                    "chassis_path_m": _finite(getattr(env, "chassis_distance_m", 0.)),
                    "chassis_abs_turn_rad": _finite(getattr(env, "chassis_abs_turn_rad", 0.)),
                }
                for key in before:
                    if before[key] is None or after[key] is None:
                        # The old writer requires summable fields.  Its output
                        # is explicitly marked unknown by annotate_report().
                        metrics[key] = 0.
                        unknown.append(key)
                    else:
                        metrics[key] = max(0., after[key] - before[key])
                reason = f"终端数值异常：{exc.reason}；位置={exc.where}；停止本次任务，不普通重试"
                attempts = [] if not scope.parent_entered else [{
                    "attempt": None, "success": False, "controller_success": False,
                    "visual_verification_success": False, "failure_reason": reason,
                    "control_log": [f"[numerical-abort] {reason}"],
                    "r2_terminal_execution": dict(event),
                }]
                record = {
                    "trial": seq, "target_color": target, "success": False,
                    "attempt_count": None if scope.parent_entered else 0,
                    "attempt_count_status": (
                        "unavailable_after_terminal_unwind; no fabricated retry count"
                        if scope.parent_entered else "preflight_abort_before_attempt"),
                    "attempts": attempts, "mission_plan": mission_plan,
                    "failure_reason": reason, "failure_code": TERMINAL_CODE,
                    "failure_stage": "numerical_terminal",
                    "recommended_recovery": "stop_preserve_state_and_diagnose",
                    "r2_terminal_execution": dict(event),
                    "r2_unknown_terminal_metrics": unknown,
                    "final_position_xyz": _json_finite(np.asarray(env.block_pos(target), dtype=float).tolist()),
                    "final_offset_m": None,
                    "elapsed_s": float(time.perf_counter() - started), **metrics,
                }
                return False, record
            finally:
                _ACTIVE_MISSION.reset(token)
        return guarded_mission

    def annotate_report(self, report):
        """Restore explicit terminal codes after legacy taxonomy annotation."""
        terminal_seen = False
        unknown = set()
        unknown_attempt_history = False
        for trial in report.get("trials", []):
            event = trial.get("r2_terminal_execution")
            if event:
                terminal_seen = True
                unknown.update(trial.get("r2_unknown_terminal_metrics", []))
                unknown_attempt_history = unknown_attempt_history or trial.get("attempt_count") is None
                code, label = TERMINAL_CODE, "终端数值异常，已停止完整任务"
            elif terminal_seen and not trial.get("success") and not trial.get("attempts"):
                code, label = SKIPPED_CODE, "数值终止后跳过，未执行后续目标"
                trial["failure_reason"] = label
            else:
                continue
            trial.update({
                "failure_code": code, "failure_stage": "numerical_terminal",
                "failure_label": label, "recommended_recovery": "stop_preserve_state_and_diagnose",
                "failure_trace": [code],
            })
            if event and trial.get("attempt_count") is None:
                trial["failure_trace_status"] = "terminal_event_only; frozen_local_attempt_history_unavailable"
            for attempt in trial.get("attempts", []):
                attempt.update({"failure_code": code, "failure_stage": "numerical_terminal",
                                "failure_label": label,
                                "recommended_recovery": "stop_preserve_state_and_diagnose"})
        failures = [trial for trial in report.get("trials", []) if not trial.get("success")]
        codes = dict(sorted(Counter(trial.get("failure_code", "task.unclassified") for trial in failures).items()))
        stages = dict(sorted(Counter(trial.get("failure_stage", "task") for trial in failures).items()))
        summary = report.setdefault("summary", {})
        summary["terminal_failure_counts"] = codes
        summary["failure_stage_counts"] = stages
        summary["r2_terminal_execution_abort_count"] = sum(
            bool(trial.get("r2_terminal_execution")) for trial in report.get("trials", []))
        summary["r2_skipped_after_terminal_count"] = sum(
            trial.get("failure_code") == SKIPPED_CODE for trial in report.get("trials", []))
        if unknown_attempt_history:
            summary["mean_attempts"] = None
            summary["mean_attempts_status"] = "unknown_after_terminal_unwind; not averaged over only known records"
        for key in unknown:
            summary[key] = None
        taxonomy = report.setdefault("failure_taxonomy", {})
        taxonomy["terminal_failure_counts"] = codes
        taxonomy["terminal_failure_stage_counts"] = stages
        unavailable_statistics = []
        if unknown_attempt_history:
            # The old taxonomy only sees the boundary's terminal record.  It
            # cannot know how many ordinary attempts preceded the fault inside
            # the unwound frozen frame, so its apparent zeros are not evidence.
            for key in ("recovery_attempts", "recovery_successes", "recovery_success_rate"):
                summary[key] = None
                taxonomy[key] = None
                unavailable_statistics.append(key)
            unavailable_statistics.append("mean_attempts")
            summary["r2_terminal_unknown_statistics"] = list(unavailable_statistics)
            taxonomy["recovery_statistics_status"] = "unknown_after_terminal_unwind; no fabricated zero counts"
        report["ub4_r2_execution_boundary"] = {
            "policy": "known_numerical_fault_terminates_mission_without_ordinary_retry",
            "component_false_return_contract_preserved_outside_mission": True,
            "unknown_attempt_count_not_fabricated": True,
            "unavailable_statistics": unavailable_statistics,
            "events": list(self.events),
        }
        return _json_finite(report)


def install_execution_boundaries(frozen_main):
    manager = ExecutionBoundaryManager()
    frozen_main.navigate_to = manager.wrap_navigation(frozen_main.navigate_to)
    frozen_main._run_single = manager.wrap_run_single(frozen_main._run_single)
    return manager
