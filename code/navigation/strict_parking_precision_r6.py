"""Explicit one-call failed-probe precision scope; ordinary navigation unchanged.

This only tightens inputs to the original driver. A turn tol of5mrad still
has the ORIGINAL25mrad settling slack and10mrad final slack: it is not a
guarantee of5mrad actual yaw. The original full actual-action gate remains
mandatory. drive_to timeout20s is not a whole-operation deadline; its final
original turn_to can use its original25s timeout. No extra turn is added.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import asdict
import inspect
import json
import math
from threading import get_ident

from nav import KinematicDriver
from nav_ub4_9_r2 import RouteSpeedContract
from task_search_ub4_9_r2 import exact_key

POLICY = {
    "version": "failed_probe_existing_single_precision_tighter_inputs_v1",
    "integration_scope": "only_existing_failed_probe_alternative_precision_call",
    "position_tol_argument_m": .005,
    "maximum_turn_tol_argument_rad": .005,
    "original_turn_settle_slack_rad": .025,
    "original_turn_final_slack_rad": .010,
    "original_final_yaw_acceptance_upper_bound_rad": .040,
    "actual_yaw5mrad_guaranteed": False,
    "drive_to_timeout_argument_s": 20.,
    "original_final_turn_timeout_s": 25.,
    "whole_operation_deadline_s": None,
    "authorization_expires": "when_the_one_synchronous_parent_drive_to_returns_or_raises",
    "scope_bindings_rechecked_at": "native_drive_and_each_turn_entry_and_return",
    "additional_explicit_outer_drive_or_terminal_turn_calls": 0,
    "internal_native_turn_count_can_change_with_stricter_input": True,
    "original_route_pick_and_fine_operation_budgets_changed": False,
    "original_gains_force_caps_models_feedback_and_safety_gates_changed": False,
    "original_complete_actual_action_validation_still_required": True,
}
TOKEN_ATTRIBUTE = "_r6_failed_probe_strict_precision_token"
_ACTIVE = ContextVar("_r6_failed_probe_strict_precision", default=None)
_TURN_SIGNATURE = inspect.signature(KinematicDriver.turn_to)
_DRIVE_SIGNATURE = inspect.signature(KinematicDriver.drive_to)
_MISSING = object()


class PrecisionScopeRejected(ValueError):
    """An ordinary scope/identity refusal, never a physical-safety verdict."""


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PrecisionScopeRejected("finite native numeric input required")
    return float(value)


def _xy(value):
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise PrecisionScopeRejected("finite two-coordinate goal required")
    return tuple(_number(item) for item in value)


def _contract_key(contract):
    if type(contract) is not RouteSpeedContract:
        raise PrecisionScopeRejected("the existing native immutable route contract is required")
    if type(contract.index) is not int or contract.index <= 0 or contract.holding is not False:
        raise PrecisionScopeRejected("a positive indexed empty native route contract is required")
    for name in ("profile_linear_limit_mps", "profile_angular_limit_rps",
                 "evaluated_linear_limit_mps", "evaluated_angular_limit_rps"):
        if _number(getattr(contract, name)) <= 0.:
            raise PrecisionScopeRejected("positive finite original speed limits required")
    for name in ("recommendation", "feedback_scale", "transport_scale"):
        if not 0. < _number(getattr(contract, name)) <= 1.:
            raise PrecisionScopeRejected("original route scales must remain in(0,1]")
    try:
        return json.dumps(asdict(contract), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PrecisionScopeRejected("nonfinite or unknown native route contract") from exc


def _event(driver, row):
    # Metadata must never replace an inherited exception or motion result.
    try:
        rows = getattr(driver, "_r6_strict_precision_events", None)
        if rows is None:
            rows = []; driver._r6_strict_precision_events = rows
        if isinstance(rows, list) and len(rows) < 64:
            rows.append(row)
    except Exception:
        return


def _metadata_time(env):
    try:
        return _number(env.data.time)
    except (PrecisionScopeRejected, AttributeError, TypeError):
        return None


def _reject(driver, reason, token=None):
    # A known higher-priority callback is never caught or translated. On a
    # foreign/missing token, at least retain the original driver entry guard.
    if isinstance(token, _Token):
        token.invalid_reason = token.invalid_reason or reason
    guard = getattr(driver, "_r2_motion_entry_rejected", None)
    if callable(guard) and guard():
        return False  # Retain THIS driver's original numerical refusal first.
    if isinstance(token, _Token) and token.driver is driver:
        token.higher_priority_check()
    stop = getattr(getattr(driver, "env", None), "stop_wheels", None)
    if callable(stop):
        stop()
    _event(driver, {"event": "strict_precision_scope_refused", "reason": reason,
                    "physical_unsafety_inferred": False})
    return False


class _Token:
    def __init__(self, driver, goal, yaw, higher_priority_check):
        self.driver, self.env = driver, driver.env
        self.contract = driver.route_speed_contract
        self.contract_key = _contract_key(self.contract)
        self.goal_object, self.goal_xy, self.goal_yaw = goal, _xy(goal), _number(yaw)
        self.higher_priority_check = higher_priority_check
        self.mission = getattr(self.env, "r6_task_context", None)
        if not isinstance(self.mission, dict):
            raise PrecisionScopeRejected("the current native mission context is required")
        self.plan = self.mission.get("mission_plan")
        self.color = self.mission.get("target_color")
        if (self.color not in ("red", "blue", "yellow") or not isinstance(self.plan, dict)
                or self.plan.get("color") != self.color):
            raise PrecisionScopeRejected("same-color current native mission plan required")
        self.plan_key = exact_key(self.plan)
        self.owner_thread = get_ident()
        self.start_s = _number(self.env.data.time)
        self.last_s = self.start_s
        self.live, self.claimed, self.in_drive = True, False, False
        self.invalid_reason = None
        self.turn_count = 0

    def verify(self, driver, *, inside=False):
        # The owning callback is an existing no-query priority gate, e.g.
        # bounded_failed_probe_replan.checked_empty. It must raise its own
        # original numerical/state/payload signal; we never catch it.
        if driver is not self.driver or getattr(driver, "env", None) is not self.env:
            raise PrecisionScopeRejected("foreign driver or environment token")
        self.higher_priority_check()
        if (not self.live or self.invalid_reason is not None or _ACTIVE.get() is not self
                or getattr(driver, TOKEN_ATTRIBUTE, None) is not self
                or driver is not self.driver or getattr(driver, "env", None) is not self.env
                or get_ident() != self.owner_thread
                or getattr(driver, "route_speed_contract", None) is not self.contract
                or _contract_key(self.contract) != self.contract_key
                or getattr(self.env, "r6_task_context", None) is not self.mission
                or self.mission.get("target_color") != self.color
                or self.mission.get("mission_plan") is not self.plan
                or exact_key(self.plan) != self.plan_key
                or getattr(self.env, "holding", _MISSING) is not False
                or getattr(self.env, "_carry", _MISSING) is not None
                or _xy(self.goal_object) != self.goal_xy
                or (inside and not self.in_drive)):
            raise PrecisionScopeRejected("scope driver/environment/contract/lifetime/goal identity changed")
        now = _number(self.env.data.time)
        if now < self.start_s or now < self.last_s:
            raise PrecisionScopeRejected("scope native clock moved backwards")
        self.last_s = now


def _current_token(driver):
    active, attached = _ACTIVE.get(), getattr(driver, TOKEN_ATTRIBUTE, None)
    if active is None and attached is None:
        return None
    if not isinstance(active, _Token) or attached is not active:
        raise PrecisionScopeRejected("unknown foreign copied or expired precision token")
    return active


class StrictPrecisionTurnMixin:
    """First driver mixin; no token means exact original parent dispatch."""
    def drive_to(self, *args, **kwargs):
        try:
            token = _current_token(self)
        except PrecisionScopeRejected as exc:
            return _reject(self, str(exc), _ACTIVE.get())
        if token is None:
            return super().drive_to(*args, **kwargs)
        try:
            token.verify(self)
            if token.claimed:
                raise PrecisionScopeRejected("a precision scope owns exactly one native drive_to")
            bound = _DRIVE_SIGNATURE.bind(self, *args, **kwargs)
            if (bound.arguments.get("goal_xy") is not token.goal_object
                    or _number(bound.arguments.get("goal_yaw")) != token.goal_yaw
                    or bound.arguments.get("tol") != .005 or bound.arguments.get("timeout") != 20.):
                raise PrecisionScopeRejected("scope drive arguments differ from the one authorized precision")
            token.claimed = token.in_drive = True
        except PrecisionScopeRejected as exc:
            return _reject(self, str(exc), token)
        try:
            # Every inherited R2/R4/R5/R6 guard and the original drive kernel
            # still execute; their exceptions and return objects are retained.
            result = super().drive_to(*args, **kwargs)
            try:
                token.verify(self, inside=True)
            except PrecisionScopeRejected as exc:
                return _reject(self, str(exc), token)
            return result
        finally:
            token.in_drive = False

    def turn_to(self, *args, **kwargs):
        try:
            token = _current_token(self)
        except PrecisionScopeRejected as exc:
            return _reject(self, str(exc), _ACTIVE.get())
        if token is None:
            return super().turn_to(*args, **kwargs)
        try:
            token.verify(self, inside=True)
            bound = _TURN_SIGNATURE.bind(self, *args, **kwargs)
            original_tol = _number(bound.arguments.get("tol", .06))
            if original_tol <= 0.:
                raise PrecisionScopeRejected("positive original turn tolerance required")
            bound.arguments["tol"] = min(original_tol, .005)
            token.turn_count += 1
        except PrecisionScopeRejected as exc:
            return _reject(self, str(exc), token)
        result = super().turn_to(*bound.args[1:], **bound.kwargs)
        try:
            token.verify(self, inside=True)
        except PrecisionScopeRejected as exc:
            return _reject(self, str(exc), token)
        return result


def strict_failed_probe_precision(driver, goal_xy, *, goal_yaw, higher_priority_check):
    """Replace only one ALREADY-BUDGETED failed-probe fine drive_to call.

    This function does not validate or grant a complete action. The caller
    keeps its existing pre/post full validation, exact route contract checks,
    false-motion revalidation, one-fine-per-route counter and stop policy.
    ``higher_priority_check`` must be the existing no-motion/no-query guard.
    """
    if not callable(higher_priority_check):
        return _reject(driver, "existing higher-priority callback required")
    higher_priority_check()
    existing = _ACTIVE.get()
    if existing is not None or getattr(driver, TOKEN_ATTRIBUTE, None) is not None:
        return _reject(driver, "nested or stale precision scope refused", existing)
    if not isinstance(driver, StrictPrecisionTurnMixin):
        return _reject(driver, "driver must include the strict turn mixin")
    try:
        token = _Token(driver, goal_xy, goal_yaw, higher_priority_check)
    except (PrecisionScopeRejected, TypeError, AttributeError) as exc:
        return _reject(driver, str(exc))
    handle = _ACTIVE.set(token)
    setattr(driver, TOKEN_ATTRIBUTE, token)
    event = {"event": "single_failed_probe_strict_precision", "position_tol_argument_m": .005,
        "maximum_turn_tol_argument_rad": .005, "original_final_yaw_acceptance_upper_bound_rad": .040,
        "drive_timeout_argument_s": 20., "original_final_turn_timeout_s": 25.,
        "whole_operation_deadline_claimed": False, "full_action_qualification_granted": False,
        "additional_explicit_outer_drive_or_terminal_turn_calls": 0,
        "internal_native_turn_count_can_change_with_stricter_input": True,
        "original_route_pick_and_fine_operation_budgets_changed": False}
    result = None
    try:
        result = driver.drive_to(goal_xy, goal_yaw=goal_yaw, tol=.005, timeout=20.)
        return result
    finally:
        event.update(parent_drive_invocations=int(token.claimed), internal_native_turn_calls=token.turn_count,
            invalid_scope_reason=token.invalid_reason, returned_true=result is True,
            started_time_s=token.start_s, finished_time_s=_metadata_time(token.env))
        token.live = token.in_drive = False
        try:
            setattr(driver, TOKEN_ATTRIBUTE, None)
        finally:
            _ACTIVE.reset(handle)
        _event(driver, event)
