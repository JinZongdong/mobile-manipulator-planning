"""One bounded precision correction inside the original native pick navigation.

The owning entry explicitly scopes ONLY its injected whole-parent navigation
callback. Alternative recovery routes run outside that callback and retain
their own budgets. This component never installs a hook, selects a parking
candidate, changes a mission, adds a pick attempt, or returns navigation success.
The complete parent navigation must still run its actual IK, singularity,
joint-margin and clearance checks after the driver's return.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from pick_navigation_recovery_r6 import (
    HigherPrioritySafetyAbort, key, qualified_record, remaining_matches,
    require_empty, require_higher_clear, robot_state, xy,
)


SCOPE_ATTRIBUTE = "_r6_native_pick_arrival_precision_scope"
PRECISION_POLICY = {
    "version": "native_verified_pick_goal_single_precision_v1",
    "maximum_precision_per_whole_parent_navigation": 1,
    "position_tolerance_m": .02,
    "timeout_s": 20.,
    "maximum_target_shift_m": .08,
    "full_parent_action_validation_before_precision": True,
    "full_observed_scene_must_remain_position_identical": True,
    "same_route_speed_contract_object_required": True,
    "parent_actual_navigation_gates_still_required": True,
    "new_parking_candidates_or_native_retry_increments": False,
}
_COLORS = frozenset(("red", "blue", "yellow"))
_MECHANICS = frozenset(("stable", "ustable", "zmp"))


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.floating)):
        raise ValueError("A finite real scalar is required")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("A finite real scalar is required")
    return result


def _compact(env, main):
    tool, base = np.asarray(env.tool_pos(), float), np.asarray(env.arm_base_world(), float)
    return bool(tool.shape == (3,) and base.shape == (3,)
        and np.all(np.isfinite(tool)) and np.all(np.isfinite(base))
        and tool[2] >= main.LIFT_Z - .02
        and np.linalg.norm(tool[:2] - base[:2]) <= main.CARRY_FRONT + .035)


class NativePickArrivalPrecisionScope:
    """An opt-in scope for one original native pick-navigation invocation.

    ``observation_reader(env, refresh)`` returns all three qualified native
    observation records with original stamps/source/measurement identity.
    ``validate_action(goal_xy, goal_yaw, target_xy)`` runs a NEW full R6 action
    validation and returns ``(checked_action, rejection_reason)``. Its original
    drop, transport (including speed) and delivery yaw must remain locked.
    Neither callback may substitute object truth into an RGB localization.

    The R6 driver's hook captures its previous route contract BEFORE calling
    its inherited ``plan_and_drive``. AFTER that method returns, call
    ``refine_after_route(..., previous_contract=that_exact_object)``. The hook
    returns the parent's result unchanged except that an attempted correction
    whose postcondition fails returns False. A True here is still only the
    driver's result: the enclosing whole-parent navigation must continue.
    """

    def __init__(self, controller, target_xy, *, get_active, main, v2,
                 numerical, observation_reader, validate_action, snapshot=robot_state):
        self.controller, self.env = controller, controller.env
        self.target_xy = xy(target_xy)
        self.get_active, self.main, self.v2 = get_active, main, v2
        self.numerical, self.observation_reader = numerical, observation_reader
        self.validate_action = validate_action
        self.snapshot = snapshot
        self.mission = self.action = self.context_action = self.action_signature = None
        self.goal_xy = self.goal_yaw = self.initial_positions_key = None
        self.color = None
        self.events = []
        self.admitted = self.entered = self.busy = self.used = False
        self.precision_count = 0

    def _event(self, event, **detail):
        row = {"event": event, "time_s": _number(self.env.data.time), **deepcopy(detail)}
        self.events.append(row)
        return row

    def _scene(self, refresh):
        rows = self.observation_reader(self.env, refresh)
        if not isinstance(rows, dict) or set(rows) != _COLORS:
            raise ValueError("All three observed scene objects must be available")
        expected = "ground_truth" if getattr(self.mission["args"], "no_render", False) else "fixed_rgb"
        now = _number(self.env.data.time)
        records = {color: qualified_record(rows[color], color, now, expected) for color in sorted(_COLORS)}
        positions = {color: records[color]["xy_m"] for color in sorted(_COLORS)}
        return records, positions

    def _bound(self, driver):
        return bool(self.entered and self.admitted
            and getattr(self.env, SCOPE_ATTRIBUTE, None) is self
            and getattr(self.env, "r6_task_context", None) is self.mission
            and self.get_active() is self.action
            and self.mission.get("mission_plan") is self.context_action
            and key(self.context_action) == self.action_signature
            and key(self.action) == self.action_signature
            and self.mission.get("target_color") == self.color
            and self.action.get("color") == self.color
            and getattr(self.env, "r6_driver", None) is driver
            and getattr(driver, "_r6_recovery_request_authorized", None) is None)

    def _ready(self, driver):
        require_empty(self.controller, self.numerical)
        if not self._bound(driver) or not _compact(self.env, self.main):
            raise ValueError("The native pick scope, active action or actual compact posture changed")

    def __enter__(self):
        if self.used or self.entered or getattr(self.env, SCOPE_ATTRIBUTE, None) is not None:
            raise ValueError("Native pick precision scopes cannot nest or be reused")
        self.used = True
        self.entered = True
        mission = getattr(self.env, "r6_task_context", None)
        action = self.get_active()
        try:
            if (not isinstance(mission, dict) or not isinstance(action, dict)
                    or not isinstance(mission.get("mission_plan"), dict)
                    or key(mission["mission_plan"]) != key(action)
                    or action.get("color") not in _COLORS
                    or mission.get("target_color") != action["color"]
                    or getattr(self.env, "holding", None) is not False
                    or not hasattr(self.env, "_carry") or self.env._carry is not None
                    or not isinstance(action.get("execution_route_check"), dict)
                    or action["execution_route_check"].get("passed") is not True
                    or not _compact(self.env, self.main)):
                raise ValueError("Only an execution-verified empty native pick can be admitted")
            require_empty(self.controller, self.numerical)
            self.mission, self.action, self.color = mission, action, action["color"]
            # The inherited R6 mission context deliberately deep-copies the
            # native V2 active action. Bind BOTH exact objects and their equal
            # contents; do not require these two legitimate objects to be one.
            self.context_action = mission["mission_plan"]
            self.goal_xy = xy(action.get("pick_spot"))
            self.goal_yaw = _number(action["execution_route_check"].get("pick_goal_yaw_rad"))
            self.action_signature = key(deepcopy(action))
            records, positions = self._scene(False)
            if not np.array_equal(xy(positions[self.color]), self.target_xy):
                raise ValueError("Native target and qualified observed target must initially agree exactly")
            self.initial_positions_key = key(positions)
            self.initial_target_record = deepcopy(records[self.color])
            self.admitted = True
            setattr(self.env, SCOPE_ATTRIBUTE, self)
        except (ValueError, TypeError, KeyError) as exc:
            require_higher_clear(self.controller, self.numerical)
            self._event("native_pick_precision_scope_not_admitted", reason=str(exc),
                        parent_navigation_must_continue=True)
        return self

    def __exit__(self, kind, value, traceback):
        if getattr(self.env, SCOPE_ATTRIBUTE, None) is self:
            setattr(self.env, SCOPE_ATTRIBUTE, None)
        self.entered = False
        self.admitted = False
        self.busy = False
        return False

    def refine_after_route(self, driver, goal_xy, goal_yaw, parent_result, *, previous_contract):
        """Optional driver post-hook; never bypass or call parent navigation."""
        if (self.busy or not self._bound(driver) or self.precision_count >= 1
                or not isinstance(parent_result, tuple) or len(parent_result) != 2
                or parent_result[0] is not True):
            return parent_result
        try:
            if (goal_yaw is None or _number(goal_yaw) != self.goal_yaw
                    or not np.array_equal(xy(goal_xy), self.goal_xy)):
                return parent_result
        except (ValueError, TypeError):
            return parent_result
        self.busy = True
        try:
            return self._refine(driver, parent_result, previous_contract)
        finally:
            self.busy = False

    def _refine(self, driver, parent_result, previous_contract):
        event = None
        try:
            self._ready(driver)
            records, positions = self._scene(True)
            target = xy(positions[self.color])
            if (np.linalg.norm(target - self.target_xy) > PRECISION_POLICY["maximum_target_shift_m"]
                    or key(positions) != self.initial_positions_key):
                raise ValueError("The freshly observed scene changed; no old-route precision motion is authorized")
            # The reference target and all neighbors retain their original
            # coordinates and source. New stamps are retained as new native
            # measurements, never assigned by this component.
            if not self.v2._parking_pose_robust(self.env, self.goal_xy, target,
                                               self.goal_yaw, carried=False):
                raise ValueError("The original planned parking goal is not robust in the current model")
            actual, yaw = self.env.chassis_pose()
            actual_xy, actual_yaw = xy(actual[:2]), _number(yaw)
            if self.v2._parking_pose_robust(self.env, actual_xy, target, actual_yaw, carried=False):
                return parent_result
            contract = getattr(driver, "route_speed_contract", None)
            if (driver.planner_mode not in _MECHANICS or contract is None
                    or contract is previous_contract):
                raise ValueError("The successful original route did not retain its own new speed contract")
            validation_snapshot = key(self.snapshot(self.env))
            checked, reason = self.validate_action(self.goal_xy.copy(), self.goal_yaw, target.copy())
            if key(self.snapshot(self.env)) != validation_snapshot:
                raise ValueError("Complete action validation advanced or mutated the live robot state")
            route = checked.get("execution_route_check", {}) if isinstance(checked, dict) else {}
            if (not isinstance(checked, dict) or route.get("passed") is not True
                    or checked.get("color") != self.color
                    or not np.array_equal(xy(checked.get("pick_spot")), self.goal_xy)
                    or _number(route.get("pick_goal_yaw_rad")) != self.goal_yaw
                    or not remaining_matches(self.action, checked)):
                raise ValueError("Original complete action was not revalidated: " + str(reason))
            self._ready(driver)
            if getattr(driver, "route_speed_contract", None) is not contract:
                raise ValueError("The original route speed contract changed during complete validation")
            # A validation callback must be a pure planner, not advance physics
            # or relocate the observation map. Recheck both after its return.
            records_before, positions_before = self._scene(False)
            if key(positions_before) != self.initial_positions_key:
                raise ValueError("Observed scene changed during complete validation")
            before_time = _number(self.env.data.time)
            self.precision_count += 1
            event = self._event("native_verified_pick_goal_precision", target_color=self.color,
                attempted=True, parent_route_returned_true=True,
                planned_goal_xy_m=self.goal_xy.tolist(), planned_goal_yaw_rad=self.goal_yaw,
                actual_before_xy_m=actual_xy.tolist(), actual_before_yaw_rad=actual_yaw,
                original_planned_goal_robust=True, actual_before_robust=False,
                full_action_before_precision_passed=True,
                qualified_target_record=records_before[self.color],
                precision_index=self.precision_count,
                maximum_per_whole_parent_navigation=1,
                position_tolerance_m=PRECISION_POLICY["position_tolerance_m"],
                timeout_s=PRECISION_POLICY["timeout_s"],
                parent_actual_IK_singularity_joint_and_clearance_gates_still_required=True,
                new_parking_candidate_created=False, native_attempt_budget_changed=False,
                new_route_speed_contract_claimed=False)
            precise = driver.drive_to(self.goal_xy.copy(), goal_yaw=self.goal_yaw,
                tol=PRECISION_POLICY["position_tolerance_m"], timeout=PRECISION_POLICY["timeout_s"])
            self._ready(driver)
            event["public_drive_to_returned_true"] = precise is True
            if getattr(driver, "route_speed_contract", None) is not contract:
                raise ValueError("The captured route speed contract was replaced during precision motion")
            records_after, positions_after = self._scene(True)
            self._ready(driver)
            if key(positions_after) != self.initial_positions_key:
                raise ValueError("Observed scene changed after precision motion")
            point, heading = self.env.chassis_pose()
            robust = bool(self.v2._parking_pose_robust(self.env, xy(point[:2]),
                xy(positions_after[self.color]), _number(heading), carried=False))
            event.update({"actual_after_xy_m": xy(point[:2]).tolist(),
                "actual_after_yaw_rad": _number(heading), "actual_after_original_robust": robust,
                "qualified_target_after": records_after[self.color],
                "same_route_speed_contract_object": True,
                "elapsed_simulated_s": _number(self.env.data.time) - before_time,
                "precision_postcondition_passed": bool(precise is True and robust),
                "whole_native_navigation_success_claimed": False})
            return parent_result if precise is True and robust else (False, parent_result[1])
        except (ValueError, TypeError, KeyError) as exc:
            # Ordinary observation/geometry/identity refusals are navigation
            # failures. Preserve all higher-priority aborts as terminal signals.
            require_higher_clear(self.controller, self.numerical)
            if event is None:
                self._event("native_pick_precision_refused", reason=str(exc),
                    attempted=False, physical_or_mechanics_unsafety_inferred=False)
            else:
                event.update({"precision_postcondition_passed": False, "rejection_reason": str(exc),
                              "whole_native_navigation_success_claimed": False})
            return False, parent_result[1]


def refine_native_pick_arrival(driver, goal_xy, goal_yaw, parent_result, *, previous_contract):
    """Entry-owned R6 driver integration point; outside a scope is a no-op."""
    scope = getattr(driver.env, SCOPE_ATTRIBUTE, None)
    if not isinstance(scope, NativePickArrivalPrecisionScope):
        return parent_result
    return scope.refine_after_route(driver, goal_xy, goal_yaw, parent_result,
                                    previous_contract=previous_contract)
