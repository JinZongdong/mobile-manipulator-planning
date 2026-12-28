"""Explicit R6 component: consume failed-probe repair at native pick navigation.

Installation is explicit in the owning R6 entry; this module installs nothing by itself. Recovery-for-retry keeps its existing
empty-hand compaction; a final R4 cleanup never enters native navigate_to and
therefore cannot start this planner. Only the parent's original attempt loop
invokes native navigation; this adapter adds no grasp attempt or task retry.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
from strict_parking_precision_r6 import strict_failed_probe_precision


REMAINING_BINDING = "original_drop_transport_speed_and_delivery_yaw_locked_and_revalidated"
MAXIMUM_CANDIDATES = 8
MAXIMUM_ROUTES = 2
MAXIMUM_PRECISION_PER_ROUTE = 1
ARRIVAL_ONLY_REJECTIONS = frozenset(("actual_stop_not_robust", "pick_parking_not_robust",
                                   "pick_parking_not_robust_to_tracking_tolerance"))
PARTIAL_ROUTE_ACTUAL_POSE_POLICY = {
    "scope": "same_verified_empty_failed_probe_reset_only",
    "original_route_false_retained": True,
    "maximum_static_complete_revalidations_per_false_route": 1,
    "maximum_static_complete_revalidations_per_false_precision_motion": 1,
    "new_route_speed_contract_required": True,
    "original_full_action_and_new_approach_required": True,
    "extra_route_precision_or_grasp_budget": 0,
    "whole_original_parent_navigation_still_required": True,
}
RECOVERY_CANDIDATE_ORDER_POLICY = {
    "version": "original_pool_inner_standoff_then_original_score_then_original_direction_diversity_v1",
    "development_hypothesis": "observed_outer_stop_error; not_a_general_inner_stability_guarantee",
    "candidate_pool_coordinates_scores_and_objects_changed": False,
    "original_direction_diversity_and_full_action_gates_retained": True,
    "candidate_route_precision_or_pick_budgets_increased": False,
    "canonical_standoff_label_tolerance_m": 1e-9,
}


def candidate_standoff(row, target_xy):
    """Return actual radius and its original-ring sorting label only.

    Tiny norm roundoff must not reorder equal original parking rings ahead of
    their original scores. Unknown rings keep their exact finite radius; no
    coordinate, collision check or admissibility tolerance is changed.
    """
    from config import PARKING_STANDOFFS
    radius = float(np.linalg.norm(xy(row[1])-xy(target_xy)))
    if not math.isfinite(radius):
        raise ValueError("Original parking radius must be finite")
    label = next((float(value) for value in PARKING_STANDOFFS
        if math.isclose(radius, float(value), rel_tol=0., abs_tol=1e-9)), radius)
    return radius, label


def inner_first_candidate_rows(rows, target_xy):
    """Reorder the existing pool stably, retaining every original row object."""
    def rank(row):
        if not isinstance(row, (tuple, list)) or len(row) != 4:
            raise ValueError("Original four-field parking candidate required")
        score = float(row[0])
        if not math.isfinite(score):
            raise ValueError("Original parking score must be finite")
        _, label = candidate_standoff(row, target_xy)
        return label, score
    return sorted(rows, key=rank)


class HigherPrioritySafetyAbort(RuntimeError):
    """Component signal: the entry must retain its original terminal pathway."""


def require_finite_observation_values(env):
    """Do not turn a nonfinite clock/measurement into an ordinary RGB miss.

    This reads observation metadata only. Shape, provenance and freshness are
    still checked by the original observation validator; no timestamps change.
    """
    now = float(env.data.time)
    if not math.isfinite(now):
        raise HigherPrioritySafetyAbort("nonfinite observation clock")
    records = getattr(env, "r6_observation_records", None)
    rows = list(records.values()) if isinstance(records, Mapping) else []
    forecast = getattr(env, "r6_release_forecast", None)
    if isinstance(forecast, Mapping):
        rows.append(forecast)
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        values = [row.get("timestamp_s")]
        point = row.get("xy_m")
        if isinstance(point, (tuple, list, np.ndarray)):
            values.extend(point)
        for value in values:
            if isinstance(value, (int, float, np.integer, np.floating)) and not math.isfinite(value):
                raise HigherPrioritySafetyAbort("nonfinite observation coordinate or timestamp")


def key(value):
    from task_search_ub4_9_r2 import exact_key
    return exact_key(value)


def remaining_matches(original, checked):
    from grasp_parking_recovery_r6 import remaining_action_matches
    return remaining_action_matches(original, checked)


def xy(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError("Two finite observed/robot XY coordinates are required")
    return result.copy()


def robot_state(env):
    # Explicit robot-only indices: never use the full free-object qpos array
    # as a shortcut for matching the next RGB navigation invocation.
    from manipulation_geometry_r6 import snapshot_proprioception
    result = snapshot_proprioception(env)
    result["time_s"] = float(env.data.time)
    result["tool_xyz_m"] = np.asarray(env.tool_pos(), float).tolist()
    result["arm_commands"] = np.asarray(env.data.ctrl[env.ctrl_arm], float).tolist()
    result["wheel_commands"] = np.asarray(env.data.ctrl[env.ctrl_wheels], float).tolist()
    result["gripper_command"] = float(env.data.ctrl[env.ctrl_grip])
    model = env.model
    chassis_joint = int(model.body_jntadr[model.body("chassis").id])
    velocity_indices = list(range(int(model.jnt_dofadr[chassis_joint]), int(model.jnt_dofadr[chassis_joint])+6))
    for name in ("j0","j1","j2","j3","gripper_l","gripper_r"):
        velocity_indices.append(int(model.jnt_dofadr[model.joint(name).id]))
    wheel_state={}
    for wheel in ("fl","fr","rl","rr"):
        for name in (wheel,wheel+"_sus"):
            joint=model.joint(name).id
            wheel_state[name]=float(env.data.qpos[int(model.jnt_qposadr[joint])])
            velocity_indices.append(int(model.jnt_dofadr[joint]))
    result["wheel_and_suspension_qpos"]=wheel_state
    result["robot_velocities"] = np.asarray(env.data.qvel[velocity_indices], float).tolist()
    return result


def require_higher_clear(controller,numerical):
    env = controller.env
    driver=getattr(env,"r6_driver",None)
    if (numerical(env) is not None or controller._r2_abort_reason() is not None
            or getattr(env, "r6_manipulation_abort_request", None) is not None
            or getattr(env, "r6_navigation_blocked", False)
            or getattr(env, "arm_tracking_abort_request", None) is not None
            or getattr(env,"state_confidence_abort_request",None) is not None
            or getattr(env,"state_estimation_abort_request",None) is not None
            or getattr(env,"payload_abort_request",None) is not None
            or getattr(env,"r4_final_failure_recovery_abort_request",None) is not None
            or getattr(driver,"_terminal_numerical_abort",False)
            or getattr(driver,"_r5_bridge_abort_reason",None) is not None
            or getattr(driver,"_speed_contract_fault",None) is not None
            or getattr(env, "r6_replan_request", None) is not None):
        raise HigherPrioritySafetyAbort("a higher-priority physical/numerical/execution protection remains active")


def require_empty(controller, numerical):
    env=controller.env
    require_higher_clear(controller,numerical)
    for field in ("_r2_operation_depth", "_r2_recovery_depth", "_r4_reveal_depth"):
        if getattr(controller, field, 0) != 0:
            raise HigherPrioritySafetyAbort("not an idle native navigation boundary")
    if (getattr(controller, "_r6_retraction_token", None) is not None
            or getattr(controller, "_r6_provisional_context", None) is not None
            or getattr(controller, "_r6_provisional_retreat_pending", None) is not None
            or getattr(env, "r6_failed_probe_reset_scope", None) is not None):
        raise HigherPrioritySafetyAbort("a physical/numerical/pending/provisional protection remains active")
    if not hasattr(env, "_carry") or env._carry is not None or getattr(env, "holding", None) is not False:
        raise HigherPrioritySafetyAbort("registered or unknown load is not empty-hand retry")
    grip = np.asarray(env.data.qpos[env.gripper_qpos_idx], float)
    command = np.asarray(env.data.ctrl[env.ctrl_grip], float)
    if (grip.shape != (2,) or command.shape != () or not np.all(np.isfinite(grip)) or
            not np.isfinite(command) or float(command) != 0. or np.max(np.abs(grip)) > .002):
        raise HigherPrioritySafetyAbort("measured open jaws and zero command are required")


@dataclass
class ResetReceipt:
    mission: object
    color: str
    producer_request: object
    producer_signature: object
    reset_signature: object
    serial: int
    consumed: bool = False

    @classmethod
    def capture(cls, controller, color, mission):
        env = controller.env
        reset = getattr(env, "r6_failed_probe_reset_success", None)
        producer = getattr(controller, "_r6_last_completed_grasp_request", None)
        failures = getattr(controller, "_r6_failed_probe_approaches", {}).get(color, [])
        if (getattr(env, "r6_task_context", None) is not mission or not isinstance(mission, dict)
                or mission.get("target_color") != color
                or not isinstance(mission.get("mission_plan"),dict) or mission["mission_plan"].get("color")!=color
                or getattr(controller, "_r6_failed_probe_replan_required", None) != color
                or not isinstance(reset, dict) or reset.get("color") != color or reset.get("verified") is not True
                or type(reset.get("reset_serial")) is not int or reset["reset_serial"] < 1
                or reset.get("original_probe_passed") is not False or reset.get("original_probe_result_preserved") is not True
                or producer is None or getattr(env, "_r6_failed_probe_reset_success_request", None) is not producer
                or not failures or failures[-1].get("reset_serial") != reset["reset_serial"]):
            raise ValueError("Only the same mission's new verified failed-probe reset can be remembered")
        return cls(mission, color, producer, key(deepcopy(producer)), key(deepcopy(reset)), reset["reset_serial"])

    def matches(self, controller, mission):
        env = controller.env
        return (mission is self.mission and getattr(env, "r6_task_context", None) is self.mission
            and getattr(controller, "_r6_failed_probe_replan_required", None) == self.color
            and getattr(controller, "_r6_last_completed_grasp_request", None) is self.producer_request
            and getattr(env, "_r6_failed_probe_reset_success_request", None) is self.producer_request
            and key(self.producer_request) == self.producer_signature
            and key(getattr(env, "r6_failed_probe_reset_success", None)) == self.reset_signature)


@dataclass
class VerifiedArrival:
    mission: object
    active_action: object
    action_signature: object
    robot_signature: object
    target_xy: object
    contract: object
    snapshot: object
    consumed: bool = False

    @classmethod
    def issue(cls, controller, mission, action, target_xy, evidence, *, snapshot=robot_state):
        if (not isinstance(evidence, dict) or evidence.get("complete_action_revalidated") is not True
                or evidence.get("actual_stopping_pose_revalidated") is not True
                or evidence.get("remaining_action_binding") != REMAINING_BINDING):
            raise ValueError("An actual complete-action postcondition is required before issuing arrival")
        env = controller.env
        if getattr(env, "r6_task_context", None) is not mission:
            raise ValueError("Arrival belongs to another mission")
        route=action.get("execution_route_check") or {}
        if (action.get("color")!=mission.get("target_color") or route.get("passed") is not True
                or route.get("pick_goal_yaw_rad")!=float(env.chassis_pose()[1])
                or not np.array_equal(xy(action.get("pick_spot")), xy(env.chassis_xy()))):
            raise ValueError("Arrival must describe the actual validated parking pose")
        return cls(mission, action, key(deepcopy(action)), key(snapshot(env)), xy(target_xy).tolist(),
                   getattr(env.r6_driver, "route_speed_contract", None), snapshot)

    def consume(self, controller, mission, action, target_xy):
        # A mismatch also revokes the token. It can never revive later.
        if self.consumed:
            return False
        self.consumed = True
        env = controller.env
        try:
            return bool(mission is self.mission and env.r6_task_context is self.mission
                and action is self.active_action and key(action) == self.action_signature
                and key(self.snapshot(env)) == self.robot_signature
                and np.array_equal(xy(target_xy), xy(self.target_xy))
                and getattr(env.r6_driver, "route_speed_contract", None) is self.contract
                and env._carry is None and getattr(env, "holding", None) is False
                and float(env.data.ctrl[env.ctrl_grip]) == 0.
                and np.max(np.abs(env.data.qpos[env.gripper_qpos_idx])) <= .002)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False  # Invalid hint never skips the parent's ordinary gates.


def qualified_record(row,color,now,expected_source=None):
    if (not isinstance(row,dict) or row.get("source") not in ("fixed_rgb","ground_truth")
            or expected_source is not None and row.get("source")!=expected_source
            or row.get("color",color)!=color or row.get("is_prediction") is True):
        raise ValueError("A qualified observed ground target is required, never a payload forecast")
    stamp=row.get("timestamp_s")
    if (isinstance(stamp,bool) or not isinstance(stamp,(int,float)) or not math.isfinite(stamp)
            or not 0.<=now-float(stamp)<=20.):
        raise ValueError("Qualified target observation is stale or from the future")
    if row["source"]=="fixed_rgb" and (not isinstance(row.get("measurement_id"),str) or not row["measurement_id"]
            or isinstance(row.get("area_px"),bool) or not isinstance(row.get("area_px"),(int,float))
            or not math.isfinite(row["area_px"]) or row["area_px"]<=0.):
        raise ValueError("RGB handoff requires the same accepted native area/measurement identity")
    result=deepcopy(row)
    result["xy_m"]=xy(row.get("xy_m")).tolist()
    return result


@dataclass
class VerifiedPickTarget:
    mission: object
    active_action: object
    action_signature: object
    parent_initial_xy: object
    recovery_xy: object
    original_qualified_record: object
    ready: bool = False
    consumed: bool = False
    handoff_succeeded: bool = False


class NativePickNavigationAdapter:
    """Explicit entry component; the original full parent navigation always runs.

    Bind remember_verified_reset only after the existing remember function
    accepted a NEW producer. Bind navigate only around frozen_main.navigate_to,
    not around driver.plan_and_drive, so recovery routes cannot recursively
    consume this scope and R4's final arm-only cleanup cannot call it.
    """
    def __init__(self, controller, *, get_active, set_active, parent_navigation,
                 replan, numerical, qualified_reader, snapshot=robot_state):
        self.controller, self.get_active, self.set_active = controller, get_active, set_active
        self.parent_navigation, self.replan, self.numerical, self.snapshot = parent_navigation, replan, numerical, snapshot
        self.qualified_reader=qualified_reader
        self.receipt = self.arrival = None
        self.pick_target=None
        self.events = []

    def remember_verified_reset(self, color, *, original_remember_accepted):
        if original_remember_accepted is not True:
            return False
        mission = getattr(self.controller.env, "r6_task_context", None)
        receipt = ResetReceipt.capture(self.controller, color, mission)
        if (self.receipt is not None and self.receipt.mission is mission and self.receipt.serial == receipt.serial
                and self.receipt.producer_request is receipt.producer_request):
            return False  # Duplicate remember must not reset consumed=False.
        self.receipt = receipt
        return True

    def _qualified(self,env,color,refresh):
        expected="ground_truth" if getattr(env.r6_task_context["args"],"no_render",False) else "fixed_rgb"
        return qualified_record(self.qualified_reader(env,color,refresh),color,float(env.data.time),expected)

    def install_generic_arrival(self, checked_action, observed_target_xy, evidence):
        # Called only AFTER generic recover committed the actual V2 action.
        if self.get_active() is not checked_action:
            raise ValueError("Only the actually committed V2 action can own arrival")
        require_empty(self.controller, self.numerical)
        prepared_arrival = VerifiedArrival.issue(self.controller, self.controller.env.r6_task_context,
            checked_action, observed_target_xy, evidence, snapshot=self.snapshot)
        env=self.controller.env
        row=self._qualified(env,checked_action["color"],False)
        if not np.array_equal(xy(row["xy_m"]),xy(observed_target_xy)):
            raise ValueError("Generic arrival and qualified target are not the same observation")
        self.arrival=prepared_arrival
        self.pick_target=VerifiedPickTarget(env.r6_task_context,checked_action,key(deepcopy(checked_action)),
            xy(observed_target_xy).tolist(),xy(observed_target_xy).tolist(),row)

    def navigate(self, env, driver, target_xy, *args, **kwargs):
        if env is not self.controller.env or getattr(env, "r6_driver", None) is not driver:
            return self.parent_navigation(env, driver, target_xy, *args, **kwargs)
        context = getattr(env, "r6_task_context", None)
        native_input_target=xy(target_xy).tolist()
        native_empty_pick=env._carry is None and getattr(env,"holding",None) is False
        color = context.get("target_color") if isinstance(context, dict) else None
        receipt = self.receipt
        if (receipt is not None and color == receipt.color and context is receipt.mission
                and getattr(self.controller, "_r6_failed_probe_replan_required", None) == color
                and env._carry is None and getattr(env,"holding",None) is False):
            require_empty(self.controller, self.numerical)
            if receipt.consumed or not receipt.matches(self.controller, context):
                self.events.append({"event": "same_reset_retry_scope_refused", "reset_serial": receipt.serial})
                return None, False
            # Consume at the actual next native pick-navigation call, never in
            # recover_for_retry. The parent's original retry count is untouched.
            receipt.consumed = True
            completed=getattr(self.controller,"_r6_task_pick_calls",None)
            retries=getattr(context.get("args"),"retries",None)
            if (type(completed) is not int or type(retries) is not int or completed<1 or retries<0
                    or completed>=retries+1):
                return None,False
            # This count is a necessary bound only. A prior navigation failure
            # need not have entered pick; the real native loop owns the final
            # attempt budget, and this adapter never invokes that loop itself.
            original = deepcopy(context["mission_plan"])
            active = self.get_active()
            if (not isinstance(original,dict) or original.get("color")!=color
                    or not isinstance(active,dict) or active.get("color")!=color
                    or not remaining_matches(original, active)):
                return None, False
            proposal = self.replan(self.controller, color, xy(target_xy), receipt)
            require_empty(self.controller, self.numerical)
            self.events.append({"event": "failed_probe_pre_native_navigation_recovery", "reset_serial": receipt.serial,
                "proposal": deepcopy(proposal), "original_probe_stays_failed": True,
                "native_retry_or_pick_count_incremented_by_adapter": False})
            if proposal.get("passed") is not True:
                return None, False  # An ordinary native navigation failure, not a physical unsafe label.
            checked, observed = proposal.get("checked_action"), proposal.get("observed_target_xy")
            if (not receipt.matches(self.controller, context) or self.get_active() is not active
                    or key(context.get("mission_plan"))!=key(original) or not remaining_matches(original,active)
                    or not remaining_matches(original, checked)
                    or np.linalg.norm(xy(observed)-xy(target_xy)) > .08):
                return None, False
            committed = deepcopy(checked)
            context_copy = deepcopy(checked)
            try:
                prepared_arrival=VerifiedArrival.issue(self.controller,context,committed,observed,
                    proposal.get("evidence"),snapshot=self.snapshot)
                accepted=self._qualified(env,color,False)
                if not np.array_equal(xy(accepted["xy_m"]),xy(observed)):
                    return None,False
            except (AttributeError,KeyError,TypeError,ValueError):
                return None,False  # No partial action/flag commit on bad final-pose evidence.
            self.set_active(committed)
            context["mission_plan"] = context_copy
            self.controller._r6_failed_probe_replan_required = None
            self.arrival = prepared_arrival
            self.pick_target=VerifiedPickTarget(context,committed,key(deepcopy(committed)),
                xy(target_xy).tolist(),xy(observed).tolist(),accepted)
            target_xy = xy(observed).tolist()
        if self.arrival is not None and not self.arrival.consumed:
            try:
                require_higher_clear(self.controller,self.numerical)
            except HigherPrioritySafetyAbort:
                self.arrival.consumed=True
                self.events.append({"event":"verified_arrival_hint_revoked","matched":False,
                    "higher_priority_abort_retained":True,"parent_success_not_fabricated":True})
                raise
            matched = self.arrival.consume(self.controller, context, self.get_active(), target_xy)
            self.events.append({"event": "verified_arrival_hint_consumed", "matched": matched,
                "only_move_away_changed": matched, "parent_whole_navigation_still_required": True})
            if matched:
                if len(args) >= 2:
                    arguments=list(args)
                    arguments[1]=False
                    args=tuple(arguments)
                    kwargs={name:value for name,value in kwargs.items() if name!="move_away"}
                else:
                    kwargs = {**kwargs, "move_away": False}
        # Never return fabricated arrival success. This retains parent nominal
        # limits, mechanics plan, drive, IK, clearance and robustness checks.
        if (self.pick_target is not None and not self.pick_target.ready
                and self.pick_target.mission is context and self.pick_target.active_action is self.get_active()):
            self.pick_target.parent_initial_xy=native_input_target
        result=self.parent_navigation(env, driver, target_xy, *args, **kwargs)
        if self.pick_target is not None:
            self.pick_target.ready=bool(result[1]) and native_empty_pick and env._carry is None and env.holding is False
            if not self.pick_target.ready:
                self.pick_target.consumed=True
        self.events.append({"event":"original_parent_navigation_finished",
            "returned_true":bool(result[1]),"arrival_hint_is_not_parent_success":True})
        return result

    def take_verified_pick_target(self,color,parent_target_xy,*,validate_action):
        """Rare recovery-only handoff; an applicable rejection means pickFalse.

        qualified_reader(env,color,True) may reobserve using the current RGB
        source; a cached accepted record retains its ORIGINAL stamp/source/id.
        validate_action(actual_spot,actual_yaw,current_xy) must create a new
        complete session and retain every original remaining-action field.
        """
        receipt=self.pick_target
        if receipt is None:
            return {"applicable":False,"passed":False}
        if receipt.consumed:
            if not receipt.handoff_succeeded and self.controller.env.r6_task_context is receipt.mission:
                return {"applicable":True,"passed":False,"reason":"same_recovery_handoff_was_not_verified"}
            return {"applicable":False,"passed":False}
        receipt.consumed=True
        env=self.controller.env
        require_empty(self.controller,self.numerical)
        active=self.get_active()
        if (not receipt.ready or env.r6_task_context is not receipt.mission or active is not receipt.active_action
                or key(active)!=receipt.action_signature or active.get("color")!=color):
            return {"applicable":True,"passed":False,"reason":"recovery_target_scope_not_current"}
        try:
            current=self._qualified(env,color,True)
        except ValueError as exc:
            require_empty(self.controller,self.numerical)
            return {"applicable":True,"passed":False,"reason":"qualified_target_unavailable:"+str(exc)}
        target=xy(current["xy_m"])
        if any(np.linalg.norm(target-xy(point))>.08 for point in (receipt.recovery_xy,receipt.parent_initial_xy,parent_target_xy)):
            return {"applicable":True,"passed":False,"reason":"original_80mm_target_movement_gate"}
        chassis,yaw=env.chassis_pose()
        checked,reason=validate_action(xy(chassis[:2]),float(yaw),target)
        require_empty(self.controller,self.numerical)
        if (checked is None or not remaining_matches(active,checked)
                or (checked.get("execution_route_check") or {}).get("passed") is not True
                or not np.array_equal(xy(checked.get("pick_spot")),xy(chassis[:2]))
                or (checked.get("execution_route_check") or {}).get("pick_goal_yaw_rad")!=float(yaw)):
            return {"applicable":True,"passed":False,"reason":reason or "actual_stop_full_validation_rejected"}
        receipt.handoff_succeeded=True
        return {"applicable":True,"passed":True,"target_xy":target.tolist(),"checked_action":checked,
            "qualified_observation":deepcopy(current),"observation_timestamp_preserved":True,
            "old_parent_target_not_silently_used":True,"new_physical_grasp_attempt_added":False}

    def revoke_mission(self, mission):
        if self.receipt is not None and self.receipt.mission is mission:
            if getattr(self.controller, "_r6_failed_probe_replan_required", None) == self.receipt.color:
                self.controller._r6_failed_probe_replan_required = None
            self.receipt = None
        if self.arrival is not None and self.arrival.mission is mission:
            self.arrival = None
        if self.pick_target is not None and self.pick_target.mission is mission:
            self.pick_target=None


def bounded_failed_probe_replan(controller, color, target_xy, receipt, *, main, v2, observe,
        numerical, validate_action, current_positions):
    """Pending-free replan with original full-validator callback.

    validate_action(spot,yaw,target) must create a NEW ordinary R6TaskSession on
    every call and retain its full route/IK/EE/mechanics/speed/posture checks.
    It is not a boolean geometry-only certificate. No flag/action is committed
    here. Every public motion still traverses its existing runtime guards.
    """
    from grasp_parking_recovery_r6 import (approach_is_new, bearing_from_base, diverse_approaches)
    env, driver = controller.env, controller.env.r6_driver
    context = receipt.mission
    template = deepcopy(context["mission_plan"])
    events, routes, fine_count = [], 0, 0
    def checked_empty():
        require_empty(controller, numerical)
        if not receipt.matches(controller, context):
            raise HigherPrioritySafetyAbort("verified reset/mission producer changed")
    def fresh():
        checked_empty()
        require_finite_observation_values(env)
        try:
            obstacles, missing = observe(env, context["per"], context["args"])
            checked_empty()
            require_finite_observation_values(env)
            if missing:
                return None
            positions = current_positions(env)
            if color in positions:
                raw_target = np.asarray(positions[color], dtype=float)
                if not np.all(np.isfinite(raw_target)):
                    raise HigherPrioritySafetyAbort("nonfinite refreshed target coordinates")
                target = xy(raw_target)
            else:
                target = None
        except (ValueError, KeyError, TypeError) as exc:
            checked_empty()  # A new physical fault still has higher priority.
            require_finite_observation_values(env)
            events.append({"event":"ordinary_observation_input_rejected","reason":str(exc)})
            return None
        if target is None:
            return None
        driver.gmap.clear_dynamic()
        driver.gmap.add_obstacles(obstacles)
        return target
    def full(spot, yaw, target):
        result, reason = validate_action(spot, yaw, target)
        if result is not None and (not remaining_matches(template, result)
                or (result.get("execution_route_check") or {}).get("passed") is not True
                or not np.array_equal(xy(result.get("pick_spot")),xy(spot))
                or (result.get("execution_route_check") or {}).get("pick_goal_yaw_rad")!=float(yaw)):
            return None, "remaining_action_or_validated_pick_pose_changed"
        return result, reason
    def actual_stop_after_false_motion(event,captured,*,cause):
        """A new complete action at the stop, never success of the old motion.

        None means ordinary refusal: retain the original bounded control flow.
        A returned dict is either a missing-scene terminal refusal or a fully
        revalidated proposal for the adapter's still-required native parent.
        """
        prefix="partial_route" if cause=="route_false" else "precision_false"
        event[prefix+"_actual_pose_revalidation_attempted"]=False
        if (driver.planner_mode not in ("stable","ustable","zmp") or captured is None
                or captured is previous or driver.route_speed_contract is not captured or not compact()):
            return None
        observed=fresh()
        if observed is None or np.linalg.norm(observed-target)>.08 or np.linalg.norm(observed-xy(target_xy))>.08:
            return {"passed":False,"reason":"post_"+prefix+"_observation_unavailable_or_moved",
                "events":events,"route_count":routes,"precision_count":fine_count,
                "reobserve_required":observed is None,"physical_unsafety_inferred":False}
        checked_empty()
        if driver.route_speed_contract is not captured or not compact():return None
        pos,actual_yaw=env.chassis_pose()
        actual_xy=xy(pos[:2]);actual_yaw=float(actual_yaw);before_time=float(env.data.time)
        event.update({prefix+"_actual_pose_revalidation_attempted":True,
            "actual_stopped_xy_m":actual_xy.tolist(),"actual_stopped_yaw_rad":actual_yaw,
            "actual_stop_observation_time_s":before_time,
            "partial_route_actual_pose_policy":deepcopy(PARTIAL_ROUTE_ACTUAL_POSE_POLICY)})
        actual,reason=full(actual_xy,actual_yaw,observed)
        checked_empty()
        after_pos,after_yaw=env.chassis_pose()
        unchanged=(float(env.data.time)==before_time
            and np.array_equal(xy(after_pos[:2]),actual_xy) and float(after_yaw)==actual_yaw
            and driver.route_speed_contract is captured and compact())
        if actual is not None and not approach_is_new(bearing_from_base(env.arm_base_world(),observed),failures):
            actual,reason=None,"actual_approach_repeats_failed_direction"
        if not unchanged:actual,reason=None,"actual_stop_or_route_contract_changed_during_full_validation"
        event.update({prefix+"_actual_pose_revalidation_passed":actual is not None,
            prefix+"_actual_pose_revalidation_reason":reason,
            "original_route_false_reclassified_as_true":False,
            "original_precision_false_reclassified_as_true":False,
            "extra_route_precision_or_grasp_attempts":0})
        if actual is None:return None
        return {"passed":True,"checked_action":actual,"observed_target_xy":observed.tolist(),
            "events":events,"route_count":routes,"precision_count":fine_count,
            "candidate_order_policy":deepcopy(RECOVERY_CANDIDATE_ORDER_POLICY),"evidence":{
                "complete_action_revalidated":True,"actual_stopping_pose_revalidated":True,
                "remaining_action_binding":REMAINING_BINDING,"original_probe_stays_failed":True,
                "actual_pose_replan_after_partial_route":cause=="route_false",
                "actual_pose_replan_after_precision_false":cause=="precision_false",
                "original_route_returned_true":cause!="route_false",
                "original_public_precision_returned_true":False if cause=="precision_false" else None,
                "whole_original_parent_navigation_still_required":True}}
    checked_empty()
    tool, base = np.asarray(env.tool_pos(), float), np.asarray(env.arm_base_world(), float)
    compact = lambda: (env.tool_pos()[2] >= main.LIFT_Z-.02 and
        np.linalg.norm(np.asarray(env.tool_pos())[:2]-np.asarray(env.arm_base_world())[:2]) <= main.CARRY_FRONT+.035)
    if not compact():
        if not controller.move_tool([*tool[:2], max(main.LIFT_Z, tool[2])]):
            checked_empty()
            return {"passed": False, "reason": "guarded_compaction_failed", "events": events}
        yaw = env.chassis_pose()[1]
        tucked = base[:2]+main.CARRY_FRONT*np.array([math.cos(yaw),math.sin(yaw)])
        current = env.tool_pos()
        if not controller.move_xy(*current[:2], *tucked, main.LIFT_Z) or not compact():
            checked_empty()
            return {"passed": False, "reason": "actual_compaction_not_verified", "events": events}
    target = fresh()
    if target is None:
        return {"passed": False, "reason": "fresh_scene_unavailable", "events": events}
    if np.linalg.norm(target-xy(target_xy))>.08:
        return {"passed":False,"reason":"initial_fresh_target_exceeds_original_80mm_gate",
                "events":events,"route_count":0,"precision_count":0,"physical_unsafety_inferred":False}
    failures = controller._r6_failed_probe_approaches[color]
    chassis,yaw = env.chassis_pose()
    rows=[]
    for score,spot in v2._frozen_parking_candidates(env,driver.gmap,target,start_xy=chassis[:2],start_yaw=yaw,
            arm_limit_deg=60.,planner_mode="astar",full_collision_check=True,fast_search=False):
        goal=v2._best_parking_yaw(env,spot,target,yaw)
        if goal is None:
            continue
        c,s=math.cos(goal),math.sin(goal)
        base_at=np.asarray([*spot,chassis[2]])+np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@np.asarray(main.ARM_OFFSET)
        bearing=bearing_from_base(base_at,target)
        if approach_is_new(bearing,failures):
            rows.append((score,spot,float(goal),bearing))
    ordered_rows = diverse_approaches(inner_first_candidate_rows(rows, target))
    for candidate_rank,row in enumerate(ordered_rows[:MAXIMUM_CANDIDATES]):
        score,spot,goal,_ = row
        checked_empty()
        candidate_target = fresh()
        if candidate_target is None:
            return {"passed":False,"reason":"candidate_scene_unavailable_reobserve_required",
                "events":events,"route_count":routes,"precision_count":fine_count,
                "reobserve_required":True,"physical_unsafety_inferred":False}
        if (np.linalg.norm(candidate_target-target)>.08 or
                np.linalg.norm(candidate_target-xy(target_xy))>.08):
            return {"passed":False,"reason":"candidate_fresh_target_exceeds_original_or_initial_80mm_gate",
                "events":events,"route_count":routes,"precision_count":fine_count,
                "physical_unsafety_inferred":False}
        proposal,reason=full(spot,goal,candidate_target)
        event={"parking_xy_m":list(spot),"candidate_passed":proposal is not None,"candidate_reason":reason,
            "route_executed":False,"precision_attempted":False,
            "candidate_observation_time_s":float(env.data.time),"candidate_target_xy_m":candidate_target.tolist(),
            "candidate_order_policy":deepcopy(RECOVERY_CANDIDATE_ORDER_POLICY),
            "candidate_rank_zero_based":candidate_rank,"original_candidate_score":float(score),
            "original_candidate_pool_index":next(index for index,item in enumerate(rows) if item is row),
            "original_candidate_radius_m":candidate_standoff(row,target)[0],
            "original_ring_sort_label_m":candidate_standoff(row,target)[1]}
        events.append(event)
        if proposal is None:
            continue
        if routes>=MAXIMUM_ROUTES:
            break
        if not compact():
            return {"passed":False,"reason":"actual_compact_posture_lost_before_next_route",
                    "events":events,"route_count":routes,"precision_count":fine_count,
                    "physical_unsafety_inferred":False}
        previous=driver.route_speed_contract
        routes+=1
        ok,_=driver.plan_and_drive(tuple(env.chassis_xy()),spot,goal_yaw=goal)
        checked_empty()
        event["route_executed"]=bool(ok)
        if not ok:
            # A failed mathematical-goal route remains failed. It may still
            # have stopped at a different useful parking pose. Replanning the
            # COMPLETE action at that actual pose is distinct from declaring
            # the old route successful or relaxing its arrival tolerance.
            event["original_route_returned_true"]=False
            event["partial_route_actual_pose_revalidation_attempted"]=False
            captured=driver.route_speed_contract
            if ok is False:
                stopped=actual_stop_after_false_motion(event,captured,cause="route_false")
                if stopped is not None:return stopped
            continue
        captured=driver.route_speed_contract
        if driver.planner_mode in ("stable","ustable","zmp") and (captured is None or captured is previous):
            continue
        actual=None
        for fine in range(MAXIMUM_PRECISION_PER_ROUTE+1):
            observed=fresh()
            if observed is None or np.linalg.norm(observed-target)>.08 or np.linalg.norm(observed-xy(target_xy))>.08:
                return {"passed":False,"reason":"post_route_observation_unavailable_or_moved","events":events}
            pos,actual_yaw=env.chassis_pose()
            actual,reason=full(pos[:2],actual_yaw,observed)
            if actual is not None and not approach_is_new(bearing_from_base(env.arm_base_world(),observed),failures):
                actual,reason=None,"actual_approach_repeats_failed_direction"
            if actual is not None:
                break
            if fine or reason not in ARRIVAL_ONLY_REJECTIONS or not compact():
                break
            fine_count+=1
            event["precision_attempted"]=True
            precise=strict_failed_probe_precision(driver,spot,goal_yaw=goal,higher_priority_check=checked_empty)
            checked_empty()
            event["original_public_precision_returned_true"]=precise is True
            if precise is not True:
                if precise is False:
                    stopped=actual_stop_after_false_motion(event,captured,cause="precision_false")
                    if stopped is not None:return stopped
                break
        if actual is not None and driver.route_speed_contract is captured:
            return {"passed":True,"checked_action":actual,"observed_target_xy":observed.tolist(),"events":events,
                "route_count":routes,"precision_count":fine_count,
                "candidate_order_policy":deepcopy(RECOVERY_CANDIDATE_ORDER_POLICY),"evidence":{
                    "complete_action_revalidated":True,"actual_stopping_pose_revalidated":True,
                    "remaining_action_binding":REMAINING_BINDING,"original_probe_stays_failed":True}}
    return {"passed":False,"reason":"bounded_alternative_full_actions_exhausted","events":events,
        "route_count":routes,"precision_count":fine_count,"physical_unsafety_inferred":False,
        "candidate_order_policy":deepcopy(RECOVERY_CANDIDATE_ORDER_POLICY)}
