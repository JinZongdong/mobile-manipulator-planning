"""R6 development candidate: complete manipulation geometry and contact guard.

The scientific mechanics model and all original physical safety criteria stay
frozen. R5's failed holdout is retained. This entry changes only its explicit
process's components and requires separately recorded qualification.
"""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
from functools import wraps
import json
import math
import time

import numpy as np

import main_ub4_9_r5 as parent
import main_ub4_9_r3 as r3_entry
import main_ub4_9_r2 as r2_entry
import main_v6_taskfix
import main_ub4_7
from execution_boundary_ub4_r2 import _json_finite
from execution_safety_ub4_9_r2 import numerical_abort_reason
from manipulation_geometry_r6 import evaluate_manipulation
from manipulation_guard_r6 import (R6ManipulationEnvMixin,
    R6ManipulationControllerMixin, R6ManipulationBlocked)
from manipulation_observation_r6 import record_observations, validated_observed_positions
from payload_geometry_state_r6 import R6PayloadGeometryStateMixin, payload_geometry_summary
from arm_tracking_r6 import GravityCompensatedArmMixin
from nav_v6 import SafetyReplan
from strict_parking_precision_r6 import (StrictPrecisionTurnMixin,
    strict_failed_probe_precision, POLICY as STRICT_PARKING_PRECISION_POLICY)
from task_manipulation_r6 import R6TaskSearchEngine, R6TaskSession, PLACE_TOOL_Z_M
from grasp_parking_recovery_r6 import (planning_positions, remaining_action_matches,
    remember_verified_failed_probe, replan_after_failed_probe)
from release_pose_r6 import compute_release_pose, verify_release_pose
from rgb_visibility_r6 import AreaQualityPolicy
from rgb_perception_r6 import (RGBVisibilityPerceptionMixin,
    preserve_same_native_measurement_metadata)
from pick_feedback_recovery_r6 import consume_verified_empty_pick_recovery
from pick_navigation_recovery_r6 import (NativePickNavigationAdapter,
    VerifiedArrival, VerifiedPickTarget, HigherPrioritySafetyAbort,
    bounded_failed_probe_replan, require_empty, require_higher_clear)
from exact_zero_turn_r6 import ExactCurrentPoseNoRotationMixin, NO_ROTATION_POLICY
from pick_arrival_precision_r6 import (NativePickArrivalPrecisionScope,
    refine_native_pick_arrival, PRECISION_POLICY)
from probe_motion_r6 import resolve_probe_motion, POLICY_VERSION as PROBE_MOTION_POLICY
from nav_phase_lattice_r6 import PhaseLatticeGridMap, PHASE_LATTICE_POLICY
from geometric_astar_memo_r6 import ExactGeometricAStarMemoMixin, GEOMETRIC_ASTAR_MEMO_POLICY
from clearance_penalty_precompute_r6 import (PrecomputedClearanceGeometricMemoMixin,
    NativeClearancePenaltyTableMixin, CLEARANCE_TABLE_POLICY)
from transport_policy_r6 import build_fixed_transport_policy, transport_only_mission
from postplacement_rgb_epoch_r6 import (apply_completed_placement_epoch,
    postplacement_epoch_summary)
from departure_readiness_r6 import (forecast_departure, record_departure,
    ineffective_loaded_candidate, completed_rgb_departure_feedback, departure_summary,
    require_departure_execution_clear, observed_operation, allocate_loaded_recovery_slots)
from legacy_body_axis_exit_r6 import (BodyAxisLegacyEscapeMixin, LegacyExitEnvMixin,
    LegacyExitDriverMixin, legacy_exit_summary, known_legacy_exit_bindings)
import task_search_ub4_9_r3 as r3_task


frozen_main, main_v2 = parent.frozen_main, parent.main_v2
# This is an explicit candidate posture, selected after exact original
# endpoint replay and private full-path geometry scans. All real routes and
# tasks still require their original mechanics/geometry/execution gates.
FIXED_TRANSPORT_POLICY = build_fixed_transport_policy(
    frozen_main.TRANSPORT_PROFILES, tool_z_m=.26)
frozen_main.TRANSPORT_PROFILES = deepcopy(FIXED_TRANSPORT_POLICY["profiles"])
_parent_writer = frozen_main.write_report
_parent_sense = frozen_main.sense_block_obstacles
_parent_run_single = frozen_main._run_single
_parent_navigate = frozen_main.navigate_to


class R6SimEnv(LegacyExitEnvMixin, R6PayloadGeometryStateMixin, R6ManipulationEnvMixin, parent.R5SimEnv):
    def _reset_dynamics_summary(self):
        result = super()._reset_dynamics_summary()
        self.r6_observation_records = {}
        self.r6_observed_positions = {}
        self.r6_observation_missing = []
        self.r6_release_forecast = None
        self.r6_active_manipulation_color = None
        self.r6_departure_events = []
        self.r6_departure_observation_operations = {"requests": 0, "completed": 0, "failed": 0, "by_operation": {}}
        self.r6_post_release_departure_request = None
        self.r6_departure_late_check_serial = 0
        self.r6_departure_release_serial = 0
        self.r6_departure_last_applied_release = None
        self._r6_departure_applied_mission_context = None
        self._legacy_exit_execution = None
        return result

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The frozen writers read their original class's latest_instance;
        # type(self)'s assignment alone would leave those writers empty.
        parent.R5SimEnv.latest_instance = self
        self.r6_observation_refresh_callback = lambda: _refresh_observations_r6(self)


def _phase_empty_context_r6(profile=None, *, grid=None):
    # This verifies the current physical registration/jaws/guard state on
    # every fallback and cache return, without observing an object again.
    env = getattr(R6SimEnv, "latest_instance", None)
    controller = getattr(env, "execution_safety_controller", None)
    if env is None or controller is None:
        return None
    if profile is not None and getattr(profile,"v6_payload_mass_kg",None)!=0.:
        from phase_payload_context_r6 import known_payload_phase_context
        scope=r3_task._ACTIVE_SCOPE.get()
        return known_payload_phase_context(env,controller,profile,grid,
            profiles=frozen_main.TRANSPORT_PROFILES,session=getattr(scope,"r6_geometric_session",None),
            scope=scope,session_type=R6TaskSession,active_mission=main_v2._active_mission_plan,
            empty_check=require_empty,higher_check=require_higher_clear,numerical=numerical_abort_reason)
    require_empty(controller, numerical_abort_reason)
    return {"holding": False, "carry_registration": None,
        "payload_mass_kg": 0., "higher_priority_clear": True,
        "source": "current_robot_proprioception_registration_and_latched_guards"}


class R6GridMap(BodyAxisLegacyEscapeMixin, PrecomputedClearanceGeometricMemoMixin, PhaseLatticeGridMap):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, phase_empty_context=_phase_empty_context_r6, **kwargs)


class R6KinematicDriver(LegacyExitDriverMixin, StrictPrecisionTurnMixin, parent.R5KinematicDriver):
    def __init__(self, env, *args, **kwargs):
        self._r6_recovery_request_authorized = None
        super().__init__(env, *args, **kwargs)
        env.r6_driver = self

    def _r6_blocked(self):
        request = getattr(self.env, "r6_replan_request", None)
        return bool(getattr(self.env, "r6_navigation_blocked", False) or
                    getattr(self.env, "r6_post_release_departure_request", None) is not None or
                    getattr(self.env, "r6_manipulation_abort_request", None) is not None or
                    getattr(self.env, "arm_tracking_abort_request", None) is not None or
                    (request is not None and request is not getattr(self, "_r6_recovery_request_authorized", None)))

    def _r2_motion_entry_rejected(self):
        # Numerical faults retain their inherited terminal classification.
        if super()._r2_motion_entry_rejected():
            return True
        if self._r6_blocked():
            self.env.stop_wheels()
            return True
        return False

    def nominal_motion_limits(self, *args, **kwargs):
        if self._r6_blocked():
            self.env.stop_wheels()
            raise SafetyReplan("unresolved_manipulation_contact_abort")
        return super().nominal_motion_limits(*args, **kwargs)

    def plan_and_drive(self, *args, **kwargs):
        if self._r6_blocked():
            self.env.stop_wheels()
            return False, None
        previous = getattr(self, "route_speed_contract", None)
        result = super().plan_and_drive(*args, **kwargs)
        goal = args[1] if len(args) > 1 else kwargs.get("goal_xy")
        goal_yaw = args[2] if len(args) > 2 else kwargs.get("goal_yaw")
        return refine_native_pick_arrival(self, goal, goal_yaw, result,
                                           previous_contract=previous)

    def _recover_from_safety_replan(self):
        if self._r6_blocked():
            self.env.stop_wheels()
            return
        return super()._recover_from_safety_replan()


def _observed_obstacles(env, per, args, *, exclude=()):
    obstacles, missing = _sense_r6(env, per, args.no_render, skip_colors=exclude)
    return obstacles, missing


def _sense_r6(env, per, no_render, skip_colors=()):
    try:
        obstacles, missing = _parent_sense(env, per, no_render, skip_colors=skip_colors)
    finally:
        if (isinstance(per, RGBVisibilityPerceptionMixin) and
                per._rgb_ground_reference_window_open):
            per.end_calibration()
    # The original producer is the sole coordinate source. No block_pos call
    # is added to RGB control, including during recovery.
    positions = {str(row[3]): (float(row[0]), float(row[1]))
                 for row in obstacles if len(row) > 3}
    record_observations(env, positions, source="ground_truth" if no_render else "fixed_rgb",
                        missing=missing, excluded=skip_colors)
    if not no_render and isinstance(per, RGBVisibilityPerceptionMixin):
        env.r6_observation_records = preserve_same_native_measurement_metadata(
            env.r6_observation_records, per._rgb_visibility_native_records)
        env.r6_observed_positions = deepcopy(env.r6_observation_records)
    return obstacles, missing


def _refresh_observations_r6(env):
    context = getattr(env, "r6_task_context", None)
    if context is None:
        return
    carry = getattr(env, "_carry", None)
    excluded = (carry[0],) if carry is not None else ()
    _sense_r6(env, context["per"], context["args"].no_render, skip_colors=excluded)


def _qualified_target_record_r6(env, color, refresh):
    return deepcopy(validated_observed_positions(env, refresh=refresh)[color])


def _replan_failed_probe_r6(controller, color, target_xy, receipt):
    return bounded_failed_probe_replan(controller, color, target_xy, receipt,
        main=frozen_main, v2=main_v2, observe=_observed_obstacles,
        numerical=numerical_abort_reason,
        current_positions=lambda env: planning_positions(validated_observed_positions(env, refresh=False)),
        validate_action=lambda spot, yaw, target: controller._r6_validate_retry_pick_action(
            target, color, spot, yaw))


def _propagate_navigation_protection_r6(controller, driver, error):
    controller.env.stop_wheels()
    # Reuse the original mission-aware numerical boundary. Its known signal
    # retains the numerical taxonomy and stops the native retry loop.
    if r2_entry.execution_boundary._check(controller.env, driver,
            "r6_native_pick_navigation_recovery") is not None:
        return None, False
    raise R6ManipulationBlocked("protected_pick_navigation_recovery:" + str(error))


def _parent_navigation_with_precision_r6(env, driver, target_xy, *args, **kwargs):
    controller = getattr(env, "execution_safety_controller", None)
    if not isinstance(controller, R6Controller):
        return _parent_navigate(env, driver, target_xy, *args, **kwargs)
    context = getattr(env, "r6_task_context", None) or {}
    color = context.get("target_color")
    scope = NativePickArrivalPrecisionScope(controller, target_xy,
        get_active=lambda: main_v2._active_mission_plan, main=frozen_main, v2=main_v2,
        numerical=numerical_abort_reason,
        observation_reader=lambda state, refresh: validated_observed_positions(state, refresh=refresh),
        validate_action=lambda spot, yaw, target: controller._r6_validate_retry_pick_action(
            target, color, spot, yaw))
    try:
        with scope:
            return _parent_navigate(env, driver, target_xy, *args, **kwargs)
    finally:
        events = getattr(controller, "_r6_native_arrival_precision_events", [])
        controller._r6_native_arrival_precision_events = events
        events.extend(deepcopy(scope.events))


@wraps(_parent_navigate)
def _navigate_r6(env, driver, target_xy, *args, **kwargs):
    controller = getattr(env, "execution_safety_controller", None)
    if not isinstance(controller, R6Controller):
        return _parent_navigate(env, driver, target_xy, *args, **kwargs)
    adapter = controller._r6_navigation_adapter()
    before = len(adapter.events)
    try:
        return adapter.navigate(env, driver, target_xy, *args, **kwargs)
    except HigherPrioritySafetyAbort as exc:
        return _propagate_navigation_protection_r6(controller, driver, exc)
    finally:
        for event in adapter.events[before:]:
            if (event.get("event") == "failed_probe_pre_native_navigation_recovery"
                    and (event.get("proposal") or {}).get("passed") is not True):
                controller._r6_record("failed_probe_replanning_exhausted",
                    recovery_target_color=(getattr(env, "r6_task_context", None) or {}).get("target_color"),
                    stage="pre_native_pick_navigation", proposal=deepcopy(event.get("proposal")),
                    original_probe_result_preserved=True, original_retry_limit_changed=False,
                    physical_or_mechanics_unsafety_claimed=False)


class R6Controller(GravityCompensatedArmMixin, R6ManipulationControllerMixin, parent.R5Controller):
    def _r6_navigation_adapter(self):
        adapter = getattr(self, "_r6_native_pick_navigation", None)
        if adapter is None:
            adapter = NativePickNavigationAdapter(self,
                get_active=lambda: main_v2._active_mission_plan,
                set_active=lambda action: setattr(main_v2, "_active_mission_plan", action),
                parent_navigation=_parent_navigation_with_precision_r6, replan=_replan_failed_probe_r6,
                numerical=numerical_abort_reason, qualified_reader=_qualified_target_record_r6)
            self._r6_native_pick_navigation = adapter
        return adapter

    def move_tool(self, target, *args, **kwargs):
        carry = getattr(self.env, "_carry", None)
        previous = self._r6_target_color, self._r6_operation
        bind = bool(isinstance(carry, (tuple, list)) and carry and carry[0] in ("red", "blue", "yellow")
            and getattr(self.env, "holding", None) is True and previous == (None, None)
            and int(getattr(self, "_r2_recovery_depth", 0)) == 0)
        if bind:
            self._r6_target_color, self._r6_operation = carry[0], "registered_payload_motion"
        try:
            if (self._r6_operation == "pick" and
                    getattr(self, "_r6_feedback_stage", None) == "closed_before_probe"):
                context = {
                    "operation": self._r6_operation, "target_color": self._r6_target_color,
                    "feedback_stage": self._r6_feedback_stage,
                    "grasp_request": getattr(self, "_r6_grasp_request", None),
                    "feedback_request": getattr(self.env, "_r6_precarry_request_token", None),
                    "close_snapshot": getattr(self.env, "r6_precarry_close_snapshot", None),
                    "current_tool_xyz_m": self.env.tool_pos(),
                    "current_time_s": float(self.env.data.time),
                    "gripper_command_m": float(self.env.data.ctrl[self.env.ctrl_grip]),
                    "carry_registered": carry is not None,
                    "provisional_reset_active": getattr(self, "_r6_provisional_context", None) is not None,
                    "retraction_active": getattr(self, "_r6_retraction_token", None) is not None,
                    "abort_pending": bool(numerical_abort_reason(self.env) is not None or
                        getattr(self.env, "r6_replan_request", None) is not None or
                        getattr(self.env, "r6_manipulation_abort_request", None) is not None or
                        getattr(self.env, "r6_navigation_blocked", False) or
                        getattr(self.env, "arm_tracking_abort_request", None) is not None),
                }
                args, kwargs, event = resolve_probe_motion(target, args, kwargs, context=context)
                if event["applied"]:
                    events = getattr(self, "_r6_probe_motion_events", [])
                    self._r6_probe_motion_events = events
                    events.append({**event, "target_color": self._r6_target_color,
                        "trial_seq": (self.env.r6_task_context.get("trial_seq")
                            if isinstance(getattr(self.env, "r6_task_context", None), dict) else None),
                        "task_pick_call": getattr(self, "_r6_task_pick_calls", None),
                        "time_s": float(self.env.data.time),
                        "target_xyz_m": np.asarray(target, float).tolist(),
                        "original_native_post_motion_probe_owns_hold_and_verdict": True})
            if self._r6_operation == "place":
                from release_center_r6 import placement_motion_scope, PlacementReferenceError
                try:
                    with placement_motion_scope(self, target):
                        return super().move_tool(target, *args, **kwargs)
                except PlacementReferenceError as exc:
                    self._r6_latch("invalid_placement_reference_scope", detail=str(exc))
                    self._r2_check_execution_event()
                    raise
            return super().move_tool(target, *args, **kwargs)
        finally:
            if bind:
                self._r6_target_color, self._r6_operation = previous

    def _r6_prepare_generic_handoff(self, context, action, target_xy, evidence):
        # Prepare all fallible geometry/observation bookkeeping BEFORE ack.
        # This uses the already validated pending-request scope, performs no
        # extra observation/physical step and grants no motion permission.
        adapter = self._r6_navigation_adapter()
        row = adapter._qualified(self.env, action["color"], False)
        if not np.array_equal(np.asarray(row["xy_m"]), np.asarray(target_xy)):
            raise ValueError("committed recovery target and qualified observation differ")
        arrival = VerifiedArrival.issue(self, context, action, target_xy, evidence,
                                        snapshot=adapter.snapshot)
        target = VerifiedPickTarget(context, action, r3_task.r2.exact_key(deepcopy(action)),
            list(target_xy), list(target_xy), row)
        return adapter, arrival, target

    def recover_for_retry(self, target_color, block_top_z):
        request = getattr(self.env, "r6_replan_request", None)
        if (not isinstance(request, dict) or request.get("interrupted_operation") != "pick"
                or request.get("target_color") != target_color
                or request.get("retraction_verified") is not True):
            return super().recover_for_retry(target_color, block_top_z)
        original_request = deepcopy(request)
        context = getattr(self.env, "r6_task_context", None) or {}
        original_action = deepcopy(context.get("mission_plan"))
        active_action = main_v2._active_mission_plan
        if (not isinstance(active_action, dict) or not isinstance(original_action, dict)
                or active_action.get("color") != target_color
                or not remaining_action_matches(original_action, active_action)):
            self.env.stop_wheels()
            raise R6ManipulationBlocked("pick_feedback_requires_same_active_mission")
        recovery = consume_verified_empty_pick_recovery(self, target_color,
            context=context, engine=selector, main=frozen_main, v2=main_v2,
            observe=_observed_obstacles, numerical=numerical_abort_reason)
        event = {"event": "verified_empty_pick_feedback_recovery",
            "target_color": target_color, "original_request": original_request,
            "original_action": original_action, **deepcopy(recovery), "committed": False,
            "original_task_retry_budget_changed": False}
        events = getattr(self, "_r6_pick_feedback_recovery_events", [])
        self._r6_pick_feedback_recovery_events = events
        events.append(event)
        checked = recovery.get("checked_action")
        evidence = recovery.get("evidence")
        if (recovery.get("passed") is not True or not isinstance(checked, dict)
                or not isinstance(original_action, dict)
                or getattr(self.env, "r6_task_context", None) is not context
                or r3_task.r2.exact_key(context.get("mission_plan")) != r3_task.r2.exact_key(original_action)
                or not isinstance(evidence, dict)
                or evidence.get("complete_action_revalidated") is not True
                or evidence.get("actual_stopping_pose_revalidated") is not True
                or evidence.get("remaining_action_binding") !=
                    "original_drop_transport_speed_and_delivery_yaw_locked_and_revalidated"
                or evidence.get("pending_request_still_requires_caller_acknowledgement") is not True
                or not remaining_action_matches(original_action, checked)
                or checked.get("color") != target_color
                or main_v2._active_mission_plan is not active_action
                or not remaining_action_matches(original_action, active_action)
                or getattr(self.env, "r6_replan_request", None) is not request
                or r3_task.r2.exact_key(request) != r3_task.r2.exact_key(original_request)):
            self.env.stop_wheels()
            raise R6ManipulationBlocked("verified_empty_pick_feedback_recovery_exhausted_or_changed")
        # Prepare copies before acknowledging. The next native navigation reads
        # the actual V2 mission binding, not merely this context's copied plan.
        committed_action = deepcopy(checked)
        context_action = deepcopy(checked)
        try:
            adapter, arrival, target = self._r6_prepare_generic_handoff(
                context, committed_action, recovery["observed_target_xy"], evidence)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self.env.stop_wheels()
            raise R6ManipulationBlocked("generic_pick_handoff_not_verified:" + str(exc)) from exc
        if (getattr(self.env, "r6_replan_request", None) is not request
                or r3_task.r2.exact_key(request) != r3_task.r2.exact_key(original_request)
                or getattr(self.env, "r6_task_context", None) is not context
                or main_v2._active_mission_plan is not active_action):
            self.env.stop_wheels()
            raise R6ManipulationBlocked("generic_pick_scope_changed_before_commit")
        self.r6_acknowledge_replan(target_color, evidence)
        main_v2._active_mission_plan = committed_action
        context["mission_plan"] = context_action
        adapter.arrival, adapter.pick_target = arrival, target
        event["committed"] = True
        event["next_native_navigation_uses_revalidated_pick_action"] = True
        # The empty gripper and compact arm were verified by the helper. A
        # second legacy reset would undo this action and is intentionally not run.
        return ["[R6] 安全退让后已重新观测并完整复验，继续执行已确认的抓取停车方案"]

    def pick(self, target_xy, target_color, block_top_z, lift_z=None):
        self._r6_task_pick_calls = getattr(self, "_r6_task_pick_calls", 0) + 1
        adapter = getattr(self, "_r6_native_pick_navigation", None)
        if adapter is not None:
            try:
                handoff = adapter.take_verified_pick_target(target_color, target_xy,
                    validate_action=lambda spot, yaw, target: self._r6_validate_retry_pick_action(
                        target, target_color, spot, yaw))
            except HigherPrioritySafetyAbort as exc:
                _propagate_navigation_protection_r6(self, getattr(self.env, "r6_driver", None), exc)
                raise R6ManipulationBlocked("protected_pick_target_handoff")
            if handoff.get("applicable") is True:
                events = getattr(self, "_r6_pick_target_handoff_events", [])
                self._r6_pick_target_handoff_events = events
                events.append(deepcopy(handoff))
                if handoff.get("passed") is not True:
                    self._r6_record("failed_probe_replanning_exhausted",
                        recovery_target_color=target_color, stage="post_navigation_target_handoff",
                        reason=handoff.get("reason"), original_probe_result_preserved=True,
                        original_retry_limit_changed=False, physical_or_mechanics_unsafety_claimed=False)
                    return False, ["[R6] 恢复目标或实际停车未通过完整复验，保持安全停止"]
                target_xy = tuple(handoff["target_xy"])
        if getattr(self, "_r6_failed_probe_replan_required", None) == target_color:
            previous = self._r6_target_color, self._r6_operation
            self._r6_target_color, self._r6_operation = target_color, "pick_replan"
            try:
                replanned = replan_after_failed_probe(self, target_color, target_xy,
                    main=frozen_main, v2=main_v2, observe=_observed_obstacles,
                    numerical=numerical_abort_reason,
                    validate_action=lambda spot, yaw, observed_target: self._r6_validate_retry_pick_action(
                        observed_target, target_color, spot, yaw))
            except ValueError as exc:
                self.env.stop_wheels()
                self._r6_record("failed_probe_replanning_refused", reason=str(exc))
                replanned = False
            finally:
                self._r6_target_color, self._r6_operation = previous
            if not replanned:
                self._r6_record("failed_probe_replanning_exhausted", recovery_target_color=target_color,
                    original_probe_result_preserved=True, original_retry_limit_changed=False,
                    physical_or_mechanics_unsafety_claimed=False)
                return False, ["[result] 安全复位后未找到经过完整复验的新抓取姿态"]
            target_xy = tuple(self._r6_replanned_pick_target_xy_m)
        reset = getattr(self.env, "r6_failed_probe_reset_success", None) or {}
        serial, started = int(reset.get("reset_serial", 0)), float(self.env.data.time)
        result = super().pick(target_xy, target_color, block_top_z, lift_z=lift_z)
        if isinstance(result, tuple) and result[0] is False:
            remembered = remember_verified_failed_probe(self, target_color, target_xy, serial, started)
            context = getattr(self.env, "r6_task_context", None)
            if remembered and isinstance(context, dict) and context.get("target_color") == target_color:
                self._r6_navigation_adapter().remember_verified_reset(target_color,
                    original_remember_accepted=True)
        probe = getattr(self.env, "r6_original_probe_evidence", None)
        if (isinstance(probe, dict) and getattr(self, "_r6_last_completed_grasp_request", None) is not None
                and getattr(self.env, "_r6_original_probe_request_token", None)
                is getattr(self, "_r6_last_completed_grasp_request", None)):
            history = getattr(self, "_r6_original_probe_history", [])
            self._r6_original_probe_history = history
            history.append({"color": target_color, "task_pick_call": self._r6_task_pick_calls,
                "pick_started_time_s": started,
                "trial_seq": (self.env.r6_task_context.get("trial_seq")
                    if isinstance(getattr(self.env, "r6_task_context", None), dict) else None),
                "time_s": float(self.env.data.time), "evidence": deepcopy(probe),
                "original_verdict_and_sample_counts_preserved": True,
                "per_step_probe_signal_trace_saved": False})
        return result

    def _r6_validate_retry_pick_action(self, target_xy, color, spot, yaw):
        from pick_navigation_recovery_r6 import require_finite_observation_values
        session = scope = token = None
        outcome = {"color": color, "passed": False, "reason": None,
            "reobserve_required": False, "event": "failed_probe_action_revalidation"}
        def clock():
            value = float(self.env.data.time)
            return value if math.isfinite(value) else None
        try:
            require_higher_clear(self, numerical_abort_reason)
            require_finite_observation_values(self.env)
            outcome["started_time_s"] = clock()
            target = np.asarray(target_xy, dtype=float)
            parking = np.asarray(spot, dtype=float)
            if (target.shape != (2,) or parking.shape != (2,) or
                    not np.all(np.isfinite(target)) or not np.all(np.isfinite(parking)) or
                    isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw)):
                raise HigherPrioritySafetyAbort("invalid or nonfinite retry action pose")
            outcome.update(target_xy_m=target.tolist(), parking_xy_m=parking.tolist(), parking_yaw_rad=float(yaw))
            context = getattr(self.env, "r6_task_context", None) or {}
            template = context.get("mission_plan")
            if not isinstance(template, dict) or any(name not in template for name in
                    ("color", "pick_spot", "drop_spot", "drop_xy", "transport")) or template["color"] != color:
                outcome["reason"] = "failed_probe_recovery_requires_complete_original_action"
                return None, outcome["reason"]
            if context.get("zone_xy") is None:
                outcome["reason"] = "failed_probe_recovery_requires_observed_zone"
                return None, outcome["reason"]
            delivery_yaw = (template.get("execution_route_check") or {}).get("delivery_goal_yaw_rad")
            if not isinstance(delivery_yaw, (int, float)) or isinstance(delivery_yaw, bool) or not math.isfinite(delivery_yaw):
                outcome["reason"] = "failed_probe_recovery_requires_bound_delivery_yaw"
                return None, outcome["reason"]
            try:
                positions = planning_positions(validated_observed_positions(self.env, refresh=False))
            except (ValueError, KeyError, TypeError) as exc:
                require_higher_clear(self, numerical_abort_reason)
                require_finite_observation_values(self.env)
                outcome.update(reason="reobserve_required:" + type(exc).__name__ + ":" + str(exc),
                    reobserve_required=True, event="retry_pick_observation_input_rejected")
                return None, outcome["reason"]
            require_higher_clear(self, numerical_abort_reason)
            require_finite_observation_values(self.env)
            positions[color] = tuple(float(value) for value in target)
            action = deepcopy(template)
            action["pick_spot"] = parking.tolist()
            session = R6TaskSession(selector, self.env, context["per"], context["args"], set(), set())
            scope = r3_task.LeafCacheScope()
            scope.r6_geometric_session = session
            token = r3_task._ACTIVE_SCOPE.set(scope)
            session.ensure_control_ready("failed_probe_action_revalidation")
            checked, reason = session.validate(positions, context["zone_xy"],
                tuple(self.env.chassis_xy()), float(self.env.chassis_pose()[1]), action,
                {"pick": float(yaw), "delivery": float(delivery_yaw)})
            session.assert_snapshot("failed_probe_action_revalidation")
            scope.assert_immutable()
            if checked is not None and not remaining_action_matches(template, checked):
                outcome["reason"] = "failed_probe_recovery_changed_legacy_remaining_action"
                return None, "failed_probe_recovery_changed_legacy_remaining_action"
            outcome.update(passed=checked is not None, reason=reason,
                checked_action=deepcopy(checked))
            return checked, reason
        except (r3_task.r2.WorkBudgetExhausted, r3_task.r2.SnapshotChanged, r3_task.r2.PlanningSafetyAbort) as exc:
            require_higher_clear(self, numerical_abort_reason)
            outcome["reason"] = type(exc).__name__ + ":" + str(exc)
            return None, outcome["reason"]
        except HigherPrioritySafetyAbort as exc:
            outcome.update(reason=type(exc).__name__ + ":" + str(exc),
                event="retry_pick_higher_priority_safety_abort")
            raise
        finally:
            if token is not None:
                r3_task._ACTIVE_SCOPE.reset(token)
            outcome["finished_time_s"] = clock()
            outcome["original_session_created"] = session is not None
            if session is not None:
                outcome.update(original_full_action_trace=deepcopy(session.trace),
                    original_session_record=deepcopy(session.record),
                    work=dict(session.work), cache=dict(session.cache_stats),
                    end_effector_cache=session.end_effector_cache_metrics())
            audits = getattr(self, "_r6_pick_action_revalidation_events", [])
            self._r6_pick_action_revalidation_events = audits
            audits.append(outcome)

    def _r6_resolve_release_request(self, place_xy, color, *, arguments=None, base_xy=None, base_yaw=None):
        """Resolve tool XYZ for the SAME payload-center drop with private FK.

        The planner's nominal reference remains recorded. The runtime action
        must independently pass its new IK, full swept geometry and tracking
        gates before the original caller may release this actual held object.
        """
        arguments = self._r6_geometry_arguments() if arguments is None else arguments
        from release_center_r6 import compute_release_center_goal, verify_release_center_goal
        payload = arguments.get("held_payload")
        if not isinstance(payload, dict) or payload.get("color") != color:
            raise R6ManipulationBlocked("release_height_requires_current_matching_payload")
        geometry = self._r6_geometry()
        proprioception = arguments["proprioception"]
        grip = np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx], float).copy()
        chassis, yaw = self.env.chassis_pose()
        base_xy = tuple(chassis[:2]) if base_xy is None else tuple(base_xy)
        base_yaw = float(yaw if base_yaw is None else base_yaw)
        origin = geometry.tool_pose(proprioception=proprioception, base_xy=base_xy,
            base_yaw=base_yaw, gripper_qpos=grip)
        object_xy = np.asarray(place_xy, dtype=float)
        if object_xy.shape != (2,) or not np.all(np.isfinite(object_xy)):
            raise R6ManipulationBlocked("release_center_target_invalid")
        tool_xy, z = object_xy.copy(), float(PLACE_TOOL_Z_M)
        for iteration in range(6):
            q = self.ik_for_base([*tool_xy, z], origin["arm_base_position_m"],
                                 origin["arm_base_rotation_world"])
            if q is None:
                raise R6ManipulationBlocked("release_height_IK_unavailable")
            pose = geometry.tool_pose(proprioception=proprioception, q=q,
                gripper_qpos=grip, base_xy=base_xy, base_yaw=base_yaw)
            result = compute_release_center_goal(payload, object_target_xy_m=object_xy,
                tool_rotation_world=pose["rotation_world"],
                minimum_tool_z_m=PLACE_TOOL_Z_M, expected_color=color)
            if result.get("passed") is not True:
                raise R6ManipulationBlocked("release_height_feedback_invalid:" + str(result.get("reason")))
            # The tool's orientation can change slightly with height on a
            # tilted chassis. Recompute IK/FK rather than assuming it fixed.
            verified = verify_release_center_goal(payload, object_target_xy_m=object_xy,
                tool_rotation_world=pose["rotation_world"], tool_position_m=pose["position_m"],
                minimum_tool_z_m=PLACE_TOOL_Z_M,
                expected_color=color)
            height = verified.get("release_geometry") or {}
            bottom = float(height.get("predicted_payload_bottom_z_m", -math.inf))
            if verified.get("passed") is True:
                request = {"color": color, "place_xy_m": object_xy.tolist(),
                    "object_target_xy_m": object_xy.tolist(), "resolved_tool_xy_m": tool_xy.tolist(),
                    "payload_xy_compensation_active": True,
                    "release_center_geometry": verified,
                    "original_z_m": float(PLACE_TOOL_Z_M), "resolved_z_m": z,
                    "minimum_recommended_z_m": float(result["tool_z_m"]),
                    "selected_goal_tool_z_m": z,
                    "created_time_s": float(self.env.data.time), "release_geometry": height,
                    "goal_tool_rotation_world": pose["rotation_world"],
                    "goal_FK_tool_position_m": pose["position_m"],
                    "goal_FK_payload_center_xy_m": verified["predicted_payload_center_xy_m"],
                    "goal_FK_payload_bottom_z_m": bottom, "height_resolution_iterations": iteration + 1,
                    "same_drop_xy_preserved": True,
                    "same_drop_xy_scope": "intended_payload_center; tool_XY_is_compensated",
                    "carry_generation": payload.get("carry_generation"),
                    "payload_measurement_timestamp_s": payload.get("measurement_timestamp_s"),
                    "physical_safety_thresholds_changed": False}
                return request
            # 0.1mm of additional upward reserve is numerical convergence
            # allowance, never a reduction of the old release clearance.
            tool_xy = np.asarray(result["resolved_tool_xy_m"], float)
            z = max(z, float(result["release_geometry"]["required_tool_z_m"]) + .0001)
            if z >= frozen_main.LIFT_Z - .005:
                raise R6ManipulationBlocked("release_height_exceeds_verified_descent_range")
        raise R6ManipulationBlocked("release_height_goal_orientation_did_not_converge")

    def _r6_actual_place_geometry(self, place_xy, color):
        chassis, yaw = self.env.chassis_pose()
        try:
            arguments = self._r6_geometry_arguments()
        except ValueError as exc:
            raise R6ManipulationBlocked("invalid_or_stale_manipulation_observations:" + str(exc)) from exc
        release = self._r6_resolve_release_request(place_xy, color, arguments=arguments)
        return evaluate_manipulation(self.env, base_xy=chassis[:2],
            base_yaw=yaw, target_xy=release["resolved_tool_xy_m"], stage="place",
            placed_object_xy=place_xy,
            obstacles=arguments["observed_obstacles"],
            target_color=color, low_tool_z=release["resolved_z_m"],
            geometry=self._r6_geometry(),
            gripper_qpos=np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx]).copy(),
            held_payload=arguments["held_payload"])

    def move_xy(self, x1, y1, x2, y2, z, *args, **kwargs):
        # Resolve BEFORE the original arc/waypoint construction. Every actual
        # resulting segment still enters the original complete move_tool gate.
        from manipulation_guard_r6 import resolved_placement_target
        from release_center_r6 import clear_placement_motion_scope
        clear_placement_motion_scope(self)
        try:
            point = resolved_placement_target(self, [x2, y2, z])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r6_latch("invalid_placement_reference", detail=str(exc))
            self._r2_check_execution_event()
            raise
        return super().move_xy(x1, y1, float(point[0]), float(point[1]), float(point[2]), *args, **kwargs)

    def can_place_here(self, place_xy, *args, **kwargs):
        if not super().can_place_here(place_xy, *args, **kwargs):
            return False
        carry = getattr(self.env, "_carry", None)
        color = carry[0] if carry is not None else None
        if color is None:
            return False
        return self._r6_actual_place_geometry(place_xy, color).get("passed") is True

    def _r6_departure_certificate(self, place_xy, color, *, base_xy=None,
                                  refresh=False, expected_replan=None, release_forecast=None):
        # NAV circle necessary condition; not the full EE/IK certificate.
        try:
            return forecast_departure(self, place_xy, color,
                block_radius_m=frozen_main._block_obstacle_radius(place_xy, place_xy),
                base_xy=base_xy, refresh=refresh, expected_replan=expected_replan,
                release_forecast=release_forecast)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r2_check_execution_event()
            return {"passed": False, "ready": None,
                "reason": "departure_observation_or_geometry_unknown:" + type(exc).__name__ + ":" + str(exc),
                "is_prediction": True, "object_xy_m": list(place_xy),
                "complete_route_or_arrival_ball_certificate": False}

    def _r6_check_departure_before_release(self):
        # Inside the original guarded action, before carry_off/open.
        self._r2_check_execution_event()
        request = self._r6_place_request
        from manipulation_guard_r6 import registered_release_forecast
        try:
            release_forecast = registered_release_forecast(self.env, request["color"])
            certificate = self._r6_departure_certificate(request["place_xy_m"], request["color"],
                release_forecast=release_forecast)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._r2_check_execution_event()
            certificate = {"passed": False, "ready": None, "is_prediction": True,
                "reason": "current_registered_release_forecast_unavailable:" + str(exc),
                "requested_object_drop_xy_m": list(request["place_xy_m"])}
        self._r6_departure_release_candidate = None
        serial = int(getattr(self.env, "r6_departure_late_check_serial", 0)) + 1
        self.env.r6_departure_late_check_serial = serial
        record_departure(self.env, "late_prerelease_navigation_clearance", certificate=certificate,
            late_check_serial=serial,
            target_color=request["color"], trial_seq=(getattr(self.env, "r6_task_context", None) or {}).get("trial_seq"))
        if certificate.get("passed") is not True:
            if getattr(self.env, "r6_replan_request", None) is None:
                self._r6_publish_replan("post_release_navigation_clearance_rejected",
                    requested_drop_xy_m=list(request["place_xy_m"]), certificate=certificate,
                    retraction_required=True, retraction_verified=False,
                    actual_collision_or_mechanics_unsafety_inferred=False)
            self._r2_stop_normal_motion()
            from execution_safety_ub4_9_r2 import ExecutionInterrupted
            raise ExecutionInterrupted("Post-release navigation clearance requires same-drop reparking before release")
        self._r6_departure_release_candidate = {"request": request,
            "carry_registration": getattr(self.env, "_carry", None),
            "mission_context": getattr(self.env, "r6_task_context", None),
            "late_check_serial": serial, "certificate": deepcopy(certificate),
            "late_check_time_s": float(self.env.data.time),
            "carry_generation": release_forecast["carry_generation"]}

    def _r6_record_applied_release(self, carry_before):
        candidate = getattr(self, "_r6_departure_release_candidate", None)
        context = getattr(self.env, "r6_task_context", None)
        if (not isinstance(candidate, dict) or candidate["carry_registration"] is not carry_before
                or carry_before is None or getattr(self.env, "_carry", None) is not None
                or candidate["request"] is not self._r6_place_request
                or candidate["mission_context"] is not context
                or candidate["late_check_time_s"] != float(self.env.data.time)
                or type(candidate["carry_generation"]) is not int
                or type(getattr(self.env, "_r6_payload_geometry_generation", None)) is not int
                or getattr(self.env, "_r6_payload_geometry_generation", None) != candidate["carry_generation"]
                or type((getattr(self.env, "r6_payload_geometry_observation", None) or {}).get("carry_generation")) is not int
                or (getattr(self.env, "r6_payload_geometry_observation", None) or {}).get("carry_generation") != candidate["carry_generation"]
                or not isinstance(context, dict) or context.get("target_color") != carry_before[0]):
            self._r6_latch("registered_release_application_not_verified")
            self._r2_check_execution_event()
            return
        serial = int(getattr(self.env, "r6_departure_release_serial", 0)) + 1
        self.env.r6_departure_release_serial = serial
        receipt = record_departure(self.env, "native_carry_off_completed",
            release_serial=serial, late_check_serial=candidate["late_check_serial"],
            target_color=carry_before[0], trial_seq=context.get("trial_seq"),
            carry_generation=candidate["carry_generation"],
            requested_object_drop_xy_m=list(self._r6_place_request["place_xy_m"]),
            original_carry_off_returned_normally=True, registered_carry_observed_cleared=True,
            proof_scope="transport_registration_removed_not_physical_gripper_release_or_support",
            physical_gripper_release_or_support_verified_by_this_event=False,
            late_certificate_passed=candidate["certificate"].get("passed") is True)
        self.env.r6_departure_last_applied_release = deepcopy(receipt)
        self.env._r6_departure_applied_mission_context = context
        self._r6_departure_release_candidate = None

    def _r6_replan_same_place(self, place_xy, color):
        from execution_safety_ub4_9_r2 import ExecutionInterrupted
        try:
            return self._r6_replan_same_place_impl(place_xy, color)
        except ExecutionInterrupted:
            self._r2_stop_normal_motion()
            return False

    def _r6_replan_same_place_impl(self, place_xy, color):
        """Change parking/yaw at the SAME drop point, within a fixed budget.

        Alternative drop points are chosen by the task session before a
        mission. Changing them here would invalidate its caller's visual
        postcondition. This recovery therefore preserves that target exactly.
        """
        context = getattr(self.env, "r6_task_context", None)
        driver = getattr(self.env, "r6_driver", None)
        carry = getattr(self.env, "_carry", None)
        if (not context or driver is None or carry is None or carry[0] != color
                or not bool(getattr(self.env, "holding", False))):
            return False
        pending = getattr(self.env, "r6_replan_request", None)
        if pending is None:
            return False
        require_departure_execution_clear(self, expected_replan=pending)
        original_gripper_command = float(self.env.data.ctrl[self.env.ctrl_grip])
        plan_identity = context.get("mission_plan")
        from task_search_ub4_9_r2 import exact_key
        plan_key, request_key = exact_key(plan_identity), exact_key(pending)
        def same_recovery_identity():
            return (getattr(self.env, "r6_task_context", None) is context
                and context.get("mission_plan") is plan_identity
                and exact_key(plan_identity) == plan_key
                and getattr(self.env, "r6_replan_request", None) is pending
                and exact_key(pending) == request_key)
        transport = (plan_identity or {}).get("transport")
        expected_transport = FIXED_TRANSPORT_POLICY["profiles"]["compact"]
        if not isinstance(transport, dict) or transport != expected_transport:
            return False
        from control import MOVE_TOL
        target_front, target_z = float(transport["front_m"]), float(transport["tool_z_m"])
        def transport_pose():
            _, heading = self.env.chassis_pose()
            arm_base = np.asarray(self.env.arm_base_world(), float)
            target = np.r_[arm_base[:2] + target_front * np.array([math.cos(heading), math.sin(heading)]), target_z]
            actual = np.asarray(self.env.tool_pos(), float)
            error = float(np.linalg.norm(actual - target))
            return bool(np.all(np.isfinite(actual)) and math.isfinite(error) and error <= MOVE_TOL), target, actual, error
        obstacles, missing = _observed_obstacles(self.env, context["per"],
                                                context["args"], exclude=(color,))
        if missing:
            return False
        base = np.asarray(self.env.arm_base_world(), float)
        _, current_yaw = self.env.chassis_pose()
        front = np.asarray([math.cos(current_yaw), math.sin(current_yaw)])
        compact_xy = base[:2] + target_front * front
        tool = np.asarray(self.env.tool_pos(), float)
        compact_before = transport_pose()[0]
        if not compact_before:
            # A vertical retreat alone leaves a long, laterally extended arm.
            # Recover the original verified transport posture, with the full
            # arm guard, before any new base motion or route assessment.
            if not self.move_tool([*tool[:2], max(target_z, tool[2])]):
                return False
            tool = np.asarray(self.env.tool_pos(), float)
            if not self.move_xy(tool[0], tool[1], compact_xy[0], compact_xy[1], target_z):
                return False
        compact_verified, compact_target_xyz, compact_tool_xyz, compact_error = transport_pose()
        if not compact_verified:
            return False
        driver.gmap.clear_dynamic()
        driver.gmap.add_obstacles(obstacles)
        chassis, yaw = self.env.chassis_pose()
        candidates = frozen_main._parking_candidates(self.env, driver.gmap,
            place_xy, start_xy=chassis[:2], start_yaw=yaw, arm_limit_deg=60.,
            planner_mode="astar", full_collision_check=True, fast_search=False)
        ordering_navigation = self._r6_departure_certificate(place_xy, color, expected_replan=pending)
        ordering_EE = {"passed": None, "reason": "current_EE_not_requested_without_navigation_pass"}
        ordering_EE_requested = ordering_navigation.get("passed") is True
        if ordering_EE_requested:
            try:
                ordering_EE = observed_operation(self.env, "same_drop_order_current_EE_preflight",
                    lambda: self._r6_actual_place_geometry(place_xy, color))
            except R6ManipulationBlocked as exc:
                require_departure_execution_clear(self, expected_replan=pending)
                ordering_EE = {"passed": None, "reason": "current_EE_unavailable",
                    "detail": type(exc).__name__ + ":" + str(exc)}
            # The EE helper may refresh qualified observations. Bind the
            # ordering hint to those same records; refresh=False adds no
            # native measurement, FK, arm motion or route search.
            ordering_navigation = self._r6_departure_certificate(place_xy, color, expected_replan=pending)
        candidates, allocation = allocate_loaded_recovery_slots(candidates, place_xy,
            chassis[:2], ordering_EE, ordering_navigation)
        record_departure(self.env, "same_drop_direction_slot_allocation", target_color=color,
            allocation=allocation, additional_current_EE_preflights=int(ordering_EE_requested),
            ordering_navigation_certificate_evaluations=1 + int(ordering_EE_requested),
            navigation_rechecked_after_current_EE=ordering_EE_requested,
            ordering_navigation_recheck_adds_native_measurement_or_FK=False,
            additional_near_yaw_EE_scans=0, motion_or_qualification_granted=False)
        events = getattr(self, "_r6_parking_recovery_events", [])
        self._r6_parking_recovery_events = events
        # At most two new complete route executions; no recursive retry or
        # relaxation of parent arrival, joint, payload or mechanics gates.
        motion_attempts = 0
        for slot_index, (pool_index, candidate) in enumerate(zip(allocation["ordered_selected_indices"], candidates)):
            _, spot = candidate
            if not same_recovery_identity():
                return False
            require_departure_execution_clear(self, expected_replan=pending)
            if (getattr(self.env, "_carry", None) is not carry or
                    float(self.env.data.ctrl[self.env.ctrl_grip]) != original_gripper_command):
                return False
            current_compact, compact_target_xyz, compact_tool_xyz, compact_error = transport_pose()
            if not current_compact:
                return False
            gate = record_departure(self.env, "same_drop_candidate_evaluation", target_color=color,
                candidate_slot_index=slot_index, original_full_pool_index=pool_index,
                original_candidate_score=float(candidate[0]), candidate_xy_m=list(spot),
                requested_object_drop_xy_m=list(place_xy),
                stage="entered", reason=None, nominal_full_EE_called=False,
                route_attempted=False, original_route_returned=None,
                actual_full_EE_called=False, candidate_is_execution_qualification=False)
            arguments = observed_operation(self.env, "repark_candidate_geometry_observation",
                self._r6_geometry_arguments)
            current_departure = self._r6_departure_certificate(place_xy, color,
                expected_replan=pending)
            predicted_departure = self._r6_departure_certificate(place_xy, color,
                base_xy=spot, expected_replan=pending)
            noop = ineffective_loaded_candidate(self.env.chassis_xy(), spot, current_departure)
            if predicted_departure.get("passed") is not True or noop:
                gate.update(stage="navigation_preflight", reason=("known_bad_stop_inside_native67mm_ball" if noop
                    else "navigation_necessary_condition_rejected"),
                    original_navigation_certificate=deepcopy(predicted_departure), route_budget_consumed=False)
                record_departure(self.env, "same_drop_candidate_departure_rejected",
                    target_color=color, candidate_xy_m=list(spot), certificate=predicted_departure,
                    unchanged_bad_stop_may_fit_native_67mm_arrival_ball=noop, route_budget_consumed=False)
                continue
            # The same qualified neighbor records drive BOTH the geometry
            # check and the original complete route planner. No held target
            # forecast is inserted in the executing loaded map.
            driver.gmap.clear_dynamic()
            driver.gmap.add_obstacles([
                (*row["xy_m"], frozen_main._block_obstacle_radius(row["xy_m"], place_xy), c)
                for c, row in predicted_departure["neighbor_observation_records"].items()])
            goal_yaw = main_v2._best_parking_yaw(self.env, spot, place_xy, yaw)
            gate["goal_yaw_rad"] = None if goal_yaw is None else float(goal_yaw)
            if goal_yaw is None:
                gate.update(stage="goal_yaw", reason="original_goal_yaw_unavailable")
                continue
            if not main_v2._parking_pose_robust(self.env, spot, place_xy, goal_yaw, carried=True):
                gate.update(stage="parking_robustness", reason="original_parking_robustness_rejected")
                continue
            try:
                release = self._r6_resolve_release_request(place_xy, color, arguments=arguments,
                    base_xy=spot, base_yaw=goal_yaw)
            except R6ManipulationBlocked as exc:
                gate.update(stage="release_solver", reason="original_release_solver_rejected",
                    original_exception_class=type(exc).__name__, original_reason=str(exc))
                continue
            gate["nominal_full_EE_called"] = True
            assessment = evaluate_manipulation(self.env, base_xy=spot,
                base_yaw=goal_yaw, target_xy=release["resolved_tool_xy_m"], stage="place",
                placed_object_xy=place_xy,
                obstacles=arguments["observed_obstacles"],
                target_color=color, low_tool_z=release["resolved_z_m"],
                geometry=self._r6_geometry(),
                gripper_qpos=np.asarray(self.env.data.qpos[self.env.gripper_qpos_idx]).copy(),
                held_payload=arguments["held_payload"])
            if assessment.get("passed") is not True:
                rejection = assessment.get("rejection") or assessment
                gate.update(stage="nominal_full_EE", reason=assessment.get("reason"),
                    original_EE_rejection={key: deepcopy(rejection.get(key)) for key in
                        ("passed", "reason", "detail", "min_gap_m", "minimum_slack_m", "closest_pair", "violations", "tool_position_m")})
                continue
            if motion_attempts >= 2:
                gate.update(stage="route_budget", reason="original_two_route_budget_exhausted")
                break
            gate.update(stage="route_pending", reason=None)
            motion_attempts += 1
            event = {"event": "same_drop_new_parking_replan", "target_color": color,
                "drop_xy_m": list(place_xy), "parking_xy_m": list(spot),
                "parking_yaw_rad": float(goal_yaw), "geometry": assessment,
                "started_time_s": float(self.env.data.time), "route_executed": False,
                "postcondition_verified": False, "drop_point_changed": False,
                "transport_posture_before_route_verified": compact_verified,
                "tool_xyz_before_route_m": compact_tool_xyz.tolist(),
                "selected_fixed_transport": deepcopy(transport),
                "transport_target_xyz_before_route_m": compact_target_xyz.tolist(),
                "transport_error_before_route_m": compact_error,
                "transport_pose_tolerance_m": float(MOVE_TOL),
                "candidate_slot_index": slot_index, "original_full_pool_index": pool_index,
                "direction_slot_allocation": allocation}
            events.append(event)
            request = getattr(self.env, "r6_replan_request", None)
            # Authorize only this matching recovery route after verified arm
            # retraction and its new full geometry preflight. Ordinary public
            # motion entries remain blocked while replanning is pending.
            driver._r6_recovery_request_authorized = request
            gate["route_attempted"] = True
            try:
                ok, _ = driver.plan_and_drive(tuple(self.env.chassis_xy()), spot,
                                               goal_yaw=float(goal_yaw))
            finally:
                driver._r6_recovery_request_authorized = None
            event["route_executed"] = bool(ok)
            gate["original_route_returned"] = ok if type(ok) is bool else None
            require_departure_execution_clear(self, expected_replan=pending)
            if (not same_recovery_identity() or getattr(self.env, "_carry", None) is not carry or
                    float(self.env.data.ctrl[self.env.ctrl_grip]) != original_gripper_command
                    or not transport_pose()[0]):
                return False
            if not ok:
                gate.update(stage="route", reason="original_route_did_not_return_success")
                if (getattr(self.env, "r6_navigation_blocked", False) or
                        getattr(self.env, "r6_manipulation_abort_request", None) is not None or
                        numerical_abort_reason(self.env) is not None):
                    return False
                continue
            route_contract = getattr(driver, "route_speed_contract", None)
            gate["actual_full_EE_called"] = True
            actual_geometry = observed_operation(self.env, "repark_actual_geometry_observation",
                lambda: self._r6_actual_place_geometry(place_xy, color))
            event["actual_stopping_geometry"] = actual_geometry
            actual_departure = self._r6_departure_certificate(place_xy, color,
                expected_replan=pending)
            event["actual_departure_navigation_clearance"] = actual_departure
            current_departure = actual_departure
            event["finished_time_s"] = float(self.env.data.time)
            if actual_geometry.get("passed") is not True or actual_departure.get("passed") is not True:
                gate.update(stage="actual_stop", reason=(actual_geometry.get("reason")
                    if actual_geometry.get("passed") is not True else "actual_navigation_necessary_condition_rejected"),
                    original_actual_EE=deepcopy(actual_geometry),
                    original_actual_navigation=deepcopy(actual_departure))
                continue
            contract = getattr(driver, "route_speed_contract", None)
            require_departure_execution_clear(self, expected_replan=pending)
            if not same_recovery_identity() or contract is not route_contract:
                gate.update(stage="contract_or_context", reason="original_recovery_identity_or_route_contract_changed")
                return False
            if driver.planner_mode in ("stable", "ustable", "zmp") and (contract is None
                    or not driver._r5_current_speed_contract_matches()):
                gate.update(stage="speed_contract", reason="original_current_speed_contract_rejected")
                continue
            evidence = {"same_drop_point": list(place_xy),
                "new_route_full_parent_gate_passed": True,
                "actual_geometry_passed": True,
                "necessary_post_release_navigation_clearance": actual_departure,
                "speed_contract_index": getattr(contract, "index", None),
                "route_plan_info": deepcopy(driver.gmap.last_plan_info)}
            if self.r6_acknowledge_replan(color, evidence):
                event["postcondition_verified"] = True
                gate.update(stage="acknowledged", reason=None,
                    actual_complete_postconditions_passed=True)
                return True
            gate.update(stage="acknowledgement", reason="original_replan_acknowledgement_refused")
        return False

    def place(self, place_xy, target_color):
        previous = self._r6_target_color, self._r6_operation
        previous_active = getattr(self.env, "r6_active_manipulation_color", None)
        previous_release_request = getattr(self, "_r6_place_request", None)
        previous_mission = getattr(self, "_r6_place_request_mission_context", None)
        self._r6_place_request_mission_context = getattr(self.env, "r6_task_context", None)
        self._r6_target_color, self._r6_operation = target_color, "place_with_parking_recovery"
        self.env.r6_active_manipulation_color = target_color
        self.env.r6_release_forecast = None
        self._r6_departure_release_candidate = None
        try:
            self._r6_place_request = self._r6_resolve_release_request(place_xy, target_color)
            releases = getattr(self, "_r6_release_height_events", [])
            self._r6_release_height_events = releases
            releases.append(deepcopy(self._r6_place_request))
            print(f"[release-r6] 同一落点工具释放高度 "
                  f"{self._r6_place_request['resolved_z_m'] * 1000.:.2f}mm，已按当前夹持几何复算")
            preflight = self._r2_run_guarded("r6_departure_preflight",
                lambda: self._r6_departure_certificate(place_xy, target_color, refresh=True),
                lambda reason: {"passed": False, "higher_priority_interrupted": True,
                    "reason": reason, "is_prediction": True})
            record_departure(self.env, "prerelease_navigation_clearance", certificate=preflight,
                target_color=target_color, trial_seq=(getattr(self.env, "r6_task_context", None) or {}).get("trial_seq"))
            if preflight.get("higher_priority_interrupted") is True:
                result = False, ["[R6] 原执行保护中断；未授权放置或预测恢复"]
            elif preflight.get("passed") is not True:
                if getattr(self.env, "r6_replan_request", None) is None:
                    self._r6_publish_replan("post_release_navigation_clearance_rejected",
                        requested_drop_xy_m=list(place_xy), certificate=preflight,
                        retraction_required=False, retraction_verified=False,
                        actual_collision_or_mechanics_unsafety_inferred=False)
                result = False, ["[R6] 放后导航必要净空未通过，保持载荷并使用原换停车预算"]
            else:
                result = super().place(place_xy, target_color)
            request = getattr(self.env, "r6_replan_request", None)
            if not request:
                return result
            if (getattr(self.env, "r6_navigation_blocked", False) or
                    getattr(self.env, "r6_manipulation_abort_request", None) is not None):
                raise R6ManipulationBlocked("manipulation_retraction_not_verified")
            if self._r6_replan_same_place(place_xy, target_color):
                # One resumed attempt at the exact caller's requested point.
                self._r6_place_request = self._r6_resolve_release_request(place_xy, target_color)
                releases.append(deepcopy(self._r6_place_request))
                resumed = super().place(place_xy, target_color)
                if getattr(self.env, "r6_replan_request", None) is None:
                    return resumed
            raise R6ManipulationBlocked("same_drop_safe_parking_recovery_exhausted")
        finally:
            self._r6_target_color, self._r6_operation = previous
            self.env.r6_active_manipulation_color = previous_active
            self.env.r6_release_forecast = None
            self._r6_place_request = previous_release_request
            self._r6_place_request_mission_context = previous_mission
            self._r6_departure_release_candidate = None
            from release_center_r6 import clear_placement_motion_scope
            clear_placement_motion_scope(self)


class R6Perception(RGBVisibilityPerceptionMixin, parent.R5Perception):
    # Fixed-camera/floor-cube experiment heuristic. Passive v6 imagery showed
    # 120/246 visible area at the biased centroid. This is an explicit quality
    # screen, not a statistical visibility guarantee or a safety-gate relaxation.
    RGB_AREA_POLICY = AreaQualityPolicy(minimum_visible_area_fraction=.8)
    RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS = {
        "known_initial_unheld_cubes_on_floor": True,
        "known_fixed_camera": True,
        "robot_initially_compact": True,
        "no_base_motion_during_reference_window": True}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parent.R5Perception.latest_instance = self


frozen_main.Controller = R6Controller
frozen_main.SimEnv = R6SimEnv
frozen_main.KinematicDriver = R6KinematicDriver
frozen_main.GridMap = R6GridMap
frozen_main.Perception = R6Perception
frozen_main.sense_block_obstacles = _sense_r6
frozen_main.navigate_to = _navigate_r6
selector = R6TaskSearchEngine(frozen_main, main_v2, main_v6_taskfix, main_ub4_7,
                            policy=parent.selector.policy)
# Both inherited report writers read these explicit engine bindings.
r2_entry.selector = r3_entry.selector = selector
_r6_choose = parent.parent.final_failure_recovery.wrap_choose_target(selector.choose_target)
frozen_main.choose_target = _r6_choose
parent.parent._guarded_choose_target = _r6_choose


def _r6_postplacement_epoch(env, per, ctrl, driver, options, target, mission_context, record):
    result = apply_completed_placement_epoch(
        env, per, ctrl, driver, options, target, mission_context, record)
    completed_rgb_departure_feedback(env, target=target, mission_context=mission_context,
        record=record, epoch_result=result,
        block_radius_m=frozen_main._block_obstacle_radius((0., 0.), (0., 0.)))
    return result


@wraps(_parent_run_single)
def _run_single_r6(*args, **kwargs):
    # The unchanged V2 wrapper reads mission_plan ONLY from kwargs. Preserve
    # a caller's explicit ninth positional plan by forwarding it by keyword.
    if len(args) == 9:
        if "mission_plan" in kwargs:
            raise TypeError("mission_plan supplied by both position and keyword")
        kwargs = {**kwargs, "mission_plan": args[8]}
        args = args[:8]
    def arg(index, name, default=None):
        return args[index] if len(args) > index else kwargs.get(name, default)
    env, per, ctrl, driver, options = (arg(0, "env"), arg(1, "per"),
        arg(2, "ctrl"), arg(3, "driver"), arg(4, "args"))
    target, seq = arg(5, "target_color"), arg(7, "seq")
    supplied_plan = arg(8, "mission_plan")
    if supplied_plan is None:
        kwargs = {**kwargs, "mission_plan": transport_only_mission(
            FIXED_TRANSPORT_POLICY, target_color=target)}
    elif (isinstance(supplied_plan, dict) and supplied_plan.get("transport") is None
            and not any(key in supplied_plan for key in
                        ("execution_route_check", "pick_spot", "drop_spot"))):
        transport_only = transport_only_mission(FIXED_TRANSPORT_POLICY, target_color=target)
        kwargs = {**kwargs, "mission_plan": {**deepcopy(supplied_plan),
            "transport_profile": transport_only["transport_profile"],
            "transport": transport_only["transport"],
            "fixed_transport_policy": transport_only["fixed_transport_policy"],
            "complete_action_validation_claimed": False,
            "fixed_transport_only_fallback": transport_only["fallback"]}}
    previous = getattr(env, "r6_task_context", None)
    zone_xy = getattr(per, "fixed_zone_xy", None)
    if zone_xy is None and getattr(options, "no_render", False):
        zone_xy = frozen_main.PLACE_POS
    mission_context = {"per": per, "args": options, "target_color": target,
        "trial_seq": seq,
        "mission_plan": deepcopy(arg(8, "mission_plan")),
        "zone_xy": None if zone_xy is None else tuple(zone_xy)}
    env.r6_task_context = mission_context
    started, simulated = time.perf_counter(), float(env.data.time)
    path, turn = env.chassis_distance_m, env.chassis_abs_turn_rad
    ctrl._r6_task_pick_calls = 0
    try:
        mission = arg(8, "mission_plan")
        transport = mission.get("transport") if isinstance(mission, dict) else None
        expected = FIXED_TRANSPORT_POLICY["profiles"]["compact"]
        matches = bool(isinstance(transport, dict) and set(transport) == set(expected) and all(
            not isinstance(transport[key], (bool, np.bool_)) and
            isinstance(transport[key], (int, float, np.floating)) and
            math.isfinite(float(transport[key])) and float(transport[key]) == value
            for key, value in expected.items()))
        if not matches:
            try:
                require_higher_clear(ctrl, numerical_abort_reason)
            except HigherPrioritySafetyAbort:
                # The original boundary retains its numerical/payload/event
                # priority. A stale configuration never waives that boundary.
                return _parent_run_single(*args, **kwargs)
            raise R6ManipulationBlocked("explicit_mission_transport_does_not_match_fixed_candidate_profile")
        result = _parent_run_single(*args, **kwargs)
        if (not getattr(options, "no_render", True) and isinstance(result, tuple)
                and len(result) == 2 and result[0] is True
                and isinstance(result[1], dict) and result[1].get("success") is True):
            _r6_postplacement_epoch(env, per, ctrl, driver, options, target,
                                   mission_context, result[1])
        return result
    except R6ManipulationBlocked as exc:
        # Do not enter the parent's final cleanup, which would unconditionally
        # mark a still-held payload as empty after a failed reset.
        env.stop_wheels()
        env.r6_navigation_blocked = True
        original = getattr(env, "r6_manipulation_abort_request", None)
        pending = getattr(env, "r6_replan_request", None)
        event = {"reason": str(exc), "target_color": target,
                 "original_guard_reason": original.get("reason") if isinstance(original, dict) else None,
                 "pending_replan_reason": pending.get("reason") if isinstance(pending, dict) else None,
                 "time_s": float(env.data.time), "verified_recovery": False}
        if original is None:
            env.r6_manipulation_abort_request = event
        known = numerical_abort_reason(env) is None
        final = np.asarray(env.block_pos(target), float).tolist() if known else None
        calls = int(ctrl._r6_task_pick_calls)
        record = {"trial": seq, "success": False, "target_color": target,
            "attempt_count": calls, "attempts": [{"success": False,
                "failure_reason": str(exc), "control_log": ["[r6] " + str(exc)]}],
            "failure_stage": "manipulation_safety", "failure_code": "execution.manipulation_safety_abort",
            "failure_reason": str(exc), "r6_terminal_execution": True,
            "r6_abort": event, "payload_held_at_stop": bool(env.holding),
            "holding_flag_scope": "registered_transport_only; false_does_not_prove_object_supported_or_released",
            "carry_registered_at_stop": getattr(env, "_carry", None) is not None,
            "unregistered_grasp_last_feedback": (deepcopy(getattr(env,
                "r6_precarry_grasp_feedback", None)) if getattr(env, "_carry", None) is None else None),
            "post_stop_physical_stability_verified": False,
            "final_position_xyz": final, "final_offset_m": None,
            "elapsed_s": time.perf_counter() - started,
            "simulated_task_s": float(env.data.time) - simulated,
            "chassis_path_m": env.chassis_distance_m - path,
            "chassis_abs_turn_rad": env.chassis_abs_turn_rad - turn,
            "mission_plan": arg(8, "mission_plan")}
        return False, record
    finally:
        adapter = getattr(ctrl, "_r6_native_pick_navigation", None)
        if adapter is not None:
            adapter.revoke_mission(mission_context)
        env.r6_task_context = previous


frozen_main._run_single = _run_single_r6
# Preserve the R4 final-empty-failure adapter inside the new mission boundary.
parent.parent._guarded_run_single = _parent_run_single


def _preserve_r6_failure_causes(report):
    # The legacy text-only taxonomy does not know R6's structured event.
    # Preserve its annotation and restore the known execution/skip causes;
    # completion, safety statistics and raw control logs are not changed.
    first_terminal = next((index for index, row in enumerate(report.get("trials", []))
                           if row.get("r6_terminal_execution") is True), None)
    exhausted_picks = {row.get("recovery_target_color") for row in
        (report.get("ub4_r6_manipulation") or {}).get("events", [])
        if row.get("event") == "failed_probe_replanning_exhausted"}
    for index, trial in enumerate(report.get("trials", [])):
        if trial.get("success"):
            continue
        if trial.get("r6_terminal_execution") is True:
            code, stage = "execution.manipulation_safety_abort", "manipulation_safety"
        elif first_terminal is not None and index > first_terminal and trial.get("attempt_count") == 0:
            code, stage = "execution.skipped_after_manipulation_abort", "execution_terminal"
        elif trial.get("target_color") in exhausted_picks and trial.get("attempt_count", 0) > 0:
            code, stage = "task_planning.grasp_recovery_exhausted", "task_planning_recovery"
        else:
            continue
        trial["legacy_failure_annotation"] = {name: trial.get(name) for name in
            ("failure_code", "failure_stage", "failure_label", "recommended_recovery")}
        trial.update(failure_code=code, failure_stage=stage,
            failure_label=("Safe failed-probe reset succeeded; no alternative complete grasp action passed"
                if code == "task_planning.grasp_recovery_exhausted" else
                "R6 structured manipulation event; see r6_abort and ub4_r6_manipulation"),
            recommended_recovery=("bounded_alternative_parking_exhausted; no_physical_unsafety_inferred"
                if code == "task_planning.grasp_recovery_exhausted" else
                "verified_arm_retraction_and_new_action_or_latched_stop"))
    failures = [row for row in report.get("trials", []) if not row.get("success")]
    codes = dict(sorted(Counter(row.get("failure_code", "unknown") for row in failures).items()))
    stages = dict(sorted(Counter(row.get("failure_stage", "unknown") for row in failures).items()))
    report["summary"].update(terminal_failure_counts=codes, failure_stage_counts=stages)
    report["failure_taxonomy"].update(terminal_failure_counts=codes, terminal_failure_stage_counts=stages,
        R6_structured_causes_preserved=True)
    return report


def _write_r6_report(*args, **kwargs):
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    env = R6SimEnv.latest_instance
    controller = getattr(env, "execution_safety_controller", None)
    manipulation = (controller.r6_manipulation_summary() if controller is not None else None)
    report["report_schema_version"] = 24
    report["software_variant"] = "ub4_9_r6_manipulation_geometry_and_contact_recovery"
    report["ub4_v9_release"] = {"version": "U-B4.9-R6", "scientific_method": "U-B4.9",
        "parent_release": "U-B4.9-R5", "mechanics_core": "U-B4.4-frozen",
        "mechanics_model_changed": False, "safety_thresholds_changed": False,
        "grasp_pose_and_manipulation_geometry_changed": True,
        "status": "development_candidate; qualification_is_recorded_separately"}
    report["ub4_v9"]["promotion_status"] = "R6_candidate_not_automatically_promoted"
    report["ub4_r6_manipulation"] = manipulation
    report["ub4_r6_probe_motion"] = {"policy": PROBE_MOTION_POLICY,
        "events": deepcopy(getattr(controller, "_r6_probe_motion_events", [])),
        "original_trial_lift_distance_and_hold_and_acceptance_unchanged": True,
        "gripper_force_friction_and_physical_model_changed": False}
    report["ub4_r6_fixed_transport_policy"] = {**deepcopy(FIXED_TRANSPORT_POLICY),
        "installed_for_planning_and_execution": True,
        "same_candidate_profile_table_for_all_task_sessions": True,
        "manual_fallback_grants_complete_action_validation": False,
        "posture_qualification_recorded_separately": True}
    _preserve_r6_failure_causes(report)
    report["ub4_r6_payload_geometry_state"] = payload_geometry_summary(env)
    report["ub4_r6_arm_tracking"] = controller.arm_tracking_summary() if controller is not None else None
    report["ub4_r6_task_search"] = selector.summary()
    report["ub4_r6_departure_readiness"] = departure_summary(env)
    report["ub4_r6_observation_map"] = {
        "policy": "complete_neighbor_identities; per_object_original_timestamp; maximum_age_20s",
        "missing_detection_erases_old_neighbor": False,
        "release_forecast_is_a_current_operation_prediction_not_RGB": True,
        "last_records": deepcopy(getattr(env, "r6_observation_records", {})),
        "last_missing": list(getattr(env, "r6_observation_missing", []))}
    report["ub4_r6_parking_recovery"] = deepcopy(getattr(controller, "_r6_parking_recovery_events", []))
    report["ub4_r6_pick_recovery"] = deepcopy(getattr(controller, "_r6_pick_recovery_events", []))
    report["ub4_r6_pick_feedback_recovery"] = deepcopy(
        getattr(controller, "_r6_pick_feedback_recovery_events", []))
    adapter = getattr(controller, "_r6_native_pick_navigation", None)
    report["ub4_r6_pick_navigation_recovery"] = {
        "policy": "verified_reset_consumed_at_native_navigation; exact_arrival_hint_keeps_full_parent_gate",
        "events": deepcopy(adapter.events if adapter is not None else []),
        "original_retry_budget_changed": False, "original_safety_thresholds_changed": False,
        "late_target_handoff": deepcopy(getattr(controller, "_r6_pick_target_handoff_events", []))}
    report["ub4_r6_original_probes"] = deepcopy(getattr(controller, "_r6_original_probe_history", []))
    report["ub4_r6_pick_action_revalidations"] = deepcopy(
        getattr(controller, "_r6_pick_action_revalidation_events", []))
    report["ub4_r6_exact_no_rotation"] = {
        "policy": deepcopy(NO_ROTATION_POLICY),
        "enabled": R6TaskSession.final_turn is ExactCurrentPoseNoRotationMixin.final_turn,
        "nonzero_turns_use_original_model": True,
        "reference_is_a_nominal_nonpivot_check_not_stationary_calibration": True}
    report["ub4_r6_native_arrival_precision"] = {
        "policy": deepcopy(PRECISION_POLICY),
        "events": deepcopy(getattr(controller, "_r6_native_arrival_precision_events", [])),
        "original_parent_navigation_still_required": True}
    report["ub4_r6_failed_probe_strict_precision"] = {
        "policy": deepcopy(STRICT_PARKING_PRECISION_POLICY),
        "events": deepcopy(getattr(getattr(env, "r6_driver", None), "_r6_strict_precision_events", [])),
        "ordinary_navigation_and_native_arrival_precision_use_original_dispatch": True,
        "complete_actual_action_validation_still_required": True}
    report["ub4_r6_lattice_phase"] = {"policy": deepcopy(PHASE_LATTICE_POLICY),
        "execution_map": (env.r6_driver.gmap.phase_lattice_summary()
            if isinstance(getattr(getattr(env, "r6_driver", None), "gmap", None), R6GridMap) else None),
        "planning_query_records": "ub4_r6_task_search.sessions[*].r6_lattice_phase",
        "execution_map_summary_scope": "last_driver_map_only; not_complete_execution_history",
        "historical_registered_phase_trigger_count": None,
        "new_tracking_or_arrival_ball_certificate_claimed": False,
        "phase_wrapper_tracker_kernel_and_runtime_safety_gates_changed": False,
        "failed_probe_precision_input_changes_are_reported_separately":
            "ub4_r6_failed_probe_strict_precision"}
    report["ub4_r6_geometric_reference_memo"] = {
        "policy": deepcopy(GEOMETRIC_ASTAR_MEMO_POLICY),
        "explicit_session_snapshot_binding_required": True,
        "final_route_mechanics_and_speed_gates_still_run": True,
        "measured_counts": "ub4_r6_task_search.sessions[*].r3_performance.leaf"}
    report["ub4_r6_clearance_penalty_table"] = {
        "policy": deepcopy(CLEARANCE_TABLE_POLICY),
        "original_Astar_loop_and_per_node_cache_preserved": True,
        "measured_counts": "ub4_r6_task_search.sessions[*].r3_performance.leaf"}
    observer = R6Perception.latest_instance
    report["ub4_r6_postplacement_rgb_reference"] = postplacement_epoch_summary(observer)
    report["ub4_r6_postplacement_rgb_reference"]["explicit_R6_entry_binding_active"] = (
        frozen_main._run_single is _run_single_r6)
    report["ub4_r6_rgb_visibility"] = (observer.rgb_visibility_summary()
        if isinstance(observer, R6Perception) else None)
    if report["ub4_r6_rgb_visibility"] is not None:
        report["ub4_r6_rgb_visibility"].update(
            explicit_R6_entry_binding_active=frozen_main.Perception is R6Perception,
            policy="explicit_R6_fixed_camera_ground_reference_area_quality_heuristic",
            same_native_metadata_preservation_installed=True,
            no_render_mode_uses_original_truth_observations=bool(env.renderer is None))
        counts = report["ub4_r6_postplacement_rgb_reference"]["counts"]
        report["ub4_r6_rgb_visibility"].update(
            original_mixin_native_locate_count_excludes_completed_placement_epoch=True,
            extra_render_calls=counts["extra_render_calls"],
            extra_original_base_locate_calls=counts["original_base_locate_calls"],
            extra_same_frame_mask_evaluations=counts["extra_mask_evaluations"],
            extra_render_accounting="completed_placement_epoch_only; departure_observation_requests_are_reported_separately",
            departure_actual_extra_render_count_unknown=True,
            postplacement_reference_scope="same_completed_RGB_target_only; heuristic_not_full_visibility_proof")
    report["ub4_r6_release_height"] = {"policy": "same_object_center_current_payload_geometry_tool_XYZ_reference",
        "same_drop_xy_preserved": True, "physical_safety_thresholds_changed": False,
        "drop_xy_scope": "intended_object_center; tool_reference_XY_may_change",
        "payload_pose_source": "simulation_current_relative_pose_telemetry",
        "full_state_sensor_estimated": False,
        "FK_reference_convergence_is_not_physical_placement_accuracy": True,
        "events": deepcopy(getattr(controller, "_r6_release_height_events", []))}
    driver = getattr(env, "r6_driver", None)
    exit_bindings = known_legacy_exit_bindings(R6GridMap, R6KinematicDriver, R6SimEnv)
    report["ub4_r5_component_configuration"]["certified_refined_navigation_active"] = (
        frozen_main.GridMap is R6GridMap and issubclass(R6GridMap, parent.R5GridMap) and
        exit_bindings["grid_wrapper_known"] and exit_bindings["resample_wrapper_known"] and
        exit_bindings["R5_escape_anchor_preserved"] and exit_bindings["R5_resample_anchor_preserved"])
    report["ub4_r5_component_configuration"]["protected_refined_exit_execution_active"] = (
        frozen_main.KinematicDriver is R6KinematicDriver and
        isinstance(driver, parent.R5KinematicDriver) and
        exit_bindings["driver_wrapper_known"] and exit_bindings["R5_follow_anchor_preserved"])
    report["ub4_r6_legacy_empty_exit"] = legacy_exit_summary(driver)
    report["ub4_r6_component_configuration"] = {
        "actual_empty_legacy_body_axis_exit_active":
            exit_bindings["grid_wrapper_known"] and exit_bindings["driver_wrapper_known"] and
            exit_bindings["resample_wrapper_known"] and exit_bindings["R5_resample_anchor_preserved"],
        "legacy_escape_per_step_Nav_guard_active": exit_bindings["env_step_wrapper_known"],
        "postrelease_navigation_clearance_prevention_active":
            hasattr(R6Controller, "_r6_check_departure_before_release"),
        "full_end_effector_geometry_active": frozen_main.Controller is R6Controller,
        "manipulation_step_guard_active": isinstance(env, R6ManipulationEnvMixin),
        "task_geometry_gate_active": isinstance(selector, R6TaskSearchEngine),
        "R4_nominal_recovery_preserved": isinstance(controller, parent.R5Controller),
        "R4_final_failure_recovery_preserved": _parent_run_single is parent.parent._guarded_run_single,
        "R5_navigation_recovery_preserved": isinstance(driver, parent.R5KinematicDriver),
        "model_based_arm_bias_compensation_active": isinstance(controller, GravityCompensatedArmMixin),
        "current_payload_relative_geometry_active": isinstance(env, R6PayloadGeometryStateMixin),
        "qualified_native_RGB_adapter_active": frozen_main.Perception is R6Perception,
        "completed_RGB_placement_reference_epoch_active": frozen_main._run_single is _run_single_r6,
        "verified_empty_pick_feedback_recovery_active":
            R6Controller.recover_for_retry is not R6ManipulationControllerMixin.recover_for_retry,
        "native_retry_navigation_and_target_handoff_active": frozen_main.navigate_to is _navigate_r6,
        "exact_current_pose_no_extra_turn_active":
            R6TaskSession.final_turn is ExactCurrentPoseNoRotationMixin.final_turn,
        "verified_native_pick_arrival_precision_active":
            isinstance(driver, R6KinematicDriver) and
            adapter is not None and adapter.parent_navigation is _parent_navigation_with_precision_r6,
        "failed_probe_stricter_precision_inputs_active":
            isinstance(driver, StrictPrecisionTurnMixin) and
            exit_bindings["strict_drive_known_outer_wrapper"] and
            exit_bindings["strict_drive_original_immediate_parent"] and
            exit_bindings["strict_turn_known_outer_wrapper"] and
            exit_bindings["strict_turn_original_immediate_parent"] and
            bounded_failed_probe_replan.__globals__.get("strict_failed_probe_precision") is
                strict_failed_probe_precision and
            "strict_failed_probe_precision" in bounded_failed_probe_replan.__code__.co_names,
        "bounded_original_probe_timing_active": PROBE_MOTION_POLICY ==
            "precisely_bound_unregistered_pick_probe_nseg100_v1" and
            "resolve_probe_motion" in R6Controller.move_tool.__code__.co_names,
        "empty_original_resolution_lattice_phase_active": frozen_main.GridMap is R6GridMap,
        "known_payload_lattice_phase_context_active": frozen_main.GridMap is R6GridMap and
            PHASE_LATTICE_POLICY.get("loaded_context_version") ==
                "known50g_fixed20cm26cm_nominal_or_registered_payload_v1",
        "payload_centered_release_reference_active":
            "compute_release_center_goal" in R6Controller._r6_resolve_release_request.__code__.co_names and
            "placement_motion_scope" in R6Controller.move_tool.__code__.co_names,
        "exact_geometric_reference_memo_active": R6GridMap.astar is ExactGeometricAStarMemoMixin.astar,
        "exact_native_clearance_table_active": R6GridMap._cache_clearance_cost is
            NativeClearancePenaltyTableMixin._cache_clearance_cost,
        "explicit_fixed_transport_binding_active": frozen_main.TRANSPORT_PROFILES ==
            FIXED_TRANSPORT_POLICY["profiles"],
        "old_physical_safety_thresholds_changed": False}
    # This inherited component has a new outer mission boundary; record its
    # actual nesting rather than pretending the function identity is unchanged.
    report["ub4_r4_component_configuration"]["final_failure_recovery_active"] = (
        _parent_run_single is parent.parent._guarded_run_single and
        frozen_main._run_single is _run_single_r6 and frozen_main.choose_target is _r6_choose)
    path.write_text(json.dumps(_json_finite(report), ensure_ascii=False, indent=2,
                              allow_nan=False) + "\n", encoding="utf-8")
    return path


frozen_main.write_report = _write_r6_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()
