"""Actual R6 entry binding contracts with fake native returns/motion helpers.

No environment is constructed and no physics/route is executed. The tests
exercise the production retry commit, V2 navigation adapter, RGB MRO, original
observation-map producer and metadata adapter rather than replacing them with
copies of their implementation.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import main_ub4_9_r6 as entry


ROOT = Path(__file__).resolve().parent


def mission():
    return {"color": "red", "pick_spot": [0., .3], "drop_spot": [-.3, .4],
        "drop_xy": [-.5, .4], "transport": deepcopy(entry.FIXED_TRANSPORT_POLICY["profiles"]["compact"]),
        "transport_profile": "compact", "adaptive_drop_offset": [-.1, -.06],
        "execution_route_check": {"passed": True, "pick_goal_yaw_rad": .1,
            "delivery_goal_yaw_rad": .2}}


class RetryCommitContracts(unittest.TestCase):
    def setUp(self):
        self.original = mission()
        self.original_bytes = deepcopy(self.original)
        self.context = {"mission_plan": deepcopy(self.original), "per": object(),
            "args": SimpleNamespace(no_render=False), "zone_xy": [-.45, .55], "target_color": "red"}
        self.request = {"target_color": "red", "interrupted_operation": "pick",
            "retraction_verified": True, "reason": "unsafe_manipulation_segment", "time_s": 314.}
        self.env = SimpleNamespace(data=SimpleNamespace(time=314., qpos=np.zeros(2), ctrl=np.zeros(1)),
            _carry=None, holding=False, ctrl_grip=0, gripper_qpos_idx=[0, 1],
            r6_replan_request=self.request, r6_task_context=self.context,
            r6_manipulation_abort_request=None, r6_navigation_blocked=False,
            arm_tracking_abort_request=None, stops=0, r6_manipulation_events=[])
        self.env.stop_wheels = lambda: setattr(self.env, "stops", self.env.stops + 1)
        self.ctrl = object.__new__(entry.R6Controller)
        self.ctrl.env = self.env
        self.ctrl._r6_target_color = self.ctrl._r6_operation = None
        self.ctrl._r6_provisional_context = self.ctrl._r6_provisional_retreat_pending = None
        self.ctrl._r2_abort_reason = lambda: None
        self.prepared_adapter = SimpleNamespace(arrival=None, pick_target=None)
        self.prepared_arrival, self.prepared_target = object(), object()
        self.env.execution_safety_controller = self.ctrl
        self.ack = Mock(wraps=self.ctrl.r6_acknowledge_replan)
        self.ctrl.r6_acknowledge_replan = self.ack
        self.proposal = deepcopy(self.original)
        self.proposal["pick_spot"] = [.1, .2]
        self.proposal["execution_route_check"]["pick_goal_yaw_rad"] = .7
        self.evidence = {"recovery_kind": "fresh_observation_and_current_stop_full_action_revalidation",
            "base_motion_not_required": True, "new_route_executed": False,
            "new_speed_contract_created_or_claimed": False,
            "complete_action_revalidated": True, "actual_stopping_pose_revalidated": True,
            "remaining_action_binding": "original_drop_transport_speed_and_delivery_yaw_locked_and_revalidated",
            "pending_request_still_requires_caller_acknowledgement": True}
        self.outcome = {"passed": True, "checked_action": deepcopy(self.proposal),
            "observed_target_xy": [.4, .1], "evidence": deepcopy(self.evidence), "events": []}
        previous = entry.main_v2._active_mission_plan
        entry.main_v2._active_mission_plan = self.original
        self.addCleanup(setattr, entry.main_v2, "_active_mission_plan", previous)

    def invoke(self, outcome=None, hook=None, *, prepare=None):
        def consume(*args, **kwargs):
            if hook: hook()
            return deepcopy(self.outcome if outcome is None else outcome)
        with patch.object(entry, "consume_verified_empty_pick_recovery", side_effect=consume) as helper, \
             patch.object(entry.R6ManipulationControllerMixin, "recover_for_retry", side_effect=AssertionError("legacy reset executed")) as legacy, \
             patch.object(self.ctrl, "_r6_prepare_generic_handoff", side_effect=prepare,
                return_value=(self.prepared_adapter, self.prepared_arrival, self.prepared_target)):
            result = self.ctrl.recover_for_retry("red", .06)
        return result, helper, legacy

    def assert_not_committed(self):
        self.assertIs(entry.main_v2._active_mission_plan, self.original)
        self.assertEqual(self.original, self.original_bytes)
        self.ack.assert_not_called()

    def test_success_swaps_actual_active_binding_without_rewriting_original_dict_or_reset(self):
        lines, helper, legacy = self.invoke()
        self.assertTrue(lines)
        helper.assert_called_once()
        legacy.assert_not_called()
        self.ack.assert_called_once_with("red", self.evidence)
        self.assertIsNone(self.env.r6_replan_request)
        self.assertEqual(entry.main_v2._active_mission_plan, self.proposal)
        self.assertIsNot(entry.main_v2._active_mission_plan, self.original)
        self.assertEqual(self.original, self.original_bytes)
        self.assertEqual(self.context["mission_plan"], self.proposal)
        self.assertIsNot(self.context["mission_plan"], entry.main_v2._active_mission_plan)
        self.assertFalse(self.env.holding)
        self.assertIsNone(self.env._carry)
        self.assertTrue(self.ctrl._r6_pick_feedback_recovery_events[-1]["committed"])
        self.assertIs(self.prepared_adapter.arrival, self.prepared_arrival)
        self.assertIs(self.prepared_adapter.pick_target, self.prepared_target)

    def test_atomic_preparation_failure_never_acknowledges_or_installs_partial_action(self):
        def fail(*args):
            self.assertIs(self.env.r6_replan_request, self.request)
            self.ack.assert_not_called()
            raise ValueError("actual arrival/qualified target evidence unavailable")
        with self.assertRaisesRegex(entry.R6ManipulationBlocked, "generic_pick_handoff_not_verified"):
            self.invoke(prepare=fail)
        self.assert_not_committed()
        self.assertIs(self.env.r6_replan_request, self.request)
        self.assertIsNone(self.prepared_adapter.arrival)
        self.assertIsNone(self.prepared_adapter.pick_target)

    def test_mutated_pending_during_preparation_cannot_be_acknowledged(self):
        def change(*args):
            self.request["reason"] = "new_contact_during_prepare"
            return self.prepared_adapter, self.prepared_arrival, self.prepared_target
        with self.assertRaisesRegex(entry.R6ManipulationBlocked, "scope_changed_before_commit"):
            self.invoke(prepare=change)
        self.assert_not_committed()
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_next_real_V2_navigation_uses_the_revalidated_pick_spot_and_yaw(self):
        self.invoke()
        driver = SimpleNamespace(plan_and_drive=lambda *args, **kwargs: (True, None))
        seen = []
        def native_navigation(env, driver, target, **kwargs):
            rows = entry.frozen_main._parking_candidates()
            self.assertEqual(rows, [(0., tuple(self.proposal["pick_spot"]))])
            start, goal = (0., 0.), rows[0][1]
            driver.plan_and_drive(start, goal, goal_yaw=-2.)
            return rows[0][1], True
        def actual_drive(start, goal, goal_yaw=None):
            seen.append((start, goal, goal_yaw)); return True, None
        driver.plan_and_drive = actual_drive
        with patch.object(entry.main_v2, "_frozen_navigate_to", side_effect=native_navigation):
            result = entry.main_v2._navigate_to_v2(self.env, driver, (.4, .1))
        self.assertTrue(result[1])
        self.assertEqual(seen, [((0., 0.), tuple(self.proposal["pick_spot"]), .7)])
        self.assertEqual(self.original, self.original_bytes)

    def test_failed_helper_never_acknowledges_or_swaps(self):
        with self.assertRaises(entry.R6ManipulationBlocked): self.invoke({"passed": False, "reason": "full gate rejects"})
        self.assert_not_committed()
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_wrong_color_or_changed_remaining_action_cannot_commit(self):
        for mutate in (lambda action: action.update(color="blue"),
                       lambda action: action["transport"].update(speed_scale=1.),
                       lambda action: action.update(drop_xy=[9., 9.]),
                       lambda action: action["execution_route_check"].update(delivery_goal_yaw_rad=.3)):
            with self.subTest(mutate=mutate):
                outcome = deepcopy(self.outcome); mutate(outcome["checked_action"])
                with self.assertRaises(entry.R6ManipulationBlocked): self.invoke(outcome)
                self.assert_not_committed()

    def test_equal_copy_of_pending_request_cannot_commit(self):
        with self.assertRaises(entry.R6ManipulationBlocked):
            self.invoke(hook=lambda: setattr(self.env, "r6_replan_request", deepcopy(self.request)))
        self.assert_not_committed()

    def test_same_pending_object_with_changed_contents_cannot_commit(self):
        with self.assertRaises(entry.R6ManipulationBlocked):
            self.invoke(hook=lambda: self.request.update(reason="a_new_fault"))
        self.assert_not_committed()
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_replaced_active_mission_even_equal_cannot_commit(self):
        replacement = deepcopy(self.original)
        with self.assertRaises(entry.R6ManipulationBlocked):
            self.invoke(hook=lambda: setattr(entry.main_v2, "_active_mission_plan", replacement))
        self.assertIs(entry.main_v2._active_mission_plan, replacement)
        self.ack.assert_not_called()

    def test_replaced_task_context_cannot_acknowledge_old_context(self):
        replacement = deepcopy(self.context)
        with self.assertRaises(entry.R6ManipulationBlocked):
            self.invoke(hook=lambda: setattr(self.env, "r6_task_context", replacement))
        self.assert_not_committed()

    def test_changed_context_remaining_action_cannot_commit(self):
        with self.assertRaises(entry.R6ManipulationBlocked):
            self.invoke(hook=lambda: self.context["mission_plan"]["transport"].update(speed_scale=1.))
        self.assert_not_committed()

    def test_missing_or_wrong_active_context_is_rejected_before_helper(self):
        for context, active in ((None, self.original), ({}, self.original),
                (self.context, None), (self.context, {**self.original, "color": "blue"})):
            with self.subTest(context=context, active=active):
                self.env.r6_task_context = context
                entry.main_v2._active_mission_plan = active
                with patch.object(entry, "consume_verified_empty_pick_recovery") as helper:
                    with self.assertRaises(entry.R6ManipulationBlocked): self.ctrl.recover_for_retry("red", .06)
                helper.assert_not_called(); self.ack.assert_not_called()

    def test_missing_or_unverified_typed_evidence_cannot_commit(self):
        for evidence in (None, {}, {"bogus": True}, {**self.evidence, "complete_action_revalidated": False},
                         {**self.evidence, "actual_stopping_pose_revalidated": False}):
            with self.subTest(evidence=evidence):
                outcome = {**deepcopy(self.outcome), "evidence": evidence}
                with self.assertRaises(entry.R6ManipulationBlocked): self.invoke(outcome)
                self.assert_not_committed()

    def test_new_abort_prevents_actual_ack_and_swap(self):
        with self.assertRaises(entry.R6ManipulationBlocked):
            self.invoke(hook=lambda: setattr(self.env, "r6_manipulation_abort_request", {"reason": "new_contact"}))
        self.assertIs(entry.main_v2._active_mission_plan, self.original)
        self.assertIs(self.env.r6_replan_request, self.request)
        # The acknowledgement method may be called but its inherited guard
        # refuses before clearing the request; this is a failed commit.
        self.assertFalse(self.ctrl._r6_pick_feedback_recovery_events[-1]["committed"])

    def test_ordinary_no_pending_retry_keeps_original_parent_path(self):
        self.env.r6_replan_request = None
        with patch.object(entry.R6ManipulationControllerMixin, "recover_for_retry", return_value=["parent retry"]) as parent, \
             patch.object(entry, "consume_verified_empty_pick_recovery") as helper:
            self.assertEqual(self.ctrl.recover_for_retry("red", .06), ["parent retry"])
        parent.assert_called_once_with("red", .06); helper.assert_not_called()
        self.assert_not_committed()


class NativeNavigationBindingContracts(unittest.TestCase):
    """Use the actual entry wrapper, adapter, V2 force binding and handoff.

    Native motion/vision/full-action computation are fake boundaries. The
    ownership, argument flow, one-shot checks and exception pathways are real.
    """
    def setUp(self):
        self.action = mission()
        self.context = {"target_color": "red", "mission_plan": deepcopy(self.action),
            "args": SimpleNamespace(no_render=False, retries=1), "per": object(), "zone_xy": [-.45, .55]}
        self.env = SimpleNamespace(data=SimpleNamespace(time=10., qpos=np.zeros(2), ctrl=np.zeros(1)),
            _carry=None, holding=False, ctrl_grip=0, gripper_qpos_idx=[0, 1],
            position=np.array([0., .3, 0.]), yaw=.1, r6_task_context=self.context,
            r6_replan_request=None, r6_manipulation_abort_request=None, r6_navigation_blocked=False,
            arm_tracking_abort_request=None, stops=0, r6_manipulation_events=[])
        self.env.chassis_xy = lambda: self.env.position[:2].copy()
        self.env.chassis_pose = lambda: (self.env.position.copy(), self.env.yaw)
        self.env.arm_base_world = lambda: self.env.position + [0., 0., .29]
        self.env.stop_wheels = lambda: setattr(self.env, "stops", self.env.stops + 1)
        for name in ("block_pos", "render", "step"):
            setattr(self.env, name, Mock(side_effect=AssertionError("No object truth/render/physics")))
        self.driver = SimpleNamespace(route_speed_contract=object(), planner_mode="ustable")
        self.env.r6_driver = self.driver
        self.ctrl = object.__new__(entry.R6Controller)
        self.ctrl.env = self.env
        self.ctrl._r6_target_color = self.ctrl._r6_operation = None
        self.ctrl._r6_provisional_context = self.ctrl._r6_provisional_retreat_pending = None
        self.ctrl._r6_failed_probe_replan_required = None
        self.ctrl._r6_task_pick_calls = 1
        self.ctrl._r2_abort_reason = lambda: None
        self.env.execution_safety_controller = self.ctrl
        self.target = [.4, .1]
        self.row = {"color": "red", "xy_m": list(self.target), "source": "fixed_rgb",
            "timestamp_s": 10., "measurement_id": "same-native-rgb-17", "area_px": 246.,
            "is_new_measurement": False}
        self.evidence = {"complete_action_revalidated": True, "actual_stopping_pose_revalidated": True,
            "remaining_action_binding": "original_drop_transport_speed_and_delivery_yaw_locked_and_revalidated"}
        self.snapshot = lambda env: {"time": env.data.time, "base": env.position.tolist(),
            "yaw": env.yaw, "qpos": env.data.qpos.tolist(), "ctrl": env.data.ctrl.tolist()}
        self.native_calls = []
        self.native_success = True
        self.replan = Mock(side_effect=AssertionError("No reset receipt must not replan"))
        self.adapter = entry.NativePickNavigationAdapter(self.ctrl,
            get_active=lambda: entry.main_v2._active_mission_plan,
            set_active=lambda action: setattr(entry.main_v2, "_active_mission_plan", action),
            parent_navigation=entry.main_v2._navigate_to_v2, replan=self.replan,
            numerical=lambda env: None, qualified_reader=lambda env, color, refresh: deepcopy(self.row),
            snapshot=self.snapshot)
        self.ctrl._r6_native_pick_navigation = self.adapter
        previous = entry.main_v2._active_mission_plan
        entry.main_v2._active_mission_plan = self.action
        self.addCleanup(setattr, entry.main_v2, "_active_mission_plan", previous)
        def native(env, driver, target, *args, **kwargs):
            self.native_calls.append({"target": list(target), "args": args, "kwargs": kwargs,
                "parking": entry.frozen_main._parking_candidates()})
            driver.plan_and_drive((0., 0.), tuple(entry.main_v2._active_mission_plan["pick_spot"]), goal_yaw=-2.)
            return tuple(env.chassis_xy()), self.native_success
        self.native = native
        self.drives = []
        self.driver.plan_and_drive = lambda start, goal, goal_yaw=None: (
            self.drives.append((tuple(goal), goal_yaw)) or (True, None))

    def navigate(self, **kwargs):
        with patch.object(entry.main_v2, "_frozen_navigate_to", side_effect=self.native), \
             patch.object(entry.frozen_main, "_parking_candidates", return_value=[(99., (9., 9.))]):
            return entry.frozen_main.navigate_to(self.env, self.driver, self.target, **kwargs)

    def prepare_arrival(self):
        adapter, arrival, target = self.ctrl._r6_prepare_generic_handoff(
            self.context, self.action, self.target, self.evidence)
        self.assertIs(adapter, self.adapter)
        adapter.arrival, adapter.pick_target = arrival, target
        return arrival, target

    def test_real_generic_prepare_binds_current_pose_and_qualified_native_identity_without_ack(self):
        pending = {"target_color": "red", "interrupted_operation": "pick", "retraction_verified": True}
        self.env.r6_replan_request = pending
        with patch.object(self.ctrl, "r6_acknowledge_replan") as ack:
            arrival, target = self.prepare_arrival()
        ack.assert_not_called()
        self.assertIs(self.env.r6_replan_request, pending)
        self.assertIs(arrival.active_action, self.action)
        self.assertIs(target.mission, self.context)
        self.assertEqual(target.original_qualified_record, self.row)
        self.assertIsNot(target.original_qualified_record, self.row)

    def test_real_preparation_rejects_unqualified_target_before_installing_any_token(self):
        self.row["source"] = "registered_release_forecast"
        with self.assertRaises(ValueError): self.prepare_arrival()
        self.assertIsNone(self.adapter.arrival)
        self.assertIsNone(self.adapter.pick_target)

    def test_actual_frozen_entry_reaches_whole_V2_navigation_and_only_skips_move_away_once(self):
        self.prepare_arrival()
        self.assertIs(entry.frozen_main.navigate_to, entry._navigate_r6)
        self.assertTrue(self.navigate(full_collision_check=True, arm_limit=55.)[1])
        self.assertEqual(self.native_calls[0]["kwargs"],
            {"full_collision_check": True, "arm_limit": 55., "move_away": False})
        self.assertEqual(self.drives, [(tuple(self.action["pick_spot"]), .1)])
        self.assertEqual(self.native_calls[0]["parking"], [(0., tuple(self.action["pick_spot"]))])
        self.navigate(full_collision_check=True)
        self.assertNotIn("move_away", self.native_calls[1]["kwargs"])
        self.assertEqual(len(self.native_calls), 2)
        self.replan.assert_not_called()

    def test_parent_failure_is_preserved_even_with_exact_verified_arrival(self):
        self.prepare_arrival()
        self.native_success = False
        self.assertFalse(self.navigate(full_collision_check=True)[1])
        # The unchanged V2 wrapper also tries its original fallback after the
        # forced parking fails. Both native returns remain False.
        self.assertEqual(len(self.native_calls), 2)
        self.assertTrue(self.adapter.pick_target.consumed)
        self.assertFalse(self.adapter.pick_target.ready)
        with patch.object(entry.R6ManipulationControllerMixin, "pick") as parent:
            result = self.ctrl.pick(self.target, "red", .06)
        self.assertFalse(result[0]); parent.assert_not_called()

    def test_actual_pick_consumes_current_RGB_target_and_revalidates_full_action_before_parent_pick(self):
        self.prepare_arrival(); self.navigate()
        self.row["xy_m"] = [.405, .1]
        checked = deepcopy(self.action)
        with patch.object(self.ctrl, "_r6_validate_retry_pick_action", return_value=(checked, None)) as full, \
             patch.object(entry.R6ManipulationControllerMixin, "pick", return_value=(True, ["original probe passes"])) as parent:
            result = self.ctrl.pick(self.target, "red", .06)
        self.assertTrue(result[0])
        observed, color, spot, yaw = full.call_args.args
        np.testing.assert_array_equal(observed, self.row["xy_m"])
        self.assertEqual(color, "red"); np.testing.assert_array_equal(spot, self.action["pick_spot"])
        self.assertEqual(yaw, .1)
        parent.assert_called_once_with(tuple(self.row["xy_m"]), "red", .06, lift_z=None)
        event = self.ctrl._r6_pick_target_handoff_events[-1]
        self.assertEqual(event["qualified_observation"]["measurement_id"], self.row["measurement_id"])
        self.assertEqual(event["qualified_observation"]["timestamp_s"], 10.)
        self.assertFalse(event["qualified_observation"]["is_new_measurement"])

    def test_failed_actual_handoff_is_sticky_and_never_falls_back_to_old_target(self):
        self.prepare_arrival(); self.navigate()
        with patch.object(self.ctrl, "_r6_validate_retry_pick_action", return_value=(None, "actual full EE rejects")), \
             patch.object(entry.R6ManipulationControllerMixin, "pick") as parent:
            first = self.ctrl.pick(self.target, "red", .06)
            second = self.ctrl.pick(self.target, "red", .06)
        self.assertFalse(first[0]); self.assertFalse(second[0]); parent.assert_not_called()
        self.assertFalse(self.adapter.pick_target.handoff_succeeded)

    def failed_native_pick(self, *, reset_verified=True):
        self.ctrl._r6_task_pick_calls = 0
        producer = {"resolved_z_m": .0435, "original_z_m": .034}
        original_probe = {"centered": False, "original_probe_passed": False, "bilateral_ratio": .97}
        def native_pick(*args, **kwargs):
            self.ctrl._r6_last_completed_grasp_request = producer
            self.env._r6_failed_probe_reset_success_request = producer
            self.env.r6_failed_probe_reset_success = {"color": "red", "verified": reset_verified,
                "reset_serial": 1, "time_s": 10., "original_probe_passed": False,
                "original_probe_result_preserved": True}
            self.env.r6_original_probe_evidence = original_probe
            self.env._r6_original_probe_request_token = producer
            return False, ["original centered/probe gate rejected; low release verified"]
        with patch.object(entry.R6ManipulationControllerMixin, "pick", side_effect=native_pick):
            result = self.ctrl.pick(self.target, "red", .06)
        return result, producer, original_probe

    def test_original_failed_probe_only_creates_same_request_receipt_and_arm_retry_stays_arm_only(self):
        result, producer, original_probe = self.failed_native_pick()
        self.assertFalse(result[0])
        self.assertIs(self.adapter.receipt.producer_request, producer)
        self.assertIs(self.adapter.receipt.mission, self.context)
        self.assertFalse(self.adapter.receipt.consumed)
        self.assertEqual(self.ctrl._r6_original_probe_history[-1]["evidence"], original_probe)
        self.assertFalse(original_probe["original_probe_passed"])
        self.assertEqual(self.ctrl._r6_task_pick_calls, 1)
        with patch.object(entry.R6ManipulationControllerMixin, "recover_for_retry", return_value=["original arm reset"]) as parent:
            self.assertEqual(self.ctrl.recover_for_retry("red", .06), ["original arm reset"])
        parent.assert_called_once_with("red", .06)
        self.replan.assert_not_called()
        self.assertFalse(self.native_calls)
        self.assertFalse(self.adapter.receipt.consumed)

    def test_unverified_reset_does_not_create_navigation_receipt_or_rewrite_failed_probe(self):
        result, producer, original_probe = self.failed_native_pick(reset_verified=False)
        self.assertFalse(result[0]); self.assertIsNone(self.adapter.receipt)
        self.assertIsNone(self.ctrl._r6_failed_probe_replan_required)
        self.assertFalse(original_probe["original_probe_passed"])
        self.replan.assert_not_called()

    def test_failed_probe_replan_runs_only_at_real_next_navigation_and_V2_reads_new_spot_yaw(self):
        self.failed_native_pick()
        original = deepcopy(self.action)
        proposal = deepcopy(self.action)
        proposal["pick_spot"] = [.1, .2]
        proposal["execution_route_check"]["pick_goal_yaw_rad"] = .7
        def full_replan(ctrl, color, target, receipt):
            self.assertTrue(receipt.consumed)
            self.env.position[:2] = proposal["pick_spot"]
            self.env.yaw = .7
            self.env.data.time = 11.
            self.row.update(timestamp_s=11., xy_m=[.405, .1], measurement_id="fresh-native-recovery")
            self.driver.route_speed_contract = object()
            return {"passed": True, "checked_action": deepcopy(proposal),
                "observed_target_xy": list(self.row["xy_m"]), "evidence": deepcopy(self.evidence)}
        self.replan.side_effect = full_replan
        self.assertTrue(self.navigate(full_collision_check=True)[1])
        self.replan.assert_called_once()
        self.assertEqual(self.native_calls[0]["target"], [.405, .1])
        self.assertEqual(self.native_calls[0]["kwargs"], {"full_collision_check": True, "move_away": False})
        self.assertEqual(self.drives, [((.1, .2), .7)])
        self.assertEqual(entry.main_v2._active_mission_plan, proposal)
        self.assertIsNot(entry.main_v2._active_mission_plan, self.context["mission_plan"])
        self.assertEqual(self.action, original)
        self.assertIsNone(self.ctrl._r6_failed_probe_replan_required)
        self.assertEqual(self.ctrl._r6_task_pick_calls, 1)
        self.assertFalse(self.env.r6_failed_probe_reset_success["original_probe_passed"])

    def test_native_replan_bad_final_qualified_evidence_never_installs_partial_action(self):
        self.failed_native_pick()
        def bad_preparation(*args):
            self.row["source"] = "registered_release_forecast"
            return {"passed": True, "checked_action": deepcopy(self.action),
                "observed_target_xy": list(self.target), "evidence": deepcopy(self.evidence)}
        self.replan.side_effect = bad_preparation
        result = self.navigate()
        self.assertEqual(result, (None, False))
        self.assertIs(entry.main_v2._active_mission_plan, self.action)
        self.assertEqual(self.context["mission_plan"], self.action)
        self.assertEqual(self.ctrl._r6_failed_probe_replan_required, "red")
        self.assertIsNone(self.adapter.arrival)
        self.assertIsNone(self.adapter.pick_target)
        self.assertFalse(self.native_calls)

    def test_native_entry_retains_original_numerical_boundary_exception(self):
        self.adapter.navigate = Mock(side_effect=entry.HigherPrioritySafetyAbort("numeric"))
        class OriginalNumericalSignal(RuntimeError): pass
        with patch.object(entry.r2_entry.execution_boundary, "_check",
                side_effect=OriginalNumericalSignal("original numerical category")) as boundary:
            with self.assertRaisesRegex(OriginalNumericalSignal, "original numerical category"):
                self.navigate()
        boundary.assert_called_once_with(self.env, self.driver, "r6_native_pick_navigation_recovery")
        self.assertGreater(self.env.stops, 0)
        self.assertFalse(self.native_calls)

    def test_new_non_numerical_protection_uses_shared_R6_terminal_path(self):
        self.adapter.navigate = Mock(side_effect=entry.HigherPrioritySafetyAbort("state"))
        with patch.object(entry.r2_entry.execution_boundary, "_check", return_value=None):
            with self.assertRaisesRegex(entry.R6ManipulationBlocked, "protected_pick_navigation_recovery"):
                self.navigate()
        self.assertFalse(self.native_calls)

    def test_real_mission_finally_revokes_receipts_before_restoring_previous_context(self):
        old_context = self.context
        self.env.chassis_distance_m = self.env.chassis_abs_turn_rad = 0.
        per = SimpleNamespace(fixed_zone_xy=[-.45, .55])
        options = SimpleNamespace(no_render=False)
        seen = []
        def parent(env, per, ctrl, driver, args, target, *unused, mission_plan=None):
            self.assertIs(mission_plan, self.action)
            current = env.r6_task_context
            token = SimpleNamespace(mission=current)
            self.adapter.arrival = token
            self.adapter.pick_target = token
            seen.append(current)
            raise ValueError("original unrelated error")
        with patch.object(entry, "_parent_run_single", side_effect=parent):
            with self.assertRaisesRegex(ValueError, "original unrelated error"):
                entry.frozen_main._run_single(self.env, per, self.ctrl, self.driver, options,
                    "red", False, 1, self.action)
        self.assertEqual(len(seen), 1)
        self.assertIsNot(seen[0], old_context)
        self.assertIs(self.env.r6_task_context, old_context)
        self.assertIsNone(self.adapter.arrival)
        self.assertIsNone(self.adapter.pick_target)

    def test_mission_replacement_still_revokes_original_created_scope_on_exit(self):
        old_context = self.context
        self.env.chassis_distance_m = self.env.chassis_abs_turn_rad = 0.
        per, options = SimpleNamespace(fixed_zone_xy=[-.45, .55]), SimpleNamespace(no_render=False)
        owned = []
        def parent(env, per, ctrl, driver, args, target, *unused, mission_plan=None):
            self.assertIs(mission_plan, self.action)
            owned.append(env.r6_task_context)
            token = SimpleNamespace(mission=env.r6_task_context)
            self.adapter.arrival = self.adapter.pick_target = token
            env.r6_task_context = deepcopy(env.r6_task_context)
            return True, {"success": True}
        with patch.object(entry, "_parent_run_single", side_effect=parent):
            self.assertTrue(entry.frozen_main._run_single(self.env, per, self.ctrl, self.driver,
                options, "red", False, 1, self.action)[0])
        self.assertEqual(len(owned), 1)
        self.assertIsNone(self.adapter.arrival); self.assertIsNone(self.adapter.pick_target)
        self.assertIs(self.env.r6_task_context, old_context)

    def test_missing_original_probe_producer_cannot_create_history_from_none_identity(self):
        self.env.r6_original_probe_evidence = {"original_probe_passed": False}
        with patch.object(entry.R6ManipulationControllerMixin, "pick", return_value=(True, [])):
            self.assertTrue(self.ctrl.pick(self.target, "red", .06)[0])
        self.assertFalse(getattr(self.ctrl, "_r6_original_probe_history", []))


class NativeRGBBindingContracts(unittest.TestCase):
    def setUp(self):
        ctrl = SimpleNamespace(_r6_operation=None, _r6_target_color=None,
            _r4_reveal_depth=0, _r4_pick_context=None)
        self.env = SimpleNamespace(data=SimpleNamespace(time=10., ctrl=[0.] * 5, qpos=[0., 0.]),
            ctrl_grip=4, ctrl_wheels=[0, 1, 2, 3], gripper_qpos_idx=[0, 1],
            _carry=None, holding=False, r6_active_manipulation_color=None,
            execution_safety_controller=ctrl, r6_observation_records={}, r6_observed_positions={})
        def forbidden(*args, **kwargs): self.fail("Unexpected render, physics or object truth query")
        self.env.render = self.env.step = self.env.block_pos = forbidden
        self.native = {"red": (-.755199751, .256175797, 246.),
            "blue": (.4, -.7, 270.), "yellow": (.55, 0., 250.)}
        self.calls = []
        previous = getattr(entry.parent.R5Perception, "latest_instance", None)
        self.addCleanup(setattr, entry.parent.R5Perception, "latest_instance", previous)
        def init(per, env): per.env = env
        with patch.object(entry.parent.R5Perception, "__init__", new=init):
            self.per = entry.R6Perception(self.env)
        def locate(per, rgb, color, *args, **kwargs):
            self.calls.append((rgb, color, args, kwargs)); return self.native.get(color)
        self.native_patch = patch.object(entry.parent.R5Perception, "locate", new=locate)
        self.native_patch.start(); self.addCleanup(self.native_patch.stop)
        self.rgb = object()

    def parent_sense(self, env, per, no_render, skip_colors=()):
        obstacles, missing = [], []
        for color in ("red", "blue", "yellow"):
            if color in skip_colors: continue
            row = per.locate(self.rgb, color)
            if row is None: missing.append(color)
            else: obstacles.append((row[0], row[1], .05, color))
        return obstacles, missing

    def sense(self):
        with patch.object(entry, "_parent_sense", side_effect=self.parent_sense) as native_sense:
            result = entry._sense_r6(self.env, self.per, False)
        return result, native_sense

    def test_entry_explicit_policy_and_actual_parent_latest_binding(self):
        self.assertEqual(self.per.RGB_AREA_POLICY.minimum_visible_area_fraction, .8)
        self.assertIs(entry.frozen_main.Perception, entry.R6Perception)
        self.assertIs(entry.parent.R5Perception.latest_instance, self.per)
        self.assertTrue(all(self.per.RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS.values()))

    def test_first_sense_closes_initial_window_and_restores_same_sample_metadata(self):
        (obstacles, missing), parent = self.sense()
        parent.assert_called_once()
        self.assertEqual(len(obstacles), 3); self.assertEqual(missing, [])
        self.assertEqual(len(self.calls), 3)
        self.assertFalse(self.per._rgb_ground_reference_window_open)
        for color, value in self.native.items():
            row = self.env.r6_observation_records[color]
            self.assertEqual(row["xy_m"], list(value[:2]))
            self.assertEqual(row["timestamp_s"], 10.)
            self.assertEqual(row["area_px"], value[2])
            self.assertTrue(row["is_new_measurement"])
            self.assertTrue(row["measurement_id"].startswith("native_locate_"))

    def test_actual_v6_partial_centroid_tuple_is_deferred_without_renewing_old_map(self):
        self.sense(); old = deepcopy(self.env.r6_observation_records["red"])
        self.env.data.time = 12.
        self.native["red"] = (-.736424067, .256175797, 120.)
        (obstacles, missing), _ = self.sense()
        self.assertIn("red", missing)
        self.assertFalse(any(row[3] == "red" for row in obstacles))
        row = self.env.r6_observation_records["red"]
        for key in ("xy_m", "timestamp_s", "measurement_id", "area_px"):
            self.assertEqual(row[key], old[key])
        self.assertFalse(row["is_new_measurement"])
        self.assertEqual(len(self.calls), 6)

    def test_good_new_native_identity_updates_both_caller_tuple_and_map(self):
        self.sense(); self.env.data.time = 13.
        self.native["red"] = (-.70, .28, 242.)
        (obstacles, missing), _ = self.sense()
        self.assertEqual(missing, [])
        self.assertIn((-.70, .28, .05, "red"), obstacles)
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["xy_m"], [-.70, .28]); self.assertEqual(row["timestamp_s"], 13.)
        self.assertEqual(row["area_px"], 242.); self.assertTrue(row["is_new_measurement"])

    def test_mismatched_same_time_parent_tuple_does_not_receive_other_sample_metadata(self):
        self.per.locate(self.rgb, "red")
        with patch.object(entry, "_parent_sense", return_value=([(-.71, .26, .05, "red")], ["blue", "yellow"])):
            entry._sense_r6(self.env, self.per, False)
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["xy_m"], [-.71, .26])
        self.assertNotIn("area_px", row)
        self.assertNotIn("measurement_id", row)

    def test_sense_exception_keeps_native_exception_and_closes_reference_window(self):
        original = LookupError("original sensing failed")
        with patch.object(entry, "_parent_sense", side_effect=original):
            with self.assertRaises(LookupError) as captured: entry._sense_r6(self.env, self.per, False)
        self.assertIs(captured.exception, original)
        self.assertFalse(self.per._rgb_ground_reference_window_open)
        self.assertEqual(self.env.r6_observation_records, {})

    def test_headless_source_cannot_be_mislabeled_as_RGB_or_inherit_area(self):
        with patch.object(entry, "_parent_sense", return_value=([(.1, .2, .05, "red")], [])):
            entry._sense_r6(self.env, self.per, True)
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["source"], "ground_truth")
        self.assertNotIn("area_px", row)

    def test_moving_same_color_is_not_republished_by_the_actual_sense_adapter(self):
        self.sense(); before = deepcopy(self.env.r6_observation_records["red"])
        self.env.data.time = 15.; self.env._carry = ("red",)
        self.env.holding = True
        ctrl = self.env.execution_safety_controller
        ctrl._r6_operation, ctrl._r6_target_color = "pick", "red"
        self.native["red"] = (9., 9., 1200.)
        (obstacles, missing), _ = self.sense()
        self.assertIn("red", missing)
        self.assertFalse(any(row[3] == "red" for row in obstacles))
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["xy_m"], before["xy_m"])
        self.assertEqual(row["timestamp_s"], before["timestamp_s"])
        self.assertFalse(row["is_new_measurement"])

    def test_non_ground_visual_postcondition_remains_original_native_tuple(self):
        self.sense(); before = deepcopy(self.env.r6_observation_records)
        self.native["red"] = (8., 9., 800.)
        original = self.native["red"]
        self.assertIs(self.per.locate(self.rgb, "red", plane_z=.064), original)
        self.assertEqual(self.env.r6_observation_records, before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if ROOT not in output.parents or output.exists(): raise ValueError("Use a fresh project output")
    names = ("validate_rgb_feedback_binding_r6.py", "main_ub4_9_r6.py", "rgb_perception_r6.py",
        "rgb_visibility_r6.py", "pick_feedback_recovery_r6.py", "recovery_task_session_r6.py",
        "manipulation_observation_r6.py", "manipulation_guard_r6.py", "pick_navigation_recovery_r6.py",
        "task_manipulation_r6.py", "exact_zero_turn_r6.py")
    before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__)))
    after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    report = {"schema_version": 1, "role": "actual_R6_RGB_and_feedback_entry_mock_integration_not_physics",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors), "source_unchanged": before == after,
        "source_before": before, "source_after": after, "physics_steps": 0, "routes_executed": 0,
        "native_vision_stubbed": True, "complete_recovery_helper_stubbed": True,
        "actual_entry_commit_and_RGB_map_producer_executed": True,
        "actual_frozen_navigation_wrapper_and_V2_forced_binding_executed": True,
        "actual_adapter_and_source_preserving_handoff_executed": True,
        "native_physical_gate_computations_stubbed": True,
        "candidate_source_only_not_original_374_source_or_new_environment_acceptance": True}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.write("\n")
    print(json.dumps({"passed": report["passed"], "tests": report["tests"], "source_sha256": after}))
    return 0 if report["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
