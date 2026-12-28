"""D6 direction slots and inherited departure contracts; no mj_step/Env.

The private-FK case uses the real scene model and original full placement
geometry. It is a component experiment, not a physical task qualification.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

import departure_readiness_r6 as d

ROOT = Path(__file__).resolve().parent


def records(now=1., source="fixed_rgb"):
    return {color: {"color": color, "xy_m": list(xy), "source": source, "timestamp_s": now,
        "is_new_measurement": True, "measurement_id": "measurement_" + color}
        for color, xy in {"red": [.362, -1.], "blue": [-1., 1.], "yellow": [1., 1.]}.items()}


def certificate(**kwargs):
    args = dict(base_xy=[0., -1.], object_xy=[.4, -1.], color="red",
        observed_records=records(), now_s=1., block_radius_m=.05,
        expected_source="fixed_rgb", prediction=True)
    args.update(kwargs)
    return d.navigation_clearance_certificate(**args)


class GeometryContracts(unittest.TestCase):
    def test_real175_actual_stop_rejects_but_nominal_stop_passes(self):
        drop = [-.547615249324037, .4876651293112296]
        scene = records()
        scene["blue"]["xy_m"] = [-.44161411567007325, .46336754316236584]
        scene["yellow"]["xy_m"] = [.5558254921248885, .0007273300686394812]
        actual = certificate(base_xy=[-.8128895729372565, .25714444606126585],
            object_xy=drop, observed_records=scene)
        nominal = certificate(base_xy=[-.8163158261749252, .21896455246034152],
            object_xy=drop, observed_records=scene)
        self.assertFalse(actual["passed"])
        self.assertAlmostEqual(actual["physical_clearance_proxy_m"], .0014402540610298081)
        self.assertTrue(nominal["passed"])
        self.assertAlmostEqual(nominal["physical_clearance_proxy_m"], .030000000000000013)
        self.assertFalse(actual["actual_collision_or_wheel_unloading_inferred"])

    def test_identical_original_nav_oracle_not_EE_clearance(self):
        scene = records()
        got = certificate(observed_records=scene)
        oracle = d.nav.GridMap()
        oracle.add_obstacles([(-1., 1., .05), (1., 1., .05), (.4, -1., .05)])
        self.assertEqual(got["physical_clearance_proxy_m"], oracle.physical_clearance(0., -1.))
        self.assertFalse(got["complete_route_or_arrival_ball_certificate"])
        self.assertEqual(got["minimum_navigation_clearance_m"], d.R5_NAVIGATION_POLICY["physical_clearance_min_m"])

    def test_original_12mm_boundary_is_not_lowered(self):
        self.assertTrue(certificate(object_xy=[.362, -1.])["passed"])
        self.assertFalse(certificate(object_xy=[math.nextafter(.362, 0.), -1.])["passed"])

    def test_object_drop_and_compensated_tool_are_not_interchangeable(self):
        self.assertFalse(certificate(object_xy=[.3514402540610298, -1.])["passed"])
        self.assertTrue(certificate(object_xy=[.4, -1.])["passed"])

    def test_forecast_never_mutates_or_freshens_neighbor_records(self):
        original = records(); original["blue"]["is_new_measurement"] = False
        before = deepcopy(original)
        certificate(observed_records=original, now_s=2.)
        self.assertEqual(original, before)

    def test_missing_stale_future_unknown_and_forecast_neighbors_reject(self):
        for mutation in ("missing", "stale", "future", "wrong_source", "forecast"):
            rows = records()
            if mutation == "missing": del rows["blue"]
            elif mutation == "stale": rows["blue"]["timestamp_s"] = -20.
            elif mutation == "future": rows["blue"]["timestamp_s"] = 2.
            elif mutation == "wrong_source": rows["blue"]["source"] = "ground_truth"
            else: rows["blue"]["source"] = "registered_release_forecast"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                certificate(observed_records=rows)

    def test_nonfinite_or_unsupported_radius_rejects(self):
        for value in (float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                certificate(base_xy=[value, -1.])
        with self.assertRaises(ValueError): certificate(block_radius_m=.04)

    def test_noop_filter_keeps_original_67mm_and_cannot_certify_full_ball(self):
        self.assertTrue(d.ineffective_loaded_candidate([0., 0.], [.04, 0.], {"passed": False}))
        self.assertFalse(d.ineffective_loaded_candidate([0., 0.], [.08, 0.], {"passed": False}))
        self.assertFalse(d.ineffective_loaded_candidate([0., 0.], [.04, 0.], {"passed": True}))


class RuntimeContracts(unittest.TestCase):
    def held(self):
        env = NS(data=NS(time=1., ctrl=np.array([.05])), ctrl_grip=0,
            _carry=("red", object()), holding=True, r6_replan_request=None,
            r6_observation_records=records(), r6_task_context={"args": NS(no_render=False)})
        env.chassis_xy = lambda: np.array([0., -1.])
        env.block_pos = lambda *a: (_ for _ in ()).throw(AssertionError("object XY query"))
        calls = []
        ctrl = NS(env=env, _r2_check_execution_event=lambda: calls.append("original_guard"))
        return env, ctrl, calls

    def test_registered_load_and_original_checks_preserved(self):
        env, ctrl, calls = self.held(); carry = env._carry; control = env.data.ctrl.copy()
        self.assertTrue(d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05)["passed"])
        self.assertIs(env._carry, carry)
        np.testing.assert_array_equal(env.data.ctrl, control)
        self.assertEqual(calls, ["original_guard", "original_guard"])

    def test_higher_priority_exception_is_same_object_before_geometry(self):
        env, ctrl, _ = self.held(); fault = RuntimeError("original numeric")
        def abort(): raise fault
        ctrl._r2_check_execution_event = abort
        with patch.object(d, "navigation_clearance_certificate") as oracle:
            with self.assertRaises(RuntimeError) as got:
                d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05)
        self.assertIs(got.exception, fault); oracle.assert_not_called()

    def test_pending_same_object_only_and_never_cleared(self):
        env, ctrl, _ = self.held(); request = {"reason": "same_drop"}; env.r6_replan_request = request
        self.assertTrue(d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05, expected_replan=request)["passed"])
        with self.assertRaises(ValueError):
            d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05, expected_replan=dict(request))
        self.assertIs(env.r6_replan_request, request)

    def test_late_current_relative_forecast_uses_actual_predicted_object_not_intended_goal(self):
        env, ctrl, _ = self.held()
        forecast = {"color": "red", "source": "registered_release_forecast", "is_prediction": True,
            "held_pose_source": "simulation_current_relative_pose_telemetry",
            "held_pose_measurement_timestamp_s": 1., "timestamp_s": 1., "carry_generation": 1,
            "xy_m": [.351, -1.]}
        out = d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05, release_forecast=forecast)
        self.assertFalse(out["passed"]); self.assertEqual(out["requested_object_drop_xy_m"], [.4, -1.])
        self.assertEqual(out["object_xy_m"], [.351, -1.])
        forecast["held_pose_measurement_timestamp_s"] = .979
        with self.assertRaises(ValueError):
            d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05, release_forecast=forecast)

    def test_refresh_requests_are_counted_without_inventing_render_totals(self):
        env, ctrl, _ = self.held(); refreshes = []
        env.r6_observation_refresh_callback = lambda: refreshes.append(1)
        d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05, refresh=True)
        summary = d.departure_summary(env)
        self.assertEqual(refreshes, [1]); self.assertEqual(summary["observation_operations"]["requests"], 1)
        self.assertEqual(summary["observation_operations"]["completed"], 1)
        self.assertIsNone(summary["actual_additional_RGB_render_count"])

    def test_driver_speed_or_bridge_fault_cannot_be_reset_by_new_plan(self):
        env, ctrl, _ = self.held()
        for field in ("_speed_contract_fault", "_r5_bridge_abort_reason"):
            env.r6_driver = NS(**{field: "old_original_fault"})
            with self.assertRaises(d.ExecutionInterrupted):
                d.forecast_departure(ctrl, [.4, -1.], "red", block_radius_m=.05)
            self.assertEqual(getattr(env.r6_driver, field), "old_original_fault")


class FeedbackContracts(unittest.TestCase):
    def fixture(self):
        rows = records(); rows["red"]["xy_m"] = [.4, -1.]
        context = {"target_color": "red"}
        env = NS(data=NS(time=1.), _carry=None, holding=False, r6_task_context=context,
            r6_observation_records=rows, r6_post_release_departure_request=None)
        env.chassis_xy = lambda: np.array([0., -1.])
        env.stop_count = 0
        def stop(): env.stop_count += 1
        env.stop_wheels = stop
        record = {"trial": 1, "target_color": "red", "success": True}
        env._r6_departure_applied_mission_context = context
        env._r6_payload_geometry_generation = 1
        env.r6_departure_release_serial = 1
        env.r6_departure_last_applied_release = {"target_color": "red", "trial_seq": 1,
            "release_serial": 1, "late_check_serial": 1, "carry_generation": 1,
            "time_s": .9, "original_carry_off_returned_normally": True,
            "registered_carry_observed_cleared": True}
        epoch = {"passed": True, "reference_committed": True, "observation_record": deepcopy(rows["red"])}
        return env, context, record, epoch

    def call(self, env, context, record, epoch):
        return d.completed_rgb_departure_feedback(env, target="red", mission_context=context,
            record=record, epoch_result=epoch, block_radius_m=.05)

    def test_same_new_measurement_and_complete_fresh_scene_required(self):
        env, context, record, epoch = self.fixture(); before = deepcopy(record)
        out = self.call(env, context, record, epoch)
        self.assertTrue(out["passed"]); self.assertEqual(record, before)
        self.assertIsNone(env.r6_post_release_departure_request)
        self.assertFalse(out["complete_route_or_arrival_ball_certificate"])

    def test_new_target_alone_does_not_make_stale_neighbors_globally_ready(self):
        env, context, record, epoch = self.fixture(); env.r6_observation_records["blue"]["timestamp_s"] = -20.
        before = deepcopy(env.r6_observation_records)
        out = self.call(env, context, record, epoch)
        self.assertIsNone(out["ready"]); self.assertIsNotNone(env.r6_post_release_departure_request)
        self.assertEqual(env.r6_observation_records, before); self.assertTrue(record["success"])

    def test_failed_epoch_and_old_or_wrong_measurement_never_unlock(self):
        for change in ("failed", "uncommitted", "wrong_id", "truth"):
            env, context, record, epoch = self.fixture()
            if change == "failed": epoch["passed"] = False
            elif change == "uncommitted": epoch["reference_committed"] = False
            elif change == "wrong_id": epoch["observation_record"]["measurement_id"] = "other"
            else: epoch["observation_record"]["source"] = "ground_truth"
            with self.subTest(change=change):
                self.assertFalse(self.call(env, context, record, epoch)["passed"])
                self.assertIsNotNone(env.r6_post_release_departure_request)
                self.assertTrue(record["success"]); self.assertIsNone(env._carry)

    def test_measured_unready_stops_without_recreating_carry(self):
        env, context, record, epoch = self.fixture()
        env.r6_observation_records["red"]["xy_m"] = [.351, -1.]
        epoch["observation_record"] = deepcopy(env.r6_observation_records["red"])
        out = self.call(env, context, record, epoch)
        self.assertFalse(out["passed"]); self.assertIs(out["ready"], False)
        self.assertEqual(env.stop_count, 1); self.assertIsNone(env._carry); self.assertIs(env.holding, False)
        self.assertTrue(record["success"])

    def test_applied_transport_receipt_cannot_be_borrowed_from_another_mission(self):
        env, context, record, epoch = self.fixture()
        env._r6_departure_applied_mission_context = dict(context)
        self.assertFalse(self.call(env, context, record, epoch)["passed"])
        self.assertIsNotNone(env.r6_post_release_departure_request)

    def test_same_trial_old_generation_or_serial_cannot_be_borrowed(self):
        for field, value in (("_r6_payload_geometry_generation", 2), ("r6_departure_release_serial", 2),
                             ("_r6_payload_geometry_generation", True)):
            env, context, record, epoch = self.fixture(); setattr(env, field, value)
            self.assertFalse(self.call(env, context, record, epoch)["passed"])


class ActualEntryContracts(unittest.TestCase):
    def test_only_one_controller_method_and_original_probe_binding_preserved(self):
        tree = ast.parse((ROOT / "main_ub4_9_r6.py").read_text(encoding="utf-8-sig"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "R6Controller")
        names = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(len(names), len(set(names)))
        move = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "move_tool")
        self.assertIn("resolve_probe_motion", ast.unparse(move))

    def test_late_hook_before_release_and_after_original_guard(self):
        tree = ast.parse((ROOT / "manipulation_guard_r6.py").read_text(encoding="utf-8-sig"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "R6ManipulationEnvMixin")
        text = ast.unparse(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "carry_off"))
        self.assertLess(text.index("_r2_check_execution_event"), text.index("departure_check()"))
        self.assertLess(text.index("departure_check()"), text.index("super().carry_off()"))

    def test_real_driver_and_session_block_new_postrelease_pending(self):
        import main_ub4_9_r6 as entry
        driver = object.__new__(entry.R6KinematicDriver)
        driver.env = NS(r6_post_release_departure_request={"ready": None})
        driver._r6_recovery_request_authorized = None
        self.assertTrue(driver._r6_blocked())
        source = ast.unparse(ast.parse((ROOT / "task_manipulation_r6.py").read_text(encoding="utf-8-sig")))
        self.assertIn("r6_post_release_departure_request", source)

    def harness(self):
        import main_ub4_9_r6 as entry
        from manipulation_guard_r6 import R6ManipulationEnvMixin
        class NativeEnv:
            def carry_off(self):
                self.native_detach_calls += 1
                if self.native_detach_exception is not None:
                    raise self.native_detach_exception
                self._carry = None
                return self.native_detach_return
        class Env(R6ManipulationEnvMixin, NativeEnv):
            pass
        class Controller(entry.R6Controller):
            def __init__(self, env):
                self.env = env
                self._r6_target_color = self._r6_operation = self._r6_place_request = None
                self._r6_retraction_token = self._r6_provisional_context = None
                self._r2_operation_depth = self._r2_recovery_depth = 0
                self.repark_calls = self.stop_hold_calls = 0
                self.preflight_passed = True
                self.late_passed = True
                self.repark_succeeds = False
            def _r2_abort_reason(self): return None
            def _r2_check_execution_event(self):
                if self.env.original_fault is not None: raise self.env.original_fault
            def _r2_required_recovery_result(self, operation, result): return result
            def _r2_stop_normal_motion(self): self.stop_hold_calls += 1
            def _r6_verify_actual_release_height(self): return {"passed": True}
            def _r6_check_gripper_preflight(self, ratio):
                if self.env.opening_fault is not None: raise self.env.opening_fault
            def _r6_resolve_release_request(self, place_xy, color):
                return {"color": color, "place_xy_m": list(place_xy), "resolved_z_m": .07}
            def _r6_departure_certificate(self, place_xy, color, **kw):
                passed = self.late_passed if kw.get("release_forecast") is not None else self.preflight_passed
                return {"passed": passed, "is_prediction": True,
                    "release_pose_forecast": deepcopy(kw.get("release_forecast", {}))}
            def _r6_replan_same_place(self, place_xy, color):
                self.repark_calls += 1
                self.assert_held_during_repark = self.env._carry is self.env.original_carry and self.env.data.ctrl[0] == .05
                if self.repark_succeeds:
                    self.env.r6_replan_request = None
                    self.preflight_passed = self.late_passed = True
                return self.repark_succeeds
        env = object.__new__(Env)
        env.data = NS(time=1., ctrl=np.array([.05]))
        env.ctrl_grip = 0
        env._carry = env.original_carry = ("red", object())
        env._r6_payload_geometry_generation = 1
        env.r6_payload_geometry_observation = {"carry_generation": 1}
        env.holding = True
        env.r6_manipulation_abort_request = env.r6_replan_request = None
        env.r6_navigation_blocked = False
        env.r6_task_context = {"target_color": "red", "trial_seq": 1, "args": NS(no_render=False)}
        env.r6_active_manipulation_color = None
        env.native_detach_calls = 0
        env.native_detach_exception = env.original_fault = env.opening_fault = None
        env.native_detach_return = object()
        ctrl = Controller(env); env.execution_safety_controller = ctrl
        return entry, env, ctrl

    @staticmethod
    def native_place(ctrl, place_xy, color):
        def execute():
            previous = ctrl._r6_operation
            ctrl._r6_operation = "place"
            try:
                ctrl.env.carry_off()
                return True, ["native original place continuation"]
            finally:
                ctrl._r6_operation = previous
        return ctrl._r2_run_guarded("place", execute, lambda reason: (False, [reason]))

    def forecast(self):
        return {"color": "red", "xy_m": [.4, -1.], "source": "registered_release_forecast",
            "held_pose_source": "simulation_current_relative_pose_telemetry",
            "held_pose_measurement_timestamp_s": 1., "timestamp_s": 1.,
            "carry_generation": 1, "is_prediction": True}

    def test_real_outer_place_preflight_rejects_without_native_detach_or_open(self):
        import manipulation_guard_r6 as guard
        entry, env, ctrl = self.harness(); ctrl.preflight_passed = False
        with patch.object(guard.R6ManipulationControllerMixin, "place", self.native_place):
            with self.assertRaises(entry.R6ManipulationBlocked): ctrl.place([.4, -1.], "red")
        self.assertEqual(env.native_detach_calls, 0)
        self.assertEqual(ctrl.repark_calls, 1)
        self.assertTrue(ctrl.assert_held_during_repark)
        self.assertIs(env._carry, env.original_carry); self.assertEqual(env.data.ctrl[0], .05)
        self.assertFalse(env.r6_replan_request["retraction_verified"])

    def test_late_interrupt_unwinds_real_R2_place_into_existing_repark_once(self):
        import manipulation_guard_r6 as guard
        entry, env, ctrl = self.harness(); ctrl.late_passed = False; ctrl.repark_succeeds = True
        with patch.object(guard.R6ManipulationControllerMixin, "place", self.native_place), \
                patch.object(guard, "registered_release_forecast", side_effect=lambda *a: self.forecast()):
            result = ctrl.place([.4, -1.], "red")
        self.assertTrue(result[0]); self.assertEqual(ctrl.repark_calls, 1)
        self.assertTrue(ctrl.assert_held_during_repark)
        self.assertEqual(ctrl.stop_hold_calls, 1); self.assertEqual(env.native_detach_calls, 1)
        applied = [e for e in env.r6_departure_events if e["event"] == "native_carry_off_completed"]
        self.assertEqual(len(applied), 1); self.assertEqual(applied[0]["late_check_serial"], 2)
        self.assertFalse(applied[0]["physical_gripper_release_or_support_verified_by_this_event"])
        self.assertIsNone(env._carry); self.assertEqual(env.data.ctrl[0], .05)

    def test_original_opening_rejection_after_lateTrue_creates_no_applied_receipt(self):
        import manipulation_guard_r6 as guard
        from execution_safety_ub4_9_r2 import ExecutionInterrupted
        entry, env, ctrl = self.harness(); env.opening_fault = ExecutionInterrupted("original opening rejected")
        with patch.object(guard.R6ManipulationControllerMixin, "place", self.native_place), \
                patch.object(guard, "registered_release_forecast", side_effect=lambda *a: self.forecast()):
            result = ctrl.place([.4, -1.], "red")
        self.assertFalse(result[0]); self.assertEqual(env.native_detach_calls, 0)
        self.assertIs(env._carry, env.original_carry)
        self.assertFalse(any(e["event"] == "native_carry_off_completed" for e in env.r6_departure_events))

    def test_parent_detach_exception_is_not_retried_or_called_applied(self):
        import manipulation_guard_r6 as guard
        entry, env, ctrl = self.harness(); fault = RuntimeError("original carry_off")
        env.native_detach_exception = fault
        with patch.object(guard.R6ManipulationControllerMixin, "place", self.native_place), \
                patch.object(guard, "registered_release_forecast", side_effect=lambda *a: self.forecast()):
            with self.assertRaises(RuntimeError) as got: ctrl.place([.4, -1.], "red")
        self.assertIs(got.exception, fault); self.assertEqual(env.native_detach_calls, 1)
        self.assertIs(env._carry, env.original_carry)
        self.assertFalse(any(e["event"] == "native_carry_off_completed" for e in env.r6_departure_events))

    def test_original_carry_off_return_identity_preserved_exactly_once(self):
        import manipulation_guard_r6 as guard
        entry, env, ctrl = self.harness()
        ctrl._r6_place_request = ctrl._r6_resolve_release_request([.4, -1.], "red")
        ctrl._r6_operation = "place"; ctrl._r6_target_color = "red"; ctrl._r2_operation_depth = 1
        env.r6_active_manipulation_color = "red"
        with patch.object(guard, "registered_release_forecast", side_effect=lambda *a: self.forecast()):
            returned = env.carry_off()
        self.assertIs(returned, env.native_detach_return); self.assertEqual(env.native_detach_calls, 1)
        self.assertEqual(env.r6_departure_last_applied_release["release_serial"], 1)
        self.assertIsNone(env._carry)

    def test_full_original_R6_mixin_to_R2_place_dispatch_catches_late_interrupt(self):
        import control
        import manipulation_guard_r6 as guard
        entry, env, ctrl = self.harness(); ctrl.late_passed = False; ctrl.repark_succeeds = True
        ctrl._r6_placement_certificate = lambda point: {"passed": True}
        bottom_calls = []
        def original_bottom(owner, place_xy, color):
            bottom_calls.append(owner._r2_operation_depth)
            owner.env.carry_off()
            return True, ["original bottom fixture returned"]
        with patch.object(control.Controller, "place", original_bottom), \
                patch.object(guard, "registered_release_forecast", side_effect=lambda *a: self.forecast()):
            result = ctrl.place([.4, -1.], "red")
        self.assertTrue(result[0]); self.assertEqual(bottom_calls, [1, 1])
        self.assertEqual(ctrl.repark_calls, 1); self.assertEqual(env.native_detach_calls, 1)
        self.assertTrue(ctrl.assert_held_during_repark)


class LoadedDirectionSlotContracts(unittest.TestCase):
    @staticmethod
    def rows():
        return [(float(3 * family + ring), [radius * math.cos(angle), radius * math.sin(angle)])
            for family, angle in enumerate((0., math.pi/2., math.pi, -math.pi/2.))
            for ring, radius in enumerate((.38, .40, .42))]

    def allocate(self, rows, ee=None, nav=None, base=(0., 0.)):
        return d.allocate_loaded_recovery_slots(rows, [0., 0.], base,
            {"passed": False} if ee is None else ee, {"passed": True} if nav is None else nav)

    def test_complete_existing_pool_round_robin_reaches_directions_outside_old_first8(self):
        rows = self.rows(); selected, meta = self.allocate(rows)
        self.assertEqual(meta["selected_round_robin_indices"], [0, 3, 6, 9, 1, 4, 7, 10])
        self.assertTrue(any(index >= 8 for index in meta["ordered_selected_indices"]))
        self.assertEqual(len(selected), 8)
        self.assertTrue(meta["selected_set_may_differ_from_original_first8"])

    def test_scores_coordinates_and_row_identity_are_preserved(self):
        rows = self.rows(); before = deepcopy(rows); selected, meta = self.allocate(rows)
        self.assertEqual(rows, before)
        self.assertTrue(all(row is rows[index] for row, index in zip(selected, meta["ordered_selected_indices"])))
        self.assertEqual([e["original_score"] for e in meta["selected_rows"]],
            [rows[index][0] for index in meta["ordered_selected_indices"]])

    def test_circular_family_seam_and_original_representative_order(self):
        rows = [(float(i), [.4*math.cos(math.radians(a)), .4*math.sin(math.radians(a))])
            for i, a in enumerate((359., 1., 9., 90.))]
        _, meta = self.allocate(rows)
        self.assertEqual([g["original_pool_indices"] for g in meta["direction_families"]], [[0, 1], [2], [3]])
        self.assertEqual(meta["selected_round_robin_indices"], [0, 2, 3, 1])

    def test_no_explicit_trigger_keeps_same_original_first8(self):
        rows = self.rows()
        for ee, nav in (({"passed": True}, {"passed": True}), ({"passed": None}, {"passed": True}),
                        ({"passed": False}, {"passed": False}), ({}, {})):
            selected, meta = self.allocate(rows, ee, nav)
            self.assertFalse(meta["triggered"])
            self.assertTrue(all(a is b for a, b in zip(selected, rows[:8])))
            self.assertEqual(meta["ordered_selected_indices"], list(range(8)))

    def test_far_priority_is_stable_and_does_not_pull_ninth_candidate(self):
        rows = [(float(i), [( .04 if i == 0 else .4)*math.cos(i*.7),
                            ( .04 if i == 0 else .4)*math.sin(i*.7)]) for i in range(9)]
        _, meta = self.allocate(rows)
        self.assertEqual(meta["selected_round_robin_indices"], list(range(8)))
        self.assertEqual(meta["ordered_selected_indices"], [1, 2, 3, 4, 5, 6, 7, 0])
        self.assertNotIn(8, meta["ordered_selected_indices"])

    def test_helper_adds_no_navigation_model_or_full_geometry_queries(self):
        with patch.object(d.nav, "GridMap", side_effect=AssertionError("no new map/search")):
            selected, meta = self.allocate(self.rows())
        self.assertEqual(len(selected), 8)
        self.assertEqual(meta["new_Astar_IK_or_candidate_EE_queries"], 0)
        self.assertFalse(meta["policy"]["sorting_or_distance_is_execution_qualification"])

    def test_undefined_or_nonfinite_pool_rows_do_not_become_candidates(self):
        for rows in ([(True, [.4, 0.])], [(0., [float("nan"), .4])], [(0., [0., 0.])], [(0.,)]):
            with self.assertRaises(ValueError): self.allocate(rows)

    def test_empty_pool_is_an_empty_allocation_not_a_success(self):
        selected, meta = self.allocate([])
        self.assertEqual(selected, []); self.assertEqual(meta["ordered_selected_indices"], [])
        self.assertTrue(meta["all_original_full_gates_still_required"])


class PrivateFKContracts(unittest.TestCase):
    def test_full_original_FK_descent_open_withdraw_and_navigation_forecast(self):
        import mujoco
        from validate_release_center_r6 import Harness
        from manipulation_geometry_r6 import evaluate_manipulation
        h = Harness()
        h.env.r6_task_context.update(args=NS(no_render=True), trial_seq=1)
        h.env.r6_observation_records = {c: {"xy_m": list(xy), "source": "ground_truth",
            "timestamp_s": float(h.data.time), "is_new_measurement": True}
            for c, xy in h.obstacles.items()}
        h.env.chassis_xy = lambda: h.env.chassis_pose()[0][:2].copy()
        h.env.block_pos = lambda *a: (_ for _ in ()).throw(AssertionError("no object XY query"))
        h.ctrl._r2_check_execution_event = lambda: None
        before = h.data.qpos.copy()
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("no physics")), \
                patch.object(mujoco, "mj_forward", side_effect=AssertionError("only private kinematics")):
            geometry = evaluate_manipulation(h.env, base_xy=h.env.chassis_pose()[0][:2], base_yaw=0.,
                target_xy=h.request["resolved_tool_xy_m"], placed_object_xy=h.target, stage="place",
                obstacles=h.obstacles, target_color="red", low_tool_z=h.request["resolved_z_m"],
                geometry=h.geometry, gripper_qpos=h.data.qpos[h.env.gripper_qpos_idx], held_payload=h.payload)
            departure = d.forecast_departure(h.ctrl, h.target, "red", block_radius_m=.05)
        self.assertTrue(geometry["passed"]); self.assertEqual(len(geometry["stages"]), 3)
        self.assertTrue(all(stage["max_samples"] == 1025 for stage in geometry["stages"]))
        self.assertTrue(departure["passed"]); self.assertEqual(departure["object_xy_m"], h.target)
        self.assertNotEqual(h.target, h.request["resolved_tool_xy_m"])
        np.testing.assert_array_equal(h.data.qpos, before)


class RealSameDropLoopContracts(unittest.TestCase):
    def fixture(self):
        import main_ub4_9_r6 as entry
        from nav_ub4_9_r2 import RouteSpeedContract
        request = {"reason": "post_release_navigation_clearance_rejected", "target_color": "red"}
        scene = records()
        env = NS(data=NS(time=1., ctrl=np.array([.05])), ctrl_grip=0,
            _carry=("red", object()), holding=True, r6_replan_request=request,
            r6_navigation_blocked=False, r6_manipulation_abort_request=None,
            r6_observation_records=scene, r6_task_context={"per": object(), "args": NS(no_render=False)},
            xy=np.array([0., -1.]), stop_calls=0, tool_z=.26)
        env.r6_task_context["mission_plan"] = {"transport": deepcopy(entry.FIXED_TRANSPORT_POLICY["profiles"]["compact"])}
        env.data.qpos = np.array([.013, .013])
        env.gripper_qpos_idx = [0, 1]
        env.chassis_xy = lambda: env.xy.copy()
        env.chassis_pose = lambda: (np.r_[env.xy, -.01], 0.)
        env.arm_base_world = lambda: np.r_[env.xy, .16]
        env.tool_pos = lambda: np.r_[env.xy + [.2, 0.], env.tool_z]
        env.stop_wheels = lambda: None
        ctrl = object.__new__(entry.R6Controller)
        ctrl.env = env; ctrl._r6_operation = "place_with_parking_recovery"; ctrl._r6_target_color = "red"
        ctrl._r6_provisional_context = None
        def checked():
            if env.r6_manipulation_abort_request is not None:
                raise d.ExecutionInterrupted("original shared latch")
        ctrl._r2_check_execution_event = checked
        ctrl._r2_abort_reason = lambda: None
        ctrl._r2_stop_normal_motion = lambda: setattr(env, "stop_calls", env.stop_calls + 1)
        ctrl._r6_geometry_arguments = lambda: {"observed_obstacles": deepcopy(scene), "held_payload": {"color": "red"}}
        ctrl._r6_resolve_release_request = lambda xy, color, **kw: {"resolved_tool_xy_m": list(xy), "resolved_z_m": .07}
        ctrl._r6_geometry = lambda: object()
        driver = NS(gmap=d.nav.GridMap(), planner_mode="ustable", route_speed_contract=None,
            route_calls=0, route_ok=True, actual_geometry_passes=True, contract_matches=True,
            inject_speed_fault=False, replace_contract=False, leave_bad_stop=False,
            swap_mission=False,
            _r6_recovery_request_authorized=None)
        env.r6_driver = driver
        def drive(start, spot, goal_yaw):
            self.assertIs(driver._r6_recovery_request_authorized, request)
            self.assertIs(env.r6_replan_request, request)
            self.assertEqual(len(driver.gmap.dynamic_obstacles), 2, "held-drop forecast leaked into loaded route map")
            driver.route_calls += 1
            driver.route_speed_contract = RouteSpeedContract(driver.route_calls, True,
                .11628, .4199, 1., 1., .646, .11628, .4199)
            if driver.inject_speed_fault:
                driver._speed_contract_fault = "original_contract_mismatch"
            if driver.route_ok and not driver.leave_bad_stop:
                env.xy = np.asarray(spot).copy()
            if driver.swap_mission:
                env.r6_task_context = dict(env.r6_task_context)
            driver.gmap.last_plan_info = {"accepted": driver.route_ok, "full_original_model_fixture": True}
            return driver.route_ok, None
        driver.plan_and_drive = drive
        driver._r5_current_speed_contract_matches = lambda: driver.contract_matches
        def actual(*a):
            if driver.replace_contract:
                from dataclasses import replace
                driver.route_speed_contract = replace(driver.route_speed_contract)
            return {"passed": driver.actual_geometry_passes}
        ctrl._r6_actual_place_geometry = actual
        return entry, env, ctrl, driver, request

    def run_loop(self, fixture, rows, *, geometry=True):
        entry, env, ctrl, driver, request = fixture
        obstacles = [(*env.r6_observation_records[c]["xy_m"], .05, c) for c in ("blue", "yellow")]
        with patch.object(entry, "_observed_obstacles", return_value=(obstacles, [])), \
                patch.object(entry.frozen_main, "_parking_candidates", return_value=rows), \
                patch.object(entry.main_v2, "_best_parking_yaw", return_value=0.), \
                patch.object(entry.main_v2, "_parking_pose_robust", return_value=True), \
                patch.object(entry, "evaluate_manipulation", return_value={"passed": geometry}) as gate:
            result = ctrl._r6_replan_same_place([.3514402540610298, -1.], "red")
        return result, gate.call_count

    def direction_failure(self, failure):
        fixture = self.fixture(); entry, env, ctrl, driver, request = fixture
        drop = [.3514402540610298, -1.]
        rows = [(float(3*family+ring), [drop[0]+radius*math.cos(angle), drop[1]+radius*math.sin(angle)])
            for family, angle in enumerate((0., math.pi/2., math.pi, -math.pi/2.))
            for ring, radius in enumerate((.38, .40, .42))]
        scene = env.r6_observation_records; actual_calls = []
        def actual(*args):
            actual_calls.append(driver.route_calls)
            if failure == "scene_change":
                env.r6_observation_records["blue"]["measurement_id"] = "qualified_after_current_EE"
            return {"passed": False, "reason": "fixture_current_or_actual_EE_rejected"}
        ctrl._r6_actual_place_geometry = actual
        env._test_ordering_nav_observation_contexts = []
        def departure(*args, **kwargs):
            env._test_ordering_nav_observation_contexts.append(bool(actual_calls))
            if failure == "scene_change" and actual_calls and kwargs.get("base_xy") is None:
                return {"passed": False, "reason": "same_updated_scene_NAV_not_passed"}
            if failure == "nav" and kwargs.get("base_xy") is not None:
                return {"passed": False, "reason": "fixture_NAV_rejected"}
            return {"passed": True, "reason": "fixture_NAV_passed",
                "neighbor_observation_records": {c: deepcopy(scene[c]) for c in ("blue", "yellow")}}
        ctrl._r6_departure_certificate = departure
        sentinel = d.ExecutionInterrupted("original higher-priority fixture")
        if failure == "release":
            ctrl._r6_resolve_release_request = lambda *a, **k: (_ for _ in ()).throw(entry.R6ManipulationBlocked("fixture_release_rejected"))
        if failure == "higher":
            ctrl._r6_resolve_release_request = lambda *a, **k: (_ for _ in ()).throw(sentinel)
        if failure == "route": driver.route_ok = False
        obstacles = [(*scene[c]["xy_m"], .05, c) for c in ("blue", "yellow")]
        with patch.object(entry, "_observed_obstacles", return_value=(obstacles, [])), \
                patch.object(entry.frozen_main, "_parking_candidates", return_value=rows) as generator, \
                patch.object(entry.main_v2, "_best_parking_yaw", return_value=None if failure == "yaw" else 0.) as yaw, \
                patch.object(entry.main_v2, "_parking_pose_robust", return_value=failure != "robust") as robust, \
                patch.object(entry, "evaluate_manipulation", return_value={"passed": failure not in ("EE", "scene_change"), "reason": "fixture_nominal_EE_rejected",
                    "rejection": {"reason": "fixture_pad_obstacle", "min_gap_m": .011, "minimum_slack_m": -.001}}) as geometry:
            if failure == "higher":
                with self.assertRaises(d.ExecutionInterrupted) as caught:
                    ctrl._r6_replan_same_place_impl(drop, "red")
                self.assertIs(caught.exception, sentinel)
                result = False
            else:
                result = ctrl._r6_replan_same_place(drop, "red")
        evaluated = [e for e in env.r6_departure_events if e["event"] == "same_drop_candidate_evaluation"]
        allocation = next(e for e in env.r6_departure_events if e["event"] == "same_drop_direction_slot_allocation")
        self.assertEqual(generator.call_count, 1)
        self.assertEqual(allocation["allocation"]["triggered"], failure != "scene_change")
        self.assertEqual(allocation["additional_current_EE_preflights"], 1)
        self.assertIs(env.r6_replan_request, request)
        self.assertFalse(result)
        return fixture, evaluated, geometry.call_count, actual_calls, yaw.call_count, robust.call_count

    def test_direction_slots_preserve_native_goal_yaw_rejection_reason(self):
        f, events, calls, actual, _, robust = self.direction_failure("yaw")
        self.assertEqual(len(events), 8); self.assertEqual(calls, 0); self.assertEqual(actual, [0])
        self.assertEqual(robust, 0); self.assertEqual(f[3].route_calls, 0)
        self.assertTrue(all(e["reason"] == "original_goal_yaw_unavailable" for e in events))

    def test_direction_slots_preserve_original_robust_failure_before_EE(self):
        f, events, calls, _, _, robust = self.direction_failure("robust")
        self.assertEqual(robust, 8); self.assertEqual(calls, 0); self.assertEqual(f[3].route_calls, 0)
        self.assertTrue(all(e["reason"] == "original_parking_robustness_rejected" for e in events))

    def test_direction_slots_preserve_original_release_solver_failure(self):
        f, events, calls, _, _, _ = self.direction_failure("release")
        self.assertEqual(calls, 0); self.assertEqual(f[3].route_calls, 0)
        self.assertTrue(all(e["original_reason"] == "fixture_release_rejected" for e in events))

    def test_direction_slots_preserve_actual_nominal_EE_reason_with_eight_calls(self):
        f, events, calls, actual, _, _ = self.direction_failure("EE")
        self.assertEqual(calls, 8); self.assertEqual(len(events), 8); self.assertEqual(actual, [0])
        self.assertEqual(f[3].route_calls, 0)
        self.assertTrue(all(e["original_EE_rejection"]["reason"] == "fixture_pad_obstacle" for e in events))

    def test_direction_slots_preserve_NAV_reason_without_extra_EE_or_route(self):
        f, events, calls, _, yaw, _ = self.direction_failure("nav")
        self.assertEqual(calls, 0); self.assertEqual(yaw, 0); self.assertEqual(f[3].route_calls, 0)
        self.assertTrue(all(e["original_navigation_certificate"]["reason"] == "fixture_NAV_rejected" for e in events))

    def test_direction_route_false_is_not_new_actual_action_acceptance(self):
        f, events, calls, actual, _, _ = self.direction_failure("route")
        self.assertEqual(f[3].route_calls, 2); self.assertLessEqual(calls, 8); self.assertEqual(actual, [0])
        self.assertEqual(sum(e["original_route_returned"] is False for e in events), 2)
        self.assertFalse(any(e["actual_full_EE_called"] for e in events))

    def test_direction_actual_full_still_rejects_after_two_original_routes(self):
        f, events, calls, actual, _, _ = self.direction_failure("actual")
        self.assertEqual(f[3].route_calls, 2); self.assertEqual(actual, [0, 1, 2]); self.assertLessEqual(calls, 8)
        stops = [e for e in events if e["stage"] == "actual_stop"]
        self.assertEqual(len(stops), 2)
        self.assertTrue(all(e["original_actual_EE"]["reason"] == "fixture_current_or_actual_EE_rejected" for e in stops))

    def test_direction_logging_does_not_translate_original_higher_priority_exception(self):
        f, events, calls, actual, _, _ = self.direction_failure("higher")
        self.assertEqual(f[3].route_calls, 0); self.assertEqual(calls, 0); self.assertEqual(actual, [0])
        self.assertIsNone(events[0]["reason"])

    def test_ordering_NAV_is_rechecked_after_current_EE_refresh_without_extra_EE(self):
        f, events, calls, actual, _, _ = self.direction_failure("scene_change")
        env, driver = f[1], f[3]
        allocation = next(e for e in env.r6_departure_events if e["event"] == "same_drop_direction_slot_allocation")
        self.assertEqual(env._test_ordering_nav_observation_contexts[:2], [False, True])
        self.assertEqual(actual, [0]); self.assertEqual(driver.route_calls, 0); self.assertLessEqual(calls, 8)
        self.assertFalse(allocation["allocation"]["triggered"])
        self.assertEqual(allocation["allocation"]["ordered_selected_indices"], list(range(8)))
        self.assertEqual(allocation["additional_current_EE_preflights"], 1)
        self.assertEqual(allocation["ordering_navigation_certificate_evaluations"], 2)
        self.assertTrue(allocation["navigation_rechecked_after_current_EE"])
        self.assertFalse(allocation["ordering_navigation_recheck_adds_native_measurement_or_FK"])

    def test_actual_loop_skips_67mm_noop_without_route_and_acknowledges_only_new_full_stop(self):
        fixture = self.fixture(); _, env, ctrl, driver, request = fixture
        carry, command = env._carry, env.data.ctrl.copy()
        result, _ = self.run_loop(fixture, [(0., [-.04, -1.]), (1., [-.12, -1.])])
        self.assertTrue(result); self.assertEqual(driver.route_calls, 1)
        self.assertIsNone(env.r6_replan_request); self.assertIs(env._carry, carry)
        np.testing.assert_array_equal(env.data.ctrl, command)
        self.assertTrue(any(e["event"] == "same_drop_candidate_departure_rejected" for e in env.r6_departure_events))
        self.assertTrue(ctrl._r6_parking_recovery_events[0]["actual_departure_navigation_clearance"]["passed"])

    def test_eight_candidate_and_two_original_route_ceilings(self):
        fixture = self.fixture(); driver = fixture[3]; driver.route_ok = False
        result, _ = self.run_loop(fixture, [(i, [-.10 - i * .01, -1.]) for i in range(9)])
        self.assertFalse(result); self.assertEqual(driver.route_calls, 2)
        self.assertIs(fixture[1].r6_replan_request, fixture[4])
        fixture = self.fixture()
        result, calls = self.run_loop(fixture, [(i, [-.10 - i * .01, -1.]) for i in range(9)], geometry=False)
        self.assertFalse(result); self.assertEqual(calls, 8); self.assertEqual(fixture[3].route_calls, 0)

    def test_original_full_geometry_or_actual_geometry_still_rejects(self):
        fixture = self.fixture(); fixture[3].actual_geometry_passes = False
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.]), (1., [-.12, -1.])])
        self.assertFalse(result); self.assertIs(fixture[1].r6_replan_request, fixture[4])
        self.assertEqual(fixture[3].route_calls, 2)

    def test_routeTrue_cannot_acknowledge_actual_still_bad_nav_stop(self):
        fixture = self.fixture(); fixture[3].leave_bad_stop = True
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.]), (1., [-.12, -1.])])
        self.assertFalse(result); self.assertEqual(fixture[3].route_calls, 2)
        self.assertIs(fixture[1].r6_replan_request, fixture[4])

    def test_route_speed_fault_cannot_be_cleared_by_second_route(self):
        fixture = self.fixture(); fixture[3].route_ok = False; fixture[3].inject_speed_fault = True
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.]), (1., [-.12, -1.])])
        self.assertFalse(result); self.assertEqual(fixture[3].route_calls, 1)
        self.assertEqual(fixture[3]._speed_contract_fault, "original_contract_mismatch")
        self.assertIs(fixture[1].r6_replan_request, fixture[4])

    def test_new_equal_contract_object_or_original_model_rejection_cannot_ack(self):
        fixture = self.fixture(); fixture[3].replace_contract = True
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.])])
        self.assertFalse(result); self.assertIs(fixture[1].r6_replan_request, fixture[4])

    def test_late_repark_returns_to_locked26cm_using_original_public_arm_calls(self):
        fixture = self.fixture(); _, env, ctrl, driver, request = fixture
        env.tool_z = .24; calls = []
        def move_tool(point):
            calls.append(("public_move_tool", list(point)))
            env.tool_z = point[2]
            return True
        def move_xy(x1, y1, x2, y2, z):
            calls.append(("public_move_xy", [x2, y2, z]))
            env.tool_z = z
            return True
        ctrl.move_tool, ctrl.move_xy = move_tool, move_xy
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.])])
        self.assertTrue(result); self.assertEqual(driver.route_calls, 1)
        self.assertEqual(len(calls), 2); self.assertTrue(all(row[1][2] == .26 for row in calls))
        self.assertEqual(ctrl._r6_parking_recovery_events[0]["selected_fixed_transport"]["tool_z_m"], .26)

    def test_swapped_mission_or_unfixed_transport_cannot_be_acknowledged(self):
        fixture = self.fixture(); fixture[3].swap_mission = True
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.])])
        self.assertFalse(result); self.assertIs(fixture[1].r6_replan_request, fixture[4])
        fixture = self.fixture(); fixture[1].r6_task_context["mission_plan"]["transport"]["tool_z_m"] = .24
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.])])
        self.assertFalse(result); self.assertEqual(fixture[3].route_calls, 0)
        fixture = self.fixture(); fixture[3].contract_matches = False
        result, _ = self.run_loop(fixture, [(0., [-.1, -1.])])
        self.assertFalse(result); self.assertIs(fixture[1].r6_replan_request, fixture[4])


class ReportContracts(unittest.TestCase):
    def report(self):
        env, context, record, epoch = FeedbackContracts().fixture()
        feedback = d.completed_rgb_departure_feedback(env, target="red", mission_context=context,
            record=record, epoch_result=epoch, block_radius_m=.05)
        self.assertTrue(feedback["passed"])
        post = deepcopy(env.r6_departure_events[-1])
        summary = d.departure_summary(env)
        late_forecast = {"color": "red", "source": "registered_release_forecast", "is_prediction": True,
            "held_pose_source": "simulation_current_relative_pose_telemetry", "carry_generation": 1,
            "timestamp_s": .9, "held_pose_measurement_timestamp_s": .9, "xy_m": [.4, -1.]}
        late_records = records(now=.9)
        late_certificate = d.navigation_clearance_certificate(base_xy=[0., -1.], object_xy=[.4, -1.],
            color="red", observed_records=late_records, now_s=.9, block_radius_m=.05,
            expected_source="fixed_rgb", prediction=True)
        late_certificate.update(release_pose_forecast=late_forecast, requested_object_drop_xy_m=[.4, -1.],
            object_position_source="current_registered_relative_pose_and_robot_tool_release_forecast")
        summary["events"] = [
            {"event": "late_prerelease_navigation_clearance", "trial_seq": 1, "target_color": "red", "late_check_serial": 1, "time_s": .9,
             "certificate": late_certificate},
            {"event": "native_carry_off_completed", "trial_seq": 1, "target_color": "red", "late_check_serial": 1,
             "release_serial": 1, "carry_generation": 1, "time_s": .9, "original_carry_off_returned_normally": True,
             "requested_object_drop_xy_m": [.4, -1.],
             "registered_carry_observed_cleared": True, "late_certificate_passed": True},
            post]
        return {"trials": [record], "ub4_r6_departure_readiness": summary,
            "ub4_r6_postplacement_rgb_reference": {"events": [{"time_s": 1., "target_color": "red",
                "passed": True, "reference_committed": True, "measurement_id": epoch["observation_record"]["measurement_id"]}]}}

    def test_completed_registration_and_original_placement_success_both_required(self):
        report = self.report()
        self.assertTrue(all(d.departure_report_checks(report, rgb=True).values()))
        for index in (0, 1, 2):
            changed = deepcopy(report); changed["ub4_r6_departure_readiness"]["events"].pop(index)
            with self.subTest(missing=index): self.assertFalse(all(d.departure_report_checks(changed, rgb=True).values()))

    def test_other_trial_earlyLate_or_reused_release_cannot_cover_success(self):
        for change in ("other_trial", "other_color", "bool_trial", "wrong_generation", "duplicate_release", "reuse_late"):
            report = self.report(); events = report["ub4_r6_departure_readiness"]["events"]
            if change == "other_trial": events[0]["trial_seq"] = 2
            elif change == "other_color": events[0]["target_color"] = "blue"
            elif change == "bool_trial": events[0]["trial_seq"] = True
            elif change == "wrong_generation": events[2]["carry_generation"] = 2
            else:
                events.append(deepcopy(events[1]))
                if change == "reuse_late": events[-1]["release_serial"] = 2
            with self.subTest(change=change): self.assertFalse(all(d.departure_report_checks(report, rgb=True).values()))

    def test_last_target_three_successes_cannot_hide_unready_pending(self):
        report = self.report(); report["ub4_r6_departure_readiness"]["postrelease_navigation_pending"] = {"ready": None}
        self.assertFalse(d.departure_report_checks(report, rgb=True)["postrelease_navigation_readiness_not_pending"])

    def test_late_applied_and_RGB_times_cannot_be_reordered(self):
        for index, stamp in ((0, 2.1), (1, float("nan")), (2, 1.9)):
            report = self.report(); report["ub4_r6_departure_readiness"]["events"][index]["time_s"] = stamp
            self.assertFalse(all(d.departure_report_checks(report, rgb=True).values()))

    def test_event_order_source_freshness_and_committed_epoch_recomputed(self):
        for mutation in ("order", "old_late", "forecast_clock", "source", "old_measurement", "unknown_measurement",
                         "no_epoch", "wrong_epoch_id", "uncommitted", "bool_generation", "bool_release", "unsafe_scene"):
            report = self.report(); events = report["ub4_r6_departure_readiness"]["events"]
            if mutation == "order": events[:] = [events[1], events[0], events[2]]
            elif mutation == "old_late": events[0]["time_s"] -= .001
            elif mutation == "forecast_clock": events[0]["certificate"]["release_pose_forecast"]["timestamp_s"] = 0.
            elif mutation == "source": events[2]["qualified_postplacement_observation"]["source"] = "ground_truth"
            elif mutation == "old_measurement": events[2]["qualified_postplacement_observation"]["timestamp_s"] = 0.
            elif mutation == "unknown_measurement": del events[2]["qualified_postplacement_observation"]
            elif mutation == "no_epoch": report["ub4_r6_postplacement_rgb_reference"]["events"] = []
            elif mutation == "wrong_epoch_id": report["ub4_r6_postplacement_rgb_reference"]["events"][0]["measurement_id"] = "other"
            elif mutation == "uncommitted": report["ub4_r6_postplacement_rgb_reference"]["events"][0]["reference_committed"] = False
            elif mutation == "bool_generation": events[2]["carry_generation"] = True
            elif mutation == "bool_release": events[2]["release_serial"] = True
            else: events[2]["neighbor_observation_records"]["blue"]["xy_m"] = [0., -1.]
            with self.subTest(mutation=mutation):
                self.assertFalse(all(d.departure_report_checks(report, rgb=True).values()))

    def test_late_oracle_sources_and_target_identity_independently_recomputed(self):
        for mutation in ("unsafe_passed", "invented_clearance", "unknown_source", "wrong_held_source", "wrong_color", "wrong_xy", "wrong_goal", "stale_neighbor"):
            report = self.report(); cert = report["ub4_r6_departure_readiness"]["events"][0]["certificate"]
            if mutation == "unsafe_passed": cert["base_xy_m"] = [.4, -1.]
            elif mutation == "invented_clearance": cert["physical_clearance_proxy_m"] = 1.
            elif mutation == "unknown_source": cert["release_pose_forecast"]["source"] = "unknown"
            elif mutation == "wrong_held_source": cert["release_pose_forecast"]["held_pose_source"] = "initial_relative"
            elif mutation == "wrong_color": cert["release_pose_forecast"]["color"] = "blue"
            elif mutation == "wrong_xy": cert["release_pose_forecast"]["xy_m"] = [.7, -1.]
            elif mutation == "wrong_goal": cert["requested_object_drop_xy_m"] = [.7, -1.]
            else: cert["neighbor_observation_records"]["blue"]["timestamp_s"] = -25.
            with self.subTest(mutation=mutation): self.assertFalse(all(d.departure_report_checks(report, rgb=True).values()))

    def test_truth_mode_also_recomputes_late_geometry_and_source(self):
        report = self.report(); cert = report["ub4_r6_departure_readiness"]["events"][0]["certificate"]
        for row in cert["neighbor_observation_records"].values(): row["source"] = "ground_truth"
        self.assertTrue(all(d.departure_report_checks(report, rgb=False).values()))
        cert["release_pose_forecast"]["held_pose_source"] = "unverified"
        self.assertFalse(all(d.departure_report_checks(report, rgb=False).values()))

    def test_boolean_forecast_clock_and_wrong_measurement_identity_are_rejected(self):
        report = self.report(); events = report["ub4_r6_departure_readiness"]["events"]
        events[0]["time_s"] = events[1]["time_s"] = 1.
        cert = events[0]["certificate"]
        cert["timestamp_s"] = 1.
        cert["release_pose_forecast"]["timestamp_s"] = cert["release_pose_forecast"]["held_pose_measurement_timestamp_s"] = 1.
        self.assertTrue(all(d.departure_report_checks(report, rgb=True).values()))
        for location in (cert, cert["release_pose_forecast"]):
            location["timestamp_s"] = True
            self.assertFalse(all(d.departure_report_checks(report, rgb=True).values()))
            location["timestamp_s"] = 1.
        cert["target_color"] = "blue"
        self.assertFalse(all(d.departure_report_checks(report, rgb=True).values()))
        cert["target_color"] = "red"
        events[2]["qualified_postplacement_observation"]["color"] = "blue"
        events[2]["neighbor_observation_records"]["red"]["color"] = "blue"
        self.assertFalse(all(d.departure_report_checks(report, rgb=True).values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    paths = ["departure_readiness_r6.py", "validate_departure_readiness_r6.py", "main_ub4_9_r6.py",
        "manipulation_guard_r6.py", "task_manipulation_r6.py", "validation_ub4_r6.py", "validate_manipulation_guard_r6.py"]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    before = {p: sha(ROOT / p) for p in paths}
    import validation_ub4_r6 as validation
    closure_before = validation.source_snapshot()
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = {p: sha(ROOT / p) for p in paths}
    closure_after = validation.source_snapshot()
    old = validation.old_source_pins()
    protected = all(sha(ROOT / name) == value for name, value in old.items())
    report = {"schema_version": 1, "role": "isolated_D6_direction_slots_and_inherited_departure_components_not_physical_task_qualification",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "passed": result.wasSuccessful() and before == after and closure_before == closure_after and protected,
        "source_sha256": before, "source_unchanged": before == after, "original339_unchanged": protected,
        "complete_source_closure_count": len(closure_before),
        "complete_source_closure_before_equals_after": closure_before == closure_after,
        "complete_source_closure_sha256": hashlib.sha256(json.dumps(closure_before,
            sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "simulations_or_mj_step_executed": False, "new_layouts_generated": False,
        "actual_tracking_or_complete_task_qualification_claimed": False}
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False); f.write("\n")
    print(json.dumps(report, ensure_ascii=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__": main()
