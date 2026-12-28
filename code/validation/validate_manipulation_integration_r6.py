"""Focused R6 integration tests; no full simulation or layout is generated."""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import math
import numpy as np
import mujoco

import task_manipulation_r6 as task
import grasp_parking_recovery_r6 as pick_recovery


class TaskGateTests(unittest.TestCase):
    def setUp(self):
        self.session = object.__new__(task.R6TaskSession)
        self.session.env = SimpleNamespace()
        self.session.trace = []
        self.session.r6_geometry = SimpleNamespace(r6_fk_calls=0)
        self.session.r6_actual_evaluations = 0
        self.session.cache_stats = Counter()
        self.session.snapshot_signature = ("isolated_gate_fixture",)
        self.positions = {"red": (.2, .3), "blue": (.4, .3)}
        self.action = {"color": "red", "pick_spot": [0., .3],
            "drop_spot": [-.3, .4], "drop_xy": [-.5, .4],
            "cost": 2., "max_safety_utilization": .61}
        self.checked = {**deepcopy(self.action), "execution_route_check": {
            "passed": True, "pick_goal_yaw_rad": .1, "delivery_goal_yaw_rad": .2}}

    def evaluate(self, parent, geometry):
        with patch.object(task.r3.R3TaskSession, "_validate", return_value=parent), \
             patch.object(self.session, "cached", side_effect=lambda kind, key, compute: compute()), \
             patch.object(task, "evaluate_manipulation", side_effect=geometry) as mocked:
            result = self.session._validate(self.positions, (0., 0.), (0., 0.), 0., self.action, {})
        return result, mocked

    def test_original_rejection_cannot_be_overridden(self):
        result, geometry = self.evaluate((None, "all_speed_scales_fail"), [])
        self.assertEqual(result, (None, "all_speed_scales_fail"))
        geometry.assert_not_called()

    def test_pick_collision_rejects_otherwise_safe_route(self):
        result, _ = self.evaluate((self.checked, None), [{"passed": False, "reason": "pad_neighbor"}])
        self.assertEqual(result, (None, "pick_end_effector_sweep_rejected"))

    def test_place_collision_rejects_otherwise_safe_route(self):
        original = deepcopy(self.action)
        result, _ = self.evaluate((self.checked, None), [{"passed": True}, {"passed": False}])
        self.assertEqual(result, (None, "delivery_end_effector_sweep_rejected"))
        self.assertEqual(self.action, original)

    def test_observed_identities_and_low_heights_reach_both_gates(self):
        (result, reason), geometry = self.evaluate((self.checked, None), [{"passed": True}, {"passed": True}])
        self.assertIsNone(reason)
        self.assertEqual(result["max_safety_utilization"], .61)
        self.assertTrue(result["execution_route_check"]["passed"])
        self.assertEqual([call.kwargs["stage"] for call in geometry.call_args_list], ["pick", "place"])
        for call, expected in zip(geometry.call_args_list, (.0435, .052)):
            self.assertAlmostEqual(call.kwargs["low_tool_z"], expected, places=12)
        for call in geometry.call_args_list:
            self.assertEqual(call.kwargs["target_color"], "red")
            self.assertEqual(call.kwargs["obstacles"], self.positions)

    def test_unknown_geometry_result_fails_closed(self):
        result, _ = self.evaluate((self.checked, None), [{}])
        self.assertEqual(result, (None, "pick_end_effector_sweep_rejected"))

    def test_geometry_yaw_retry_runs_full_validator_and_is_bounded(self):
        session = self.session
        session.policy = SimpleNamespace(yaw_retries=7)
        session.validation_context = {}
        session._validation_key = ()
        calls = []
        def reject(*args):
            calls.append(deepcopy(args[-1]))
            return None, "delivery_end_effector_sweep_rejected"
        session.validate = reject
        session.rank_yaws = lambda *args: list(range(40))
        result = session.validate_yaws(self.positions, (0., 0.), (0., 0.), 0., self.action)
        self.assertIsNone(result[0])
        self.assertEqual(len(calls), 8)
        self.assertEqual(result[2], 7)
        self.assertTrue(all(set(row) <= {"delivery"} for row in calls))

    def test_new_manipulation_latch_cannot_enter_task_search(self):
        self.session.env.r6_manipulation_abort_request = {"reason": "pad_neighbor"}
        with patch.object(task.r3.R3TaskSession, "ensure_control_ready") as inherited:
            with self.assertRaises(task.r2.PlanningSafetyAbort):
                self.session.ensure_control_ready("choose_entry")
        inherited.assert_called_once()


class ExactEndEffectorCacheTests(unittest.TestCase):
    """Use real model metadata/private FK, never advance MuJoCo physics."""
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(
            (Path(__file__).resolve().parent / "scene.xml").read_text(encoding="utf-8"))
        self.data = mujoco.MjData(self.model)
        self.env = SimpleNamespace(model=self.model, data=self.data, holding=False,
            payload_mass=lambda: 0., tool_pos=lambda: np.array([.2, 0., .24]),
            arm_base_world=lambda: np.array([0., 0., .2]), stop_wheels=lambda: None)
        self.engine = SimpleNamespace(base=SimpleNamespace(TRANSPORT_PROFILES={}),
            v2=SimpleNamespace(), taskfix=SimpleNamespace(), parent7=SimpleNamespace(),
            policy=task.r2.TaskSearchPolicy(), history=[])
        self.session = self.new_session()
        self.positions = {"red": (.2, .3), "blue": (.4, .3), "yellow": (-.5, .2)}
        self.action = {"color": "red", "pick_spot": [0., .3], "drop_spot": [-.3, .4],
            "drop_xy": [-.5, .4], "cost": 2., "max_safety_utilization": .61}

    def new_session(self):
        return task.R6TaskSession(self.engine, self.env, None,
            SimpleNamespace(planner="ustable"), set(), set())

    def evaluate(self, env, **kwargs):
        state = task.geometry_module.snapshot_proprioception(env)
        kwargs["geometry"].tool_pose(proprioception=state,
            base_xy=kwargs["base_xy"], base_yaw=kwargs["base_yaw"])
        return {"passed": True, "sample_count": 17, "stages": [{"min_gap_m": .013}]}

    def query(self, session=None, **changes):
        values = {"positions": self.positions, "color": "red", "stage": "pick",
            "spot": [0., .3], "target": self.positions["red"], "goal_yaw": .1,
            "low_z": task.GRASP_TOOL_Z_M}
        values.update(changes)
        return (session or self.session).end_effector_assessment(**values)

    def parent_result(self, *args):
        action = args[-2]
        return {**deepcopy(action), "execution_route_check": {
            "passed": True, "pick_goal_yaw_rad": .1, "delivery_goal_yaw_rad": .2}}, None

    def validate(self, action=None):
        return self.session._validate(self.positions, (0., 0.), (0., 0.), 0., action or self.action, {})

    def test_distinct_actions_reuse_same_ee_but_repeat_full_parent_and_keep_work(self):
        changed = {**deepcopy(self.action), "cost": 99., "transport": {"speed_scale": .5}}
        with patch.object(task.r3.R3TaskSession, "_validate", side_effect=self.parent_result) as parent, \
             patch.object(task, "evaluate_manipulation", side_effect=self.evaluate) as evaluate:
            first, _ = self.validate()
            second, _ = self.validate(changed)
        self.assertEqual(parent.call_count, 2)
        self.assertEqual(evaluate.call_count, 2)  # First pick/place only.
        self.assertEqual(first["max_safety_utilization"], second["max_safety_utilization"])
        self.assertEqual(second["cost"], 99.)
        self.assertEqual(self.session.work, Counter())
        self.assertEqual(self.session.cache_stats["r6_end_effector_hits"], 2)
        for row in self.session.trace[-2:]:
            telemetry = row["r6_end_effector_cache"]
            self.assertTrue(telemetry["cache_hit"])
            self.assertEqual(telemetry["cached_report_sample_count"], 17)
            self.assertEqual(telemetry["actual_evaluate_calls"], 0)
            self.assertEqual(telemetry["actual_private_fk_calls"], 0)
        metrics = self.session.end_effector_cache_metrics()
        self.assertEqual(metrics["actual_evaluate_calls"], 2)
        self.assertEqual(metrics["actual_private_fk_calls"], 2)

    def test_positive_result_is_deepcopied_on_entry_and_return(self):
        original = {"passed": True, "sample_count": 17, "stages": [{"gap": .013}]}
        with patch.object(task, "evaluate_manipulation", return_value=original) as evaluate:
            first, _ = self.query()
            first["stages"][0]["gap"] = -1.
            original["stages"].append({"gap": -2.})
            second, telemetry = self.query()
            second["stages"][0]["gap"] = -3.
            third, _ = self.query()
        self.assertEqual(evaluate.call_count, 1)
        self.assertTrue(telemetry["cache_hit"])
        self.assertEqual(third["stages"], [{"gap": .013}])

    def test_negative_certificate_reused_without_turning_rejection_into_acceptance(self):
        rejected = {"passed": False, "reason": "neighbor", "rejection": {"pairs": ["blue"]}}
        with patch.object(task.r3.R3TaskSession, "_validate", side_effect=self.parent_result), \
             patch.object(task, "evaluate_manipulation", return_value=rejected) as evaluate:
            first = self.validate()
            self.session.trace[-1]["assessment"]["rejection"]["pairs"].clear()
            second = self.validate()
        self.assertEqual(first, second)
        self.assertEqual(first, (None, "pick_end_effector_sweep_rejected"))
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(self.session.trace[-1]["assessment"]["rejection"]["pairs"], ["blue"])
        self.assertIsNone(self.session.trace[-1]["r6_end_effector_cache"]["cached_report_sample_count"])

    def test_changed_obstacle_yaw_height_target_spot_identity_or_stage_misses(self):
        changed_positions = deepcopy(self.positions)
        changed_positions["blue"] = (.40000000001, .3)
        variants = [{"positions": changed_positions}, {"goal_yaw": .10000000001},
            {"low_z": task.GRASP_TOOL_Z_M + 1e-11}, {"target": (.20000000001, .3)},
            {"spot": [1e-11, .3]}, {"color": "blue"}, {"stage": "place"}]
        with patch.object(task, "evaluate_manipulation", side_effect=self.evaluate) as evaluate:
            self.query()
            for variant in variants:
                _, telemetry = self.query(**variant)
                self.assertFalse(telemetry["cache_hit"], variant)
            self.query()
        self.assertEqual(evaluate.call_count, 1 + len(variants))

    def test_new_session_does_not_reuse_previous_session_certificate(self):
        with patch.object(task, "evaluate_manipulation", side_effect=self.evaluate) as evaluate:
            self.query()
            other = self.new_session()
            _, telemetry = self.query(session=other)
        self.assertFalse(telemetry["cache_hit"])
        self.assertEqual(evaluate.call_count, 2)
        self.assertIsNot(self.session.cache["r6_end_effector"], other.cache["r6_end_effector"])

    def test_parent_rejection_still_blocks_populated_ee_cache(self):
        with patch.object(task, "evaluate_manipulation", side_effect=self.evaluate) as evaluate:
            self.query()
            with patch.object(task.r3.R3TaskSession, "_validate", return_value=(None, "all_speed_scales_fail")):
                rejected = self.validate()
        self.assertEqual(rejected, (None, "all_speed_scales_fail"))
        self.assertEqual(evaluate.call_count, 1)

    def test_new_fk_model_dependencies_cannot_reuse_cache_after_drift(self):
        # Real metadata writes are restored without stepping or refreshing data.
        fields = ("site_pos", "site_quat", "site_bodyid", "site_sameframe",
                  "geom_bodyid", "geom_rbound", "geom_sameframe", "body_sameframe",
                  "body_parentid", "jnt_qposadr", "qpos0")
        with patch.object(task, "evaluate_manipulation", side_effect=self.evaluate) as evaluate:
            self.query()
            for name in fields:
                array = getattr(self.model, name)
                old = array.copy()
                try:
                    array.flat[0] += 1 if array.dtype.kind in "iu" else 1e-6
                    with self.assertRaises(task.r2.SnapshotChanged, msg=name):
                        self.query()
                finally:
                    array[:] = old
        self.assertEqual(evaluate.call_count, 1)

    def test_site_drift_during_evaluation_rejected_without_inserting_result(self):
        before = self.model.site_pos.copy()
        def drift(*args, **kwargs):
            self.model.site_pos[0, 0] += 1e-6
            return {"passed": True}
        try:
            with patch.object(task, "evaluate_manipulation", side_effect=drift):
                with self.assertRaises(task.r2.SnapshotChanged):
                    self.query()
        finally:
            self.model.site_pos[:] = before
        self.assertEqual(self.session.cache["r6_end_effector"], {})

    def test_geometry_constants_envelope_policy_and_clearance_changes_invalidate(self):
        with patch.object(task, "evaluate_manipulation", side_effect=self.evaluate):
            self.query()
            with patch.object(task.geometry_module, "BLOCK_HALF", .030000001):
                with self.assertRaises(task.r2.SnapshotChanged):
                    self.query()
            with patch.object(task.geometry_module, "UNKNOWN_UPRIGHT_CUBE_YAW_ENVELOPE_POLICY", "changed",
                              create=True):
                with self.assertRaises(task.r2.SnapshotChanged):
                    self.query()
            with patch.dict(task._R6_EE_POLICY, {"clearance_m": .011}):
                with self.assertRaises(task.r2.SnapshotChanged):
                    self.query()

    def test_live_state_or_safety_latch_still_blocks_cache_hit(self):
        with patch.object(task, "evaluate_manipulation", side_effect=self.evaluate) as evaluate:
            self.query()
            self.data.time += .002
            with self.assertRaises(task.r2.SnapshotChanged):
                self.query()
            self.data.time -= .002
            self.env.r6_manipulation_abort_request = {"reason": "new_contact"}
            with self.assertRaises(task.r2.PlanningSafetyAbort):
                self.query()
        self.assertEqual(evaluate.call_count, 1)


class FailedProbeRecoveryTests(unittest.TestCase):
    def test_new_route_order_uses_different_directions_before_equivalent_standoffs(self):
        rows = [(1., (.40, 0.), 0., 0.), (2., (.42, .001), 0., .002),
                (3., (0., .4), 0., math.pi/2)]
        ordered = pick_recovery.diverse_approaches(rows)
        self.assertEqual(ordered[:2], [rows[0], rows[2]])
        self.assertCountEqual(ordered, rows)
        self.assertEqual(len(set(ordered)), len(rows))

    def test_remaining_execution_must_match_revalidated_drop_speed_and_yaw(self):
        original = {"color": "red", "pick_spot": [0., 0.], "drop_spot": [.4, .5],
            "drop_xy": [.6, .7], "transport": {"speed_scale": .8, "front_m": .2},
            "execution_route_check": {"delivery_goal_yaw_rad": .3}}
        checked = deepcopy(original)
        checked["pick_spot"] = [.1, .1]
        self.assertTrue(pick_recovery.remaining_action_matches(original, checked))
        changed = deepcopy(checked)
        changed["execution_route_check"]["delivery_goal_yaw_rad"] = .4
        self.assertFalse(pick_recovery.remaining_action_matches(original, changed))
        changed = deepcopy(checked)
        changed["transport"]["speed_scale"] = 1.
        self.assertFalse(pick_recovery.remaining_action_matches(original, changed))
        changed = deepcopy(checked)
        changed["drop_xy"] = [.5, .7]
        self.assertFalse(pick_recovery.remaining_action_matches(original, changed))

    def test_provenance_records_are_adapted_to_planner_coordinates_without_mutation(self):
        records = {"red": {"xy_m": [.2, .3], "source": "fixed_rgb", "timestamp_s": 1.},
            "blue": {"xy_m": [-.1, .4], "source": "fixed_rgb", "timestamp_s": 1.}}
        original = deepcopy(records)
        self.assertEqual(pick_recovery.planning_positions(records), {"red": (.2, .3), "blue": (-.1, .4)})
        self.assertEqual(records, original)
        with self.assertRaises(ValueError):
            pick_recovery.planning_positions({"red": {"source": "fixed_rgb"}})

    def test_approach_change_wraps_at_pi_and_never_accepts_same_angle(self):
        failure = [{"approach_bearing_rad": math.pi - .01}]
        self.assertFalse(pick_recovery.approach_is_new(-math.pi + .01, failure))
        self.assertFalse(pick_recovery.approach_is_new(1., []))
        self.assertTrue(pick_recovery.approach_is_new(0., failure))

    def test_only_new_same_call_verified_empty_reset_changes_retry(self):
        env = SimpleNamespace(data=SimpleNamespace(time=5.), holding=False, _carry=None,
            r6_navigation_blocked=False, r6_manipulation_abort_request=None,
            arm_base_world=lambda: np.array([0., 0., .2]),
            chassis_pose=lambda: (np.zeros(3), 0.))
        ctrl = SimpleNamespace(env=env)
        ctrl._r6_last_completed_grasp_request = object()
        env._r6_failed_probe_reset_success_request = ctrl._r6_last_completed_grasp_request
        env.r6_failed_probe_reset_success = {"color": "red", "reset_serial": 2,
            "verified": True, "time_s": 4., "original_probe_passed": False,
            "original_probe_result_preserved": True}
        self.assertFalse(pick_recovery.remember_verified_failed_probe(ctrl, "red", (1., 0.), 2, 3.))
        self.assertFalse(pick_recovery.remember_verified_failed_probe(ctrl, "red", (1., 0.), 1, 4.5))
        self.assertFalse(pick_recovery.remember_verified_failed_probe(ctrl, "blue", (1., 0.), 1, 3.))
        env._r6_failed_probe_reset_success_request = object()
        self.assertFalse(pick_recovery.remember_verified_failed_probe(ctrl, "red", (1., 0.), 1, 3.))
        env._r6_failed_probe_reset_success_request = ctrl._r6_last_completed_grasp_request
        env.holding = True
        self.assertFalse(pick_recovery.remember_verified_failed_probe(ctrl, "red", (1., 0.), 1, 3.))
        env.holding = False
        self.assertTrue(pick_recovery.remember_verified_failed_probe(ctrl, "red", (1., 0.), 1, 3.))
        self.assertEqual(ctrl._r6_failed_probe_replan_required, "red")
        self.assertEqual(len(ctrl._r6_failed_probe_approaches["red"]), 1)

    def test_new_route_budget_and_actual_approach_recheck(self):
        calls = []
        grid = SimpleNamespace(clear_dynamic=lambda: None, add_obstacles=lambda obstacles: None)
        driver = SimpleNamespace(gmap=grid, _r6_blocked=lambda: False, planner_mode="ustable",
            plan_and_drive=lambda *args, **kwargs: (calls.append((args, kwargs)) is None, None))
        env = SimpleNamespace(data=SimpleNamespace(time=5., qpos=np.zeros(2)), holding=False, _carry=None,
            r6_task_context={"per": None, "args": None}, r6_driver=driver, gripper_qpos_idx=[0, 1],
            chassis_xy=lambda: np.zeros(2), chassis_pose=lambda: (np.zeros(3), 0.),
            tool_pos=lambda: np.array([.1, 0., .24]), arm_base_world=lambda: np.zeros(3))
        ctrl = SimpleNamespace(env=env, _r2_abort_reason=lambda: None,
            _r6_geometry_arguments=lambda: {"observed_obstacles": {}}, _r6_geometry=lambda: None,
            _r6_failed_probe_approaches={"red": [{"approach_bearing_rad": 0.}]})
        main = SimpleNamespace(LIFT_Z=.24, CARRY_FRONT=.2, ARM_OFFSET=[0., 0., 0.])
        v2 = SimpleNamespace(_frozen_parking_candidates=lambda *args, **kwargs:
            [(float(i), (1., -.4 if i % 2 else .4)) for i in range(20)],
            _best_parking_yaw=lambda *args: 0., _parking_pose_robust=lambda *args, **kwargs: True)
        complete_checks = []
        with patch.object(pick_recovery, "evaluate_manipulation", return_value={"passed": True}):
            accepted = pick_recovery.replan_after_failed_probe(ctrl, "red", (1., 0.), main=main,
                v2=v2, observe=lambda *args: ([], []), numerical=lambda env: None,
                validate_action=lambda spot, yaw, target: (complete_checks.append(spot) or {"verified": True}, None))
        self.assertFalse(accepted)  # Routes alone do not prove a changed actual approach.
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(not row["postcondition_verified"] for row in ctrl._r6_pick_recovery_events))
        self.assertGreaterEqual(len(complete_checks), 2)


class ReleaseIntegrationTests(unittest.TestCase):
    def controller(self, *, reachable=True):
        import main_ub4_9_r6 as entry
        ctrl = object.__new__(entry.R6Controller)
        env = SimpleNamespace(data=SimpleNamespace(time=5., qpos=np.zeros(2)),
            gripper_qpos_idx=[0, 1], chassis_pose=lambda: (np.zeros(3), 0.))
        ctrl.env = env
        payload = {"color": "blue", "source": "simulation_current_relative_pose_telemetry",
            "offset_tool_m": [0., -.009, -.024], "rotation_tool": np.eye(3).tolist(),
            "uncertainty_m": .002, "measurement_timestamp_s": 5.}
        ctrl._r6_geometry_arguments = lambda: {"proprioception": {}, "held_payload": payload}
        class Geometry:
            def tool_pose(self, **kwargs):
                q = kwargs.get("q")
                position = np.array([0., 0., .24]) if q is None else np.asarray(q[:3])
                angle = float(position[2]) * .2
                c, s = math.cos(angle), math.sin(angle)
                return {"position_m": position.tolist(), "rotation_world": [[1., 0., 0.], [0., c, -s], [0., s, c]],
                    "arm_base_position_m": [0., 0., 0.], "arm_base_rotation_world": np.eye(3).tolist()}
        geometry = Geometry()
        ctrl._r6_geometry = lambda: geometry
        ctrl.ik_for_base = lambda target, *args: np.r_[target, 0.] if reachable else None
        return entry, ctrl, payload

    def test_release_height_rechecks_FK_rotation_and_keeps_same_drop(self):
        _, ctrl, _ = self.controller()
        before = ctrl.env.data.qpos.copy()
        request = ctrl._r6_resolve_release_request((.4, .5), "blue")
        self.assertGreater(request["resolved_z_m"], .052)
        self.assertEqual(request["place_xy_m"], [.4, .5])
        self.assertTrue(request["release_geometry"]["passed"])
        self.assertTrue(all(request["release_geometry"]["verification_checks"].values()))
        self.assertGreaterEqual(request["goal_FK_payload_bottom_z_m"],
                                request["release_geometry"]["required_payload_bottom_z_m"])
        self.assertLessEqual(request["height_resolution_iterations"], 6)
        np.testing.assert_array_equal(ctrl.env.data.qpos, before)

    def test_unreachable_resolved_release_never_falls_back_to_52mm(self):
        entry, ctrl, _ = self.controller(reachable=False)
        with self.assertRaises(entry.R6ManipulationBlocked):
            ctrl._r6_resolve_release_request((.4, .5), "blue")

    def test_release_height_requires_matching_current_payload(self):
        entry, ctrl, payload = self.controller()
        payload["source"] = "initial_grasp_pose"
        with self.assertRaises(entry.R6ManipulationBlocked):
            ctrl._r6_resolve_release_request((.4, .5), "blue")
        payload["source"] = "simulation_current_relative_pose_telemetry"
        with self.assertRaises(entry.R6ManipulationBlocked):
            ctrl._r6_resolve_release_request((.4, .5), "red")

    def test_place_failure_restores_private_release_request_scope(self):
        entry, ctrl, _ = self.controller()
        old_request = {"marker": "previous"}
        ctrl._r6_place_request = old_request
        ctrl._r6_target_color, ctrl._r6_operation = None, None
        ctrl.env.r6_active_manipulation_color = None
        with patch.object(entry.R6ManipulationControllerMixin, "place",
                          side_effect=entry.R6ManipulationBlocked("fixture_abort")):
            with self.assertRaises(entry.R6ManipulationBlocked):
                ctrl.place((.4, .5), "blue")
        self.assertIs(ctrl._r6_place_request, old_request)
        self.assertIsNone(ctrl._r6_operation)
        self.assertIsNone(ctrl._r6_target_color)


class EntryTests(unittest.TestCase):
    def test_exhausted_grasp_replanning_is_not_reported_as_physical_unsafety(self):
        import main_ub4_9_r6 as entry
        report = {"summary": {"successes": 0}, "failure_taxonomy": {}, "ub4_r6_manipulation": {"events": [
            {"event": "failed_probe_replanning_exhausted", "recovery_target_color": "red"}]},
            "trials": [{"target_color": "red", "success": False, "attempt_count": 2,
                "failure_code": "execution.unclassified", "failure_stage": "execution"},
                {"target_color": "blue", "success": False, "attempt_count": 0,
                "failure_code": "task_planning.no_executable_action", "failure_stage": "task_planning"}]}
        entry._preserve_r6_failure_causes(report)
        self.assertEqual(report["trials"][0]["failure_code"], "task_planning.grasp_recovery_exhausted")
        self.assertEqual(report["trials"][0]["failure_stage"], "task_planning_recovery")
        self.assertEqual(report["trials"][0]["legacy_failure_annotation"]["failure_code"], "execution.unclassified")
        self.assertEqual(report["trials"][1]["failure_code"], "task_planning.no_executable_action")
        self.assertEqual(report["summary"]["successes"], 0)

    def test_structured_failure_survives_legacy_text_taxonomy(self):
        import main_ub4_9_r6 as entry
        report = {"summary": {"successes": 0}, "failure_taxonomy": {}, "trials": [
            {"success": False, "attempt_count": 0, "failure_code": "perception.missing", "failure_stage": "perception"},
            {"success": False, "attempt_count": 1, "failure_code": "execution.unclassified", "r6_terminal_execution": True},
            {"success": False, "attempt_count": 0, "failure_code": "task_planning.no_executable_action"}]}
        entry._preserve_r6_failure_causes(report)
        self.assertEqual(report["trials"][0]["failure_code"], "perception.missing")
        self.assertEqual(report["trials"][1]["failure_code"], "execution.manipulation_safety_abort")
        self.assertEqual(report["trials"][2]["failure_code"], "execution.skipped_after_manipulation_abort")
        self.assertEqual(report["summary"]["successes"], 0)
        self.assertEqual(sum(report["summary"]["terminal_failure_counts"].values()), 3)
        self.assertEqual(report["trials"][1]["legacy_failure_annotation"]["failure_code"], "execution.unclassified")

    def test_environment_reset_clears_previous_scene_observations(self):
        import main_ub4_9_r6 as entry
        env = object.__new__(entry.R6SimEnv)
        env.r6_observation_records = {"red": {"timestamp_s": 0., "xy_m": [.1, .2]}}
        env.r6_release_forecast = {"color": "red"}
        with patch.object(entry.R6ManipulationEnvMixin, "_reset_dynamics_summary"):
            env._reset_dynamics_summary()
        self.assertEqual(env.r6_observation_records, {})
        self.assertEqual(env.r6_observed_positions, {})
        self.assertIsNone(env.r6_release_forecast)

    def test_terminal_boundary_preserves_loaded_payload(self):
        import main_ub4_9_r6 as entry
        env = SimpleNamespace(data=SimpleNamespace(time=5.), holding=True,
            chassis_distance_m=2., chassis_abs_turn_rad=1.,
            block_pos=lambda color: [.1, .2, .15])
        stops = []
        env.stop_wheels = lambda: stops.append(True)
        ctrl = SimpleNamespace()
        def interrupted(*args, **kwargs):
            ctrl._r6_task_pick_calls += 1
            raise entry.R6ManipulationBlocked("no_safe_retraction")
        with patch.object(entry, "_parent_run_single", side_effect=interrupted), \
             patch.object(entry, "numerical_abort_reason", return_value=None):
            success, record = entry._run_single_r6(env, object(), ctrl, object(), object(),
                                                  "red", "green", 1)
        self.assertFalse(success)
        self.assertTrue(env.holding)
        self.assertTrue(env.r6_navigation_blocked)
        self.assertEqual(record["attempt_count"], 1)
        self.assertEqual(record["failure_code"], "execution.manipulation_safety_abort")
        self.assertTrue(record["payload_held_at_stop"])
        self.assertEqual(len(stops), 1)

    def test_numeric_driver_guard_precedes_manipulation_guard(self):
        import main_ub4_9_r6 as entry
        driver = object.__new__(entry.R6KinematicDriver)
        driver.env = SimpleNamespace(r6_navigation_blocked=True)
        with patch.object(entry.parent.R5KinematicDriver, "_r2_motion_entry_rejected", return_value=True):
            self.assertTrue(driver._r2_motion_entry_rejected())

    def test_pending_replan_blocks_public_navigation_without_matching_authorization(self):
        import main_ub4_9_r6 as entry
        driver = object.__new__(entry.R6KinematicDriver)
        request = {"target_color": "red"}
        driver.env = SimpleNamespace(r6_replan_request=request)
        self.assertTrue(driver._r6_blocked())
        driver._r6_recovery_request_authorized = {"target_color": "red"}
        self.assertTrue(driver._r6_blocked())
        driver._r6_recovery_request_authorized = request
        self.assertFalse(driver._r6_blocked())
        driver.env.r6_navigation_blocked = True
        self.assertTrue(driver._r6_blocked())

    def test_frozen_r5_closure_unchanged(self):
        root = Path(__file__).resolve().parent
        protocol = json.loads((root / "output/research/ub4_r5/paired_holdout/protocol.json").read_text(encoding="utf-8"))
        changed = [name for name, digest in protocol["source_sha256"].items()
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
        self.assertEqual(changed, [])


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__)))
    names = ["task_manipulation_r6.py", "main_ub4_9_r6.py", "grasp_parking_recovery_r6.py", "manipulation_geometry_r6.py",
             "manipulation_guard_r6.py", "arm_tracking_r6.py", "release_pose_r6.py", Path(__file__).name]
    root = Path(__file__).resolve().parent
    payload = {"passed": result.wasSuccessful(), "tests_run": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "full_robot_simulation_executed": False,
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2); stream.write("\n")
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
