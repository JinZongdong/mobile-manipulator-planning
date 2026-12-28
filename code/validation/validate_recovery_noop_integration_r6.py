"""Candidate-only recovery/no-extra-turn MRO contracts; no Env/FK/physics.

Only the private geometry-object constructor is replaced. Recovery
authorization, readiness, snapshots, parent caches, planning and the exact
no-extra-turn branch are the actual candidate implementations.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

import task_manipulation_r6 as task
import recovery_task_session_r6 as recovery
import exact_zero_turn_r6 as noop
import validate_exact_zero_turn_r6 as fixture


ROOT = Path(__file__).resolve().parent


class RecoveryNoOpContracts(unittest.TestCase):
    def setUp(self):
        row = fixture.RECORDED_POSES[0]
        self.env = fixture.Env(row["actual_start_equals_goal_xy_m"], row["actual_yaw_equals_goal_yaw_rad"])
        # Add the explicit measured jaw state required by the REAL recovery
        # authorizer. No free-object pose or dynamics data is constructed.
        self.env.data.qpos = np.r_[self.env.data.qpos, 0., 0.]
        self.env.gripper_qpos_idx, self.env.ctrl_grip = [3, 4], 0
        self.env.execution_safety_controller = SimpleNamespace(
            _r6_provisional_context=None, _r6_provisional_retreat_pending=None)
        self.env.r6_manipulation_abort_request = self.env.arm_tracking_abort_request = None
        self.env.r6_navigation_blocked = False
        self.env.r6_failed_probe_reset_scope = None
        self.request = {"target_color": "red", "interrupted_operation": "pick",
            "retraction_verified": True, "time_s": 1., "reason": "unsafe_manipulation_segment",
            "interrupted_request": {"provisional_unregistered_payload": False}}
        self.env.r6_replan_request = self.request
        self.grid = fixture.R5GridMap(mechanics=fixture.profile())
        self.positions = deepcopy(row["explicit_scene_positions_xy_m"])
        self.grid.add_obstacles([(*xy, .05, color) for color, xy in self.positions.items()])
        self.engine = SimpleNamespace(
            base=SimpleNamespace(TRANSPORT_PROFILES={}, _path_end_yaw=fixture.frozen_main._path_end_yaw),
            v2=SimpleNamespace(), taskfix=SimpleNamespace(), parent7=SimpleNamespace(),
            policy=task.r2.TaskSearchPolicy(), history=[])
        self.args = SimpleNamespace(planner="ustable")
        self.session = self.make_session()
        self.action = {"color": "red", "pick_spot": list(self.env.xy),
            "drop_spot": [-.3, .7], "drop_xy": [-.45, .47],
            "transport": {"front_m": .22, "payload_z_m": .18, "speed_scale": .85}}

    def make_session(self, authorization=None, ordinary=False):
        # Preserve the complete constructor/MRO. The omitted object would
        # allocate private FK MjData; no test here claims geometry accuracy.
        with patch.object(task, "_PlanningGeometry", return_value=SimpleNamespace(r6_fk_calls=0)):
            if ordinary:
                return task.R6TaskSession(self.engine, self.env, None, self.args, set(), set())
            return recovery.VerifiedEmptyPickRecoverySession(self.engine, self.env, None,
                self.args, set(), set(), recovery_authorization=
                    self.request if authorization is None else authorization)

    def witness(self, session=None):
        session = session or self.session
        path = session.plan(self.grid, self.env.xy, self.env.xy, self.env.yaw,
            "ustable", "execution.pick_route")
        self.assertEqual(path, [self.env.xy])
        return session

    def turn(self, session=None):
        return (session or self.session).final_turn(self.grid, self.env.yaw,
            self.env.yaw, "ustable", "execution.pick_final_turn")

    def prime(self):
        self.witness(); self.assertTrue(self.turn())
        self.assertTrue(self.turn())
        self.assertGreater(self.session.cache_stats["routes_hits"], 0)

    def test_production_recovery_MRO_and_methods_are_real_candidate_components(self):
        self.assertIsInstance(self.session, task.R6TaskSession)
        self.assertIsInstance(self.session, noop.ExactCurrentPoseNoRotationMixin)
        self.assertIs(type(self.session), recovery.VerifiedEmptyPickRecoverySession)
        self.assertIs(type(self.session).ensure_control_ready,
            recovery.VerifiedEmptyPickRecoverySession.ensure_control_ready)
        self.assertIs(type(self.session).cached, task.r2._TaskSession.cached)

    def test_same_pending_can_use_real_noop_cache_without_driving_or_clearing_request(self):
        before, controls = deepcopy(self.request), self.env.data.ctrl.copy()
        self.prime()
        proof = self.session.trace[-1]["no_motion_certificate"]
        self.assertTrue(proof["passed"])
        self.assertFalse(proof["pivot_primitive_evaluated"])
        self.assertFalse(proof["reference_primitive"]["pivot"])
        self.assertIs(self.env.r6_replan_request, self.request)
        self.assertEqual(self.request, before)
        self.assertIsNone(self.env._carry); self.assertFalse(self.env.holding)
        self.assertEqual(self.env.data.time, 1.)
        np.testing.assert_array_equal(self.env.data.ctrl, controls)

    def test_ordinary_candidate_session_still_rejects_identical_pending_before_route(self):
        ordinary = self.make_session(ordinary=True)
        with self.assertRaises(task.r2.PlanningSafetyAbort) as caught:
            self.witness(ordinary)
        self.assertEqual(caught.exception.category, "manipulation_recovery_required")
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_equal_copy_cannot_construct_authorized_session(self):
        with self.assertRaises(task.r2.PlanningSafetyAbort):
            self.make_session(deepcopy(self.request))
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_cached_noop_refuses_replaced_equal_request_before_hit(self):
        self.prime(); hits = self.session.cache_stats["routes_hits"]
        self.env.r6_replan_request = deepcopy(self.request)
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.turn()
        self.assertEqual(self.session.cache_stats["routes_hits"], hits)
        self.assertIsNot(self.env.r6_replan_request, self.request)

    def test_cached_noop_refuses_same_request_changed_contents_before_hit(self):
        self.prime(); hits = self.session.cache_stats["routes_hits"]
        self.request["reason"] = "a_new_event"
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.turn()
        self.assertEqual(self.session.cache_stats["routes_hits"], hits)
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_cached_noop_preserves_numeric_priority_over_changed_authorization(self):
        self.prime(); hits = self.session.cache_stats["routes_hits"]
        self.env.data.qpos[0] = np.nan
        self.request["retraction_verified"] = False
        with self.assertRaises(task.r2.PlanningSafetyAbort) as caught: self.turn()
        self.assertEqual(caught.exception.category, "numerical_state_abort")
        self.assertEqual(self.session.cache_stats["routes_hits"], hits)
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_cached_noop_does_not_waive_new_payload_abort(self):
        self.prime()
        self.env.payload_abort_request = {"reason": "new_payload_event"}
        with self.assertRaises(task.r2.PlanningSafetyAbort) as caught: self.turn()
        self.assertEqual(caught.exception.category, "payload_loss_abort")
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_cached_noop_rechecks_live_wheel_support_in_authorized_scope(self):
        self.prime(); reads = self.env.contact_reads
        self.env.counts["rr"] = 0
        self.assertFalse(self.turn())
        self.assertEqual(self.env.contact_reads, reads + 1)
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_real_parent_delivery_rejection_survives_authorized_pick_noop(self):
        # Establish the original planner's accepted route_mechanics metadata;
        # returning a list alone is deliberately insufficient for the no-op.
        self.witness()
        self.session.cache["routes"].clear()
        self.env.mechanics_profile = lambda **kwargs: self.grid.mechanics
        with patch.object(self.session, "map", return_value=self.grid), \
             patch.object(self.session, "robust", return_value=True), \
             patch.object(self.grid, "plan", side_effect=[[self.env.xy], None]), \
             patch.object(task, "evaluate_manipulation") as ee:
            checked, reason = self.session.validate(self.positions, (-.45, .55),
                self.env.xy, self.env.yaw, self.action,
                {"pick": self.env.yaw, "delivery": .1})
        self.assertIsNone(checked)
        self.assertEqual(reason, "delivery_route_rejected_by_execution_planner")
        self.assertTrue(any(row.get("action") == "no_additional_rotation" for row in self.session.trace))
        ee.assert_not_called()
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_full_EE_rejection_not_overridden_by_previous_authorized_noop_pass(self):
        self.prime()
        checked = {**deepcopy(self.action), "execution_route_check": {"passed": True,
            "pick_goal_yaw_rad": self.env.yaw, "delivery_goal_yaw_rad": .1}}
        with patch.object(task.r3.R3TaskSession, "_validate", return_value=(checked, None)), \
             patch.object(task, "evaluate_manipulation", side_effect=[
                {"passed": True, "sample_count": 17}, {"passed": False, "reason": "neighbor hand collision"}]) as ee:
            result, reason = self.session.validate(self.positions, (-.45, .55),
                self.env.xy, self.env.yaw, self.action, {"pick": self.env.yaw, "delivery": .1})
        self.assertIsNone(result); self.assertEqual(reason, "delivery_end_effector_sweep_rejected")
        self.assertEqual([row.kwargs["stage"] for row in ee.call_args_list], ["pick", "place"])
        self.assertIs(self.env.r6_replan_request, self.request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if ROOT not in output.parents or output.exists(): raise ValueError("Use a fresh candidate output")
    names = (Path(__file__).name, "task_manipulation_r6.py", "recovery_task_session_r6.py",
        "exact_zero_turn_r6.py", "validate_exact_zero_turn_r6.py", "task_search_ub4_9_r2.py",
        "task_search_ub4_9_r3.py", "mechanics_v6.py", "nav_ub4_9_r5.py")
    digest = lambda: {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    before = digest()
    with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model construction")), \
         patch.object(mujoco, "MjData", side_effect=AssertionError("No planning FK allocation")), \
         patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")):
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(RecoveryNoOpContracts))
    after = digest()
    payload = {"role": "candidate_recovery_authorization_and_exact_noop_actual_MRO_pure_integration",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "errors": len(result.errors), "failures": len(result.failures),
        "source_before": before, "source_after": after, "source_unchanged": before == after,
        "actual_recovery_constructor_ensure_snapshot_cache_and_noop_used": True,
        "private_geometry_constructor_stubbed": True, "EE_numerical_computation_stubbed": True,
        "original_parent_delivery_rejection_exercised": True,
        "environment_instances": 0, "model_or_data_instances": 0, "physics_steps": 0,
        "routes_executed": 0, "pending_acknowledgements": 0,
        "scope": "isolated_candidate_contracts_not_physical_or_new_environment_qualification"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.write("\n")
    print(json.dumps({"passed": payload["passed"], "tests": result.testsRun, "source_sha256": after}))
    return 0 if payload["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
