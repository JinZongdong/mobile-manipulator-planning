"""Pure tests of an unbound prototype; no Env, MjModel, MjData or step."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import mujoco
from mechanics_v6 import MechanicsProfileV6
from nav_ub4_9_r5 import R5GridMap
import task_manipulation_r6 as assembled_task
import task_search_ub4_9_r2 as original
import main as frozen_main
import exact_zero_turn_r6 as candidate

R6TaskSession = getattr(assembled_task, "_R6SessionWithoutExactZeroTurn", assembled_task.R6TaskSession)


RECORDED_POSE_FIXTURE_SOURCE_SHA256 = "8dd7e20079a7ce2fc302de292894f56c9c576bf9d5cbbe88f76fcb3d437601d7"
RECORDED_POSES = (
    {"case": "observed_truth_1074831930",
     "actual_start_equals_goal_xy_m": [-.7148183333054897, -.7427261547797304],
     "actual_yaw_equals_goal_yaw_rad": 2.6372901084824547,
     "explicit_scene_positions_xy_m": {"red": [-.8410229148547229, .6639681160530929],
         "blue": [-.4249283952357906, -.46295436610149154],
         "yellow": [.8911181248629302, -.7693153971552684]}},
    {"case": "observed_truth_1137862121",
     "actual_start_equals_goal_xy_m": [1.277271254040603, -.057995544692308734],
     "actual_yaw_equals_goal_yaw_rad": 1.458924073480517,
     "explicit_scene_positions_xy_m": {"red": [.8609441979531336, -.017625223672129247],
         "blue": [-.4504913255978011, .4692863178105645],
         "yellow": [-.4501224059647691, .6587326358116142]}},
)


def profile():
    return MechanicsProfileV6(total_mass_kg=10., com_xyz_m=(0., 0., .15),
        wheel_xy_m=((.21, .18), (.21, -.18), (-.21, .18), (-.21, -.18)),
        stiffness_npm=(3000.,) * 4, unsprung_mass_kg=(.2,) * 4,
        suspension_range_m=((-0.015, .015),) * 4,
        friction_coefficient=.55, uncertainty_enabled=True)


class Env:
    def __init__(self, xy, yaw):
        self.xy, self.yaw = tuple(xy), float(yaw)
        self.data = SimpleNamespace(time=1., qpos=np.asarray([*xy, yaw]),
            qvel=np.zeros(3), ctrl=np.zeros(4))
        self.model = SimpleNamespace(body_mass=np.asarray([0., 10.]),
            opt=SimpleNamespace(gravity=np.asarray([0., 0., -9.81]), timestep=.002))
        self.robot_body_ids = [1]
        self.holding, self._carry = False, None
        self.loads = {wheel: 24.525 for wheel in ("fl", "fr", "rl", "rr")}
        self.counts = {wheel: 1 for wheel in self.loads}
        self.contact_reads = self.stop_calls = 0
    def chassis_pose(self): return np.asarray([*self.xy, 0.]), self.yaw
    def payload_mass(self): return 0.
    def tool_pos(self): return np.asarray([.22, 0., .24])
    def arm_base_world(self): return np.asarray([*self.xy, .1])
    def stop_wheels(self): self.stop_calls += 1
    def wheel_contact_state(self):
        self.contact_reads += 1
        return deepcopy(self.loads), deepcopy(self.counts), {}, {}


class OriginalHarness(R6TaskSession):
    def __init__(self, env):
        # Bypass only the private-FK constructor, which would need MjData.
        # cached, readiness, snapshot, model signatures, route query and final
        # turn are the inherited real implementations, not copied validators.
        self.env = env
        self.b = SimpleNamespace(TRANSPORT_PROFILES={},
            _path_end_yaw=frozen_main._path_end_yaw)
        self.record, self.trace = {}, []
        self.validation_context, self._validation_key = {}, ("pure_fixture",)
        self.cache = {"routes": {}}
        self.cache_stats, self.work = Counter(), Counter()
        self.policy = SimpleNamespace(total_route_queries=100)
        self.snapshot_signature = self.live_snapshot_signature()
        self.parent_turn_calls = 0
    def final_turn(self, *args, **kwargs):
        self.parent_turn_calls += 1
        return super().final_turn(*args, **kwargs)


class Session(candidate.ExactCurrentPoseNoRotationMixin, OriginalHarness):
    pass


class Contracts(unittest.TestCase):
    def setUp(self):
        self.fixture = RECORDED_POSES[0]
        self.env, self.session, self.grid = self.make(self.fixture)
    def make(self, data, p=None):
        env = Env(data["actual_start_equals_goal_xy_m"], data["actual_yaw_equals_goal_yaw_rad"])
        grid = R5GridMap(mechanics=profile() if p is None else p)
        grid.add_obstacles([(*xy, .05, color) for color, xy in data["explicit_scene_positions_xy_m"].items()])
        session = Session(env)
        path = session.plan(grid, env.xy, env.xy, env.yaw, "ustable", "execution.pick_route")
        self.assertEqual(len(path), 1)
        return env, session, grid
    def turn(self, session=None, grid=None, goal=None, path_yaw=None):
        session, grid = session or self.session, grid or self.grid
        return session.final_turn(grid,
            session.env.yaw if path_yaw is None else path_yaw,
            session.env.yaw if goal is None else goal,
            "ustable", "execution.pick_final_turn")
    def test_two_recorded_pose_real_model_positive(self):
        for fixture in RECORDED_POSES:
            env, session, grid = self.make(fixture)
            self.assertTrue(self.turn(session, grid))
            self.assertEqual(session.parent_turn_calls, 0)
            proof = session.trace[-1]["no_motion_certificate"]
            self.assertFalse(proof["pivot_primitive_evaluated"])
            self.assertFalse(proof["reference_primitive"]["pivot"])
            self.assertTrue(proof["reference_primitive"]["feasible"])
            self.assertTrue(proof["reference_is_nominal_forward_not_stationary_calibration"])
    def test_hit_rereads_contacts_and_static_then_keeps_original_deepcopy(self):
        static_reads = []
        original_static = MechanicsProfileV6.static_loads
        def counted(value, *args, **kwargs):
            static_reads.append(True)
            return original_static(value, *args, **kwargs)
        with patch.object(MechanicsProfileV6, "static_loads", counted):
            self.assertTrue(self.turn()); reads = self.env.contact_reads
            static_before = len(static_reads)
            self.session.trace[-1]["no_motion_certificate"]["current_measurement"]["wheel_load_N"]["fl"] = -999.
            self.assertTrue(self.turn())
            self.assertEqual(len(static_reads), static_before + 1)
        self.assertEqual(self.env.contact_reads, reads + 1)
        self.assertGreater(self.session.cache_stats["routes_hits"], 0)
        self.assertGreater(self.session.trace[-1]["no_motion_certificate"]["current_measurement"]["wheel_load_N"]["fl"], 0.)
    def test_current_force_change_is_new_key_and_low_load_refuses_old_hit(self):
        self.assertTrue(self.turn()); before = self.session.cache_stats["routes_misses"]
        self.env.loads["fl"] = 1.
        self.assertFalse(self.turn())
        self.assertEqual(self.session.cache_stats["routes_misses"], before + 1)
    def test_missing_wheel_contact_refuses_old_hit(self):
        self.assertTrue(self.turn()); self.env.counts["rr"] = 0
        self.assertFalse(self.turn())
    def test_bad_force_and_bad_contact_type_fail_closed(self):
        for bad in (float("nan"), float("inf"), -1.):
            self.env.loads["fl"] = bad
            self.assertFalse(self.turn())
        self.env.loads["fl"] = 24.525; self.env.counts["rr"] = True
        self.assertFalse(self.turn())
    def test_occupied_point_cannot_get_noop_pass(self):
        self.assertTrue(self.turn())
        # Bind an explicit denied free query without changing the map arrays.
        with patch.object(self.grid, "free", return_value=False):
            self.assertFalse(self.turn())
    def test_static_infeasible_or_below_original_limit_refuses(self):
        for feasible, minimum in ((False, .25), (True, .024999)):
            with patch.object(MechanicsProfileV6, "static_loads", return_value=SimpleNamespace(feasible=feasible, min_load_fraction=minimum)):
                self.assertFalse(self.turn())
    def test_current_static_change_cannot_reuse_old_pass(self):
        self.assertTrue(self.turn()); misses = self.session.cache_stats["routes_misses"]
        with patch.object(MechanicsProfileV6, "static_loads", return_value=SimpleNamespace(feasible=True, min_load_fraction=.024)):
            self.assertFalse(self.turn())
        self.assertEqual(self.session.cache_stats["routes_misses"], misses+1)
    def test_unsupported_original_nonpivot_reference_still_refuses(self):
        env, session, grid = self.make(self.fixture, replace(profile(), nominal_speed_mps=0., nominal_turn_rate_rps=0.))
        self.assertFalse(self.turn(session, grid))
        self.assertEqual(session.trace[-1]["no_motion_certificate"]["reference_primitive"]["uncertainty_margins"]["v6_supported"], 0.)
    def test_unsafe_original_nonpivot_reference_still_refuses(self):
        original_method = MechanicsProfileV6.assess_primitive
        def unsafe(value, *args, **kwargs): return replace(original_method(value, *args, **kwargs), feasible=False)
        with patch.object(MechanicsProfileV6, "assess_primitive", unsafe):
            self.assertFalse(self.turn())
    def test_positive_and_negative_cached_proofs_are_deepcopied(self):
        self.env.counts["rr"] = 0
        self.assertFalse(self.turn())
        self.session.trace[-1]["no_motion_certificate"]["passed"] = True
        self.assertFalse(self.turn())
    def test_nonzero_including_adjacent_float_always_calls_parent(self):
        for goal in (np.nextafter(self.env.yaw, np.inf), np.nextafter(self.env.yaw, -np.inf), self.env.yaw+.01, self.env.yaw+.7):
            before = self.session.parent_turn_calls
            expected_session = OriginalHarness(self.env)
            expected = expected_session.final_turn(self.grid, self.env.yaw, float(goal), "ustable", "execution.pick_final_turn")
            self.assertEqual(self.turn(goal=float(goal)), expected)
            self.assertEqual(self.session.parent_turn_calls, before + 1)
            self.assertEqual(self.session.trace[-1], expected_session.trace[-1])
    def test_nan_and_inf_never_enter_noop(self):
        with patch.object(OriginalHarness, "final_turn", return_value=False) as parent:
            for bad in (float("nan"), float("inf"), -float("inf")):
                self.assertFalse(self.turn(goal=bad))
            self.assertEqual(parent.call_count, 3)
    def test_higher_precision_heading_never_narrows_into_noop(self):
        raw = Fraction.from_float(self.env.yaw)
        different = raw + Fraction(1, 10**30)
        self.assertNotEqual(raw, different)
        self.assertEqual(float(raw), float(different))
        with patch.object(OriginalHarness, "final_turn", return_value=False) as parent:
            self.assertFalse(self.turn(goal=different, path_yaw=raw))
            self.assertFalse(self.turn(goal=np.longdouble(self.env.yaw), path_yaw=np.longdouble(self.env.yaw)))
            self.assertEqual(parent.call_count, 2)
    def test_fraction_xy_cannot_create_a_same_pose_witness_by_narrowing(self):
        raw = Fraction.from_float(self.env.xy[0]) + Fraction(1, 10**30)
        self.assertEqual(float(raw), self.env.xy[0])
        self.session.plan(self.grid, (raw, self.env.xy[1]), self.env.xy,
                          self.env.yaw, "ustable", "execution.pick_route")
        self.assertIsNone(self.session._no_rotation_plan_witness)
        self.assertFalse(self.turn())
        self.assertEqual(self.session.parent_turn_calls, 1)
    def test_higher_precision_wheel_force_is_rejected_not_narrowed(self):
        self.assertTrue(self.turn())
        self.env.loads["fl"] = Fraction(24525, 1000)
        self.assertFalse(self.turn())
    def test_missing_or_wrong_grid_witness_delegates(self):
        self.session._no_rotation_plan_witness = None
        self.assertFalse(self.turn()); self.assertEqual(self.session.parent_turn_calls, 1)
        _, other, grid = self.make(self.fixture)
        self.assertFalse(self.turn(other, self.grid)); self.assertEqual(other.parent_turn_calls, 1)
    def test_multisegment_and_different_pose_do_not_enter_noop(self):
        with patch.object(OriginalHarness, "plan", return_value=[self.env.xy, (self.env.xy[0]+.01, self.env.xy[1])]):
            self.session.plan(self.grid, self.env.xy, self.env.xy, self.env.yaw, "ustable", "execution.pick_route")
        self.assertFalse(self.turn()); self.assertEqual(self.session.parent_turn_calls, 1)
    def test_different_current_pose_delegates_instead_of_using_old_witness(self):
        self.env.xy = (self.env.xy[0]+1e-12, self.env.xy[1])
        with patch.object(OriginalHarness, "final_turn", return_value=False) as parent:
            self.assertFalse(self.turn()); self.assertEqual(parent.call_count, 1)
    def test_wrong_stage_and_raw_2pi_equivalent_keep_parent_behavior(self):
        with patch.object(OriginalHarness, "final_turn", return_value=False) as parent:
            self.assertFalse(self.session.final_turn(self.grid, self.env.yaw, self.env.yaw, "ustable", "execution.delivery_final_turn"))
            self.assertFalse(self.turn(goal=self.env.yaw+2*np.pi)); self.assertEqual(parent.call_count, 2)
    def test_holding_does_not_enter_narrow_branch(self):
        self.env.holding = True
        with patch.object(OriginalHarness, "final_turn", return_value=False) as parent:
            self.assertFalse(self.turn()); self.assertEqual(parent.call_count, 1)
    def test_original_numeric_state_and_payload_priority_remain(self):
        self.assertTrue(self.turn())
        self.env.payload_abort_request = {"reason": "new_payload_event"}
        with self.assertRaises(original.PlanningSafetyAbort): self.turn()
        self.env.payload_abort_request = None; self.env.data.qpos[0] = np.nan
        with self.assertRaises(original.PlanningSafetyAbort): self.turn()
    def test_pending_r6_recovery_and_arm_tracking_still_interrupt(self):
        for field in ("r6_replan_request", "r6_manipulation_abort_request", "arm_tracking_abort_request"):
            setattr(self.env, field, {"reason": "new_event"})
            with self.assertRaises(original.PlanningSafetyAbort): self.turn()
            setattr(self.env, field, None)
    def test_live_state_and_model_or_policy_drift_reject(self):
        self.assertTrue(self.turn()); self.env.data.qvel[0] = 1e-6
        with self.assertRaises(original.SnapshotChanged): self.turn()
        self.env.data.qvel[0] = 0.
        with patch.dict(candidate.NO_ROTATION_POLICY, {"version": "changed"}):
            with self.assertRaises(original.SnapshotChanged): self.turn()
        self.env.model.body_mass[1] += 1e-6
        with self.assertRaises(original.SnapshotChanged): self.turn()
    def test_measurement_cannot_mutate_live_state_unnoticed(self):
        original_read = self.env.wheel_contact_state
        def changed():
            value = original_read(); self.env.data.ctrl[0] += 1e-6; return value
        with patch.object(self.env, "wheel_contact_state", changed):
            with self.assertRaises(original.SnapshotChanged): self.turn()
    def test_policy_is_in_original_model_signature_and_query_cache_key(self):
        self.assertTrue(self.turn())
        keys = repr(list(self.session.cache["routes"]))
        self.assertIn(candidate.NO_ROTATION_POLICY["version"], keys)
        self.assertIn(candidate.NO_ROTATION_POLICY["version"], repr(self.session.model_signature()))
    def test_trace_has_no_process_specific_identity_and_no_fake_pivot_prediction(self):
        self.assertTrue(self.turn()); row = self.session.trace[-1]
        self.assertNotIn("assessment", row)
        encoded = json.dumps(row, allow_nan=False, sort_keys=True)
        self.assertNotIn("grid_object", encoded); self.assertNotIn("object at", encoded)
        self.assertNotIn("id(", encoded)
    def test_new_session_does_not_reuse_old_certificate_cache(self):
        self.assertTrue(self.turn()); _, other, grid = self.make(self.fixture)
        self.assertTrue(self.turn(other, grid)); self.assertEqual(other.cache_stats["routes_hits"], 0)
    def test_downstream_parent_action_rejection_not_turned_into_success(self):
        self.session.args = SimpleNamespace(planner="ustable")
        self.session.cache["routes"].clear()
        action = {"color": "blue", "pick_spot": list(self.env.xy),
            "drop_spot": [-.3, .7], "drop_xy": [-.45, .47],
            "transport": {"front_m": .22, "payload_z_m": .18, "speed_scale": .85}}
        positions = self.fixture["explicit_scene_positions_xy_m"]
        with patch.object(self.session, "map", return_value=self.grid), \
             patch.object(self.env, "mechanics_profile", create=True, return_value=self.grid.mechanics), \
             patch.object(self.session, "robust", return_value=True), \
             patch.object(self.grid, "plan", side_effect=[[self.env.xy], None]):
            checked, reason = original._TaskSession._validate(self.session, positions,
                (-.45, .55), self.env.xy, self.env.yaw, action,
                {"pick": self.env.yaw, "delivery": .1})
        self.assertIsNone(checked)
        self.assertEqual(reason, "delivery_route_rejected_by_execution_planner")
        self.assertTrue(any(row.get("action") == "no_additional_rotation" for row in self.session.trace))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sources = [Path(candidate.__file__), Path(__file__), ROOT/"task_manipulation_r6.py",
        ROOT/"task_search_ub4_9_r2.py", ROOT/"mechanics.py", ROOT/"mechanics_v6.py",
        ROOT/"nav_v6.py", ROOT/"nav_ub4_9_r5.py"]
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    before = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    # Any accidental robot/model construction is an error. No physics helpers
    # are patched into acceptance; the real pure mechanics stays untouched.
    with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model construction")):
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    after = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    payload = {"role": "unbound_exact_no_rotation_pure_prototype_not_task_qualification",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "source_before": before, "source_after": after, "source_unchanged": before == after,
        "physics_steps": 0, "robot_environment_created": False,
        "validator_installs_or_rebinds_core": False,
        "candidate_public_session_has_exact_mixin": issubclass(
            assembled_task.R6TaskSession, candidate.ExactCurrentPoseNoRotationMixin),
        "candidate_task_module_path": str(Path(assembled_task.__file__).resolve()),
        "test_parent_anchor_name": R6TaskSession.__name__,
        "entry_binding_scope": "Assembly is external to this pure validator; its harness uses the explicit original parent anchor. No full task is executed.",
        "recorded_pose_fixture_source_sha256": RECORDED_POSE_FIXTURE_SOURCE_SHA256,
        "original_fixed16_failures_reclassified": False}
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream: stream.write(encoded)
    print(json.dumps({"passed": payload["passed"], "tests": payload["tests"], "output": str(args.output)}))
    return 0 if payload["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
