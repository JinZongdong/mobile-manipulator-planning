"""Pure differential tests of scoped geometric A-star memo; no Env/FK/step."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

import geometric_astar_memo_r6 as memo
from nav_ub4_9_r5 import R5GridMap
import task_search_ub4_9_r2 as original
import task_search_ub4_9_r3 as r3
import validate_exact_zero_turn_r6 as fixture
import validate_recovery_noop_integration_r6 as recovery_fixture
from nav_phase_lattice_r6 import PhaseLatticeGridMap


ROOT = Path(__file__).resolve().parent


class Grid(memo.ExactGeometricAStarMemoMixin, R5GridMap):
    pass


class Contracts(unittest.TestCase):
    def setUp(self):
        self.env = fixture.Env((-1., -1.), 0.)
        self.session = fixture.OriginalHarness(self.env)
        self.scope = r3.LeafCacheScope()
        self.scope.r6_geometric_session = self.session
        self.token = r3._ACTIVE_SCOPE.set(self.scope)
        self.addCleanup(r3._ACTIVE_SCOPE.reset, self.token)
        self.start, self.goal = (-1., -1.), (-.84, -1.)

    def grid(self, profile=None):
        return Grid(mechanics=fixture.profile() if profile is None else profile)

    def test_original_path_matches_and_cross_profile_hit_does_not_recompute_clearance_costs(self):
        first = self.grid(); second = self.grid(replace(fixture.profile(), friction_coefficient=.01))
        expected = R5GridMap(mechanics=fixture.profile()).astar(self.start, self.goal)
        self.assertTrue(expected)
        self.assertEqual(first.astar(self.start, self.goal), expected)
        self.assertGreater(first.r3_geometry_metrics["clearance_misses"], 0)
        second.last_plan_info = {"native_profile_metadata": "leave unchanged"}
        self.assertEqual(second.astar(self.start, self.goal), expected)
        self.assertEqual(second.r3_geometry_metrics["clearance_misses"], 0)
        self.assertEqual(second.last_plan_info, {"native_profile_metadata": "leave unchanged"})
        self.assertEqual(self.scope.metrics["geometric_astar_reference_hits"], 1)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_misses"], 1)

    def test_positive_return_is_copied_on_both_boundaries(self):
        grid = self.grid(); result = grid.astar(self.start, self.goal)
        expected = deepcopy(result); result.append((99., 99.))
        self.assertEqual(grid.astar(self.start, self.goal), expected)

    def test_negative_geometry_result_is_memoized_but_not_a_mechanics_rejection(self):
        first = self.grid(); first.grid[first.nx // 2, :] = True
        start, goal = (-1., -1.), (1., -1.)
        self.assertIsNone(first.astar(start, goal))
        second = self.grid(); second.grid[:] = first.grid
        second.last_plan_info = {"accepted": "not touched by reference cache"}
        self.assertIsNone(second.astar(start, goal))
        self.assertEqual(self.scope.metrics["geometric_astar_reference_hits"], 1)
        self.assertEqual(second.last_plan_info, {"accepted": "not touched by reference cache"})

    def test_actual_coordinate_one_ulp_difference_is_a_different_key(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        near = (float(np.nextafter(self.start[0], np.inf)), self.start[1])
        grid.astar(near, self.goal)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_misses"], 2)

    def test_obstacle_grid_or_dynamic_radius_changes_cannot_reuse_previous_path(self):
        self.grid().astar(self.start, self.goal)
        grid = self.grid(); grid.grid[0, 0] = True
        grid.astar(self.start, self.goal)
        third = self.grid(); third.dynamic_obstacles.append((1., 1., .09))
        third.astar(self.start, self.goal)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_misses"], 3)

    def test_absent_leaf_or_session_binding_is_original_behavior(self):
        grid = self.grid(); self.scope.r6_geometric_session = None
        first = grid.astar(self.start, self.goal)
        self.assertNotIn(memo.CACHE_KIND, self.scope.cache)
        token = r3._ACTIVE_SCOPE.set(None)
        try: second = grid.astar(self.start, self.goal)
        finally: r3._ACTIVE_SCOPE.reset(token)
        self.assertEqual(first, second)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_misses"], 0)

    def test_different_leaf_scope_never_reuses_previous_result(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        other = r3.LeafCacheScope(); other.r6_geometric_session = self.session
        token = r3._ACTIVE_SCOPE.set(other)
        try: grid.astar(self.start, self.goal)
        finally: r3._ACTIVE_SCOPE.reset(token)
        self.assertEqual(other.metrics["geometric_astar_reference_misses"], 1)
        self.assertEqual(other.metrics["geometric_astar_reference_hits"], 0)

    def test_rebound_session_is_not_permission_to_use_previous_scope(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        self.scope.r6_geometric_session = fixture.OriginalHarness(self.env)
        with self.assertRaises(original.SnapshotChanged): grid.astar(self.start, self.goal)

    def test_new_numerical_or_payload_abort_is_checked_before_a_hit(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        self.env.payload_abort_request = {"reason": "new"}
        with self.assertRaises(original.PlanningSafetyAbort) as caught: grid.astar(self.start, self.goal)
        self.assertEqual(caught.exception.category, "payload_loss_abort")
        self.env.payload_abort_request = None; self.env.data.qpos[0] = np.nan
        with self.assertRaises(original.PlanningSafetyAbort) as caught: grid.astar(self.start, self.goal)
        self.assertEqual(caught.exception.category, "numerical_state_abort")
        self.assertEqual(self.scope.metrics["geometric_astar_reference_hits"], 0)

    def test_live_robot_or_model_change_does_not_reuse_hit(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        self.env.data.qvel[0] = 1e-6
        with self.assertRaises(original.SnapshotChanged): grid.astar(self.start, self.goal)
        self.env.data.qvel[0] = 0.; self.env.model.body_mass[1] += .001
        with self.assertRaises(original.SnapshotChanged): grid.astar(self.start, self.goal)

    def test_policy_change_inside_scope_fails_closed(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        with patch.dict(memo.GEOMETRIC_ASTAR_MEMO_POLICY, {"version": "changed"}):
            with self.assertRaises(original.SnapshotChanged): grid.astar(self.start, self.goal)

    def test_blocked_endpoint_and_refined_escape_scope_are_never_memoized(self):
        grid = self.grid(); grid.grid[grid.to_idx(*self.goal)] = True
        expected = R5GridMap(mechanics=fixture.profile()); expected.grid[:] = grid.grid
        self.assertEqual(grid.astar(self.start, self.goal), expected.astar(self.start, self.goal))
        self.assertNotIn(memo.CACHE_KIND, self.scope.cache)
        other = self.grid(); other._r5_refinement_depth = 1
        other.astar(self.start, self.goal)
        self.assertNotIn(memo.CACHE_KIND, self.scope.cache)

    def test_unknown_overridden_geometric_algorithm_bypasses_memo(self):
        class Custom(Grid):
            def _astar_clearance_cached(self, start, goal): return [start, goal, (9., 9.)]
        grid = Custom(mechanics=fixture.profile())
        self.assertEqual(grid.astar(self.start, self.goal), [self.start, self.goal, (9., 9.)])
        self.assertNotIn(memo.CACHE_KIND, self.scope.cache)

    def test_coarse_alias_even_with_fine_free_actual_endpoint_is_not_cached(self):
        grid = self.grid(); start = (-.98, -1.)
        coarse = (grid.xmin + round((start[0] - grid.xmin) / .04) * .04,
            grid.ymin + round((start[1] - grid.ymin) / .04) * .04)
        self.assertNotEqual(grid.to_idx(*start), grid.to_idx(*coarse))
        grid.grid[grid.to_idx(*coarse)] = True
        self.assertTrue(grid.free(*start))
        expected = R5GridMap(mechanics=fixture.profile()); expected.grid[:] = grid.grid
        self.assertEqual(grid.astar(start, self.goal), expected.astar(start, self.goal))
        self.assertNotIn(memo.CACHE_KIND, self.scope.cache)

    def test_phase_grid_composition_preserves_original_geometric_implementation(self):
        class Combined(memo.ExactGeometricAStarMemoMixin, PhaseLatticeGridMap): pass
        first = Combined(mechanics=fixture.profile())
        second = Combined(mechanics=replace(fixture.profile(), nominal_speed_mps=.12))
        expected = first.astar(self.start, self.goal)
        self.assertEqual(second.astar(self.start, self.goal), expected)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_hits"], 1)
        self.assertFalse(first.r6_phase_events)
        self.assertFalse(second.r6_phase_events)

    def test_actual_authorized_recovery_session_keeps_same_pending_before_geometry_hit(self):
        contract = recovery_fixture.RecoveryNoOpContracts()
        contract.setUp()
        self.scope.r6_geometric_session = contract.session
        grid = self.grid(); point = contract.env.xy
        expected = grid.astar(point, point)
        self.assertTrue(expected)
        self.assertEqual(grid.astar(point, point), expected)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_hits"], 1)
        self.assertIs(contract.env.r6_replan_request, contract.request)
        contract.request["reason"] = "new_event"
        with self.assertRaises(original.PlanningSafetyAbort): grid.astar(point, point)
        self.assertIs(contract.env.r6_replan_request, contract.request)

    def test_capacity_bypass_uses_original_result_without_raising_original_cap(self):
        self.scope.cache[memo.CACHE_KIND] = {("fixture", n): None for n in range(16384)}
        grid = self.grid(); result = grid.astar(self.start, self.goal)
        self.assertTrue(result)
        self.assertEqual(len(self.scope.cache[memo.CACHE_KIND]), 16384)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_capacity_bypass"], 1)

    def test_memo_result_cannot_bypass_original_uncertainty_mechanics_gates(self):
        safe = self.grid(); safe.astar(self.start, self.goal)
        unsafe = self.grid(replace(fixture.profile(), friction_coefficient=.01))
        path = unsafe.plan(self.start, self.goal, 0., planner="ustable")
        self.assertIsNone(path)
        self.assertGreater(self.scope.metrics["geometric_astar_reference_hits"], 0)
        self.assertGreater(unsafe.last_plan_info.get("mechanics_rejections", 0), 0)

    def test_guards_run_before_and_after_an_existing_hit(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        stages = []
        native = self.session.assert_snapshot
        def checked(stage):
            stages.append(stage)
            return native(stage)
        with patch.object(self.session, "assert_snapshot", side_effect=checked):
            grid.astar(self.start, self.goal)
        self.assertEqual(stages, ["geometric_astar_memo.before", "geometric_astar_memo.before_return"])
        self.assertEqual(grid._r3_geometry_depth, 0)
        self.assertIsNone(grid._r3_free_cache)

    def test_geometry_change_at_hit_return_boundary_fails_closed(self):
        grid = self.grid(); grid.astar(self.start, self.goal)
        native = self.session.assert_snapshot
        def changed(stage):
            if stage == "geometric_astar_memo.before_return": grid.grid[0, 0] = True
            return native(stage)
        with patch.object(self.session, "assert_snapshot", side_effect=changed):
            with self.assertRaises(original.SnapshotChanged): grid.astar(self.start, self.goal)
        self.assertEqual(grid._r3_geometry_depth, 0)

    def test_model_change_during_original_compute_prevents_cache_entry(self):
        grid = self.grid(); native = self.session.assert_snapshot
        def changed(stage):
            if stage == "geometric_astar_memo.after_compute": self.env.model.body_mass[1] += .001
            return native(stage)
        with patch.object(self.session, "assert_snapshot", side_effect=changed):
            with self.assertRaises(original.SnapshotChanged): grid.astar(self.start, self.goal)
        self.assertFalse(self.scope.cache[memo.CACHE_KIND])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(); out = (ROOT / args.output).resolve()
    if ROOT not in out.parents or out.exists(): raise ValueError("Use a fresh candidate proof")
    names = (Path(__file__).name, "geometric_astar_memo_r6.py", "nav.py", "nav_ub4_9_r3.py",
        "nav_ub4_9_r5.py", "nav_phase_lattice_r6.py", "task_search_ub4_9_r2.py", "task_search_ub4_9_r3.py",
        "task_manipulation_r6.py", "validate_recovery_noop_integration_r6.py")
    hashes = lambda: {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    before = hashes()
    with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model construction")), \
         patch.object(mujoco, "MjData", side_effect=AssertionError("No private FK")), \
         patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")):
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    after = hashes()
    proof = {"role": "candidate_exact_geometric_Astar_reference_leaf_memo_pure_differential",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "errors": len(result.errors), "failures": len(result.failures), "source_before": before,
        "source_after": after, "source_unchanged": before == after,
        "original_geometric_Astar_and_original_U_B4_4_rejection_used": True,
        "actual_recorded_robot_profile_reconstructed": False, "physics_steps": 0,
        "Env_or_MjData_instances": 0, "speedup_measured": False,
        "cached_result_is_only_geometry_not_mechanics_or_controller_acceptance": True}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.write("\n")
    print(json.dumps({"passed": proof["passed"], "tests": result.testsRun, "source_sha256": after}))
    return 0 if proof["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
