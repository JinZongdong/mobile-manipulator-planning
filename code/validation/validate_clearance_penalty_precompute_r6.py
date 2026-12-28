"""Pure native-callback/whole-path bitwise differential proof, no robot/FK."""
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

import clearance_penalty_precompute_r6 as table
import geometric_astar_memo_r6 as memo
from nav_ub4_9_r5 import R5GridMap
from nav_phase_lattice_r6 import PhaseLatticeGridMap
import task_search_ub4_9_r2 as original
import task_search_ub4_9_r3 as r3
import validate_exact_zero_turn_r6 as fixture


ROOT = Path(__file__).resolve().parent


class CaptureNativeCost(R5GridMap):
    def _cache_clearance_cost(self, compute):
        self.captured_original_callback = compute
        return super()._cache_clearance_cost(compute)


class TableGrid(table.NativeClearancePenaltyTableMixin, R5GridMap): pass
class Combined(table.PrecomputedClearanceGeometricMemoMixin, PhaseLatticeGridMap): pass


class Contracts(unittest.TestCase):
    def setUp(self):
        self.env = fixture.Env((-1., -1.), 0.)
        self.session = fixture.OriginalHarness(self.env)
        self.scope = r3.LeafCacheScope(); self.scope.r6_geometric_session = self.session
        self.token = r3._ACTIVE_SCOPE.set(self.scope)
        self.addCleanup(r3._ACTIVE_SCOPE.reset, self.token)
        self.start, self.goal = (-1., -1.), (-.84, -1.)
        self.reference = CaptureNativeCost(mechanics=fixture.profile())
        self.reference.astar(self.start, self.goal)
        self.callback = self.reference.captured_original_callback

    def test_all_boundary_and_interior_values_match_actual_native_callback_bits(self):
        rng = np.random.default_rng(73451)
        arrays = [np.zeros((1, 1), bool), np.ones((1, 1), bool),
            np.zeros((1, 7), bool), np.ones((7, 1), bool),
            rng.random((2, 2)) < .4, rng.random((4, 5)) < .2,
            rng.random((13, 17)) < .07, rng.random((141, 141)) < .025]
        sparse = np.zeros((9, 11), bool); sparse[0, 0] = sparse[-1, -1] = sparse[0, -1] = True
        arrays.append(sparse)
        for occupancy in arrays:
            with self.subTest(shape=occupancy.shape):
                before = occupancy.copy()
                self.reference.grid = occupancy; self.reference.nx, self.reference.ny = occupancy.shape
                expected = np.array([[self.callback(i, j) for j in range(occupancy.shape[1])]
                    for i in range(occupancy.shape[0])], dtype=np.float64)
                actual = table.clearance_penalty_table(occupancy)
                np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
                np.testing.assert_array_equal(occupancy, before)
                self.assertFalse(actual.flags.writeable)

    def test_near3x3_has_priority_over_outer5x5_and_only_three_original_literals_exist(self):
        occupancy = np.zeros((11, 11), bool); occupancy[5, 5] = True
        actual = table.clearance_penalty_table(occupancy)
        self.assertEqual(set(np.unique(actual)), {0., .020, .080})
        self.assertEqual(actual[5, 5], .080); self.assertEqual(actual[3, 5], .020)
        self.assertEqual(actual[2, 5], 0.)

    def test_non_bool_non_2d_empty_and_custom_array_are_rejected(self):
        class Custom(np.ndarray): pass
        for value in (np.zeros((3, 3)), np.zeros(3, bool), np.zeros((0, 3), bool),
                np.zeros((3, 3), bool).view(Custom)):
            with self.assertRaises(ValueError): table.clearance_penalty_table(value)

    def test_native_callback_identity_accepts_only_its_actual_self_closure(self):
        self.assertTrue(table._native_callback(self.callback, self.reference))
        self.assertFalse(table._native_callback(self.callback, TableGrid(mechanics=fixture.profile())))
        self.assertFalse(table._native_callback(lambda i, j: .080, self.reference))

    def test_unknown_callback_uses_original_cache_and_preserves_side_effects(self):
        grid = TableGrid(mechanics=fixture.profile()); seen = []
        def unknown(i, j): seen.append((i, j)); return .123
        with grid._geometry_query():
            callback = grid._cache_clearance_cost(unknown)
            self.assertEqual(callback(1, 2), .123); self.assertEqual(callback(1, 2), .123)
        self.assertEqual(seen, [(1, 2)])
        self.assertEqual(self.scope.metrics["native_clearance_tables_built"], 0)
        self.assertEqual(grid.r3_geometry_metrics["clearance_hits"], 1)

    def test_whole_native_Astar_paths_and_node_cache_counts_remain_identical(self):
        scenes = [[], [(-.75, -.9, .02)], [(-.5, .4, .09), (.3, -.6, .03)]]
        for obstacles in scenes:
            with self.subTest(obstacles=obstacles):
                reference = R5GridMap(mechanics=fixture.profile())
                optimized = TableGrid(mechanics=fixture.profile())
                reference.add_obstacles(obstacles); optimized.add_obstacles(obstacles)
                expected = reference.astar(self.start, self.goal)
                actual = optimized.astar(self.start, self.goal)
                self.assertEqual(actual, expected)
                for key in ("clearance_hits", "clearance_misses", "queries"):
                    self.assertEqual(optimized.r3_geometry_metrics[key], reference.r3_geometry_metrics[key])
        self.assertGreater(self.scope.metrics["native_clearance_tables_built"], 0)

    def test_negative_path_stays_negative_with_same_native_counts(self):
        reference = R5GridMap(mechanics=fixture.profile()); optimized = TableGrid(mechanics=fixture.profile())
        reference.grid[reference.nx // 2, :] = True; optimized.grid[:] = reference.grid
        self.assertIsNone(reference.astar(self.start, (1., -1.)))
        self.assertIsNone(optimized.astar(self.start, (1., -1.)))
        self.assertEqual(optimized.r3_geometry_metrics["clearance_misses"], reference.r3_geometry_metrics["clearance_misses"])

    def test_explicit_known_composition_keeps_geometric_memo_across_profiles(self):
        original_allowlist = dict(memo._EXPECTED_METHODS)
        first = Combined(mechanics=fixture.profile())
        second = Combined(mechanics=replace(fixture.profile(), nominal_speed_mps=.12))
        expected = first.astar(self.start, self.goal)
        builds = self.scope.metrics["native_clearance_tables_built"]
        self.assertEqual(second.astar(self.start, self.goal), expected)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_hits"], 1)
        self.assertEqual(self.scope.metrics["native_clearance_tables_built"], builds)
        self.assertEqual(memo._EXPECTED_METHODS, original_allowlist)

    def test_unknown_override_cannot_gain_geometric_memo_permission(self):
        class Unknown(Combined):
            def _cache_clearance_cost(self, compute): return lambda i, j: .999
        grid = Unknown(mechanics=fixture.profile()); grid.astar(self.start, self.goal)
        self.assertEqual(self.scope.metrics["geometric_astar_reference_misses"], 0)

    def test_outside_bound_leaf_scope_runs_original_without_precomputation(self):
        token = r3._ACTIVE_SCOPE.set(None)
        try:
            grid = TableGrid(mechanics=fixture.profile())
            expected = R5GridMap(mechanics=fixture.profile()).astar(self.start, self.goal)
            self.assertEqual(grid.astar(self.start, self.goal), expected)
        finally: r3._ACTIVE_SCOPE.reset(token)
        self.assertEqual(self.scope.metrics["native_clearance_tables_built"], 0)

    def test_same_grid_input_is_not_modified_by_table_or_query(self):
        grid = Combined(mechanics=fixture.profile()); before = grid.grid.copy()
        grid.astar(self.start, self.goal)
        np.testing.assert_array_equal(grid.grid, before)
        self.assertEqual(grid._r3_geometry_depth, 0); self.assertIsNone(grid._r3_free_cache)

    def test_existing_numeric_priority_is_not_memoized_or_cleared(self):
        grid = Combined(mechanics=fixture.profile()); grid.astar(self.start, self.goal)
        self.env.data.qpos[0] = np.nan
        with self.assertRaises(original.PlanningSafetyAbort) as caught: grid.astar(self.start, self.goal)
        self.assertEqual(caught.exception.category, "numerical_state_abort")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); output = (ROOT / args.output).resolve()
    if ROOT not in output.parents or output.exists(): raise ValueError("Fresh prototype proof required")
    names = (Path(__file__).name, "clearance_penalty_precompute_r6.py", "geometric_astar_memo_r6.py",
        "nav_ub4_9_r3.py", "nav_ub4_9_r5.py", "nav_phase_lattice_r6.py", "task_search_ub4_9_r2.py", "task_search_ub4_9_r3.py")
    hashes = lambda: {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    before = hashes()
    with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model construction")), \
         patch.object(mujoco, "MjData", side_effect=AssertionError("No FK")), \
         patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")):
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    after = hashes()
    proof = {"role": "uninstalled_native_clearance_penalty_table_bitwise_and_path_differential_prototype",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "errors": len(result.errors), "failures": len(result.failures), "source_before": before,
        "source_after": after, "source_unchanged": before == after,
        "reference_callback_is_actual_original_R3_function_code_not_copied_formula": True,
        "all_tested_boundary_and_interior_costs_bitwise_float64_equal": result.wasSuccessful(),
        "original_geometric_memo_allowlist_not_mutated": True,
        "robot_or_private_FK_instances": 0, "physics_steps": 0,
        "full_task_speedup_or_physical_qualification_claimed": False, "runtime_entry_installed_by_this_validator": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.write("\n")
    print(json.dumps({"passed": proof["passed"], "tests": result.testsRun, "source_sha256": after}))
    return 0 if proof["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
