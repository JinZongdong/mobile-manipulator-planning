"""Correctness tests for P1-L lazy end-effector selection. No MuJoCo."""
from __future__ import annotations

import unittest

from p1l_lazy_ee import pick_lazy_end_effector


class LazyEndEffectorPickTests(unittest.TestCase):
    def test_skips_strictly_more_expensive_after_incumbent_passes(self):
        completes = [
            {"cost": 5.0, "name": "expensive"},
            {"cost": 1.0, "name": "cheap"},
            {"cost": 3.0, "name": "mid"},
        ]
        calls = []

        def apply_ee(state):
            calls.append(state["name"])
            return dict(state), None

        best, log = pick_lazy_end_effector(completes, apply_ee)
        self.assertEqual(best["name"], "cheap")
        self.assertEqual(calls, ["cheap"])
        self.assertEqual(log["applied"], 1)
        self.assertEqual(log["skipped_dominated"], 2)
        self.assertEqual(log["rejected"], 0)

    def test_equal_cost_still_evaluates_and_keeps_earlier_index(self):
        completes = [
            {"cost": 2.0, "name": "first"},
            {"cost": 2.0, "name": "second"},
        ]
        calls = []

        def apply_ee(state):
            calls.append(state["name"])
            return dict(state), None

        best, log = pick_lazy_end_effector(completes, apply_ee)
        self.assertEqual(best["name"], "first")
        self.assertEqual(calls, ["first", "second"])
        self.assertEqual(log["skipped_dominated"], 0)

    def test_cheaper_rejection_allows_next_and_then_prunes(self):
        completes = [
            {"cost": 1.0, "name": "cheap_fail"},
            {"cost": 2.0, "name": "ok"},
            {"cost": 4.0, "name": "dominated"},
        ]

        def apply_ee(state):
            if state["name"] == "cheap_fail":
                return None, "pick_end_effector_sweep_rejected"
            return dict(state), None

        best, log = pick_lazy_end_effector(completes, apply_ee)
        self.assertEqual(best["name"], "ok")
        self.assertEqual(log["rejected"], 1)
        self.assertEqual(log["skipped_dominated"], 1)
        self.assertIsNone(best.get("r6_manipulation_geometry"))

    def test_all_reject_returns_none(self):
        completes = [{"cost": 1.0, "name": "a"}, {"cost": 2.0, "name": "b"}]

        def apply_ee(state):
            return None, "delivery_end_effector_sweep_rejected"

        best, log = pick_lazy_end_effector(completes, apply_ee)
        self.assertIsNone(best)
        self.assertEqual(log["applied"], 2)
        self.assertEqual(log["rejected"], 2)

    def test_empty(self):
        best, log = pick_lazy_end_effector([], lambda state: (state, None))
        self.assertIsNone(best)
        self.assertEqual(log["applied"], 0)


if __name__ == "__main__":
    unittest.main()
