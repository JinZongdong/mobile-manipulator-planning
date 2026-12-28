"""Equivalence tests for P1 exact leaf caches. No frozen source is edited."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

import clearance_penalty_precompute_r6 as clearance_r6
import mechanics
import task_search_ub4_9_r2 as r2
import task_search_ub4_9_r3 as r3
from p1_exact_cache import (P1LeafCacheScope, _p1_ready, install_p1_caches)


def _profile(**kwargs):
    fields = dict(
        total_mass_kg=11.29,
        com_xyz_m=(0.01, 0.0, 0.12),
        wheel_xy_m=((-0.13, 0.16), (0.13, 0.16), (-0.13, -0.16), (0.13, -0.16)),
        stiffness_npm=(4000.0, 4000.0, 4000.0, 4000.0),
        unsprung_mass_kg=(0.4, 0.4, 0.4, 0.4),
        suspension_range_m=((-0.02, 0.02),) * 4,
    )
    fields.update(kwargs)
    return mechanics.MechanicsProfile(**fields)


class P1ExactCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        install_p1_caches()

    def test_p1_scope_accepts_new_kinds_and_r6_scope_stays_inert(self):
        p1 = P1LeafCacheScope()
        r6 = r3.LeafCacheScope()
        self.assertTrue(_p1_ready(p1))
        self.assertFalse(_p1_ready(r6))

    def test_envelope_hit_equals_original_and_skips_recompute(self):
        scope = P1LeafCacheScope()
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            model = next(iter(scope.compiled.values()))
            features = {name: 0.0 for name in model.names}
            first = model.assess(features)
            second = model.assess(features)
            self.assertEqual(first, second)
            self.assertGreaterEqual(scope.metrics["envelope_hits"], 1)
            self.assertGreaterEqual(scope.metrics["envelope_misses"], 1)
            self.assertEqual(deepcopy(first), second)
        finally:
            r3._ACTIVE_SCOPE.reset(token)

    def test_static_loads_does_not_use_rounded_signature(self):
        profile = _profile()
        scope = P1LeafCacheScope()
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            a = profile.static_loads()
            b = profile.static_loads()
            self.assertEqual(a.feasible, b.feasible)
            self.assertEqual(a.wheel_load_n, b.wheel_load_n)
            self.assertGreaterEqual(scope.metrics["static_loads_hits"], 1)
            nearby = _profile(total_mass_kg=11.290004)
            nearby.static_loads()
            self.assertGreaterEqual(scope.metrics["static_loads_misses"], 2)
        finally:
            r3._ACTIVE_SCOPE.reset(token)

    def test_r6_scope_does_not_record_p1_hits(self):
        profile = _profile()
        scope = r3.LeafCacheScope()
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            profile.static_loads()
            profile.static_loads()
            self.assertEqual(scope.metrics.get("static_loads_hits", 0), 0)
        finally:
            r3._ACTIVE_SCOPE.reset(token)

    def test_artifact_signature_is_reused_then_rechecked(self):
        scope = P1LeafCacheScope()
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            first = r3._artifact_signature()
            second = r3._artifact_signature()
            self.assertEqual(first, second)
            self.assertEqual(first, scope._p1_artifact_live)
            scope.revalidate_immutable_identity()
            self.assertEqual(r3._artifact_signature(), first)
        finally:
            r3._ACTIVE_SCOPE.reset(token)

    def test_clearance_table_hit_matches_original_occupancy(self):
        occupancy = np.zeros((9, 9), dtype=bool)
        occupancy[4, 4] = True
        original = clearance_r6.clearance_penalty_table.__wrapped__(occupancy) \
            if hasattr(clearance_r6.clearance_penalty_table, "__wrapped__") else None
        scope = P1LeafCacheScope()
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            first = clearance_r6.clearance_penalty_table(occupancy)
            second = clearance_r6.clearance_penalty_table(occupancy)
            np.testing.assert_array_equal(first, second)
            self.assertGreaterEqual(scope.metrics["clearance_table_hits"], 1)
            self.assertGreaterEqual(scope.metrics["clearance_table_misses"], 1)
            changed = occupancy.copy()
            changed[0, 0] = True
            clearance_r6.clearance_penalty_table(changed)
            self.assertGreaterEqual(scope.metrics["clearance_table_misses"], 2)
        finally:
            r3._ACTIVE_SCOPE.reset(token)
        if original is not None:
            np.testing.assert_array_equal(first, original)

    def test_second_session_scope_does_not_reuse_first_session_entries(self):
        occupancy = np.zeros((9, 9), dtype=bool)
        occupancy[4, 4] = True
        first = P1LeafCacheScope()
        token = r3._ACTIVE_SCOPE.set(first)
        try:
            clearance_r6.clearance_penalty_table(occupancy)
            clearance_r6.clearance_penalty_table(occupancy)
            self.assertGreaterEqual(first.metrics["clearance_table_hits"], 1)
        finally:
            r3._ACTIVE_SCOPE.reset(token)
        second = P1LeafCacheScope()
        token = r3._ACTIVE_SCOPE.set(second)
        try:
            clearance_r6.clearance_penalty_table(occupancy)
            self.assertEqual(second.metrics.get("clearance_table_hits", 0), 0)
            self.assertGreaterEqual(second.metrics["clearance_table_misses"], 1)
        finally:
            r3._ACTIVE_SCOPE.reset(token)

    def test_tampered_artifact_signature_fail_closes(self):
        scope = P1LeafCacheScope()
        scope.artifact_signature = ("tampered",)
        with self.assertRaises(r2.SnapshotChanged):
            scope.assert_immutable()


if __name__ == "__main__":
    unittest.main()
