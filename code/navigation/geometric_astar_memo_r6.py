"""Opt-in exact, one-LeafCacheScope memo for PURE geometric A-star only.

The original uncertainty search still runs every primitive, speed and full
route gate. This module never installs a class, extends a logical budget,
changes occupancy or caches a mechanics acceptance result.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import inspect
import math

import numpy as np

import nav
from nav_ub4_9_r3 import R3GridMap
import task_search_ub4_9_r2 as r2
import task_search_ub4_9_r3 as r3


CACHE_KIND = "r6_pure_geometric_astar_reference"
GEOMETRIC_ASTAR_MEMO_POLICY = {
    "version": "one_leaf_exact_free_endpoint_geometric_astar_reference_v1",
    "scope": "explicit_r6_geometric_session_in_current_LeafCacheScope",
    "capacity": 16384,
    "actual_and_quantized_start_and_goal_must_be_free": True,
    "quantized_domains": "original_20mm_grid_and_original_40mm_U_B4_lattice",
    "alias_or_escape_results_cached": False,
    "mechanics_profile_in_geometric_key": False,
    "final_uncertainty_or_mechanics_acceptance_cached": False,
    "original_candidate_order_and_logical_work_budgets_changed": False,
    "positive_and_negative_results_deep_copied": True,
}
_EXPECTED_METHODS = {
    "_geometry_signature": R3GridMap._geometry_signature,
    "_geometry_query": R3GridMap._geometry_query,
    "_astar_clearance_cached": R3GridMap._astar_clearance_cached,
    "_cache_clearance_cost": R3GridMap._cache_clearance_cost,
    "free": R3GridMap.free,
    "to_idx": nav.GridMap.to_idx,
    "to_xy": nav.GridMap.to_xy,
}
_ORIGINAL_ASTAR = R3GridMap.astar
_ALGORITHM_SOURCE_SIGNATURE = tuple((name, hashlib.sha256(
    inspect.getsource(method).encode("utf-8")).hexdigest())
    for name, method in sorted({**_EXPECTED_METHODS, "astar": _ORIGINAL_ASTAR}.items()))


def _point(value):
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError("Two native binary64 coordinates required")
    if any(type(item) not in (float, np.float64) or not math.isfinite(item) for item in value):
        raise ValueError("No coordinate narrowing or rounding is permitted")
    return tuple(value)


def _guard(scope, session, stage):
    # Keep the original numeric/state/payload priority, followed by exact
    # recovery authorization and snapshot checks. None is memoized.
    session.ensure_control_ready(stage)
    session.assert_snapshot(stage)
    scope.assert_immutable()


class ExactGeometricAStarMemoMixin:
    """Mix before the original R5/phase grid; absent explicit binding is inert.

    The owning candidate sets ``scope.r6_geometric_session = session`` when
    creating its normal or authorized-recovery LeafCacheScope. The existing
    per-session full model/robot snapshot remains authoritative on every hit.
    """

    def _r6_geometric_implementation_supported(self, inherited):
        return (getattr(inherited, "__func__", None) is _ORIGINAL_ASTAR and all(
            getattr(getattr(self, name, None), "__func__", None) is expected
            for name, expected in _EXPECTED_METHODS.items()))

    def _r6_geometric_endpoint_scope(self, start, goal):
        if (getattr(self, "_r5_refinement_depth", 0)
                or getattr(self, "_r5_execution_bridge", None) is not None
                or getattr(self, "_r5_refined_geometry_result", None) is not None):
            return False
        points = (_point(start), _point(goal))
        for point in points:
            if not (self.xmin <= point[0] <= self.xmax and self.ymin <= point[1] <= self.ymax):
                return False
            quantized = self.to_xy(*self.to_idx(*point))
            coarse = (self.xmin + round((point[0] - self.xmin) / .04) * .04,
                self.ymin + round((point[1] - self.ymin) / .04) * .04)
            if not self.free(*point) or not self.free(*quantized) or not self.free(*coarse):
                return False
        return True

    def astar(self, start_xy, goal_xy):
        inherited = super().astar
        scope = r3._ACTIVE_SCOPE.get()
        session = getattr(scope, "r6_geometric_session", None)
        if (not isinstance(scope, r3.LeafCacheScope) or session is None
                or not self._r6_geometric_implementation_supported(inherited)):
            return inherited(start_xy, goal_xy)
        _guard(scope, session, "geometric_astar_memo.before")
        # Scope/session binding uses private identity only. No id/repr of an
        # object enters reproducible keys or reports.
        previous = getattr(scope, "_r6_geometric_owner", session)
        if previous is not session:
            raise r2.SnapshotChanged("Geometric leaf scope was rebound to another session")
        scope._r6_geometric_owner = session
        scope_policy = r2.exact_key((GEOMETRIC_ASTAR_MEMO_POLICY,
            _ALGORITHM_SOURCE_SIGNATURE, r3._MAX_CACHE_ENTRIES))
        if getattr(scope, "_r6_geometric_policy_signature", scope_policy) != scope_policy:
            raise r2.SnapshotChanged("Pure geometric memo policy changed inside its leaf scope")
        scope._r6_geometric_policy_signature = scope_policy
        # The original R3 context still surrounds both cache reads and misses.
        # super.astar nests its original context on a miss; no guard is removed.
        with self._geometry_query():
            before = r2.exact_key((self._geometry_signature(), GEOMETRIC_ASTAR_MEMO_POLICY,
                _ALGORITHM_SOURCE_SIGNATURE))
            try:
                eligible = self._r6_geometric_endpoint_scope(start_xy, goal_xy)
            except (TypeError, ValueError, IndexError, OverflowError):
                eligible = False
            if not eligible:
                scope.metrics["geometric_astar_reference_ineligible_bypass"] += 1
                result = inherited(start_xy, goal_xy)
            else:
                key = r2.exact_key({"geometry_and_algorithm": before,
                    "actual_start": np.asarray(start_xy, dtype=np.float64),
                    "actual_goal": np.asarray(goal_xy, dtype=np.float64),
                    "scope_artifact": scope.artifact_signature,
                    "scope_constants": scope.constants_signature,
                    "session_snapshot": session.snapshot_signature})
                store = scope.cache.setdefault(CACHE_KIND, {})
                if key in store:
                    scope.metrics["geometric_astar_reference_hits"] += 1
                    result = deepcopy(store[key])
                else:
                    scope.metrics["geometric_astar_reference_misses"] += 1
                    result = inherited(start_xy, goal_xy)
                    _guard(scope, session, "geometric_astar_memo.after_compute")
                    after = r2.exact_key((self._geometry_signature(), GEOMETRIC_ASTAR_MEMO_POLICY,
                        _ALGORITHM_SOURCE_SIGNATURE))
                    if after != before or not self._r6_geometric_implementation_supported(inherited):
                        raise r2.SnapshotChanged("Pure geometric A-star inputs changed during computation")
                    if len(store) < min(r3._MAX_CACHE_ENTRIES, GEOMETRIC_ASTAR_MEMO_POLICY["capacity"]):
                        store[key] = deepcopy(result)
                    else:
                        scope.metrics["geometric_astar_reference_capacity_bypass"] += 1
                    result = deepcopy(result)
            _guard(scope, session, "geometric_astar_memo.before_return")
            after = r2.exact_key((self._geometry_signature(), GEOMETRIC_ASTAR_MEMO_POLICY,
                _ALGORITHM_SOURCE_SIGNATURE))
            if (scope.r6_geometric_session is not session or after != before
                    or not self._r6_geometric_implementation_supported(inherited)):
                raise r2.SnapshotChanged("Pure geometric cache return no longer matches its authorized snapshot")
            return result
