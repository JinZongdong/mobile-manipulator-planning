"""Exact table for the ORIGINAL geometric A-star clearance cost.

Only the known native callback may use the table. The original A-star loop,
heap ordering, per-node memo, literals and budgets remain untouched. This is
not a whole-task speedup result or a new physics/clearance acceptance gate.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import inspect
from types import CodeType, FunctionType

import numpy as np

import nav_ub4_9_r3 as native
import task_search_ub4_9_r2 as r2
import task_search_ub4_9_r3 as r3
import geometric_astar_memo_r6 as memo


CLEARANCE_TABLE_POLICY = {
    "version": "exact_native_3x3_5x5_boolean_OR_clearance_table_v1",
    "values": (0., .020, .080),
    "native_3x3_priority_over_5x5": True,
    "boundary_policy": "same_clipped_in_bounds_neighborhoods_as_native_slices",
    "accepted_callback": "exact_native_code_globals_and_self_closure_identity",
    "table_lifetime": "one_guarded_geometric_Astar_call_no_persistent_cache",
    "requires_explicit_leaf_session_and_original_geometry_query": True,
    "original_heap_tie_order_candidates_and_work_budgets_changed": False,
}
_NATIVE_CODE = next(value for value in native.R3GridMap._astar_clearance_cached.__code__.co_consts
    if isinstance(value, CodeType) and value.co_name == "clearance_cost")
_IMPLEMENTATION_SIGNATURE = None


def clearance_penalty_table(grid):
    """Return immutable float64 costs, exactly matching all native slices."""
    if (type(grid) is not np.ndarray or grid.dtype != np.bool_ or grid.ndim != 2
            or any(size <= 0 for size in grid.shape)):
        raise ValueError("Expected a nonempty original bool occupancy array")
    occupancy = grid.copy()
    nx, ny = occupancy.shape
    def neighborhood(radius):
        padded = np.pad(occupancy, radius, mode="constant", constant_values=False)
        result = np.zeros_like(occupancy)
        for di in range(2 * radius + 1):
            for dj in range(2 * radius + 1):
                result |= padded[di:di + nx, dj:dj + ny]
        return result
    near, outer = neighborhood(1), neighborhood(2)
    costs = np.zeros(occupancy.shape, dtype=np.float64)
    costs[outer] = .020
    costs[near] = .080
    costs.setflags(write=False)
    return costs


def _native_callback(compute, grid):
    return (type(compute) is FunctionType and compute.__code__ is _NATIVE_CODE
        and compute.__globals__ is vars(native) and _NATIVE_CODE.co_freevars == ("self",)
        and compute.__closure__ is not None and len(compute.__closure__) == 1
        and compute.__closure__[0].cell_contents is grid
        and compute.__defaults__ is None and compute.__kwdefaults__ is None)


class NativeClearancePenaltyTableMixin:
    def _geometry_signature(self):
        return r2.exact_key((super()._geometry_signature(), CLEARANCE_TABLE_POLICY,
            _IMPLEMENTATION_SIGNATURE))

    def _cache_clearance_cost(self, compute):
        original = super()._cache_clearance_cost
        scope = r3._ACTIVE_SCOPE.get()
        session = getattr(scope, "r6_geometric_session", None)
        if (not _native_callback(compute, self) or not isinstance(scope, r3.LeafCacheScope)
                or session is None or getattr(self, "_r3_geometry_depth", 0) <= 0
                or getattr(self, "_r3_free_cache", None) is None
                or type(self.grid) is not np.ndarray or self.grid.dtype != np.bool_
                or self.grid.shape != (self.nx, self.ny)):
            return original(compute)
        memo._guard(scope, session, "clearance_table.before_build")
        signature = self._geometry_signature()
        policy = r2.exact_key((CLEARANCE_TABLE_POLICY, _IMPLEMENTATION_SIGNATURE))
        if getattr(scope, "_r6_clearance_table_policy", policy) != policy:
            raise r2.SnapshotChanged("Native clearance table policy changed inside leaf scope")
        scope._r6_clearance_table_policy = policy
        table = clearance_penalty_table(self.grid)
        memo._guard(scope, session, "clearance_table.after_build")
        if self._geometry_signature() != signature:
            raise r2.SnapshotChanged("Occupancy changed while building native clearance costs")
        scope.metrics["native_clearance_tables_built"] += 1
        scope.metrics["native_clearance_table_cells_precomputed"] += int(table.size)
        def lookup(i, j):
            scope.metrics["native_clearance_table_node_lookups"] += 1
            return float(table[i, j])
        # Keep the original node-key cache and its exact hit/miss counts.
        # Only its known expensive native slice callback is replaced.
        return original(lookup)


class PrecomputedClearanceGeometricMemoMixin(memo.ExactGeometricAStarMemoMixin,
                                             NativeClearancePenaltyTableMixin):
    """Explicit known-method extension; original memo's allowlist is untouched.

    Unknown callbacks inside the approved hook still use the original cache;
    unknown hook/geometry overrides never qualify for geometric path memo.
    """
    def _r6_geometric_implementation_supported(self, inherited):
        if getattr(inherited, "__func__", None) is not memo._ORIGINAL_ASTAR:
            return False
        expected = {**memo._EXPECTED_METHODS,
            "_geometry_signature": NativeClearancePenaltyTableMixin._geometry_signature,
            "_cache_clearance_cost": NativeClearancePenaltyTableMixin._cache_clearance_cost}
        return all(getattr(getattr(self, name, None), "__func__", None) is method
            for name, method in expected.items())


_IMPLEMENTATION_SIGNATURE = tuple((name, hashlib.sha256(inspect.getsource(function).encode("utf-8")).hexdigest())
    for name, function in (("table", clearance_penalty_table), ("native_callback", _native_callback),
        ("geometry_signature", NativeClearancePenaltyTableMixin._geometry_signature),
        ("hook", NativeClearancePenaltyTableMixin._cache_clearance_cost),
        ("known_composition", PrecomputedClearanceGeometricMemoMixin._r6_geometric_implementation_supported)))
