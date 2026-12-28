"""P1-v3 isolated search-cache candidate over frozen U-B4.9-R6.

Copied from P1-v2 and edited independently. This module does not edit R6
sources, U-B4.4 thresholds, work budgets, or existing p1 files.
Caches live in one choose_target LeafCacheScope, use exact keys without
rounding, deep-copy hits, and fail closed if the live snapshot or calibrated
artifact changes. Hits are telemetry only; they never consume extra work and
never skip a new-state revalidation.

Thin-layer addition: memoize TaskSession.map_key() per GridMap instance so
repeated plan/parking cache lookups do not re-tobytes() an unchanged occupancy
grid. The memo stores the same exact_key bytes the parent would compute and
is cleared if add_obstacles, clear_dynamic, or set_mechanics runs.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import wraps
import time

import numpy as np

import clearance_penalty_precompute_r6 as clearance_r6
import mechanics
import main_v2
import task_search_ub4_9_r2 as r2
import task_search_ub4_9_r3 as r3
from task_manipulation_r6 import R6TaskSearchEngine, R6TaskSession


P1V3_CACHE_POLICY = {
    "version": "p1v3_session_exact_leaf_cache_plus_map_key_memo_v1",
    "scope": "one_choose_target_P1v3LeafCacheScope",
    "kinds": ("envelope", "static_loads", "robust", "clearance_table"),
    "rounded_mechanics_signature_used": False,
    "stale_observation_reuse": False,
    "map_key_memo": (
        "per_GridMap_instance; exact occupancy/dynamic/mechanics key computed once; "
        "invalidated on add_obstacles, clear_dynamic, set_mechanics; "
        "does not skip assert_snapshot or ensure_control_ready"
    ),
    "work_budget_or_candidate_order_changed": False,
    "safety_thresholds_changed": False,
    "cache_hit_counts_as_logical_work": False,
    "immutable_model_and_artifact_rechecked_at_choose_return": True,
    "equivalent_candidate": (
        "robust eligibility is independent of ranking reference_yaw; "
        "identical occupancy reuses the native clearance table; "
        "original score expression, sort order, A* loop and work budgets are unchanged"
    ),
}

_INSTALLED = False


class P1v3LeafCacheScope(r3.LeafCacheScope):
    def __init__(self):
        super().__init__()
        self._p1v3_artifact_live = None
        for kind in P1V3_CACHE_POLICY["kinds"]:
            self.cache.setdefault(kind, {})

    def revalidate_immutable_identity(self):
        self._p1v3_artifact_live = None
        self.assert_immutable()


def _p1v3_ready(scope):
    return (scope is not None and all(
        kind in getattr(scope, "cache", {}) for kind in P1V3_CACHE_POLICY["kinds"]))


def install_p1v3_caches():
    """Wrappers are inert unless the active scope is a P1v3LeafCacheScope."""
    global _INSTALLED
    if _INSTALLED:
        return P1V3_CACHE_POLICY
    r3.install_leaf_caches()

    raw_static = mechanics.MechanicsProfile.static_loads
    if not getattr(raw_static, "_ub4_p1v3_cached", False):
        @wraps(raw_static)
        def static_loads(self, com_xy_m=None):
            scope = r3._ACTIVE_SCOPE.get()
            if not _p1v3_ready(scope):
                return raw_static(self, com_xy_m)
            xy = self.com_xyz_m[:2] if com_xy_m is None else com_xy_m
            key = r2.exact_key({
                "total_mass_kg": self.total_mass_kg,
                "query_com_xy_m": np.asarray(xy, dtype=float),
                "com_xyz_m": np.asarray(self.com_xyz_m, dtype=float),
                "wheel_xy_m": np.asarray(self.wheel_xy_m, dtype=float),
                "stiffness_npm": self.stiffness_npm,
                "unsprung_mass_kg": self.unsprung_mass_kg,
                "preload_n": 0.0,
                "ground_height_m": 0.0,
                "gravity_mps2": self.gravity_mps2,
                "negative_tolerance_n": 1e-7,
                "terrain_slope_xy_rad": np.asarray(self.terrain_slope_xy_rad, dtype=float),
                "artifact": scope.artifact_signature,
                "constants": scope.constants_signature,
            })
            return scope.memo("static_loads", key, lambda: raw_static(self, com_xy_m))
        static_loads._ub4_p1v3_cached = True
        mechanics.MechanicsProfile.static_loads = static_loads

    raw_envelope = r3._CompiledEnvelope.assess
    if not getattr(raw_envelope, "_ub4_p1v3_cached", False):
        @wraps(raw_envelope)
        def assess(self, features):
            scope = r3._ACTIVE_SCOPE.get()
            if not _p1v3_ready(scope):
                return raw_envelope(self, features)
            key = r2.exact_key({
                "names": self.names,
                "features": features,
                "artifact": scope.artifact_signature,
                "constants": scope.constants_signature,
            })
            return scope.memo("envelope", key, lambda: raw_envelope(self, features))
        assess._ub4_p1v3_cached = True
        r3._CompiledEnvelope.assess = assess

    raw_robust = main_v2._parking_pose_robust
    if not getattr(raw_robust, "_ub4_p1v3_cached", False):
        @wraps(raw_robust)
        def robust(env, spot, target_xy, nominal_yaw, *, carried):
            scope = r3._ACTIVE_SCOPE.get()
            if not _p1v3_ready(scope):
                return raw_robust(env, spot, target_xy, nominal_yaw, carried=carried)
            frozen = main_v2.frozen_main
            key = r2.exact_key({
                "spot": np.asarray(spot, dtype=float),
                "target": np.asarray(target_xy, dtype=float),
                "yaw": float(nominal_yaw),
                "carried": bool(carried),
                "chassis_z": float(env.chassis_pose()[0][2]),
                "arm_offset": frozen.ARM_OFFSET,
                "arm_limits": frozen.ARM_LIMITS,
                "lift_z": frozen.LIFT_Z,
                "block_top": frozen.BLOCK_TOP,
                "block_half": frozen.BLOCK_HALF,
                "grasp_clearance": frozen.GRASP_CLEARANCE,
                "place_disc_top": frozen.PLACE_DISC_TOP,
                "place_release_clearance": frozen.PLACE_RELEASE_CLEARANCE,
                "artifact": scope.artifact_signature,
                "constants": scope.constants_signature,
            })
            return scope.memo("robust", key,
                              lambda: raw_robust(env, spot, target_xy, nominal_yaw, carried=carried))
        robust._ub4_p1v3_cached = True
        main_v2._parking_pose_robust = robust

    raw_artifact = r3._artifact_signature
    if not getattr(raw_artifact, "_ub4_p1v3_cached", False):
        @wraps(raw_artifact)
        def artifact_signature():
            scope = r3._ACTIVE_SCOPE.get()
            if not _p1v3_ready(scope):
                return raw_artifact()
            cached = getattr(scope, "_p1v3_artifact_live", None)
            if cached is None:
                cached = raw_artifact()
                scope._p1v3_artifact_live = cached
            return cached
        artifact_signature._ub4_p1v3_cached = True
        r3._artifact_signature = artifact_signature

    raw_table = clearance_r6.clearance_penalty_table
    if not getattr(raw_table, "_ub4_p1v3_cached", False):
        @wraps(raw_table)
        def clearance_table(grid):
            scope = r3._ACTIVE_SCOPE.get()
            if not _p1v3_ready(scope):
                return raw_table(grid)
            key = r2.exact_key({
                "occupancy": np.asarray(grid),
                "policy": clearance_r6.CLEARANCE_TABLE_POLICY,
                "artifact": scope.artifact_signature,
                "constants": scope.constants_signature,
            })
            return scope.memo("clearance_table", key, lambda: raw_table(grid))
        clearance_table._ub4_p1v3_cached = True
        clearance_r6.clearance_penalty_table = clearance_table

    _INSTALLED = True
    return P1V3_CACHE_POLICY


class P1v3TaskSession(R6TaskSession):
    def __init__(self, *args, **kwargs):
        self._p1v3_model_signature = None
        self.p1v3_profile = {}
        super().__init__(*args, **kwargs)

    def model_signature(self):
        if self._p1v3_model_signature is None:
            self._p1v3_model_signature = super().model_signature()
        return self._p1v3_model_signature

    def revalidate_live_snapshot(self, stage):
        self._p1v3_model_signature = None
        self.assert_snapshot(stage)

    def _p1v3_guard_grid_map_key(self, grid):
        """Invalidate the memo if a GridMap mutator runs. A* only reads occupancy."""
        if getattr(grid, "_p1v3_map_key_guarded", False):
            return
        for name in ("add_obstacles", "clear_dynamic", "set_mechanics"):
            raw = getattr(grid, name, None)
            if raw is None:
                continue
            def _wrapped(*args, _raw=raw, _grid=grid, **kwargs):
                if hasattr(_grid, "_p1v3_map_key_memo"):
                    delattr(_grid, "_p1v3_map_key_memo")
                return _raw(*args, **kwargs)
            _wrapped._p1v3_wrapped_mutator = name
            setattr(grid, name, _wrapped)
        grid._p1v3_map_key_guarded = True

    def map_key(self, grid):
        self._p1v3_guard_grid_map_key(grid)
        memo = getattr(grid, "_p1v3_map_key_memo", None)
        if memo is not None:
            return memo
        key = super().map_key(grid)
        grid._p1v3_map_key_memo = key
        return key

    def _p1v3_time(self, name, started):
        row = self.p1v3_profile.setdefault(name, {"seconds": 0.0, "calls": 0})
        row["seconds"] += time.perf_counter() - started
        row["calls"] += 1

    def parking(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return super().parking(*args, **kwargs)
        finally:
            self._p1v3_time("parking", started)

    def plan(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return super().plan(*args, **kwargs)
        finally:
            self._p1v3_time("plan", started)

    def rank_yaws(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return super().rank_yaws(*args, **kwargs)
        finally:
            self._p1v3_time("rank_yaws", started)

    def robust(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return super().robust(*args, **kwargs)
        finally:
            self._p1v3_time("robust", started)

    def end_effector_assessment(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return super().end_effector_assessment(*args, **kwargs)
        finally:
            self._p1v3_time("end_effector", started)


class P1v3TaskSearchEngine(R6TaskSearchEngine):
    def choose_target(self, env, per, args, done, failed):
        session = P1v3TaskSession(self, env, per, args, done, failed)
        scope = P1v3LeafCacheScope()
        scope.r6_geometric_session = session
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            session.ensure_control_ready("choose_entry")
            target, info = (session.choose() if args.task_planner == "full" else
                            self._legacy_choose(env, per, args, done, failed))
            session.ensure_control_ready("choose_return")
            session.revalidate_live_snapshot("choose_return")
            scope.revalidate_immutable_identity()
        except r2.WorkBudgetExhausted:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_work_budget_exhausted"
        except r2.SnapshotChanged:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_snapshot_changed_reobserve_required"
        except r2.PlanningSafetyAbort as exc:
            target, info = None, session.info
            session.record["terminal_category"] = exc.category
            session.record["planning_safety_abort_reason"] = exc.reason
        finally:
            r3._ACTIVE_SCOPE.reset(token)
            session.record["planning_wall_s"] = float(time.perf_counter() - session.started)
            session.record["work"] = dict(session.work)
            session.record["cache"] = dict(session.cache_stats)
            session.record["r6_end_effector_cache"] = session.end_effector_cache_metrics()
            session.record["r6_lattice_phase"] = [
                {"map_index": index, **grid.phase_lattice_summary()}
                for index, grid in enumerate(session.r3_maps)
                if getattr(grid, "r6_phase_events", None)]
            session.record["r3_performance"] = {"leaf": dict(scope.metrics),
                "geometry": session.geometry_metrics(),
                "leaf_cache_scope": "one_choose_target; exact_inputs; deep_copy",
                "array_preparation": "same_calibrated_model_and_numpy_operations",
                "parent_work_budgets_and_mechanics_thresholds_changed": False}
            session.record["p1v3_exact_cache"] = {
                "policy": deepcopy(P1V3_CACHE_POLICY),
                "leaf": {kind: {
                    "entries": len(scope.cache.get(kind, {})),
                    "hits": int(scope.metrics.get(kind + "_hits", 0)),
                    "misses": int(scope.metrics.get(kind + "_misses", 0)),
                    "capacity_bypass": int(scope.metrics.get(kind + "_capacity_bypass", 0)),
                } for kind in (*r3.LeafCacheScope().cache, *P1V3_CACHE_POLICY["kinds"])},
                "profile": deepcopy(session.p1v3_profile),
                "r3_leaf": dict(scope.metrics),
            }
        info = info or {}
        selected = info.get("_selected_plan")
        if target is None:
            info.pop("_selected_plan", None)
            selected = None
        session.record["selected_color"] = target
        session.record["selected_action"] = deepcopy(selected)
        session.record["budget_exit_paths"] = r2.budget_paths(session.record)
        if target is None:
            self.parent7._terminal_task_events.append({"event": "task_planner_returned_no_action",
                "category": session.record.get("terminal_category", "no_verified_executable_action"),
                "r2_session_index": len(self.history),
                "budget_exit_paths": session.record["budget_exit_paths"],
                "done": sorted(done), "failed": sorted(failed), "remaining": session.remaining,
                "full_search": deepcopy(info.get("_full_search", {})),
                "geometric_search": deepcopy(info.get("_geometric_search", {})),
                "expanded_recovery": deepcopy(info.get("_expanded_task_recovery", {})),
                "adaptive_drop_recovery": deepcopy(info.get("_adaptive_drop_slot_recovery", {})),
            })
        info["_r2_search_session"] = {
            "index": len(self.history), "selected_color": target,
            "budget_basis": "logical work", "work": dict(session.work),
            "cache": dict(session.cache_stats),
            "p1v3_exact_cache": deepcopy(session.record.get("p1v3_exact_cache")),
        }
        self.history.append(deepcopy(session.record))
        print(f"[task-p1v3] selected={target} work={dict(session.work)} "
              f"wall={session.record['planning_wall_s']:.2f}s "
              f"p1={dict(scope.metrics)}")
        return target, info


def configure_p1v3_search(frozen_main, main_v2_module, taskfix, parent7, *,
                        recovery, parent_selector, r2_entry, r3_entry):
    install_p1v3_caches()
    engine = P1v3TaskSearchEngine(frozen_main, main_v2_module, taskfix, parent7,
                                policy=parent_selector.policy)
    choose = recovery.wrap_choose_target(engine.choose_target)
    frozen_main.choose_target = choose
    r2_entry.selector = r3_entry.selector = engine
    return engine, choose
