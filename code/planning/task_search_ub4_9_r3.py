"""R3 exact leaf caches over the unchanged finite R2 search policy.

The calibrated envelope, its kNN ordering, safety margins and equations are
unchanged. Immutable numeric arrays are prepared once per choose operation;
pure IK / primitive results are copied on cache entry and return. Caches never
survive a task-choice call or authorize a stale changed world snapshot.
"""
from __future__ import annotations

from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict
from functools import wraps
import hashlib
import json
import time

import numpy as np

import control
import mechanics
import mechanics_v6
import task_search_ub4_9_r2 as r2


_ACTIVE_SCOPE = ContextVar("ub4_r3_planning_leaf_cache", default=None)
_MAX_CACHE_ENTRIES = 16384


def _artifact_signature():
    return hashlib.sha256(json.dumps(mechanics_v6.MODEL_ARTIFACT,
        sort_keys=True, ensure_ascii=True, allow_nan=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _runtime_constants_signature():
    return r2.exact_key((control.L1, control.L2, control.TOOL_OFFSET,
        control.ARM_LIMITS, mechanics_v6.MODEL_SHA256,
        mechanics_v6.MIN_EXECUTABLE_ACHIEVED_TURN_RPS,
        mechanics_v6.SPEED_SCALES))


class _CompiledEnvelope:
    """Same NumPy operations as V6, with only invariant conversion hoisted."""
    def __init__(self, model):
        self.names = tuple(model["feature_names"])
        self.low = np.asarray(model["feature_min"], dtype=float)
        self.high = np.asarray(model["feature_max"], dtype=float)
        self.tolerance = np.maximum(1e-9, .05 * np.maximum(self.high-self.low, 1e-9))
        self.center = np.asarray(model["center"], dtype=float)
        self.scale = np.asarray(model["scale"], dtype=float)
        train = np.asarray(model["training_features"], dtype=float)
        self.normalized = (train-self.center) / self.scale
        self.safe = np.asarray(model["training_safe"], dtype=bool)
        self.load = np.asarray(model["training_load_fraction"], dtype=float)
        self.slip = np.asarray(model["training_slip_mps"], dtype=float)
        self.k = int(model["k"])
        self.radius = float(model["support_radius"])
        self.safe_fraction = float(model.get("neighbor_safe_fraction", 1.0))
        self.tail = float(model.get("envelope_tail_fraction", 0.))
        self.load_padding = float(model["load_padding_fraction"])
        self.slip_padding = float(model["slip_padding_mps"])
        for value in self.__dict__.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    def assess(self, features):
        raw = np.asarray([features[name] for name in self.names], dtype=float)
        in_box = bool(np.all(raw >= self.low-self.tolerance) and
                      np.all(raw <= self.high+self.tolerance))
        query = (raw-self.center) / self.scale
        distances = np.sqrt(np.mean((self.normalized-query)**2, axis=1))
        indices = np.argsort(distances)[:self.k]
        kth = float(distances[indices[-1]])
        supported = bool(in_box and kth <= self.radius+1e-12)
        neighbor_safe = bool(np.mean(self.safe[indices])+1e-12 >= self.safe_fraction)
        load, slip = self.load[indices], self.slip[indices]
        if self.tail <= 0.:
            load_point, slip_point = float(np.min(load)), float(np.max(slip))
        else:
            load_point = float(np.quantile(load, self.tail, method="lower"))
            slip_point = float(np.quantile(slip, 1.-self.tail, method="higher"))
        return (max(0., load_point-self.load_padding),
                float(slip_point+self.slip_padding), supported, neighbor_safe, kth)


class LeafCacheScope:
    def __init__(self):
        self.artifact_signature = _artifact_signature()
        self.constants_signature = _runtime_constants_signature()
        self.compiled = {name: _CompiledEnvelope(deepcopy(model))
                         for name, model in mechanics_v6.MODEL_ARTIFACT["models"].items()}
        self.cache = {"ik": {}, "primitive": {}, "adaptive_primitive": {}}
        self.metrics = Counter()

    def assert_immutable(self):
        if _artifact_signature() != self.artifact_signature:
            raise r2.SnapshotChanged("Calibrated mechanics artifact changed during planning")
        if _runtime_constants_signature() != self.constants_signature:
            raise r2.SnapshotChanged("IK or mechanics execution constants changed during planning")

    def memo(self, kind, key, compute):
        key = r2.exact_key(key)
        store = self.cache[kind]
        if key in store:
            self.metrics[f"{kind}_hits"] += 1
            return deepcopy(store[key])
        self.metrics[f"{kind}_misses"] += 1
        value = compute()
        if len(store) < _MAX_CACHE_ENTRIES:
            store[key] = deepcopy(value)
        else:
            self.metrics[f"{kind}_capacity_bypass"] += 1
        return deepcopy(value)


def _install_method_cache(owner, name, kind, extra_key=None):
    raw = getattr(owner, name)
    if getattr(raw, "_ub4_r3_leaf_cached", False):
        return
    @wraps(raw)
    def wrapped(*args, **kwargs):
        scope = _ACTIVE_SCOPE.get()
        if scope is None:
            return raw(*args, **kwargs)
        extra = extra_key() if extra_key is not None else None
        key = (owner.__module__, owner.__qualname__, name, args, kwargs, extra)
        return scope.memo(kind, key, lambda: raw(*args, **kwargs))
    wrapped._ub4_r3_leaf_cached = True
    # ik_for_base is static; mechanics methods bind the immutable profile.
    setattr(owner, name, staticmethod(wrapped) if name == "ik_for_base" else wrapped)


def install_leaf_caches():
    """Wrappers are inert outside an explicit task-choice ContextVar scope."""
    _install_method_cache(control.Controller, "ik_for_base", "ik", lambda: (
        control.L1, control.L2, control.TOOL_OFFSET, control.ARM_LIMITS))
    _install_method_cache(mechanics.MechanicsProfile, "assess_primitive", "primitive")
    _install_method_cache(mechanics_v6.MechanicsProfileV6, "assess_primitive", "primitive")
    _install_method_cache(mechanics_v6.MechanicsProfileV6,
                          "fastest_feasible_primitive", "adaptive_primitive")
    raw = mechanics_v6.MechanicsProfileV6._local_envelope
    if not getattr(raw, "_ub4_r3_compiled_envelope", False):
        @wraps(raw)
        def envelope(profile, primitive, features):
            scope = _ACTIVE_SCOPE.get()
            if scope is None:
                return raw(profile, primitive, features)
            regime = "unladen" if profile.v6_payload_mass_kg <= .01 else "loaded"
            scope.metrics["compiled_envelope_queries"] += 1
            return scope.compiled[f"{regime}_{primitive}"].assess(features)
        envelope._ub4_r3_compiled_envelope = True
        mechanics_v6.MechanicsProfileV6._local_envelope = envelope


class R3TaskSession(r2._TaskSession):
    def __init__(self, *args, **kwargs):
        self.r3_maps = []
        super().__init__(*args, **kwargs)

    def map(self, *args, **kwargs):
        grid = super().map(*args, **kwargs)
        self.r3_maps.append(grid)
        return grid

    def geometry_metrics(self):
        total = Counter()
        for grid in self.r3_maps:
            total.update(getattr(grid, "r3_geometry_metrics", {}))
        return dict(total)


class R3TaskSearchEngine(r2.TaskSearchEngine):
    def choose_target(self, env, per, args, done, failed):
        session = R3TaskSession(self, env, per, args, done, failed)
        scope = LeafCacheScope()
        token = _ACTIVE_SCOPE.set(scope)
        try:
            session.ensure_control_ready("choose_entry")
            target, info = (session.choose() if args.task_planner == "full" else
                            self._legacy_choose(env, per, args, done, failed))
            session.ensure_control_ready("choose_return")
            session.assert_snapshot("choose_return")
            scope.assert_immutable()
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
            _ACTIVE_SCOPE.reset(token)
            session.record["planning_wall_s"] = float(time.perf_counter()-session.started)
            session.record["work"] = dict(session.work)
            session.record["cache"] = dict(session.cache_stats)
            session.record["r3_performance"] = {
                "leaf": dict(scope.metrics), "geometry": session.geometry_metrics(),
                "leaf_cache_scope": "one_choose_target; exact_inputs; deep_copy",
                "array_preparation": "same_calibrated_model_and_numpy_operations",
                "policy_and_safety_thresholds_changed": False,
            }
        selected = (info or {}).get("_selected_plan")
        if target is None:
            info.pop("_selected_plan", None)
            selected = None
        session.record["selected_color"] = target
        session.record["selected_action"] = deepcopy(selected)
        session.record["budget_exit_paths"] = r2.budget_paths(session.record)
        if target is None:
            self.parent7._terminal_task_events.append({
                "event": "task_planner_returned_no_action",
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
        }
        self.history.append(deepcopy(session.record))
        print(f"[task-r3] selected={target} work={dict(session.work)} "
              f"wall={session.record['planning_wall_s']:.2f}s leaf={dict(scope.metrics)}")
        return target, info

    def summary(self):
        result = super().summary()
        result["r3_optimization"] = {
            "candidate_order_and_work_budgets_unchanged": True,
            "exact_leaf_cache": True,
            "calibrated_envelope_numeric_arrays_prepared_once_per_choice": True,
            "query_local_geometry_cache": True,
        }
        return result


def configure_task_search(frozen_main, main_v2, taskfix, parent7, policy=None):
    """Explicitly bind the new map and selector in only the candidate process."""
    from nav_ub4_9_r3 import R3GridMap
    install_leaf_caches()
    frozen_main.GridMap = R3GridMap
    engine = R3TaskSearchEngine(frozen_main, main_v2, taskfix, parent7, policy)
    frozen_main.choose_target = engine.choose_target
    return engine
