"""Bounded work-based task search for U-B4.9-R2.

Frozen algorithms/models are not edited. Wall time is telemetry, never a
candidate-selection condition. Every leaf uses the same geometry, IK,
tracking-tolerance and mechanics checks as the R1 task/execution stack.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
import hashlib
import math
import time

import numpy as np

from execution_safety_ub4_9_r2 import numerical_abort_reason


@dataclass(frozen=True)
class TaskSearchPolicy:
    """Logical ceilings, not timing deadlines or relaxed safety thresholds."""
    full_transitions: int = 18
    full_states: int = 18
    full_bucket: int = 3
    geometric_transitions: int = 144
    geometric_states: int = 24
    geometric_branch: int = 4
    parking_pages: int = 4
    preferred_variants: int = 16
    other_variants: int = 4
    adaptive_variants: int = 4
    alternative_slots_per_color: int = 11
    yaw_retries: int = 7
    total_transitions: int = 128
    total_route_queries: int = 8192

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field.name} must be a positive integer")
        if self.preferred_variants > self.parking_pages ** 2:
            raise ValueError("preferred_variants exceeds the finite page grid")


class WorkBudgetExhausted(RuntimeError):
    pass


class SnapshotChanged(RuntimeError):
    pass


class PlanningSafetyAbort(RuntimeError):
    def __init__(self, category, reason):
        super().__init__(reason)
        self.category, self.reason = category, reason


_ABORT_FIELDS = ("payload_abort_request", "state_confidence_abort_request",
                 "state_estimation_abort_request", "r2_numerical_abort_request")
# Explicit immutable inputs read by mechanics snapshots, geometry and the
# robot's IK/contact/control configuration. Their exact bytes are checked
# before and after every cached computation, not just at session creation.
_MODEL_ARRAY_FIELDS = (
    "body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
    "geom_pos", "geom_quat", "geom_size", "geom_type", "geom_friction",
    "geom_contype", "geom_conaffinity", "geom_condim", "geom_margin", "geom_gap",
    "geom_solref", "geom_solimp", "geom_priority",
    "pair_friction", "pair_solref", "pair_solimp", "pair_margin", "pair_gap",
    "pair_dim", "pair_geom1", "pair_geom2",
    "jnt_pos", "jnt_axis", "jnt_range", "jnt_limited", "jnt_stiffness", "jnt_margin",
    "dof_damping", "dof_frictionloss", "dof_armature",
    "actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_gear",
    "actuator_ctrlrange", "actuator_forcerange", "actuator_trnid",
)
_MODEL_OPTION_FIELDS = (
    "timestep", "gravity", "wind", "density", "viscosity", "magnetic",
    "integrator", "cone", "jacobian", "solver", "iterations", "tolerance",
    "ls_iterations", "ls_tolerance", "noslip_iterations", "noslip_tolerance",
    "disableflags", "enableflags", "impratio", "o_margin", "o_solref", "o_solimp", "o_friction",
)
_MAP_CONFIG_FIELDS = ("MAP_RES", "MAP_XYMIN", "MAP_XYMAX", "OBS", "OBS_INFLATE", "ROBOT_RADIUS")


def exact_key(value):
    """No rounding: mutable cached values are copied on both boundaries."""
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if is_dataclass(value):
        return (type(value).__qualname__, exact_key(asdict(value)))
    if isinstance(value, dict):
        return tuple((str(k), exact_key(v)) for k, v in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(exact_key(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def budget_paths(value, prefix=""):
    """Locate nested exits rather than labeling any no-action as mechanics."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if (("budget_exhausted" in str(key) or key == "timed_out") and
                    isinstance(item, (bool, int, float)) and item):
                found.append(path)
            found.extend(budget_paths(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(budget_paths(item, f"{prefix}[{index}]"))
    return found


class TaskSearchEngine:
    def __init__(self, frozen_main, main_v2, taskfix, parent7, policy=None):
        self.base, self.v2, self.taskfix, self.parent7 = (
            frozen_main, main_v2, taskfix, parent7)
        self.policy = policy or TaskSearchPolicy()
        self.history = []
        self.sessions = self.history
        self._legacy_choose = frozen_main.choose_target

    def summary(self):
        return {
            "policy": asdict(self.policy),
            "budget_basis": "fixed logical work; wall time telemetry only",
            "snapshot_scope": "caches discarded after each choose_target call",
            "mechanics_and_safety_thresholds_changed": False,
            "sessions": deepcopy(self.history),
        }

    def choose_target(self, env, per, args, done, failed):
        session = _TaskSession(self, env, per, args, done, failed)
        try:
            session.ensure_control_ready("choose_entry")
            target, info = (session.choose() if args.task_planner == "full" else
                            self._legacy_choose(env, per, args, done, failed))
            session.ensure_control_ready("choose_return")
            session.assert_snapshot("choose_return")
        except WorkBudgetExhausted:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_work_budget_exhausted"
        except SnapshotChanged:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_snapshot_changed_reobserve_required"
        except PlanningSafetyAbort as exc:
            target, info = None, session.info
            session.record["terminal_category"] = exc.category
            session.record["planning_safety_abort_reason"] = exc.reason
        finally:
            session.record["planning_wall_s"] = float(time.perf_counter() - session.started)
            session.record["work"] = dict(session.work)
            session.record["cache"] = dict(session.cache_stats)
        selected = (info or {}).get("_selected_plan")
        if target is None:
            info.pop("_selected_plan", None)
            selected = None
        session.record["selected_color"] = target
        session.record["selected_action"] = deepcopy(selected)
        session.record["budget_exit_paths"] = budget_paths(session.record)
        if target is None:
            event = {
                "event": "task_planner_returned_no_action",
                "category": session.record.get("terminal_category", "no_verified_executable_action"),
                "r2_session_index": len(self.history),
                "budget_exit_paths": session.record["budget_exit_paths"],
                "done": sorted(done), "failed": sorted(failed),
                "remaining": session.remaining,
                "full_search": deepcopy(info.get("_full_search", {})),
                "geometric_search": deepcopy(info.get("_geometric_search", {})),
                "expanded_recovery": deepcopy(info.get("_expanded_task_recovery", {})),
                "adaptive_drop_recovery": deepcopy(info.get("_adaptive_drop_slot_recovery", {})),
            }
            self.parent7._terminal_task_events.append(event)
        info["_r2_search_session"] = {
            "index": len(self.history), "selected_color": target,
            "budget_basis": "logical work", "work": dict(session.work),
            "cache": dict(session.cache_stats),
        }
        self.history.append(deepcopy(session.record))
        print(f"[task-r2] selected={target} work={dict(session.work)} "
              f"wall={session.record['planning_wall_s']:.2f}s")
        return target, info


class _TaskSession:
    def __init__(self, engine, env, per, args, done, failed):
        self.engine, self.env, self.per, self.args = engine, env, per, args
        self.b, self.v2, self.tf, self.p7 = engine.base, engine.v2, engine.taskfix, engine.parent7
        self.policy = engine.policy
        self.started = time.perf_counter()
        self.done, self.failed = set(done), set(failed)
        self.remaining = [c for c in ("red", "blue", "yellow") if c not in done and c not in failed]
        self.work, self.cache_stats = Counter(), Counter()
        self.cache = {name: {} for name in ("parking", "routes", "yaw", "robust", "validate", "transition")}
        self.validation_context = {}
        self.trace, self.info = [], {}
        self.snapshot_signature = self.live_snapshot_signature()
        self.record = {
            "session_index": len(engine.history), "done": sorted(done), "failed": sorted(failed),
            "remaining": list(self.remaining), "policy": asdict(self.policy),
            "initial_state": {
                "time_s": float(env.data.time),
                **{name: np.asarray(getattr(env.data, name, []), dtype=float).tolist()
                   for name in ("qpos", "qvel", "ctrl")},
                "payload_mass_kg": float(env.payload_mass()),
                "holding": bool(getattr(env, "holding", False)),
                "tool_xyz_m": np.asarray(env.tool_pos(), dtype=float).tolist(),
                "arm_base_xyz_m": np.asarray(env.arm_base_world(), dtype=float).tolist(),
                "operation_hold": getattr(env, "operation_hold", None),
            },
            "trace": self.trace, "budget_exits": [],
            "immutable_model_signature": {
                "sha256": hashlib.sha256(repr(self.model_signature()).encode("utf-8")).hexdigest(),
                "model_array_fields": list(_MODEL_ARRAY_FIELDS),
                "model_option_fields": list(_MODEL_OPTION_FIELDS),
                "map_config_fields": list(_MAP_CONFIG_FIELDS),
                "policy": "exact immutable per-session inputs; fail closed on a change",
            },
        }

    def model_signature(self):
        import nav
        model = getattr(self.env, "model", None)
        option = getattr(model, "opt", None)
        return exact_key({
            "arrays": {name: np.asarray(getattr(model, name)).copy()
                for name in _MODEL_ARRAY_FIELDS if hasattr(model, name)},
            "options": {name: np.asarray(getattr(option, name)).copy()
                for name in _MODEL_OPTION_FIELDS if hasattr(option, name)},
            "map": {name: deepcopy(getattr(nav, name)) for name in _MAP_CONFIG_FIELDS if hasattr(nav, name)},
            "transport_profiles": deepcopy(self.b.TRANSPORT_PROFILES),
            "robot_geometry": {name: deepcopy(getattr(self.b, name))
                for name in ("ARM_OFFSET", "ARM_LIMITS", "BLOCK_HALF", "PARKING_STANDOFFS")
                if hasattr(self.b, name)},
        })

    def warning_signature(self):
        import mujoco
        warnings = getattr(self.env.data, "warning", None)
        if warnings is None:
            return ()
        return tuple((name, int(warnings[int(getattr(mujoco.mjtWarning, name))].number))
            for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"))

    def ensure_control_ready(self, stage):
        reason = numerical_abort_reason(self.env)
        category = "numerical_state_abort" if reason is not None else None
        if reason is None:
            for field in ("state_confidence_abort_request", "state_estimation_abort_request", "payload_abort_request"):
                if getattr(self.env, field, None) is not None:
                    reason = field
                    category = "payload_loss_abort" if field == "payload_abort_request" else "state_observation_abort"
                    break
        if reason is not None:
            self.record["execution_abort"] = {"stage": stage, "category": category, "reason": reason}
            if category == "numerical_state_abort" and getattr(self.env, "r2_numerical_abort_request", None) is None:
                self.env.r2_numerical_abort_request = {"reason": reason, "source": "task_search", "stage": stage}
            stop = getattr(self.env, "stop_wheels", None)
            if stop is not None:
                stop()
            raise PlanningSafetyAbort(category, reason)

    def live_snapshot_signature(self):
        return exact_key((float(self.env.data.time),
            tuple(np.asarray(getattr(self.env.data, name, []), dtype=float)
                  for name in ("qpos", "qvel", "ctrl")),
            float(self.env.payload_mass()), bool(getattr(self.env, "holding", False)),
            np.asarray(self.env.tool_pos(), dtype=float),
            np.asarray(self.env.arm_base_world(), dtype=float),
            deepcopy(getattr(self.env, "_carry", None)),
            int(getattr(self.env, "_hold_depth", 0)),
            bool(getattr(self.env, "_parking_brake", False)),
            {field: deepcopy(getattr(self.env, field, None)) for field in _ABORT_FIELDS},
            self.warning_signature(), self.model_signature()))

    def assert_snapshot(self, stage):
        if self.live_snapshot_signature() != self.snapshot_signature:
            self.record["snapshot_changed_at"] = stage
            raise SnapshotChanged("Planning state or immutable model changed during task search")

    def consume(self, name, limit):
        if self.work[name] >= limit:
            self.record["budget_exits"].append({"stage": name, "limit": limit,
                "used": self.work[name], "work_budget_exhausted": True})
            raise WorkBudgetExhausted(name)
        self.work[name] += 1

    def cached(self, kind, key, compute):
        self.ensure_control_ready(f"{kind}.before")
        self.assert_snapshot(f"{kind}.before")
        key = exact_key(key)
        if key in self.cache[kind]:
            self.cache_stats[f"{kind}_hits"] += 1
            return deepcopy(self.cache[kind][key])
        self.cache_stats[f"{kind}_misses"] += 1
        value = compute()
        self.ensure_control_ready(f"{kind}.after_compute")
        self.assert_snapshot(f"{kind}.after_compute")
        self.cache[kind][key] = deepcopy(value)
        return deepcopy(value)

    def map(self, positions, zone, exclude=None, mechanics=None):
        grid = self.b.GridMap(mechanics=mechanics)
        grid.add_obstacles([(*xy, self.b._block_obstacle_radius(xy, zone), name)
                            for name, xy in positions.items() if name != exclude])
        return grid

    def map_key(self, grid):
        return (type(grid).__module__, type(grid).__qualname__, grid.res,
                grid.xmin, grid.ymin, grid.xmax, grid.ymax,
                exact_key(grid.grid), exact_key(grid.dynamic_obstacles),
                exact_key(grid.mechanics))

    def plan(self, grid, start, goal, yaw, planner, stage, goal_yaw=None, _raw=None):
        key = (self.map_key(grid), tuple(start), tuple(goal), float(yaw), planner, goal_yaw)
        def compute():
            self.consume("route_queries", self.policy.total_route_queries)
            raw = grid.plan if _raw is None else _raw
            path = raw(start, goal, yaw, planner=planner, goal_yaw=goal_yaw)
            return path, deepcopy(grid.last_plan_info)
        path, info = self.cached("routes", key, compute)
        grid.last_plan_info = deepcopy(info)
        self.trace.append({"stage": stage, "planner": planner,
            "start_xy": list(start), "goal_xy": list(goal), "start_yaw_rad": float(yaw),
            "path_found": path is not None,
            "path_end_yaw_rad": None if path is None else float(self.b._path_end_yaw(path, yaw)),
            "last_plan_info": deepcopy(info)})
        return path

    def parking(self, grid, target, start, yaw, *, arm_limit=55., fast=False):
        key = (self.map_key(grid), tuple(target), tuple(start), float(yaw),
               float(arm_limit), "astar", True, bool(fast))
        def compute():
            raw = grid.plan
            def recorded_plan(start_xy, goal_xy, start_yaw=0., planner="astar", goal_yaw=None):
                return self.plan(grid, start_xy, goal_xy, start_yaw, planner,
                    "parking.candidate_route", goal_yaw=goal_yaw, _raw=raw)
            grid.plan = recorded_plan
            try:
                return self.tf._parking_candidates(self.env, grid, target, start, yaw,
                    arm_limit, planner_mode="astar", full_collision_check=True, fast_search=fast)
            finally:
                grid.plan = raw
        return self.cached("parking", key, compute)

    def yaw(self, spot, target, reference):
        return self.cached("yaw", ("nominal", tuple(spot), tuple(target), float(reference)),
            lambda: self.v2._best_parking_yaw(self.env, spot, target, reference))

    def robust(self, spot, target, yaw, carried):
        return self.cached("robust", (tuple(spot), tuple(target), float(yaw), bool(carried)),
            lambda: self.v2._parking_pose_robust(self.env, spot, target, yaw, carried=carried))

    def rank_yaws(self, spot, target, reference):
        return self.cached("yaw", ("ranked", tuple(spot), tuple(target), float(reference)),
            lambda: self.tf._ranked_parking_yaws(self.env, spot, target, reference))

    def route_assessment(self, profile, route, yaw):
        # Exact profile and route are part of the key; no data-trained shortcuts.
        def compute():
            result = profile.assess_route(route, yaw)
            failures = []
            if not result["feasible"]:
                heading = float(yaw)
                for a, b in zip(route, route[1:]):
                    delta = np.asarray(b) - np.asarray(a)
                    distance = float(np.linalg.norm(delta))
                    if distance < 1e-9:
                        continue
                    next_heading = float(np.arctan2(delta[1], delta[0]))
                    turn = float((next_heading-heading+np.pi) % (2*np.pi)-np.pi)
                    primitives = ([(0., turn, True)] if abs(turn) > 1e-3 else []) + [(distance, 0., False)]
                    for length, angle, pivot in primitives:
                        assessment = profile.assess_primitive(length, angle, pivot=pivot)
                        if not assessment.feasible:
                            failures.append(self.primitive_detail(assessment, length, angle, pivot))
                    heading = next_heading
            result["r2_primitive_rejections"] = failures
            return result
        return self.cached("routes", ("assessment", profile, route, float(yaw)), compute)

    @staticmethod
    def primitive_detail(assessment, distance, angle, pivot):
        return {"distance_m": float(distance), "delta_yaw_rad": float(angle), "pivot": bool(pivot),
            "feasible": bool(assessment.feasible),
            "safety_utilization": float(assessment.safety_utilization),
            "active_constraint": assessment.active_constraint,
            "utilization_components": dict(assessment.utilization_components),
            "uncertainty_margins": dict(assessment.uncertainty_margins)}

    def fastest_route(self, profile, route, yaw):
        for scale in (1., .85, .70, .55, .40):
            assessment = self.route_assessment(replace(profile,
                nominal_speed_mps=profile.nominal_speed_mps * scale,
                nominal_turn_rate_rps=profile.nominal_turn_rate_rps * scale), route, yaw)
            self.trace.append({"stage": "transition.route_mechanics", "speed_scale": scale,
                "linear_limit_mps": float(profile.nominal_speed_mps * scale),
                "angular_limit_rps": float(profile.nominal_turn_rate_rps * scale),
                "assessment": deepcopy(assessment)})
            if assessment["feasible"]:
                return scale, assessment
        return .40, assessment

    def transition(self, positions, zone, start, yaw, color, pick_page=0, drop_page=0,
                   *, expanded=False):
        key = (positions, tuple(zone), tuple(start), float(yaw), color, pick_page, drop_page,
               bool(expanded), self.b.AUTO_DROP_OFFSETS[color],
               self.b.TRANSPORT_PROFILES, self.args.planner)
        def compute():
            self.consume("transitions", self.policy.total_transitions)
            return self._transition(positions, zone, start, yaw, color, pick_page,
                                    drop_page, expanded)
        return self.cached("transition", key, compute)

    def _transition(self, positions, zone, start, yaw, color, pick_page, drop_page, expanded):
        """Frozen finite leaf, with page bounds replacing timing cutoffs."""
        profile = self.env.mechanics_profile(nominal_speed_mps=.18,
            nominal_turn_rate_rps=.65, uncertainty_enabled=self.args.planner == "ustable")
        pick_map = self.map(positions, zone, mechanics=profile)
        all_picks = self.parking(pick_map, positions[color], start, yaw,
                                 fast=not expanded)
        # Page zero uses the same top-two ordering as the frozen transition.
        pick_candidates = all_picks[pick_page * 2:pick_page * 2 + 2]
        rejected = Counter()
        if not pick_candidates:
            rejected["no_pick_parking_candidate"] += 1
        best = None
        profile_specs = []
        seen_specs = set()
        for name, spec in self.b.TRANSPORT_PROFILES.items():
            signature = exact_key(spec)
            if signature not in seen_specs:
                profile_specs.append((name, spec))
                seen_specs.add(signature)
        for pick_rank, (_, pick_spot) in enumerate(pick_candidates, start=1):
            pick_path = self.plan(pick_map, start, pick_spot, yaw, "astar", "transition.pick_geometry")
            if pick_path is None:
                rejected["pick_geometric_route_unreachable"] += 1
                continue
            pick_yaw = self.b._path_end_yaw(pick_path, yaw)
            pick_scale, pick_assessment = self.fastest_route(
                profile, pick_map._resample_path(pick_path, spacing=.18), yaw)
            if not pick_assessment["feasible"]:
                rejected["all_pick_speed_scales_fail_mechanics"] += 1
                continue
            delivery_map = self.map(positions, zone, exclude=color)
            offset = self.b.AUTO_DROP_OFFSETS[color]
            drop_xy = (float(zone[0] + offset[0]), float(zone[1] + offset[1]))
            all_drops = self.parking(delivery_map, drop_xy, pick_spot, pick_yaw,
                                    arm_limit=60., fast=not expanded)
            drop_candidates = all_drops[drop_page * 2:drop_page * 2 + 2]
            if not drop_candidates:
                rejected["no_drop_parking_candidate"] += 1
            options = []
            for drop_rank, (_, drop_spot) in enumerate(drop_candidates, start=1):
                path = self.plan(delivery_map, pick_spot, drop_spot, pick_yaw,
                                 "astar", "transition.delivery_geometry")
                if path is not None:
                    options.append((drop_rank, drop_spot, path))
                else:
                    rejected["delivery_geometric_route_unreachable"] += 1
            for profile_name, spec in profile_specs:
                payload = self.env.mechanics_profile(payload_color=color,
                    payload_offset=(spec["front_m"], 0., spec["payload_z_m"]),
                    nominal_speed_mps=.16 * spec["speed_scale"],
                    nominal_turn_rate_rps=.65 * spec["speed_scale"],
                    uncertainty_enabled=self.args.planner == "ustable")
                c, s = np.cos(pick_yaw), np.sin(pick_yaw)
                rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                arm_base = np.array([pick_spot[0], pick_spot[1],
                    float(self.env.chassis_pose()[0][2])]) + rotation @ np.asarray(self.b.ARM_OFFSET)
                carry_xy = arm_base[:2] + spec["front_m"] * np.array([c, s])
                if any(self.v2.FrozenController.ik_for_base([*carry_xy, height], arm_base, rotation)
                       is None for height in (.40, spec["tool_z_m"])):
                    rejected["transport_pose_ik_unreachable"] += 1
                    continue
                for drop_rank, drop_spot, path in options:
                    end_yaw = self.b._path_end_yaw(path, pick_yaw)
                    scale, assessment = self.fastest_route(payload,
                        delivery_map._resample_path(path, spacing=.18), pick_yaw)
                    if not assessment["feasible"]:
                        rejected["all_delivery_speed_scales_fail_mechanics"] += 1
                        continue
                    cost = (delivery_map.route_cost(pick_path, yaw) +
                            delivery_map.route_cost(path, pick_yaw) + assessment["risk_cost"])
                    maximum = max(pick_assessment["max_safety_utilization"], assessment["max_safety_utilization"])
                    action = {
                        "color": color, "pick_spot": list(pick_spot), "drop_spot": list(drop_spot),
                        "drop_xy": list(drop_xy), "transport_profile": profile_name,
                        "transport": {**dict(spec), "speed_scale": float(spec["speed_scale"] * scale)},
                        "pick_speed_scale": pick_scale, "pick_candidate_rank": pick_rank,
                        "drop_candidate_rank": drop_rank,
                        "pick_path_m": self.b._path_length(pick_path),
                        "delivery_path_m": self.b._path_length(path), "cost": float(cost),
                        "max_safety_utilization": float(maximum),
                        "active_constraint": (pick_assessment["active_constraint"]
                            if pick_assessment["max_safety_utilization"] >= assessment["max_safety_utilization"]
                            else assessment["active_constraint"]),
                        "safety_exposure_s": float(pick_assessment["safety_exposure_s"] + assessment["safety_exposure_s"]),
                        "end_xy": list(drop_spot), "end_yaw": float(end_yaw),
                    }
                    if best is None or action["cost"] < best["cost"]:
                        best = action
        self.trace.append({"stage": "transition", "color": color,
            "pick_page": pick_page, "drop_page": drop_page, "accepted": best is not None,
            "rejections": dict(sorted(rejected.items()))})
        return best

    def validate(self, positions, zone, start, yaw, action, yaw_overrides=None):
        key = (positions, tuple(zone), tuple(start), float(yaw), action, yaw_overrides,
               self.args.planner)
        self._validation_key = exact_key(key)
        return self.cached("validate", key, lambda: self._validate(
            positions, zone, start, yaw, action, yaw_overrides or {}))

    def _validate(self, positions, zone, start, yaw, action, overrides):
        planner, color = self.args.planner, action["color"]
        pick = tuple(float(v) for v in action["pick_spot"])
        pick_map = self.map(positions, zone, mechanics=self.env.mechanics_profile(
            nominal_speed_mps=.18, nominal_turn_rate_rps=.65,
            uncertainty_enabled=planner == "ustable") if planner in ("stable", "ustable", "zmp") else None)
        path = self.plan(pick_map, start, pick, yaw, planner, "execution.pick_route")
        if path is None:
            return None, "pick_route_rejected_by_execution_planner"
        path_yaw = self.b._path_end_yaw(path, yaw)
        self.validation_context[self._validation_key] = {"pick_path_yaw": float(path_yaw)}
        goal_yaw = overrides.get("pick")
        if goal_yaw is None:
            goal_yaw = self.yaw(pick, positions[color], path_yaw)
        if goal_yaw is None:
            return None, "pick_parking_has_no_robust_goal_yaw"
        if not self.robust(pick, positions[color], goal_yaw, False):
            return None, "pick_parking_not_robust_to_tracking_tolerance"
        if not self.final_turn(pick_map, path_yaw, goal_yaw, planner, "execution.pick_final_turn"):
            return None, "pick_goal_yaw_turn_rejected_by_mechanics"
        transport = action["transport"]
        base_transport = dict(self.b.TRANSPORT_PROFILES.get(action.get("transport_profile"), transport))
        payload = self.env.mechanics_profile(payload_color=color,
            payload_offset=(float(base_transport["front_m"]), 0., float(base_transport["payload_z_m"])),
            nominal_speed_mps=.16 * base_transport["speed_scale"],
            nominal_turn_rate_rps=.65 * base_transport["speed_scale"],
            uncertainty_enabled=planner == "ustable")
        delivery = self.map(positions, zone, exclude=color,
            mechanics=payload if planner in ("stable", "ustable", "zmp") else None)
        drop = tuple(float(v) for v in action["drop_spot"])
        delivery_path = self.plan(delivery, pick, drop, goal_yaw, planner, "execution.delivery_route")
        if delivery_path is None:
            return None, "delivery_route_rejected_by_execution_planner"
        delivery_yaw = self.b._path_end_yaw(delivery_path, goal_yaw)
        self.validation_context[self._validation_key]["delivery_path_yaw"] = float(delivery_yaw)
        drop_yaw = overrides.get("delivery")
        if drop_yaw is None:
            drop_yaw = self.yaw(drop, action["drop_xy"], delivery_yaw)
        if drop_yaw is None:
            return None, "delivery_parking_has_no_robust_goal_yaw"
        if not self.robust(drop, action["drop_xy"], drop_yaw, True):
            return None, "delivery_parking_not_robust_to_tracking_tolerance"
        if not self.final_turn(delivery, delivery_yaw, drop_yaw, planner, "execution.delivery_final_turn"):
            return None, "delivery_goal_yaw_turn_rejected_by_mechanics"
        checked = dict(action)
        checked["transport"] = base_transport
        checked["task_predicted_combined_speed_scale"] = float(transport["speed_scale"])
        checked["execution_route_check"] = {
            "passed": True, "planner": planner, "pick_path_m": self.b._path_length(path),
            "delivery_path_m": self.b._path_length(delivery_path),
            "pick_goal_yaw_rad": float(goal_yaw), "delivery_goal_yaw_rad": float(drop_yaw),
            "pick_risk_speed_scale": float(pick_map.last_plan_info.get("recommended_speed_scale", 1.)),
            "delivery_risk_speed_scale": float(delivery.last_plan_info.get("recommended_speed_scale", 1.)),
            "transport_posture_speed_scale": float(base_transport["speed_scale"]),
        }
        checked["end_yaw"] = float(drop_yaw)
        return checked, None

    def final_turn(self, grid, path_yaw, goal_yaw, planner, stage):
        if planner not in ("stable", "ustable", "zmp") or grid.mechanics is None:
            return True
        angle = float((goal_yaw-path_yaw+np.pi) % (2*np.pi)-np.pi)
        if planner == "ustable":
            scale, assessment = grid.mechanics.fastest_feasible_primitive(0., angle, pivot=True)
        else:
            scale = 1.
            assessment = grid.mechanics.assess_primitive(0., angle, pivot=True)
        self.trace.append({"stage": stage, "speed_scale": float(scale),
            "assessment": self.primitive_detail(assessment, 0., angle, True)})
        return bool(assessment.feasible)

    def validate_yaws(self, positions, zone, start, yaw, action):
        checked, reason = self.validate(positions, zone, start, yaw, action)
        if checked is not None or reason not in {
                "pick_goal_yaw_turn_rejected_by_mechanics", "delivery_goal_yaw_turn_rejected_by_mechanics"}:
            return checked, reason, 0
        pick_failure = reason.startswith("pick_")
        target = positions[action["color"]] if pick_failure else action["drop_xy"]
        spot = action["pick_spot"] if pick_failure else action["drop_spot"]
        # Parent computes ranks relative to the terminal route yaw. Rank tie
        # impact is only the tiny turn-cost term; use the actual route end yaw.
        context = self.validation_context.get(self._validation_key, {})
        reference = context.get("pick_path_yaw" if pick_failure else "delivery_path_yaw", float(yaw))
        alternatives = self.rank_yaws(spot, target, reference)
        count = 0
        for page in range(1, min(len(alternatives), self.policy.yaw_retries + 1)):
            count += 1
            checked, reason = self.validate(positions, zone, start, yaw, action,
                {"pick" if pick_failure else "delivery": alternatives[page]})
            if checked is not None:
                checked["alternative_terminal_yaw_rank"] = page + 1
                return checked, None, count
        return None, reason, count

    def full_search(self, positions, zone, colors, start, yaw):
        states = [{"remaining": tuple(sorted(colors)), "positions": dict(positions),
            "xy": tuple(start), "yaw": float(yaw), "cost": 0., "actions": []}]
        expanded, rejected, exhausted = 0, Counter(), False
        while states and states[0]["remaining"]:
            next_states = []
            for state in states:
                for color in state["remaining"]:
                    if expanded >= self.policy.full_transitions:
                        exhausted = True
                        break
                    expanded += 1
                    action = self.transition(state["positions"], zone, state["xy"], state["yaw"], color)
                    if action is None:
                        rejected["task_transition_infeasible"] += 1
                        continue
                    checked, reason = self.validate(state["positions"], zone, state["xy"], state["yaw"], action)
                    if checked is None:
                        rejected[reason] += 1
                        continue
                    new_positions = dict(state["positions"])
                    new_positions[color] = tuple(checked["drop_xy"])
                    next_states.append({"remaining": tuple(c for c in state["remaining"] if c != color),
                        "positions": new_positions, "xy": tuple(checked["end_xy"]),
                        "yaw": checked["end_yaw"], "cost": state["cost"] + checked["cost"],
                        "actions": state["actions"] + [checked]})
                if exhausted:
                    break
            if exhausted or not next_states:
                states = next_states
                break
            grouped = {}
            for item in sorted(next_states, key=lambda item: item["cost"]):
                bucket = grouped.setdefault((item["remaining"], item["actions"][-1]["color"]), [])
                if len(bucket) < self.policy.full_bucket:
                    bucket.append(item)
            states = [item for bucket in grouped.values() for item in bucket][:self.policy.full_states]
        complete = [s for s in states if not s["remaining"]]
        best = min(complete, key=lambda s: s["cost"]) if complete else None
        return best, {"complete": best is not None, "timed_out": False,
            "work_budget_exhausted": exhausted, "expanded_transitions": expanded,
            "transition_budget": self.policy.full_transitions,
            "execution_route_rejections": dict(sorted(rejected.items())),
            "predicted_sequence": [a["color"] for a in best["actions"]] if best else [],
            "execution_planner_consistency_gate": True}

    def geometric_search(self, positions, zone, colors, start, yaw):
        expanded, exhausted = 0, False
        def quick(grid, target, origin):
            raw = sorted((float(np.hypot(x-origin[0], y-origin[1])), (float(x), float(y)))
                         for x, y in self.b.SimEnv._parking_positions(*target) if grid.free(x, y))
            found = []
            for _, spot in raw:
                path = self.plan(grid, origin, spot, 0., "astar", "geometric.quick_spot")
                if path is not None:
                    found.append((self.b._path_length(path), spot))
                if len(found) >= self.policy.geometric_branch:
                    break
            return found
        states = [{"remaining": tuple(sorted(colors)), "positions": dict(positions),
            "xy": tuple(start), "yaw": float(yaw), "cost": 0., "actions": []}]
        while states and states[0]["remaining"]:
            next_states = []
            for state in states:
                for color in state["remaining"]:
                    if expanded >= self.policy.geometric_transitions:
                        exhausted = True
                        break
                    expanded += 1
                    pick_map = self.map(state["positions"], zone)
                    drop_map = self.map(state["positions"], zone, exclude=color)
                    offset = self.b.AUTO_DROP_OFFSETS[color]
                    drop_xy = (float(zone[0] + offset[0]), float(zone[1] + offset[1]))
                    for pick_cost, pick in quick(pick_map, state["positions"][color], state["xy"]):
                        for drop_cost, drop in quick(drop_map, drop_xy, pick):
                            action = {"color": color, "pick_spot": list(pick), "drop_spot": list(drop),
                                "drop_xy": list(drop_xy), "cost": pick_cost + drop_cost,
                                "end_xy": list(drop), "end_yaw": state["yaw"], "planning_level": "complete_geometric"}
                            new_positions = dict(state["positions"])
                            new_positions[color] = drop_xy
                            next_states.append({"remaining": tuple(c for c in state["remaining"] if c != color),
                                "positions": new_positions, "xy": tuple(drop), "yaw": state["yaw"],
                                "cost": state["cost"] + action["cost"], "actions": state["actions"] + [action]})
                if exhausted:
                    break
            if exhausted or not next_states:
                states = next_states
                break
            grouped = {}
            for item in sorted(next_states, key=lambda item: item["cost"]):
                bucket = grouped.setdefault((item["remaining"], item["actions"][-1]["color"]), [])
                if len(bucket) < self.policy.geometric_branch:
                    bucket.append(item)
            states = [item for bucket in grouped.values() for item in bucket][:self.policy.geometric_states]
        complete = [s for s in states if not s["remaining"]]
        best = min(complete, key=lambda s: s["cost"]) if complete else None
        return best, {"complete": best is not None, "timed_out": False,
            "work_budget_exhausted": exhausted, "expanded_transitions": expanded,
            "transition_budget": self.policy.geometric_transitions,
            "predicted_sequence": [a["color"] for a in best["actions"]] if best else [],
            "predicted_total_cost": float(best["cost"]) if best else None}

    def expanded(self, positions, zone, start, yaw, color, variants):
        accepted, rejected, attempted = [], Counter(), 0
        for pick_page in range(self.policy.parking_pages):
            for drop_page in range(self.policy.parking_pages):
                if attempted >= variants:
                    break
                attempted += 1
                action = self.transition(positions, zone, start, yaw, color,
                                         pick_page, drop_page, expanded=True)
                if action is None:
                    rejected["task_transition_infeasible"] += 1
                    continue
                checked, reason, retries = self.validate_yaws(positions, zone, start, yaw, action)
                if checked is None:
                    rejected[reason] += 1
                    continue
                checked["expanded_parking_pages"] = {"pick_page": pick_page,
                    "drop_page": drop_page, "terminal_yaw_retries": retries}
                accepted.append(checked)
            if attempted >= variants:
                break
        detail = {"attempted_variants": attempted, "accepted_variants": len(accepted),
            "variant_budget": variants, "finite_page_grid": self.policy.parking_pages ** 2,
            "work_budget_exhausted": attempted < self.policy.parking_pages ** 2,
            "rejections": dict(sorted(rejected.items()))}
        return min(accepted, key=lambda a: a["cost"]) if accepted else None, detail

    def adaptive(self, positions, zone, colors, start, yaw):
        occupied = [np.asarray(positions[c], dtype=float) for c in self.done if c in positions]
        minimum = float(2. * self.b.BLOCK_HALF + .015)
        maximum = float(self.b.PLACE_SUCCESS_RADIUS - self.b.BLOCK_HALF - .005)
        diagnostics = {"attempted": True, "remaining": list(colors),
            "minimum_block_separation_m": minimum, "maximum_zone_offset_m": maximum,
            "candidates": [], "slots_per_color_budget": self.policy.alternative_slots_per_color,
            "variants_per_slot_budget": self.policy.adaptive_variants}
        accepted = []
        for color in colors:
            default = np.asarray(self.b.AUTO_DROP_OFFSETS[color], dtype=float)
            offsets = sorted({tuple(float(v) for v in offset) for offset in self.p7._ALTERNATIVE_DROP_OFFSETS
                if np.linalg.norm(offset) <= maximum + 1e-12 and not np.allclose(offset, default)})
            grid = self.map(positions, zone, exclude=color)
            access = {}
            for offset in offsets:
                parking = self.parking(grid, np.asarray(zone) + offset, start, yaw, fast=True)
                access[offset] = {"parking_candidate_count": len(parking),
                    "best_geometric_cost": float(parking[0][0]) if parking else None}
            def priority(offset):
                point = np.asarray(zone) + offset
                clearance = min((float(np.linalg.norm(point-p)) for p in occupied), default=float("inf"))
                entry = access[offset]
                return (-entry["parking_candidate_count"],
                    entry["best_geometric_cost"] if entry["best_geometric_cost"] is not None else float("inf"),
                    -clearance, float(np.linalg.norm(np.asarray(offset)-default)), offset)
            for rank, offset in enumerate(sorted(offsets, key=priority)[:self.policy.alternative_slots_per_color], 1):
                point = np.asarray(zone) + offset
                clearance = min((float(np.linalg.norm(point-p)) for p in occupied), default=float("inf"))
                record = {"color": color, "offset": list(offset), "candidate_rank": rank,
                    "occupied_clearance_m": clearance, **access[offset]}
                diagnostics["candidates"].append(record)
                if clearance + 1e-12 < minimum:
                    record["result"] = "occupied_slot"
                    continue
                previous = self.b.AUTO_DROP_OFFSETS[color]
                self.b.AUTO_DROP_OFFSETS[color] = tuple(offset)
                try:
                    checked, detail = self.expanded(positions, zone, start, yaw, color,
                                                    self.policy.adaptive_variants)
                finally:
                    self.b.AUTO_DROP_OFFSETS[color] = previous
                record.update({"detail": detail, "result": "accepted" if checked else "rejected"})
                if checked is not None:
                    checked["adaptive_drop_offset"], checked["adaptive_drop_xy"] = list(offset), point.tolist()
                    checked["fallback"] = "occupancy_aware_drop_slot_recovery"
                    checked["adaptive_drop_slot_recovery"] = {"occupied_clearance_m": clearance,
                        "minimum_separation_m": minimum, "candidate_rank": rank,
                        "evaluated_candidate_count": len(diagnostics["candidates"]),
                        "priority": "collision_aware_parking_access_then_clearance"}
                    accepted.append(checked)
                    break
        diagnostics["accepted_actions"] = [{"color": a["color"],
            "offset": a["adaptive_drop_offset"], "cost": a["cost"]} for a in accepted]
        return min(accepted, key=lambda a: a["cost"]) if accepted else None, diagnostics

    def choose(self):
        positions = {}
        rgb = None if self.args.no_render else self.env.render()
        for color in ("red", "blue", "yellow"):
            point = self.env.block_pos(color) if self.args.no_render else self.per.locate(rgb, color)
            if point is not None:
                positions[color] = (float(point[0]), float(point[1]))
        available = [c for c in self.remaining if c in positions]
        chassis, yaw = self.env.chassis_pose()
        start = (float(chassis[0]), float(chassis[1]))
        zone = (self.env.place_pos()[:2] if self.args.no_render else np.asarray(self.per.fixed_zone_xy))
        self.record["observed_positions_xy_m"] = deepcopy(positions)
        self.record["initial_state"].update({"chassis_xyz_m": np.asarray(chassis).tolist(),
            "chassis_yaw_rad": float(yaw), "zone_xy_m": np.asarray(zone).tolist(),
            "nominal_pick_limits": {"linear_mps": .18, "angular_rps": .65},
            "transport_profiles": deepcopy(self.b.TRANSPORT_PROFILES)})
        if not available:
            self.record["terminal_category"] = "perception_no_available_target"
            return None, self.info
        full, full_diag = self.full_search(positions, zone, available, start, yaw)
        self.info["_full_search"] = self.record["full_search"] = full_diag
        if full is not None:
            selected = full["actions"][0]
            selected["full_search"] = full_diag
            self.info["_selected_plan"] = selected
            self.record["selection_reason"] = "complete_execution_verified_sequence"
            return selected["color"], self.info
        geometric, geometric_diag = self.geometric_search(positions, zone, available, start, yaw)
        self.info["_geometric_search"] = self.record["geometric_search"] = geometric_diag
        preferred = geometric["actions"][0]["color"] if geometric is not None else None
        checked = []
        rolling = {"attempted": True, "available": available, "feasible_actions": [], "rejections": {}}
        rejected = Counter()
        for color in available:
            action = self.transition(positions, zone, start, yaw, color)
            candidate, reason = self.validate(positions, zone, start, yaw, action) if action else (None, "task_transition_infeasible")
            if candidate is None:
                rejected[reason] += 1
            else:
                checked.append(candidate)
                rolling["feasible_actions"].append(color)
        rolling["rejections"] = dict(sorted(rejected.items()))
        self.info["_rolling_mechanics_recovery"] = self.record["rolling_recovery"] = rolling
        expanded = {"attempted": True, "preferred_geometric_first": preferred, "colors": {}}
        self.info["_expanded_task_recovery"] = self.record["expanded_recovery"] = expanded
        # Preserve a complete geometric sequence when its first action has any
        # verified parking page; otherwise rescue a single stranded target.
        difficult = [c for c in available if c not in rolling["feasible_actions"]]
        order = ([preferred] if preferred else []) + [c for c in difficult if c != preferred]
        if not checked and not order:
            order = list(available)
        for color in order:
            variants = self.policy.preferred_variants if color == preferred else self.policy.other_variants
            candidate, detail = self.expanded(positions, zone, start, yaw, color, variants)
            expanded["colors"][color] = detail
            if candidate is not None:
                candidate["fallback"] = "sequence_preserving_expanded_parking_recovery"
                candidate["expanded_task_recovery"] = deepcopy(expanded)
                if color == preferred or len(difficult) == 1:
                    self.info["_selected_plan"] = candidate
                    self.record["selection_reason"] = "preferred_geometric_first_passed_expanded_execution_gate"
                    return color, self.info
                checked.append(candidate)
        if checked:
            selected = min(checked, key=lambda action: action["cost"])
            selected["fallback"] = "matched_one_step_mechanics_recovery"
            selected["rolling_mechanics_recovery"] = rolling
            self.info["_selected_plan"] = selected
            self.record["selection_reason"] = "lowest_cost_verified_one_step_after_preferred_search"
            return selected["color"], self.info
        selected, adaptive = self.adaptive(positions, zone, available, start, yaw)
        self.info["_adaptive_drop_slot_recovery"] = self.record["adaptive_drop_recovery"] = adaptive
        if selected is not None:
            self.info["_selected_plan"] = selected
            self.record["selection_reason"] = "verified_alternative_drop_slot"
            return selected["color"], self.info
        self.record["terminal_category"] = ("planning_work_budget_exhausted"
            if budget_paths(self.record) else "no_verified_executable_action")
        return None, self.info


def configure_task_search(frozen_main, main_v2, taskfix, parent7, policy=None):
    """Install only in the new R2 process; frozen files remain unchanged."""
    engine = TaskSearchEngine(frozen_main, main_v2, taskfix, parent7, policy)
    frozen_main.choose_target = engine.choose_target
    return engine
