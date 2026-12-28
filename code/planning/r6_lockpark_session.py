"""Locked geometric page-0 set plus D/N search equalization for r6lp.

Does not edit frozen R6/U-B4.4. Default --method r6 is unchanged.
D and N share astar_uncertainty, expansion cap, speed-scale search, and
recovery entries. Only uncertainty_enabled differs. G stays geometric A*.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from exact_zero_turn_r6 import ExactCurrentPoseNoRotationMixin
from task_manipulation_r6 import R6TaskSession

PAGE0_SPOTS = 2
XY_DECIMALS = 4
SHARED_MAX_EXPANSIONS = 250000
SPEED_SCALES = (1.0, 0.85, 0.70, 0.55, 0.40)
PACK_REVISION = "r6lp_v3_equal_recovery_20261127"
PACK_ROLE = "single_factor_uncertainty_on_locked_xy_and_shared_search"

DN_EQUALIZED = (
    "D/N route search is astar_uncertainty (N remaps stable→ustable)",
    "D/N max_expansions_per_pass=250000 (production ustable is 80000; this run uses the shared larger cap)",
    "D/N final_turn and route primitives use fastest_feasible_primitive on (1.0, 0.85, 0.70, 0.55, 0.40)",
    "N assesses those scales with uncertainty_enabled=False; D with True",
    "phase-lattice extra search is disabled for D and N (was D-only via uncertainty_enabled)",
    "legacy body-axis exit uses the same entry for D and N (planner remapped stable→ustable at mixin)",
    "R5 refined escape already shares astar_uncertainty; each arm still uses its own mechanics gate",
)

DN_NOT_EQUALIZED = (
    "G remains geometric A* and is not in the D–N factor",
)

FACTOR_SCOPE = (
    "uncertainty_enabled changes both feasibility bounds (envelope constraints) and risk_cost (ranking/exposure)",
    "this pack measures the uncertainty module as a whole, not safety bounds alone",
)

EXECUTION_LOCK = {
    "filter": True,
    "allow": {},
    "dropped": [],
    "arrivals": [],
    "equalization_installed": False,
    "recovery_equalization_installed": False,
    "recovery_counts": {
        "phase_lattice_extra_search_calls": 0,
        "phase_lattice_extra_search_triggered": 0,
        "legacy_exit_calls": 0,
        "legacy_exit_triggered": 0,
        "legacy_exit_accepted": 0,
    },
    "recovery_events": [],
}


def wrap_angle(angle):
    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


def xy_key(point):
    if point is None:
        return None
    return (round(float(point[0]), XY_DECIMALS), round(float(point[1]), XY_DECIMALS))


def compact_ranked(ranked):
    rows = []
    for index, item in enumerate(ranked, start=1):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        score, spot = item[0], item[1]
        rows.append({
            "id": f"geo{index}",
            "rank": index,
            "score": None if score is None else float(score),
            "xy": [float(spot[0]), float(spot[1])],
            "page": 0 if index <= PAGE0_SPOTS else 1,
        })
    return rows


def page0_fingerprint(rows):
    return [{"id": item["id"], "xy": item["xy"]} for item in rows if item.get("page") == 0]


def catalog_id(spot):
    key = xy_key(spot)
    for allow in EXECUTION_LOCK["allow"].values():
        if key in allow:
            return allow[key]
    return None


def register_page0(target, ranked):
    rows = compact_ranked(ranked)
    allow = {xy_key(item["xy"]): item["id"] for item in rows if item["page"] == 0}
    EXECUTION_LOCK["allow"][xy_key(target)] = allow
    return rows, allow


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_root():
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        session = candidate / "code" / "planning" / "r6_lockpark_session.py"
        entry = candidate / "code" / "entrypoints" / "main_ub4_9_r6_lockpark.py"
        if session.is_file() and entry.is_file():
            return candidate
    return None


def pack_identity():
    root = project_root()
    if root is None:
        raise FileNotFoundError("r6lp organized sources not found")
    session_path = root / "code" / "planning" / "r6_lockpark_session.py"
    entry_path = root / "code" / "entrypoints" / "main_ub4_9_r6_lockpark.py"
    return {
        "pack_revision": PACK_REVISION,
        "role": PACK_ROLE,
        "session_sha256": file_sha(session_path),
        "entry_sha256": file_sha(entry_path),
        "session_bytes": session_path.stat().st_size,
        "entry_bytes": entry_path.stat().st_size,
    }


def _bump(name, amount=1):
    counts = EXECUTION_LOCK["recovery_counts"]
    counts[name] = int(counts.get(name) or 0) + amount


def _record_recovery(kind, *, triggered, accepted=False, **extra):
    if not triggered and not accepted:
        return
    event = {"kind": kind, "triggered": bool(triggered), "accepted": bool(accepted)}
    event.update(extra)
    log = EXECUTION_LOCK["recovery_events"]
    log.append(event)
    del log[:-64]


def install_dn_search_equalization():
    import nav
    from legacy_body_axis_exit_r6 import BodyAxisLegacyEscapeMixin
    from nav_phase_lattice_r6 import PhaseLatticeGridMap

    original_u = nav.GridMap.astar_uncertainty
    original_plan = nav.GridMap.plan
    original_legacy = BodyAxisLegacyEscapeMixin.plan

    def astar_uncertainty(self, start_xy, goal_xy, start_yaw,
                          constraint_mode="full",
                          max_expansions=SHARED_MAX_EXPANSIONS):
        path = original_u(
            self, start_xy, goal_xy, start_yaw,
            constraint_mode=constraint_mode,
            max_expansions=SHARED_MAX_EXPANSIONS)
        info = self.last_plan_info if isinstance(self.last_plan_info, dict) else {}
        expanded = info.get("expanded")
        info["max_expansions_per_pass"] = SHARED_MAX_EXPANSIONS
        info["shared_search"] = "astar_uncertainty"
        info["budget_exhausted"] = bool(
            path is None and isinstance(expanded, (int, float))
            and expanded >= SHARED_MAX_EXPANSIONS)
        self.last_plan_info = info
        return path

    def plan(self, start_xy, goal_xy, start_yaw=0.0, planner="astar", goal_yaw=None):
        if planner == "stable":
            planner = "ustable"
        return original_plan(
            self, start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)

    def phase_plan(self, start_xy, goal_xy, start_yaw=0.0, planner="astar", goal_yaw=None):
        if planner == "stable":
            planner = "ustable"
        path = super(PhaseLatticeGridMap, self).plan(
            start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)
        info = dict(self.last_plan_info) if isinstance(self.last_plan_info, dict) else {}
        info["phase_lattice_extra_search"] = "disabled_shared_dn_rule"
        info["phase_lattice_triggered"] = False
        self.last_plan_info = info
        _bump("phase_lattice_extra_search_calls")
        return path

    def legacy_plan(self, start_xy, goal_xy, start_yaw=0.0, planner="astar", goal_yaw=None):
        caller = planner
        if planner == "stable":
            planner = "ustable"
        before = len(getattr(self, "legacy_exit_queries", []) or [])
        path = original_legacy(
            self, start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)
        info = dict(self.last_plan_info) if isinstance(self.last_plan_info, dict) else {}
        after = len(getattr(self, "legacy_exit_queries", []) or [])
        triggered = after > before
        accepted = info.get("actual_empty_body_axis_legacy_exit") is not None
        info["legacy_exit_entry"] = "shared_dn_remap_stable_to_ustable"
        info["legacy_exit_triggered"] = bool(triggered)
        info["legacy_exit_accepted"] = bool(accepted)
        info["legacy_exit_caller_planner"] = caller
        self.last_plan_info = info
        _bump("legacy_exit_calls")
        if triggered:
            _bump("legacy_exit_triggered")
        if accepted:
            _bump("legacy_exit_accepted")
        _record_recovery(
            "legacy_body_axis_exit",
            triggered=triggered,
            accepted=accepted,
            rule="shared_dn_remap_stable_to_ustable",
            caller_planner=caller,
            used_planner=planner,
        )
        return path

    nav.GridMap.astar_uncertainty = astar_uncertainty
    nav.GridMap.plan = plan
    PhaseLatticeGridMap.plan = phase_plan
    BodyAxisLegacyEscapeMixin.plan = legacy_plan
    EXECUTION_LOCK["equalization_installed"] = True
    EXECUTION_LOCK["recovery_equalization_installed"] = True
    return True


def install_execution_parking_lock(frozen_main, extra_modules=()):
    original = frozen_main._parking_candidates

    def wrapped(env, gmap, target_xy, *args, **kwargs):
        rows = original(env, gmap, target_xy, *args, **kwargs)
        allowed = EXECUTION_LOCK["allow"].get(xy_key(target_xy))
        if not EXECUTION_LOCK["filter"] or not allowed:
            return rows
        kept, dropped = [], []
        for item in rows:
            spot = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else None
            if xy_key(spot) in allowed:
                kept.append(item)
            else:
                dropped.append({
                    "xy": None if spot is None else [float(spot[0]), float(spot[1])],
                    "id": catalog_id(spot),
                })
        if dropped:
            EXECUTION_LOCK["dropped"].append({
                "target_xy": [float(target_xy[0]), float(target_xy[1])],
                "dropped": dropped,
            })
        return kept

    frozen_main._parking_candidates = wrapped
    for module in extra_modules:
        if hasattr(module, "_frozen_parking_candidates"):
            module._frozen_parking_candidates = wrapped
        if getattr(module, "_parking_candidates", None) is original:
            module._parking_candidates = wrapped
    return wrapped


def install_arrival_log(frozen_main):
    original = frozen_main.navigate_to

    def wrapped(env, driver, target_xy, *args, **kwargs):
        result = original(env, driver, target_xy, *args, **kwargs)
        try:
            if isinstance(result, tuple) and len(result) >= 2:
                spot, ok = result[0], result[1]
            else:
                spot, ok = None, False
            pos, yaw = env.chassis_pose()
            planned = None if spot is None else [float(spot[0]), float(spot[1])]
            info = {}
            grid = getattr(driver, "gmap", None)
            if grid is not None and isinstance(getattr(grid, "last_plan_info", None), dict):
                info = {
                    "expanded": grid.last_plan_info.get("expanded"),
                    "max_expansions_per_pass": grid.last_plan_info.get("max_expansions_per_pass"),
                    "budget_exhausted": grid.last_plan_info.get("budget_exhausted"),
                    "recommended_speed_scale": grid.last_plan_info.get("recommended_speed_scale"),
                    "planner": grid.last_plan_info.get("planner"),
                    "legacy_exit_triggered": grid.last_plan_info.get("legacy_exit_triggered"),
                    "legacy_exit_accepted": grid.last_plan_info.get("legacy_exit_accepted"),
                    "phase_lattice_extra_search": grid.last_plan_info.get("phase_lattice_extra_search"),
                }
            EXECUTION_LOCK["arrivals"].append({
                "target_xy": [float(target_xy[0]), float(target_xy[1])],
                "planned_spot_xy": planned,
                "planned_spot_id": catalog_id(planned),
                "ok": bool(ok),
                "actual_xy": [float(pos[0]), float(pos[1])],
                "actual_yaw_rad": float(yaw),
                "xy_error_m": None if planned is None else float(
                    math.hypot(pos[0] - planned[0], pos[1] - planned[1])),
                "search": info,
            })
        except (TypeError, ValueError, AttributeError, IndexError):
            pass
        return result

    frozen_main.navigate_to = wrapped
    return wrapped


class LockParkSession(R6TaskSession):
    def parking(self, grid, target, start, yaw, *, arm_limit=55., fast=False):
        previous = grid.mechanics
        previous_filter = EXECUTION_LOCK["filter"]
        EXECUTION_LOCK["filter"] = False
        try:
            if hasattr(grid, "set_mechanics"):
                grid.set_mechanics(None)
            else:
                grid.mechanics = None
            ranked = super().parking(
                grid, target, start, yaw, arm_limit=arm_limit, fast=False)
        finally:
            if hasattr(grid, "set_mechanics"):
                grid.set_mechanics(previous)
            else:
                grid.mechanics = previous
            EXECUTION_LOCK["filter"] = previous_filter
        rows, _allow = register_page0(target, ranked)
        page0_rows = [item for item in rows if item["page"] == 0]
        ledger = self.record.setdefault("locked_parking", {
            "generator": "geometry_astar_mechanics_none_full_rank_then_page0",
            "page0_spots": PAGE0_SPOTS,
            "queries": [],
        })
        ledger["queries"].append({
            "target_xy": [float(target[0]), float(target[1])],
            "start_xy": [float(start[0]), float(start[1])],
            "start_yaw_rad": float(yaw),
            "arm_limit_deg": float(arm_limit),
            "caller_fast": bool(fast),
            "ranked": rows,
            "page0": page0_rows,
            "page0_fingerprint": page0_fingerprint(rows),
            "page0_xy": [item["xy"] for item in page0_rows],
            "page0_ids": [item["id"] for item in page0_rows],
        })
        return list(ranked[:PAGE0_SPOTS])

    def plan(self, grid, start, goal, yaw, planner, stage, goal_yaw=None, _raw=None):
        use = "ustable" if planner == "stable" else planner
        path = super().plan(grid, start, goal, yaw, use, stage, goal_yaw=goal_yaw, _raw=_raw)
        info = deepcopy_info(grid.last_plan_info)
        telemetry = self.record.setdefault("lockpark_search", [])
        telemetry.append({
            "stage": stage,
            "caller_planner": planner,
            "used_planner": use,
            "goal_xy": [float(goal[0]), float(goal[1])],
            "path_found": path is not None,
            "expanded": None if not info else info.get("expanded"),
            "max_expansions_per_pass": None if not info else info.get("max_expansions_per_pass"),
            "budget_exhausted": None if not info else info.get("budget_exhausted"),
            "recommended_speed_scale": None if not info else info.get("recommended_speed_scale"),
            "mechanics_rejections": None if not info else info.get("mechanics_rejections"),
            "phase_lattice_extra_search": None if not info else info.get("phase_lattice_extra_search"),
            "legacy_exit_triggered": None if not info else info.get("legacy_exit_triggered"),
            "legacy_exit_accepted": None if not info else info.get("legacy_exit_accepted"),
        })
        return path

    def final_turn(self, grid, path_yaw, goal_yaw, planner, stage):
        binding = self._no_rotation_binding(grid, path_yaw, goal_yaw, planner, stage)
        if binding is not None:
            return ExactCurrentPoseNoRotationMixin.final_turn(
                self, grid, path_yaw, goal_yaw, planner, stage)
        if planner not in ("stable", "ustable", "zmp") or grid.mechanics is None:
            return True
        angle = float((goal_yaw - path_yaw + math.pi) % (2.0 * math.pi) - math.pi)
        scale, assessment = grid.mechanics.fastest_feasible_primitive(
            0., angle, pivot=True, speed_scales=SPEED_SCALES)
        detail = self.primitive_detail(assessment, 0., angle, True)
        self.trace.append({
            "stage": stage, "speed_scale": float(scale),
            "speed_scales": list(SPEED_SCALES),
            "caller_planner": planner,
            "uncertainty_enabled": bool(getattr(grid.mechanics, "uncertainty_enabled", None)),
            "assessment": detail,
        })
        return bool(assessment.feasible)

    def adaptive(self, positions, zone, colors, start, yaw):
        diagnostics = {
            "attempted": False,
            "skipped": "locked_page0_xy_set",
            "reason": "alternative_drop_slots_rebuild_parking_candidates",
        }
        return None, diagnostics


def deepcopy_info(info):
    if not isinstance(info, dict):
        return {}
    row = {}
    for key in (
        "expanded", "max_expansions_per_pass", "budget_exhausted",
        "recommended_speed_scale", "mechanics_rejections", "planner",
        "corridor_used", "accepted",
        "phase_lattice_extra_search", "phase_lattice_triggered",
        "legacy_exit_triggered", "legacy_exit_accepted", "legacy_exit_entry",
    ):
        if key in info:
            row[key] = info[key]
    return row
