"""Contract, scope, and alias-safety validation for U-B4.9-R1."""
from __future__ import annotations

import inspect
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from main_ub4_7 import frozen_main
from nav import GridMap
from nav_ub4_9 import AliasSafeGridMap, ParentGridMap
from nav_ub4_9_release import ReleaseAliasSafeGridMap


ROOT = Path(__file__).resolve().parent
PROTOCOL = (ROOT / "output" / "research" / "data" /
            "ub4_v9_paired_holdout_protocol.json")
OUTPUT = (ROOT / "output" / "research" / "data" /
          "ub4_v9_release_validation.json")


def _profile():
    env = frozen_main.SimEnv(render=False)
    return env.mechanics_profile(
        nominal_speed_mps=0.18,
        nominal_turn_rate_rps=0.65,
        uncertainty_enabled=True,
    )


def _parameters(method):
    rows = []
    for parameter in inspect.signature(method).parameters.values():
        default = parameter.default
        if default is inspect.Parameter.empty:
            default = "<required>"
        rows.append((parameter.name, parameter.kind.name, default))
    return rows


def _raises_value_error(callable_):
    try:
        callable_()
    except ValueError:
        return True
    return False


def _same_path(first, second):
    if first is None or second is None:
        return first is None and second is None
    return (len(first) == len(second) and
            np.allclose(np.asarray(first), np.asarray(second),
                        rtol=0.0, atol=1e-12))


def _challenge_rows(profile, cases):
    rows = []
    for case in cases:
        obstacle = (*case["obstacle_xy"], case["obstacle_radius_m"],
                    "challenge_block")
        maps = {
            "parent": ParentGridMap(mechanics=profile),
            "candidate": AliasSafeGridMap(mechanics=profile),
            "release": ReleaseAliasSafeGridMap(mechanics=profile),
        }
        for gmap in maps.values():
            gmap.add_obstacles([obstacle])
        start = tuple(case["start_xy"])
        goal = tuple(case["goal_xy"])
        paths = {
            name: gmap.plan(
                start, goal, case["start_yaw_rad"], planner="ustable")
            for name, gmap in maps.items()
        }
        release_info = dict(maps["release"].last_plan_info or {})
        route = release_info.get("route_mechanics") or {}
        rows.append({
            "case_id": case["case_id"],
            "parent_found": paths["parent"] is not None,
            "candidate_found": paths["candidate"] is not None,
            "release_found": paths["release"] is not None,
            "candidate_release_path_equal": _same_path(
                paths["candidate"], paths["release"]),
            "release_alias_triggered": bool(
                release_info.get("coarse_start_alias_triggered")),
            "release_escape_found": bool(
                release_info.get("coarse_start_alias_escape_found")),
            "release_mechanics_accepted": bool(
                release_info.get(
                    "coarse_start_alias_mechanics_accepted")),
            "release_alias_recovered": bool(
                release_info.get("coarse_start_alias_recovered")),
            "release_route_feasible": bool(route.get("feasible", False)),
            "release_max_safety_utilization": (
                float(route["max_safety_utilization"])
                if route.get("max_safety_utilization") is not None else None),
        })
    return rows


def _nonalias_rows(profile, count=100):
    rng = np.random.default_rng(20261014)
    rows = []
    attempts = 0
    while len(rows) < count and attempts < 5000:
        attempts += 1
        start = tuple(float(value) for value in rng.uniform(-1.05, 1.05, 2))
        goal = tuple(float(value) for value in rng.uniform(-1.05, 1.05, 2))
        yaw = float(rng.uniform(-math.pi, math.pi))
        parent = ParentGridMap(mechanics=profile)
        release = ReleaseAliasSafeGridMap(mechanics=profile)
        coarse = release._UNCERTAINTY_COARSE_RES_M
        coarse_start = (
            release.xmin + round((start[0] - release.xmin) / coarse) * coarse,
            release.ymin + round((start[1] - release.ymin) / coarse) * coarse,
        )
        if (not parent.free(*start) or not parent.free(*goal) or
                not parent.free(*coarse_start)):
            continue
        parent_path = parent.astar_uncertainty(start, goal, yaw)
        release_path = release.astar_uncertainty(start, goal, yaw)
        parent_info = dict(parent.last_plan_info or {})
        release_info = dict(release.last_plan_info or {})
        rows.append({
            "query": len(rows) + 1,
            "path_equal": _same_path(parent_path, release_path),
            "expanded_equal": (
                parent_info.get("expanded") == release_info.get("expanded")),
            "mechanics_rejections_equal": (
                parent_info.get("mechanics_rejections") ==
                release_info.get("mechanics_rejections")),
            "recommended_speed_scale_equal": (
                parent_info.get("recommended_speed_scale", 1.0) ==
                release_info.get("recommended_speed_scale", 1.0)),
            "release_alias_triggered": bool(
                release_info.get("coarse_start_alias_triggered")),
        })
    if len(rows) != count:
        raise RuntimeError(f"only constructed {len(rows)}/{count} queries")
    return rows


def _find_low_clearance_alias(profile):
    # The real 20 mm occupancy grid includes a 40 mm planning inflation, so
    # a fine-grid-free alias start is already well outside the 12 mm physical
    # guard.  This controlled subclass exercises the fail-closed branch
    # directly without pretending such a geometry was sampled naturally.
    class SyntheticLowClearanceMap(ReleaseAliasSafeGridMap):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.synthetic_start = (0.019, 0.019)

        def free(self, x, y):
            if math.dist((float(x), float(y)), self.synthetic_start) < 1e-9:
                return True
            coarse = self._UNCERTAINTY_COARSE_RES_M
            coarse_start = (
                self.xmin + round(
                    (self.synthetic_start[0] - self.xmin) / coarse) * coarse,
                self.ymin + round(
                    (self.synthetic_start[1] - self.ymin) / coarse) * coarse,
            )
            if math.dist((float(x), float(y)), coarse_start) < 1e-9:
                return False
            return True

        def physical_clearance(self, x, y):
            return 0.005

    gmap = SyntheticLowClearanceMap(mechanics=profile)
    path = gmap.astar_uncertainty(
        gmap.synthetic_start, (1.05, 1.05), 0.0)
    return {
        "found_case": True,
        "case_role": "controlled_branch_test",
        "clearance_m": 0.005,
        "path_rejected": path is None,
        "failure_reason": (gmap.last_plan_info or {}).get("failure_reason"),
    }


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    cases = protocol["challenge_design"]["cases"]
    profile = _profile()

    parent_parameters = _parameters(GridMap.astar_uncertainty)
    release_parameters = _parameters(
        ReleaseAliasSafeGridMap.astar_uncertainty)
    challenge_rows = _challenge_rows(profile, cases)
    nonalias_rows = _nonalias_rows(profile)

    first = cases[0]
    obstacle = (*first["obstacle_xy"], first["obstacle_radius_m"],
                "contract_block")
    alias_without_mechanics = ReleaseAliasSafeGridMap(mechanics=None)
    alias_without_mechanics.add_obstacles([obstacle])
    alias_with_mechanics = ReleaseAliasSafeGridMap(mechanics=profile)
    alias_with_mechanics.add_obstacles([obstacle])
    start = tuple(first["start_xy"])
    goal = tuple(first["goal_xy"])
    yaw = float(first["start_yaw_rad"])

    positional_path = alias_with_mechanics.astar_uncertainty(
        start, goal, yaw, "full", 80000)
    invalid_checks = {
        "none_mechanics_alias_raises_value_error": _raises_value_error(
            lambda: alias_without_mechanics.astar_uncertainty(
                start, goal, yaw)),
        "invalid_mode_alias_raises_value_error": _raises_value_error(
            lambda: alias_with_mechanics.astar_uncertainty(
                start, goal, yaw, "invalid_mode")),
        "parent_style_positional_call_succeeds": positional_path is not None,
    }
    nonfinite = ReleaseAliasSafeGridMap(mechanics=profile)
    nonfinite_path = nonfinite.astar_uncertainty(
        (float("nan"), 0.0), goal, yaw)
    invalid_checks["nonfinite_start_fails_closed"] = (
        nonfinite_path is None and
        (nonfinite.last_plan_info or {}).get("failure_reason") ==
        "nonfinite_or_malformed_endpoint")

    low_clearance = _find_low_clearance_alias(profile)
    checks = {
        "parent_parameter_contract_restored": (
            parent_parameters == release_parameters),
        "default_search_budget_is_80000": (
            inspect.signature(
                ReleaseAliasSafeGridMap.astar_uncertainty).parameters[
                    "max_expansions"].default == 80000),
        "all_contract_checks_pass": all(invalid_checks.values()),
        "all_12_candidate_paths_preserved": all(
            row["candidate_release_path_equal"] for row in challenge_rows),
        "all_12_alias_cases_recovered": all(
            row["release_alias_recovered"] for row in challenge_rows),
        "all_12_routes_pass_mechanics": all(
            row["release_route_feasible"] and
            row["release_max_safety_utilization"] <= 1.0
            for row in challenge_rows),
        "all_100_nonalias_paths_equal_parent": all(
            row["path_equal"] for row in nonalias_rows),
        "all_100_nonalias_diagnostics_equal_parent": all(
            row["expanded_equal"] and row["mechanics_rejections_equal"] and
            row["recommended_speed_scale_equal"] and
            not row["release_alias_triggered"]
            for row in nonalias_rows),
        "low_clearance_alias_fails_closed": bool(
            low_clearance.get("found_case") and
            low_clearance.get("path_rejected") and
            low_clearance.get("failure_reason") ==
            "coarse_start_alias_insufficient_physical_clearance"),
    }
    payload = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "release": "U-B4.9-R1",
        "scientific_method": "U-B4.9",
        "parent_parameters": parent_parameters,
        "release_parameters": release_parameters,
        "invalid_input_checks": invalid_checks,
        "low_clearance_adversarial_case": low_clearance,
        "challenge_rows": challenge_rows,
        "nonalias_query_count": len(nonalias_rows),
        "formal_checks": checks,
        "passed": all(checks.values()),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "passed": payload["passed"],
        "formal_checks": checks,
    }, ensure_ascii=False, indent=2))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
