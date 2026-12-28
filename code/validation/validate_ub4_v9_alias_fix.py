"""Deterministic reproduction of the seed-81119 terminal red-plan defect."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

import main_ub4_9
from nav_ub4_9 import AliasSafeGridMap, ParentGridMap


ROOT = Path(__file__).resolve().parent
OUTPUT = (ROOT / "output" / "research" / "data" /
          "ub4_v9_alias_fix_validation.json")
START_XY = (-0.6773644818626843, 0.14857092469636624)
START_YAW = 2.4680442840773025
POSITIONS = {
    "red": (0.3212145103583165, 0.5247522295255255),
    "blue": (-0.4536845786356807, 0.46582425025221635),
    "yellow": (-0.4454505142274407, 0.6641320069593388),
}
PICK_SPOTS = (
    (0.3212145103583165, 0.9247522295255255),
    (0.3212145103583165, 0.9447522295255255),
    (0.6181993584566665, 0.8217370776238755),
    (0.6040572228329355, 0.8075949420001445),
)
COUNTERFACTUAL_START_XY = (START_XY[0], START_XY[1] - 0.02)


def _map(cls, env):
    zone = tuple(float(v) for v in env.place_pos()[:2])
    profile = env.mechanics_profile(
        nominal_speed_mps=0.18, nominal_turn_rate_rps=0.65,
        uncertainty_enabled=True)
    gmap = cls(mechanics=profile)
    gmap.add_obstacles([
        (*xy, main_ub4_9.frozen_main._block_obstacle_radius(xy, zone), color)
        for color, xy in POSITIONS.items()
    ])
    return gmap


def main():
    env = main_ub4_9.frozen_main.SimEnv(render=False)
    for color, xy in POSITIONS.items():
        block_slice = env.block_qpos[color]
        env.data.qpos[block_slice.start:block_slice.start + 3] = [
            xy[0], xy[1], 0.03]
        env.data.qvel[env.block_qvel[color]] = 0.0
    chassis_z = float(env.data.qpos[env.chassis_qpos.start + 2])
    half = START_YAW * 0.5
    env.data.qpos[env.chassis_qpos] = np.asarray([
        START_XY[0], START_XY[1], chassis_z,
        np.cos(half), 0.0, 0.0, np.sin(half)])
    env.data.qvel[env.chassis_qvel] = 0.0
    mujoco.mj_forward(env.model, env.data)

    parent = _map(ParentGridMap, env)
    candidate = _map(AliasSafeGridMap, env)
    rows = []
    for spot in PICK_SPOTS:
        parent_path = parent.plan(
            START_XY, spot, START_YAW, planner="ustable")
        parent_info = dict(parent.last_plan_info or {})
        candidate_path = candidate.plan(
            START_XY, spot, START_YAW, planner="ustable")
        candidate_info = dict(candidate.last_plan_info or {})
        rows.append({
            "spot_xy": list(spot),
            "parent_path_found": parent_path is not None,
            "parent_info": parent_info,
            "candidate_path_found": candidate_path is not None,
            "candidate_info": candidate_info,
        })
    counterfactual_parent_path = parent.plan(
        COUNTERFACTUAL_START_XY, PICK_SPOTS[0], START_YAW,
        planner="ustable")
    counterfactual_parent_info = dict(parent.last_plan_info or {})
    coarse = AliasSafeGridMap._UNCERTAINTY_COARSE_RES_M
    coarse_start = (
        candidate.xmin + round((START_XY[0] - candidate.xmin) / coarse) * coarse,
        candidate.ymin + round((START_XY[1] - candidate.ymin) / coarse) * coarse,
    )
    checks = {
        "continuous_start_free": bool(candidate.free(*START_XY)),
        "coarse_start_occupied": bool(not candidate.free(*coarse_start)),
        "parent_rejects_all_four": all(
            not row["parent_path_found"] for row in rows),
        "parent_has_zero_mechanics_rejections": all(
            int(row["parent_info"].get("mechanics_rejections", -1)) == 0
            for row in rows),
        "candidate_recovers_all_four": all(
            row["candidate_path_found"] for row in rows),
        "candidate_routes_pass_original_mechanics_gate": all(
            bool(row["candidate_info"].get("route_mechanics", {}).get(
                "feasible", False)) for row in rows),
        "candidate_marks_alias_recovery": all(
            bool(row["candidate_info"].get(
                "coarse_start_alias_recovered", False)) for row in rows),
        "counterfactual_start_is_free": bool(
            parent.free(*COUNTERFACTUAL_START_XY)),
        "counterfactual_parent_finds_route": (
            counterfactual_parent_path is not None),
        "counterfactual_has_zero_mechanics_rejections": int(
            counterfactual_parent_info.get(
                "mechanics_rejections", -1)) == 0,
    }
    payload = {
        "schema_version": 1,
        "case": "seed81119_post_yellow_blue_red_pick",
        "start_xy": list(START_XY),
        "start_yaw_rad": START_YAW,
        "coarse_start_xy": list(coarse_start),
        "start_physical_clearance_m": float(
            candidate.physical_clearance(*START_XY)),
        "counterfactual": {
            "change": "start_y_minus_0.02_m_only",
            "start_xy": list(COUNTERFACTUAL_START_XY),
            "path_found": counterfactual_parent_path is not None,
            "parent_info": counterfactual_parent_info,
        },
        "safety_thresholds_changed": False,
        "passed": all(checks.values()),
        "checks": checks,
        "routes": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
