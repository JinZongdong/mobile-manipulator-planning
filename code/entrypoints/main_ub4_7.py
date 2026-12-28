"""U-B4.7 development entry point for the completed execution feedback loop.

The candidate inherits the frozen U-B4.4 mechanics core and the promoted
U-B4.6 task-layer recovery.  It changes only execution-feedback integration
and reporting; frozen sources and sealed results remain untouched.
"""
from __future__ import annotations

import json
import time

import numpy as np

import main_v6_taskfix
from config import AUTO_DROP_OFFSETS, BLOCK_HALF, PLACE_SUCCESS_RADIUS
from execution_observation_ub4_7 import (
    ObservationControllerMixin, ObservationPerceptionMixin,
    PayloadSafetyEnvMixin)
from nav_ub4_7 import ClosedLoopKinematicDriver


main_v2 = main_v6_taskfix.main_v2
frozen_main = main_v6_taskfix.frozen_main
_u_b4_6_writer = frozen_main.write_report
_u_b4_6_choose_target = frozen_main.choose_target
_u_b4_6_run_single = frozen_main._run_single
_u_b4_6_env = frozen_main.SimEnv
_u_b4_6_perception = frozen_main.Perception
_u_b4_6_controller = frozen_main.Controller
_terminal_task_events = []


_ALTERNATIVE_DROP_OFFSETS = (
    (-0.10, -0.06), (0.00, -0.08), (0.00, 0.11),
    (-0.05, -0.12), (0.05, -0.12), (-0.12, 0.00),
    (0.12, 0.00), (-0.10, 0.07), (0.10, 0.07),
    (-0.06, 0.11), (0.06, 0.11),
)
_ALTERNATIVE_DROP_TOTAL_BUDGET_S = 120.0
_ALTERNATIVE_DROP_CANDIDATE_BUDGET_S = 45.0


class U_B4_7SimEnv(PayloadSafetyEnvMixin, _u_b4_6_env):
    """Frozen U-B4.6 dynamics plus a latched payload-loss control event."""


class U_B4_7Perception(ObservationPerceptionMixin, _u_b4_6_perception):
    """Frozen RGB detector exposed through a timestamped control interface."""


class U_B4_7Controller(ObservationControllerMixin, _u_b4_6_controller):
    """Frozen manipulation controller with observation and payload aborts."""


def _summarize_terminal_planning(info):
    info = dict(info or {})
    full = dict(info.get("_full_search") or {})
    geometric = dict(info.get("_geometric_search") or {})
    rolling = dict(info.get("_rolling_mechanics_recovery") or {})
    expanded = dict(info.get("_expanded_task_recovery") or {})
    adaptive = dict(info.get("_adaptive_drop_slot_recovery") or {})
    available = rolling.get("available")
    if available == []:
        category = "perception_no_available_target"
    elif full.get("timed_out") or expanded.get("budget_exhausted"):
        category = "planning_budget_exhausted"
    elif rolling.get("rejections") or expanded.get("colors"):
        category = "no_mechanics_verified_action"
    elif not geometric.get("complete", True):
        category = "no_complete_geometric_sequence"
    else:
        category = "no_executable_task_action"
    return {
        "event": "task_planner_returned_no_action",
        "category": category,
        "full_search": full,
        "geometric_search": geometric,
        "rolling_recovery": rolling,
        "expanded_recovery": expanded,
        "adaptive_drop_recovery": adaptive,
    }


def _choose_target_ub4_7(env, per, args, done, failed):
    target, info = _u_b4_6_choose_target(env, per, args, done, failed)
    if target is None and args.task_planner == "full":
        recovered, recovery = _recover_with_alternative_drop_slot(
            env, per, args, done, failed)
        info = dict(info or {})
        info["_adaptive_drop_slot_recovery"] = recovery
        if recovered is not None:
            info["_selected_plan"] = recovered
            print("[task-feedback] 固定落点不可执行，改用已通过完整复验的"
                  f"备用落点搬运【{recovered['color']}】")
            return recovered["color"], info
    if target is None and args.task_planner == "full":
        event = _summarize_terminal_planning(info)
        event.update({
            "done": sorted(done),
            "failed": sorted(failed),
            "remaining": sorted(
                color for color in ("red", "blue", "yellow")
                if color not in done and color not in failed),
        })
        _terminal_task_events.append(event)
        print("[task-feedback] 无动作终止类别=" + event["category"])
    return target, info


def _recover_with_alternative_drop_slot(env, per, args, done, failed):
    """Search free positions inside the goal zone without relaxing any gate."""
    recovery_started = time.perf_counter()
    colors = ("red", "blue", "yellow")
    remaining = [
        color for color in colors if color not in done and color not in failed]
    rgb = None if args.no_render else env.render()
    positions = {}
    for color in colors:
        if args.no_render:
            point = env.block_pos(color)
            positions[color] = (float(point[0]), float(point[1]))
        else:
            located = per.locate(rgb, color)
            if located is not None:
                positions[color] = (float(located[0]), float(located[1]))
    remaining = [color for color in remaining if color in positions]
    zone = (np.asarray(env.place_pos()[:2], dtype=float) if args.no_render else
            np.asarray(per.fixed_zone_xy, dtype=float))
    chassis, yaw = env.chassis_pose()
    start_xy = (float(chassis[0]), float(chassis[1]))
    occupied = [
        np.asarray(positions[color], dtype=float)
        for color in done if color in positions]
    minimum_separation = float(2.0 * BLOCK_HALF + 0.015)
    maximum_offset = float(PLACE_SUCCESS_RADIUS - BLOCK_HALF - 0.005)
    deadline = time.perf_counter() + _ALTERNATIVE_DROP_TOTAL_BUDGET_S
    diagnostics = {
        "attempted": True,
        "remaining": list(remaining),
        "minimum_block_separation_m": minimum_separation,
        "maximum_zone_offset_m": maximum_offset,
        "total_budget_s": _ALTERNATIVE_DROP_TOTAL_BUDGET_S,
        "per_candidate_budget_s": _ALTERNATIVE_DROP_CANDIDATE_BUDGET_S,
        "candidates": [],
    }
    accepted = []
    for color in remaining:
        default = np.asarray(AUTO_DROP_OFFSETS[color], dtype=float)
        offsets = {
            tuple(float(v) for v in item)
            for item in _ALTERNATIVE_DROP_OFFSETS
            if np.linalg.norm(item) <= maximum_offset + 1e-12 and
            not np.allclose(item, default)
        }
        drop_map = frozen_main.GridMap(mechanics=None)
        drop_map.add_obstacles([
            (*point, frozen_main._block_obstacle_radius(point, zone), name)
            for name, point in positions.items() if name != color
        ])
        accessibility = {}
        for offset in offsets:
            drop_xy = zone + np.asarray(offset, dtype=float)
            try:
                parking = main_v6_taskfix._parking_candidates(
                    env, drop_map, drop_xy, start_xy, yaw,
                    planner_mode="astar", full_collision_check=True,
                    fast_search=True)
                accessibility[offset] = {
                    "parking_candidate_count": len(parking),
                    "best_geometric_cost": (
                        float(parking[0][0]) if parking else None),
                }
            except (ArithmeticError, FloatingPointError, ValueError) as exc:
                accessibility[offset] = {
                    "parking_candidate_count": 0,
                    "best_geometric_cost": None,
                    "screen_error": type(exc).__name__,
                }

        def slot_priority(offset):
            drop_xy = zone + np.asarray(offset, dtype=float)
            clearance = min(
                (float(np.linalg.norm(drop_xy - point))
                 for point in occupied),
                default=float("inf"))
            default_distance = float(np.linalg.norm(
                np.asarray(offset, dtype=float) - default))
            access = accessibility[offset]
            candidate_count = int(access["parking_candidate_count"])
            best_cost = access["best_geometric_cost"]
            # Goal occupancy caused the original no-action state.  Testing the
            # slots with a cheap collision-aware parking solution first avoids
            # spending the mechanics budget on geometrically poor approaches.
            return (-candidate_count,
                    float("inf") if best_cost is None else float(best_cost),
                    -clearance, default_distance, tuple(offset))

        offsets = sorted(offsets, key=slot_priority)
        for candidate_rank, offset in enumerate(offsets, start=1):
            if time.perf_counter() >= deadline:
                diagnostics["budget_exhausted"] = True
                break
            drop_xy = zone + np.asarray(offset, dtype=float)
            clearance = min(
                (float(np.linalg.norm(drop_xy - point)) for point in occupied),
                default=float("inf"))
            record = {
                "color": color,
                "offset": [float(v) for v in offset],
                "candidate_rank": candidate_rank,
                "occupied_clearance_m": clearance,
                **accessibility[offset],
            }
            if clearance + 1e-12 < minimum_separation:
                record["result"] = "occupied_slot"
                diagnostics["candidates"].append(record)
                continue
            previous = tuple(frozen_main.AUTO_DROP_OFFSETS[color])
            frozen_main.AUTO_DROP_OFFSETS[color] = tuple(offset)
            try:
                candidate_deadline = min(
                    deadline,
                    time.perf_counter() +
                    _ALTERNATIVE_DROP_CANDIDATE_BUDGET_S)
                checked, detail = main_v6_taskfix._expanded_checked_action(
                    env, args, positions, zone, start_xy, yaw, color,
                    candidate_deadline)
            finally:
                frozen_main.AUTO_DROP_OFFSETS[color] = previous
            record["detail"] = detail
            record["result"] = "accepted" if checked is not None else "rejected"
            diagnostics["candidates"].append(record)
            if checked is not None:
                checked["adaptive_drop_offset"] = [float(v) for v in offset]
                checked["adaptive_drop_xy"] = [float(v) for v in drop_xy]
                checked["fallback"] = "occupancy_aware_drop_slot_recovery"
                checked["adaptive_drop_slot_recovery"] = {
                    "occupied_clearance_m": clearance,
                    "minimum_separation_m": minimum_separation,
                    "candidate_rank": candidate_rank,
                    "evaluated_candidate_count": len(
                        diagnostics["candidates"]),
                    "search_elapsed_s": float(
                        time.perf_counter() - recovery_started),
                    "priority": (
                        "collision_aware_parking_access_then_clearance"),
                }
                accepted.append(checked)
                break
        if time.perf_counter() >= deadline:
            break
    diagnostics["accepted_actions"] = [
        {"color": action["color"],
         "offset": action["adaptive_drop_offset"],
         "cost": float(action["cost"])} for action in accepted]
    diagnostics["evaluated_candidate_count"] = len(diagnostics["candidates"])
    diagnostics["search_elapsed_s"] = float(
        time.perf_counter() - recovery_started)
    if not accepted:
        return None, diagnostics
    return min(accepted, key=lambda action: action["cost"]), diagnostics


def _run_single_ub4_7(*args, **kwargs):
    """Execute the exact adaptive drop slot that passed task validation."""
    target_color = args[5] if len(args) > 5 else kwargs.get("target_color")
    mission_plan = kwargs.get("mission_plan")
    if mission_plan is None and len(args) > 8:
        mission_plan = args[8]
    offset = ((mission_plan or {}).get("adaptive_drop_offset")
              if isinstance(mission_plan, dict) else None)
    if offset is None or target_color is None:
        return _u_b4_6_run_single(*args, **kwargs)
    previous = tuple(frozen_main.AUTO_DROP_OFFSETS[target_color])
    frozen_main.AUTO_DROP_OFFSETS[target_color] = tuple(
        float(value) for value in offset)
    try:
        return _u_b4_6_run_single(*args, **kwargs)
    finally:
        frozen_main.AUTO_DROP_OFFSETS[target_color] = previous


def _write_ub4_7_report(*args, **kwargs):
    path = _u_b4_6_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 13
    report["software_variant"] = "ub4_7_closed_loop_candidate"
    report["ub4_v7"] = {
        "version": "U-B4.7-development",
        "parent_task_system": "U-B4.6",
        "mechanics_core": "U-B4.4",
        "mechanics_model_changed": False,
        "task_search_changed": True,
        "execution_feedback_changes": [
            "all chassis motion entry points monitored",
            "feedback speed limit persists into replanning",
            "replan request, plan success and execution success separated",
            "numerical abort separated from physical-threshold recovery",
            "occupied goal slots trigger bounded alternative-drop recovery",
            "near-grasp correction uses a timestamped observation interface",
            "payload-loss telemetry aborts execution and requests task recovery",
        ],
        "evidence_role": "development candidate; requires fresh holdout",
    }
    report["terminal_task_planning_events"] = list(_terminal_task_events)
    report["summary"]["terminal_task_planning_event_count"] = len(
        _terminal_task_events)
    report["summary"]["terminal_task_planning_categories"] = sorted({
        event["category"] for event in _terminal_task_events
    })
    perception = U_B4_7Perception.latest_instance
    observation = (perception.control_observation_summary()
                   if perception is not None else None)
    report["control_observation"] = observation
    if observation is not None:
        report["summary"]["control_observation_count"] = observation[
            "control_observation_count"]
        report["summary"]["invalid_control_observation_count"] = observation[
            "invalid_control_observation_count"]
    environment = U_B4_7SimEnv.latest_instance
    payload_feedback = (environment.payload_feedback_summary()
                        if environment is not None else None)
    report["payload_feedback"] = payload_feedback
    if payload_feedback is not None:
        report["summary"]["payload_abort_count"] = payload_feedback[
            "payload_abort_count"]
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


frozen_main.KinematicDriver = ClosedLoopKinematicDriver
frozen_main.SimEnv = U_B4_7SimEnv
frozen_main.Perception = U_B4_7Perception
frozen_main.Controller = U_B4_7Controller
frozen_main.choose_target = _choose_target_ub4_7
frozen_main._run_single = _run_single_ub4_7
frozen_main.write_report = _write_ub4_7_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()
