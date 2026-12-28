"""U-B4.4R task-layer recovery with the frozen U-B4.4 mechanics model.

The frozen U-B4.4 system only validated the cheapest two geometric parking
poses for each leg.  If that pair was rejected by the execution planner, its
rolling fallback stopped even when the geometric sequence still had other
parking poses.  This wrapper preserves the frozen mechanics model and safety
checks, but expands parking-pose pages before declaring an action infeasible.
"""
from __future__ import annotations

import collections
import json
import time

import numpy as np

import main_v6_frozen


main_v2 = main_v6_frozen.main_v6.main_v2
frozen_main = main_v2.frozen_main
_frozen_choose_target = frozen_main.choose_target
_frozen_write_report = frozen_main.write_report
_full_transition = main_v2._frozen_full_transition
_parking_candidates = main_v2._frozen_parking_candidates
_validate_action_routes = main_v2._validate_action_routes
_best_parking_yaw = main_v2._best_parking_yaw


def _ranked_parking_yaws(env, spot, target_xy, reference_yaw):
    """Return robust IK yaws in the same score order as the frozen selector."""
    spot = np.asarray(spot, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    chassis_z = float(env.chassis_pose()[0][2])
    pick_z = (frozen_main.BLOCK_TOP - frozen_main.BLOCK_HALF +
              frozen_main.GRASP_CLEARANCE)
    place_z = (frozen_main.PLACE_DISC_TOP + frozen_main.BLOCK_HALF +
               frozen_main.PLACE_RELEASE_CLEARANCE)
    ranked = []
    for yaw in np.linspace(-np.pi, np.pi, 32, endpoint=False):
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.asarray(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        arm_base = (
            np.asarray([spot[0], spot[1], chassis_z]) +
            rotation @ np.asarray(frozen_main.ARM_OFFSET, dtype=float))
        solutions = [main_v2.FrozenController.ik_for_base(
            [target[0], target[1], z], arm_base, rotation)
            for z in (frozen_main.LIFT_Z, pick_z, place_z)]
        if any(solution is None for solution in solutions):
            continue
        elbow = min(abs(float(np.sin(solution[2])))
                    for solution in solutions)
        margin = min(
            min(float(solution[index] - frozen_main.ARM_LIMITS[index][0]),
                float(frozen_main.ARM_LIMITS[index][1] - solution[index]))
            for solution in solutions for index in range(4))
        if elbow < 0.60 or margin < np.radians(7.0):
            continue
        if not main_v2._parking_pose_robust(
                env, spot, target, float(yaw), carried=False):
            continue
        turn = abs(float(
            (yaw - reference_yaw + np.pi) % (2.0 * np.pi) - np.pi))
        score = elbow + 0.2 * margin - 0.02 * turn
        ranked.append((float(score), float(yaw)))
    return [yaw for _, yaw in sorted(ranked, reverse=True)]


def _validate_with_yaw_recovery(env, args, positions, zone, start_xy,
                                start_yaw, action, deadline):
    """Retry robust terminal yaws; never bypass the frozen mechanics gate."""
    checked, reason = _validate_action_routes(
        env, args, positions, zone, start_xy, start_yaw, action)
    if checked is not None or reason not in {
            "pick_goal_yaw_turn_rejected_by_mechanics",
            "delivery_goal_yaw_turn_rejected_by_mechanics"}:
        return checked, reason, 0

    color = action["color"]
    pick_target = np.asarray(positions[color], dtype=float)
    trigger_reason = reason
    last_reason = reason
    retry_count = 0
    # Page zero is the frozen selector already tested above.
    for yaw_page in range(1, 8):
        if time.perf_counter() >= deadline:
            break
        previous = main_v2._best_parking_yaw

        def paged_yaw(env_arg, spot, target_xy, reference_yaw):
            is_pick = bool(np.linalg.norm(
                np.asarray(target_xy, dtype=float) - pick_target) < 1e-7)
            use_alternative = (
                (trigger_reason.startswith("pick_") and is_pick) or
                (trigger_reason.startswith("delivery_") and not is_pick))
            if not use_alternative:
                return _best_parking_yaw(
                    env_arg, spot, target_xy, reference_yaw)
            ranked = _ranked_parking_yaws(
                env_arg, spot, target_xy, reference_yaw)
            return ranked[yaw_page] if yaw_page < len(ranked) else None

        main_v2._best_parking_yaw = paged_yaw
        try:
            candidate, candidate_reason = _validate_action_routes(
                env, args, positions, zone, start_xy, start_yaw, action)
        finally:
            main_v2._best_parking_yaw = previous
        retry_count += 1
        if candidate is not None:
            candidate["alternative_terminal_yaw_rank"] = yaw_page + 1
            return candidate, None, retry_count
        last_reason = candidate_reason
    return None, last_reason, retry_count


def _expanded_checked_action(env, args, positions, zone, start_xy, start_yaw,
                             color, deadline):
    """Try later parking-pose pages using the unchanged execution gate."""
    target = np.asarray(positions[color], dtype=float)
    accepted = []
    rejected = collections.Counter()
    attempted_variants = 0

    # Four pages cover at most eight ranked poses per leg.  The frozen
    # transition still evaluates two poses at a time and retains all original
    # IK, collision, speed-search and mechanics checks.
    for pick_page in range(4):
        for drop_page in range(4):
            if time.perf_counter() >= deadline:
                rejected["expanded_recovery_budget_exhausted"] += 1
                break
            previous = frozen_main._parking_candidates

            def paged_candidates(env_arg, gmap, target_xy, start_xy=None,
                                 start_yaw=None, arm_limit_deg=55.0,
                                 planner_mode="astar",
                                 full_collision_check=False,
                                 fast_search=False):
                candidates = _parking_candidates(
                    env_arg, gmap, target_xy, start_xy, start_yaw,
                    arm_limit_deg, planner_mode, full_collision_check, False)
                is_pick = bool(np.linalg.norm(
                    np.asarray(target_xy, dtype=float) - target) < 1e-7)
                page = pick_page if is_pick else drop_page
                offset = 2 * page
                if offset >= len(candidates):
                    return []
                # The frozen transition takes [:2]; keep only the requested
                # page first, followed by the rest for API compatibility.
                return candidates[offset:offset + 2] + candidates[:offset]

            frozen_main._parking_candidates = paged_candidates
            try:
                action = _full_transition(
                    env, args, positions, zone, start_xy, start_yaw,
                    color, deadline)
            finally:
                frozen_main._parking_candidates = previous
            attempted_variants += 1
            if action is None:
                rejected["task_transition_infeasible"] += 1
                continue
            checked, reason, yaw_retries = _validate_with_yaw_recovery(
                env, args, positions, zone, start_xy, start_yaw, action,
                deadline)
            if checked is None:
                rejected[reason] += 1
                continue
            checked["expanded_parking_pages"] = {
                "pick_page": pick_page,
                "drop_page": drop_page,
                "terminal_yaw_retries": yaw_retries,
            }
            accepted.append(checked)
        if time.perf_counter() >= deadline:
            break
    if not accepted:
        return None, {
            "attempted_variants": attempted_variants,
            "rejections": dict(sorted(rejected.items())),
        }
    best = min(accepted, key=lambda item: item["cost"])
    return best, {
        "attempted_variants": attempted_variants,
        "accepted_variants": len(accepted),
        "rejections": dict(sorted(rejected.items())),
    }


def _choose_target_taskfix(env, per, args, done, failed):
    target, info = _frozen_choose_target(env, per, args, done, failed)
    if args.task_planner != "full":
        return target, info

    colors = ("red", "blue", "yellow")
    candidates = [
        color for color in colors if color not in done and color not in failed]
    positions = {}
    rgb = None if args.no_render else env.render()
    for color in colors:
        if args.no_render:
            point = env.block_pos(color)
            positions[color] = (float(point[0]), float(point[1]))
        else:
            located = per.locate(rgb, color)
            if located is not None:
                positions[color] = (float(located[0]), float(located[1]))
    available = [color for color in candidates if color in positions]
    if not available:
        return target, info

    selected = (info or {}).get("_selected_plan") or {}
    fallback_selected = bool(selected.get("fallback"))
    geometric = (info or {}).get("_geometric_search") or {}
    geometric_sequence = geometric.get("predicted_sequence", [])
    complete_geometric_sequence = bool(
        geometric.get("complete") and geometric_sequence)
    rolling = ((info or {}).get("_rolling_mechanics_recovery") or
               selected.get("rolling_mechanics_recovery") or {})
    feasible_one_step = set(rolling.get("feasible_actions", []))
    difficult_now = [color for color in available if (
        (info or {}).get(color) is None or
        (feasible_one_step and color not in feasible_one_step))]
    # A normal full-sequence solution is already preferable.  When rolling
    # recovery selected an easy one-step action while another remaining block
    # is currently unreachable, first try to rescue that difficult block so it
    # is not stranded as the final action.
    if target is not None and (
            complete_geometric_sequence or not fallback_selected or
            len(difficult_now) != 1):
        return target, info

    # Preserve the first action of a complete geometric sequence when one was
    # found; only then consider other colors.  Every returned action must still
    # pass the unchanged U-B4.4 execution-planner consistency gate.
    predicted = [
        color for color in geometric_sequence
        if color in available]
    if target is not None:
        order = difficult_now
    else:
        order = predicted[:1] + [color for color in available
                                 if color not in predicted[:1]]
    chassis, yaw = env.chassis_pose()
    start_xy = (float(chassis[0]), float(chassis[1]))
    zone = (env.place_pos()[:2] if args.no_render else
            np.asarray(per.fixed_zone_xy, dtype=float))
    deadline = time.perf_counter() + 75.0
    diagnostics = {
        "attempted": True,
        "preferred_geometric_first": predicted[0] if predicted else None,
        "colors": {},
    }
    checked_actions = []
    for color in order:
        if time.perf_counter() >= deadline:
            diagnostics["budget_exhausted"] = True
            break
        checked, detail = _expanded_checked_action(
            env, args, positions, zone, start_xy, yaw, color, deadline)
        diagnostics["colors"][color] = detail
        if checked is not None:
            checked_actions.append(checked)
            # A geometrically complete first action has priority once it also
            # passes the U-B4.4 execution gate.
            if predicted and color == predicted[0]:
                break
    info = dict(info or {})
    info["_expanded_task_recovery"] = diagnostics
    if not checked_actions:
        print("[task-recovery] 扩展停车位仍无可执行动作：" +
              json.dumps(diagnostics, ensure_ascii=False, sort_keys=True))
        return target, info
    selected = checked_actions[0] if predicted else min(
        checked_actions, key=lambda item: item["cost"])
    selected["fallback"] = "sequence_preserving_expanded_parking_recovery"
    selected["expanded_task_recovery"] = diagnostics
    info["_selected_plan"] = selected
    print("[task-recovery] 易形成末端死局的目标已通过扩展停车位与同规划器复验："
          f"【{selected['color']}】")
    return selected["color"], info


def _write_taskfix_report(*args, **kwargs):
    path = _frozen_write_report(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 12
    report["software_variant"] = "closed_loop_ub4_v6_taskfix"
    report["ub4_v6_taskfix"] = {
        "label": "U-B4.4R",
        "mechanics_model_changed": False,
        "task_layer_change": (
            "sequence-preserving expanded parking-pose recovery"),
        "maximum_parking_candidates_per_leg": 8,
        "execution_planner_consistency_gate_preserved": True,
        "development_only_until_fresh_task_holdout": True,
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


frozen_main.choose_target = _choose_target_taskfix
frozen_main.write_report = _write_taskfix_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()
