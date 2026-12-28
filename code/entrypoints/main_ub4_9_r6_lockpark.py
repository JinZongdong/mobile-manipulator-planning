"""Locked parking set; D/N share search, speed scales, and recovery entries.

Default --method r6 is unchanged. G is a geometric reference, not in the factor.
This 9-run pack diagnoses the uncertainty module as a whole on known-difference
layouts; it is not a random-layout success-rate result.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import os

import main_ub4_9_r6 as r6
import task_manipulation_r6 as task_r6
from execution_boundary_ub4_r2 import _json_finite
from r6_lockpark_session import (
    DN_EQUALIZED, DN_NOT_EQUALIZED, EXECUTION_LOCK, FACTOR_SCOPE,
    LockParkSession, PACK_REVISION, PACK_ROLE, SHARED_MAX_EXPANSIONS,
    SPEED_SCALES, catalog_id, install_arrival_log,
    install_dn_search_equalization, install_execution_parking_lock,
    pack_identity, wrap_angle,
)
from task_search_ub4_9_r2 import TaskSearchPolicy

LOCKED_POLICY = TaskSearchPolicy(
    parking_pages=1,
    preferred_variants=1,
    other_variants=1,
    adaptive_variants=1,
)

task_r6.R6TaskSession = LockParkSession
r6.selector.policy = LOCKED_POLICY
r6.r2_entry.selector = r6.selector
r6.r3_entry.selector = r6.selector
install_dn_search_equalization()
install_execution_parking_lock(
    r6.frozen_main, extra_modules=(r6.main_v2, r6.main_v6_taskfix))
install_arrival_log(r6.frozen_main)

_parent_writer = r6.frozen_main.write_report

MECHANICS_REJECT = {
    "pick_goal_yaw_turn_rejected_by_mechanics",
    "delivery_goal_yaw_turn_rejected_by_mechanics",
    "all_pick_speed_scales_fail_mechanics",
    "all_delivery_speed_scales_fail_mechanics",
}
EE_REJECT = {
    "pick_end_effector_sweep_rejected",
    "delivery_end_effector_sweep_rejected",
}
BUDGET_REJECT = {
    "planning_work_budget_exhausted",
    "work_budget_exhausted",
}
ROUTE_SEARCH_REJECT = {
    "pick_route_rejected_by_execution_planner",
    "delivery_route_rejected_by_execution_planner",
}


def _first_session(report):
    sessions = (report.get("ub4_r6_task_search") or {}).get("sessions") or []
    for sess in sessions:
        if set(sess.get("remaining") or []) == {"red", "blue", "yellow"}:
            return sess
    return sessions[0] if sessions else {}


def _reject_buckets(full_rejections, expanded_rejections, terminal, search_rows):
    buckets = {
        "planning_mechanics": {},
        "planning_end_effector": {},
        "planning_budget": {},
        "planning_route_no_path": {},
        "planning_other": {},
        "route_budget_exhausted_count": 0,
        "budget_exhausted_is_not_mechanics_infeasible": True,
    }
    merged = {}
    for source in (full_rejections, expanded_rejections):
        for name, count in (source or {}).items():
            merged[name] = merged.get(name, 0) + int(count)
    if terminal in BUDGET_REJECT:
        merged[terminal] = merged.get(terminal, 0) + 1
    exhausted = any(row.get("budget_exhausted") is True for row in search_rows)
    for name, count in merged.items():
        if name in MECHANICS_REJECT:
            buckets["planning_mechanics"][name] = count
        elif name in EE_REJECT:
            buckets["planning_end_effector"][name] = count
        elif name in BUDGET_REJECT:
            buckets["planning_budget"][name] = count
        elif name in ROUTE_SEARCH_REJECT:
            if exhausted:
                buckets["planning_budget"][name] = count
            else:
                buckets["planning_route_no_path"][name] = count
        else:
            buckets["planning_other"][name] = count
    buckets["route_budget_exhausted_count"] = sum(
        1 for row in search_rows if row.get("budget_exhausted") is True)
    return buckets


def _physical_buckets(trial):
    code = str(trial.get("failure_code") or trial.get("failure_reason") or "")
    probe = "probe_lift" in code or "试抬" in code
    parking = "no_reachable_parking" in code or "没有找到可执行" in code
    return {
        "execution_parking_fail": bool(parking),
        "probe_lift_fail": bool(probe),
        "failure_code": code or None,
        "not_a_physical_unsafety_certificate": True,
    }


def _turn_scales(sess):
    rows = []
    for item in sess.get("trace") or []:
        if not isinstance(item, dict):
            continue
        if "final_turn" not in str(item.get("stage", "")):
            continue
        rows.append({
            "stage": item.get("stage"),
            "speed_scale": item.get("speed_scale"),
            "uncertainty_enabled": item.get("uncertainty_enabled"),
            "feasible": ((item.get("assessment") or {}).get("feasible")),
        })
    return rows


def _mechanism_chain(report):
    sess = _first_session(report)
    action = sess.get("selected_action") or {}
    route = action.get("execution_route_check") or {}
    full = sess.get("full_search") or {}
    expanded = sess.get("expanded_recovery") or {}
    expanded_rej = {}
    for detail in (expanded.get("colors") or {}).values():
        for name, count in ((detail or {}).get("rejections") or {}).items():
            expanded_rej[name] = expanded_rej.get(name, 0) + int(count)
    trials = report.get("trials") or []
    first_trial = trials[0] if trials else {}
    pick = action.get("pick_spot")
    queries = ((sess.get("locked_parking") or {}).get("queries") or [])
    fingerprint = (queries[0].get("page0_fingerprint") if queries else None) or []
    search_rows = sess.get("lockpark_search") or []
    arrivals = deepcopy(EXECUTION_LOCK["arrivals"])
    pick_arrival = arrivals[0] if arrivals else {}
    planned_yaw = route.get("pick_goal_yaw_rad")
    actual_yaw = pick_arrival.get("actual_yaw_rad")
    yaw_error = None
    if planned_yaw is not None and actual_yaw is not None:
        yaw_error = wrap_angle(actual_yaw - planned_yaw)
    selected_id = catalog_id(pick)
    used_ids = [row.get("planned_spot_id") for row in arrivals if row.get("planned_spot_id")]
    rejects = _reject_buckets(
        full.get("execution_route_rejections"), expanded_rej,
        sess.get("terminal_category"), search_rows)
    return {
        "selected_color": sess.get("selected_color") or action.get("color"),
        "selection_reason": sess.get("selection_reason"),
        "full_search_complete": full.get("complete"),
        "page0_fingerprint": fingerprint,
        "page0_queries": deepcopy(queries),
        "selected_pick_xy": None if not pick else [float(pick[0]), float(pick[1])],
        "selected_pick_id": selected_id,
        "selected_pick_yaw_rad": planned_yaw,
        "selected_in_page0": selected_id is not None if pick else None,
        "recovery_spot_ids": used_ids,
        "yaw_retry_queries": action.get("r6_alternative_terminal_yaw_queries")
        or action.get("alternative_terminal_yaw_rank"),
        "fallback": action.get("fallback"),
        "final_turn_speed_scales": _turn_scales(sess),
        "selected_pick_route_speed_scale": route.get("pick_risk_speed_scale"),
        "selected_delivery_route_speed_scale": route.get("delivery_risk_speed_scale"),
        "search": {
            "shared_max_expansions_per_pass": SHARED_MAX_EXPANSIONS,
            "any_budget_exhausted": any(row.get("budget_exhausted") for row in search_rows),
            "max_expanded": max(
                (row.get("expanded") or 0) for row in search_rows) if search_rows else 0,
            "queries": search_rows,
            "budget_exhausted_is_not_mechanics_infeasible": True,
        },
        "planning_rejects": rejects,
        "physical": _physical_buckets(first_trial),
        "arrival": {
            "nav_pick_error_m": pick_arrival.get("xy_error_m"),
            "nav_pick_actual_yaw_rad": actual_yaw,
            "nav_pick_planned_yaw_rad": planned_yaw,
            "nav_pick_yaw_error_rad": yaw_error,
            "planned_spot_id": pick_arrival.get("planned_spot_id"),
            "log": arrivals,
        },
        "recovery": {
            "rules": {
                "phase_lattice_extra_search": "disabled_shared_dn_rule",
                "legacy_body_axis_exit": "shared_dn_remap_stable_to_ustable",
            },
            "counts": deepcopy(EXECUTION_LOCK["recovery_counts"]),
            "triggered_events": deepcopy(EXECUTION_LOCK["recovery_events"]),
            "legacy_report": deepcopy(report.get("ub4_r6_legacy_empty_exit") or {}),
            "phase_report": deepcopy(report.get("ub4_r6_lattice_phase") or {}),
        },
        "execution_feedback": {
            "slowdown_count": (first_trial.get("execution_feedback") or {}).get("slowdown_count"),
            "event_count": len((first_trial.get("execution_feedback") or {}).get("events") or []),
        },
        "execution_dropped_later_pages": deepcopy(EXECUTION_LOCK["dropped"]),
    }


def _write_lockpark_report(*args, **kwargs):
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    planner = report.get("planner_mode")
    identity = pack_identity()
    report["software_variant"] = "ub4_9_r6_locked_parking_page0"
    report["locked_parking_ablation"] = {
        "name": "锁定停车候选下仅开关不确定性的机制消融",
        "role": PACK_ROLE,
        "pack_revision": PACK_REVISION,
        "code_identity": identity,
        "parent_release": "U-B4.9-R6",
        "mechanics_core": "U-B4.4-frozen",
        "default_entry_unchanged": True,
        "primary_contrast": "d_ustable vs n_stable_remapped_to_shared_ustable_search",
        "geometry_reference_only": "g_astar",
        "g_is_not_in_the_single_factor_ablation": True,
        "layouts_are_known_difference_cases_not_a_random_sample": True,
        "lock_limits_the_full_system": True,
        "factor_scope": list(FACTOR_SCOPE),
        "factor_is_uncertainty_module_overall_not_safety_bounds_alone": True,
        "parking_pages": LOCKED_POLICY.parking_pages,
        "preferred_variants": LOCKED_POLICY.preferred_variants,
        "other_variants": LOCKED_POLICY.other_variants,
        "adaptive_variants": LOCKED_POLICY.adaptive_variants,
        "yaw_retries": LOCKED_POLICY.yaw_retries,
        "page0_generator": "geometry_astar_mechanics_none_full_rank_then_slice2",
        "adaptive_drop_slots": "disabled",
        "execution_parking_filtered_to_page0": True,
        "shared_max_expansions_per_pass": SHARED_MAX_EXPANSIONS,
        "shared_speed_scales": list(SPEED_SCALES),
        "dn_equalized": list(DN_EQUALIZED),
        "dn_not_equalized": list(DN_NOT_EQUALIZED),
        "recovery_equalization": {
            "phase_lattice_extra_search": "disabled_shared_dn_rule",
            "legacy_body_axis_exit": "shared_dn_remap_stable_to_ustable",
        },
        "mechanics_feedback_unchanged": True,
        "engine_policy": asdict(r6.selector.policy),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "planner": planner,
        "mechanism_chain": _mechanism_chain(report),
    }
    path.write_text(
        json.dumps(_json_finite(report), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return path


r6.frozen_main.write_report = _write_lockpark_report


def main():
    identity = pack_identity()
    print(
        f"[r6lp] {PACK_REVISION} page0 lock + D/N shared astar_uncertainty "
        f"max_exp={SHARED_MAX_EXPANSIONS} speed_scales={SPEED_SCALES} "
        f"hash_seed={os.environ.get('PYTHONHASHSEED')} "
        f"session={identity['session_sha256'][:12]}",
        flush=True,
    )
    r6.main_v2._configure_v2_cli()
    r6.frozen_main.main()


if __name__ == "__main__":
    main()
