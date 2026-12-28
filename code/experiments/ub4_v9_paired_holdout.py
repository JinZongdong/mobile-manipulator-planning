"""Preregistered paired evaluation of U-B4.7 and U-B4.9.

The evaluation has two deliberately separated parts:

1. six previously unrecorded random three-block tasks for broad regression;
2. a deterministic, preregistered coarse-start-alias challenge for the exact
   defect corrected by U-B4.9.

The challenge is a mechanism stress test, not a random-task generalization
claim.  U-B4.9 changes no mechanics model or safety threshold.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "research"
DATA = OUT / "data"
REPORTS = OUT / "reports_ub4_v9_paired_holdout"
PROTOCOL = DATA / "ub4_v9_paired_holdout_protocol.json"
SIDECAR = DATA / "ub4_v9_paired_holdout_protocol.sha256"
OUTPUT = DATA / "ub4_v9_paired_holdout.json"
REPORT = OUT / "ub4_v9_paired_holdout.md"
SEEDS = (91283, 92347, 93479, 94543, 95617, 96731)
CHALLENGE_DESIGN_SEED = 20261013
CHALLENGE_COUNT = 12
MODES = {
    "ub4_7": {
        "entry": "main_ub4_7.py",
        "variant": "ub4_7_closed_loop_candidate",
    },
    "ub4_9": {
        "entry": "main_ub4_9.py",
        "variant": "ub4_9_coarse_start_alias_candidate",
    },
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_seed_values(value) -> set[int]:
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if "seed" in str(key).lower():
                if isinstance(child, int):
                    found.add(child)
                elif isinstance(child, list):
                    found.update(item for item in child
                                 if isinstance(item, int))
            found.update(_extract_seed_values(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_extract_seed_values(child))
    return found


def _previous_recorded_seeds() -> set[int]:
    found = set()
    excluded = {PROTOCOL.resolve(), OUTPUT.resolve()}
    for path in OUT.rglob("*.json"):
        if path.resolve() in excluded or REPORTS in path.parents:
            continue
        try:
            found.update(_extract_seed_values(json.loads(
                path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError):
            continue
    return found


def _coarse_xy(gmap, start_xy):
    coarse = 0.04
    return (
        gmap.xmin + round((start_xy[0] - gmap.xmin) / coarse) * coarse,
        gmap.ymin + round((start_xy[1] - gmap.ymin) / coarse) * coarse,
    )


def _build_challenge_cases():
    """Freeze geometry-defined alias cases without observing U-B4.9 output."""
    import numpy as np

    from nav_ub4_9 import ParentGridMap

    rng = np.random.default_rng(CHALLENGE_DESIGN_SEED)
    goals = (
        (-1.05, -1.05), (1.05, -1.05),
        (-1.05, 1.05), (1.05, 1.05),
        (0.00, -1.10), (0.00, 1.10),
    )
    cases = []
    attempts = 0
    while len(cases) < CHALLENGE_COUNT and attempts < 600:
        attempts += 1
        obstacle = tuple(float(v) for v in rng.uniform(-0.72, 0.72, 2))
        gmap = ParentGridMap(mechanics=None)
        gmap.add_obstacles([(*obstacle, 0.05, "challenge_block")])
        found = None
        for _ in range(240):
            angle = float(rng.uniform(-np.pi, np.pi))
            radius = float(rng.uniform(0.382, 0.414))
            start = (
                obstacle[0] + radius * float(np.cos(angle)),
                obstacle[1] + radius * float(np.sin(angle)),
            )
            if not gmap.free(*start):
                continue
            coarse = _coarse_xy(gmap, start)
            if gmap.free(*coarse):
                continue
            if gmap.physical_clearance(*start) < 0.005:
                continue
            for goal in goals[len(cases) % len(goals):] + goals[:len(cases) % len(goals)]:
                if gmap.free(*goal) and gmap.astar(start, goal) is not None:
                    found = {
                        "case_id": f"alias_{len(cases) + 1:02d}",
                        "obstacle_xy": [float(v) for v in obstacle],
                        "obstacle_radius_m": 0.05,
                        "start_xy": [float(v) for v in start],
                        "coarse_start_xy": [float(v) for v in coarse],
                        "goal_xy": [float(v) for v in goal],
                        "start_yaw_rad": float(rng.uniform(-np.pi, np.pi)),
                        "start_physical_clearance_m": float(
                            gmap.physical_clearance(*start)),
                    }
                    break
            if found is not None:
                break
        if found is not None:
            cases.append(found)
    if len(cases) != CHALLENGE_COUNT:
        raise RuntimeError(
            f"could not construct {CHALLENGE_COUNT} alias challenges: "
            f"found {len(cases)}")
    return cases


def _source_paths():
    manifest = json.loads((
        DATA / "ub4_v7_dependency_manifest.json").read_text(encoding="utf-8"))
    sources = set(manifest["files"])
    sources.update({
        "main_ub4_9.py", "nav_ub4_9.py", "ub4_v9_paired_holdout.py",
        "validate_ub4_v9_alias_fix.py",
        "output/research/data/ub4_v6_joint_model.json",
        "output/research/data/ub4_v7_dependency_manifest.json",
        "output/research/data/ub4_v7_dependency_manifest.sha256",
    })
    missing = sorted(path for path in sources if not (ROOT / path).is_file())
    if missing:
        raise RuntimeError(f"missing frozen sources: {missing}")
    return sorted(sources)


def _preflight_payload():
    previous = _previous_recorded_seeds()
    overlap = sorted(set(SEEDS) & previous)
    cases = _build_challenge_cases()
    return {
        "seeds": list(SEEDS),
        "previous_recorded_seed_count": len(previous),
        "prior_recorded_seed_overlap": overlap,
        "challenge_case_count": len(cases),
        "source_count": len(_source_paths()),
    }


def freeze_protocol():
    if PROTOCOL.exists() or SIDECAR.exists():
        if not (PROTOCOL.exists() and SIDECAR.exists()):
            raise RuntimeError("holdout protocol/sidecar mismatch")
        digest = _sha(PROTOCOL)
        if digest != SIDECAR.read_text(encoding="ascii").strip():
            raise RuntimeError("holdout protocol hash mismatch")
        payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for relative, expected in payload["source_sha256"].items():
            if _sha(ROOT / relative) != expected:
                raise RuntimeError(
                    f"source changed after protocol freeze: {relative}")
        return payload, digest

    previous = _previous_recorded_seeds()
    overlap = sorted(set(SEEDS) & previous)
    if overlap:
        raise RuntimeError(f"holdout seed overlap: {overlap}")
    cases = _build_challenge_cases()
    sources = _source_paths()
    payload = {
        "schema_version": 1,
        "frozen_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "role": "fresh paired U-B4.7/U-B4.9 task holdout plus alias stress test",
        "research_question": (
            "Does the narrowly scoped coarse-start alias correction improve "
            "the defect it targets without degrading task or safety outcomes?"),
        "seeds": list(SEEDS),
        "prior_recorded_seed_overlap": overlap,
        "modes": MODES,
        "source_sha256": {
            relative: _sha(ROOT / relative) for relative in sources},
        "common_configuration": {
            "random_layout": True,
            "auto_three_block_task": True,
            "planner": "ustable",
            "tracking": "stopgo",
            "task_planner": "full",
            "carry_mode": "assisted",
            "operation_hold": "brake",
            "retries": 1,
            "perception": "sim_truth_degraded_no_render",
        },
        "challenge_design": {
            "role": "mechanism-specific stress test; not broad generalization",
            "design_seed": CHALLENGE_DESIGN_SEED,
            "selection_uses_candidate_outcomes": False,
            "selection_conditions": [
                "continuous 20 mm occupancy cell free",
                "rounded 40 mm uncertainty-planner cell occupied",
                "physical clearance at least 5 mm",
                "fine-grid geometric path exists",
            ],
            "cases": cases,
        },
        "primary_metrics": [
            "complete_layouts", "block_successes", "paired_wins_losses",
            "coarse_start_alias_recovery_count",
            "persistent_contact_loss_event_count", "max_wheel_ground_gap_m",
            "payload_drop_event_count", "numerical_abort_count",
            "invalid_control_observation_count",
            "max_predicted_safety_utilization",
        ],
        "acceptance": {
            "all_12_task_reports_present": True,
            "zero_infrastructure_failures": True,
            "candidate_complete_layouts_not_lower": True,
            "candidate_block_successes_not_lower": True,
            "candidate_has_no_paired_block_loss": True,
            "candidate_zero_persistent_contact_loss_events": True,
            "candidate_zero_payload_drops": True,
            "candidate_zero_numerical_aborts": True,
            "candidate_zero_invalid_control_observations": True,
            "candidate_max_predicted_safety_utilization_at_most_one": True,
            "candidate_max_wheel_ground_gap_at_most_0p05_mm": True,
            "challenge_candidate_not_worse": True,
            "challenge_parent_failures_have_zero_mechanics_rejections": True,
            "challenge_candidate_accepts_only_mechanics_feasible_routes": True,
            "challenge_recovers_at_least_one_parent_failure": True,
        },
        "decision_rules": {
            "mechanism_specific_superiority": (
                "candidate recovers at least one parent failure, has no "
                "challenge regression, and every accepted route passes the "
                "unchanged mechanics gate"),
            "broad_task_superiority": (
                "at least one fresh paired task block-count win, no paired "
                "loss, higher aggregate block or layout success, and every "
                "registered safety/noninferiority check passes"),
            "tie_interpretation": (
                "noninferior in this descriptive sample; broad superiority "
                "not demonstrated"),
        },
        "reporting_rules": {
            "all_layouts_remain_in_denominator": True,
            "same_seed_paired_across_methods": True,
            "run_parent_phase_before_candidate_phase": True,
            "no_post_holdout_tuning": True,
            "descriptive_small_sample": True,
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    digest = _sha(PROTOCOL)
    SIDECAR.write_text(digest + "\n", encoding="ascii")
    return payload, digest


def _report_path(mode, seed):
    return REPORTS / f"{mode}_seed{seed}.json"


def _valid(path, mode, seed, protocol_hash):
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    identity = payload.get("ub4_v9_holdout_identity") or {}
    expected = MODES[mode]
    checks = (
        int(payload.get("seed", -1)) == seed,
        payload.get("software_variant") == expected["variant"],
        payload.get("planner_mode") == "ustable",
        payload.get("task_planner") == "full",
        payload.get("task_mode") == "auto",
        payload.get("random_layout") is True,
        (payload.get("v2_experiment") or {}).get("label") == mode,
        identity.get("protocol_sha256") == protocol_hash,
        identity.get("mode") == mode,
        identity.get("entry") == expected["entry"],
    )
    return payload if all(checks) else None


def _attach_identity(path, mode, protocol_hash):
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["ub4_v9_holdout_identity"] = {
        "protocol_sha256": protocol_hash,
        "mode": mode,
        "entry": MODES[mode]["entry"],
        "source_sha256": {
            relative: _sha(ROOT / relative) for relative in (
                "main_ub4_7.py", "main_ub4_9.py", "nav_ub4_9.py")},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return payload


def _row(mode, seed, payload, process_wall_s, returncode):
    summary = payload["summary"]
    planning = payload.get("planning") or {}
    records = planning.get("records") or []
    return {
        "mode": mode,
        "seed": seed,
        "layout_complete": int(summary.get("successes", 0) == 3),
        "block_successes": int(summary.get("successes", 0)),
        "block_trials": int(summary.get("trials", 0)),
        "simulated_task_s": summary.get("simulated_task_s"),
        "process_wall_s": process_wall_s,
        "task_planning_wall_s": summary.get("task_planning_wall_time_s"),
        "persistent_contact_loss_event_count": int(
            summary.get("persistent_contact_loss_event_count", 0) or 0),
        "raw_contact_transition_count": int(
            summary.get("raw_contact_transition_count", 0) or 0),
        "max_wheel_ground_gap_m": float(
            summary.get("max_wheel_ground_gap_m", 0.0) or 0.0),
        "payload_drop_event_count": int(
            summary.get("payload_drop_event_count", 0) or 0),
        "numerical_abort_count": int(
            (planning.get("execution_feedback") or {}).get(
                "numerical_abort_count", 0) or 0),
        "invalid_control_observation_count": int(
            summary.get("invalid_control_observation_count", 0) or 0),
        "max_predicted_safety_utilization": float(
            summary.get("max_predicted_safety_utilization", 0.0) or 0.0),
        "alias_recovery_count": sum(
            bool(record.get("coarse_start_alias_recovered"))
            for record in records),
        "terminal_task_planning_categories": list(
            summary.get("terminal_task_planning_categories") or []),
        "returncode": returncode,
    }


def _run_one(mode, seed, protocol_hash):
    path = _report_path(mode, seed)
    existing = _valid(path, mode, seed, protocol_hash)
    if existing is not None:
        return _row(mode, seed, existing, None, None), None
    spec = MODES[mode]
    command = [
        sys.executable, str(ROOT / spec["entry"]),
        "--no-render", "--auto", "--random", "--seed", str(seed),
        "--planner", "ustable", "--tracking", "stopgo",
        "--task-planner", "full", "--carry-mode", "assisted",
        "--operation-hold", "brake", "--retries", "1",
        "--v2-experiment-label", mode, "--report", str(path),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        process = subprocess.run(
            command, cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=1800)
    except subprocess.TimeoutExpired as exc:
        return None, {
            "mode": mode, "seed": seed, "reason": "timeout",
            "stdout_tail": (exc.stdout or "")[-2000:]}
    wall = time.perf_counter() - started
    if not path.exists():
        return None, {
            "mode": mode, "seed": seed, "reason": "missing_report",
            "returncode": process.returncode,
            "stdout_tail": process.stdout[-2000:],
            "stderr_tail": process.stderr[-2000:]}
    _attach_identity(path, mode, protocol_hash)
    payload = _valid(path, mode, seed, protocol_hash)
    if payload is None:
        return None, {"mode": mode, "seed": seed,
                      "reason": "report_identity_mismatch"}
    return _row(mode, seed, payload, wall, process.returncode), None


def _run_challenges(cases):
    from main_ub4_7 import frozen_main
    from nav_ub4_9 import AliasSafeGridMap, ParentGridMap

    env = frozen_main.SimEnv(render=False)
    profile = env.mechanics_profile(
        nominal_speed_mps=0.18, nominal_turn_rate_rps=0.65,
        uncertainty_enabled=True)
    rows = []
    for case in cases:
        obstacle = (*case["obstacle_xy"], case["obstacle_radius_m"],
                    "challenge_block")
        parent = ParentGridMap(mechanics=profile)
        parent.add_obstacles([obstacle])
        candidate = AliasSafeGridMap(mechanics=profile)
        candidate.add_obstacles([obstacle])
        start = tuple(case["start_xy"])
        goal = tuple(case["goal_xy"])
        parent_path = parent.plan(
            start, goal, case["start_yaw_rad"], planner="ustable")
        parent_info = dict(parent.last_plan_info or {})
        candidate_path = candidate.plan(
            start, goal, case["start_yaw_rad"], planner="ustable")
        candidate_info = dict(candidate.last_plan_info or {})
        route = candidate_info.get("route_mechanics") or {}
        rows.append({
            "case_id": case["case_id"],
            "parent_path_found": parent_path is not None,
            "candidate_path_found": candidate_path is not None,
            "parent_mechanics_rejections": int(
                parent_info.get("mechanics_rejections", 0) or 0),
            "candidate_marks_alias_recovery": bool(
                candidate_info.get("coarse_start_alias_recovered", False)),
            "candidate_route_mechanics_feasible": bool(
                route.get("feasible", False)) if candidate_path else None,
            "candidate_max_safety_utilization": (
                float(route.get("max_safety_utilization"))
                if candidate_path and
                route.get("max_safety_utilization") is not None else None),
        })
        print(
            f"[challenge] {case['case_id']}: parent="
            f"{int(parent_path is not None)} candidate="
            f"{int(candidate_path is not None)}", flush=True)
    return rows


def _aggregate(rows):
    aggregates = {}
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        aggregates[mode] = {
            "layouts": len(selected),
            "complete_layouts": sum(row["layout_complete"] for row in selected),
            "block_successes": sum(row["block_successes"] for row in selected),
            "block_trials": sum(row["block_trials"] for row in selected),
            "alias_recovery_count": sum(
                row["alias_recovery_count"] for row in selected),
            "persistent_contact_loss_event_count": sum(
                row["persistent_contact_loss_event_count"] for row in selected),
            "raw_contact_transition_count": sum(
                row["raw_contact_transition_count"] for row in selected),
            "max_wheel_ground_gap_m": max(
                (row["max_wheel_ground_gap_m"] for row in selected),
                default=0.0),
            "payload_drop_event_count": sum(
                row["payload_drop_event_count"] for row in selected),
            "numerical_abort_count": sum(
                row["numerical_abort_count"] for row in selected),
            "invalid_control_observation_count": sum(
                row["invalid_control_observation_count"] for row in selected),
            "max_predicted_safety_utilization": max(
                (row["max_predicted_safety_utilization"]
                 for row in selected), default=0.0),
        }
    return aggregates


def _paired(rows):
    indexed = {(row["mode"], row["seed"]): row for row in rows}
    pairs = []
    for seed in SEEDS:
        if ("ub4_7", seed) not in indexed or ("ub4_9", seed) not in indexed:
            continue
        parent = indexed[("ub4_7", seed)]
        candidate = indexed[("ub4_9", seed)]
        delta = candidate["block_successes"] - parent["block_successes"]
        pairs.append({
            "seed": seed,
            "ub4_7_block_successes": parent["block_successes"],
            "ub4_9_block_successes": candidate["block_successes"],
            "block_success_delta": delta,
            "outcome": "win" if delta > 0 else "loss" if delta < 0 else "tie",
            "ub4_9_alias_recovery_count": candidate["alias_recovery_count"],
        })
    return pairs


def _write_results(protocol_hash, rows, failures, challenge_rows):
    aggregates = _aggregate(rows)
    pairs = _paired(rows)
    parent = aggregates["ub4_7"]
    candidate = aggregates["ub4_9"]
    challenge_parent = sum(row["parent_path_found"] for row in challenge_rows)
    challenge_candidate = sum(
        row["candidate_path_found"] for row in challenge_rows)
    challenge_regressions = sum(
        row["parent_path_found"] and not row["candidate_path_found"]
        for row in challenge_rows)
    challenge_recoveries = sum(
        not row["parent_path_found"] and row["candidate_path_found"]
        for row in challenge_rows)
    checks = {
        "all_12_task_reports_present": (
            len(rows) == len(SEEDS) * len(MODES)),
        "zero_infrastructure_failures": not failures,
        "candidate_complete_layouts_not_lower": (
            candidate["complete_layouts"] >= parent["complete_layouts"]),
        "candidate_block_successes_not_lower": (
            candidate["block_successes"] >= parent["block_successes"]),
        "candidate_has_no_paired_block_loss": not any(
            pair["outcome"] == "loss" for pair in pairs),
        "candidate_zero_persistent_contact_loss_events": (
            candidate["persistent_contact_loss_event_count"] == 0),
        "candidate_zero_payload_drops": (
            candidate["payload_drop_event_count"] == 0),
        "candidate_zero_numerical_aborts": (
            candidate["numerical_abort_count"] == 0),
        "candidate_zero_invalid_control_observations": (
            candidate["invalid_control_observation_count"] == 0),
        "candidate_max_predicted_safety_utilization_at_most_one": (
            candidate["max_predicted_safety_utilization"] <= 1.0),
        "candidate_max_wheel_ground_gap_at_most_0p05_mm": (
            candidate["max_wheel_ground_gap_m"] <= 0.00005),
        "challenge_candidate_not_worse": (
            challenge_candidate >= challenge_parent and
            challenge_regressions == 0),
        "challenge_parent_failures_have_zero_mechanics_rejections": all(
            row["parent_mechanics_rejections"] == 0
            for row in challenge_rows if not row["parent_path_found"]),
        "challenge_candidate_accepts_only_mechanics_feasible_routes": all(
            row["candidate_route_mechanics_feasible"] is True
            for row in challenge_rows if row["candidate_path_found"]),
        "challenge_recovers_at_least_one_parent_failure": (
            challenge_recoveries >= 1),
    }
    promotion_gate = bool(not failures and all(checks.values()))
    mechanism_superiority = bool(
        checks["challenge_candidate_not_worse"] and
        checks["challenge_candidate_accepts_only_mechanics_feasible_routes"] and
        checks["challenge_recovers_at_least_one_parent_failure"])
    has_task_win = any(pair["outcome"] == "win" for pair in pairs)
    aggregate_task_gain = (
        candidate["block_successes"] > parent["block_successes"] or
        candidate["complete_layouts"] > parent["complete_layouts"])
    broad_task_superiority = bool(
        promotion_gate and has_task_win and aggregate_task_gain)
    if broad_task_superiority:
        verdict = "fresh_task_and_mechanism_specific_superiority"
    elif promotion_gate and mechanism_superiority:
        verdict = "mechanism_specific_superiority_broad_holdout_noninferior"
    else:
        verdict = "superiority_or_promotion_not_demonstrated"
    payload = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "protocol_sha256": protocol_hash,
        "complete": len(rows) == len(SEEDS) * len(MODES) and not failures,
        "execution_failures": failures,
        "rows": sorted(rows, key=lambda row: (row["seed"], row["mode"])),
        "aggregates": aggregates,
        "paired_results": pairs,
        "challenge": {
            "rows": challenge_rows,
            "parent_paths_found": challenge_parent,
            "candidate_paths_found": challenge_candidate,
            "candidate_recoveries": challenge_recoveries,
            "candidate_regressions": challenge_regressions,
        },
        "formal_checks": checks,
        "promotion_gate_passed": promotion_gate,
        "mechanism_specific_superiority_demonstrated": mechanism_superiority,
        "broad_task_superiority_demonstrated": broad_task_superiority,
        "verdict": verdict,
        "interpretation_limit": (
            "Six fresh paired layouts are descriptive, not a powered "
            "generalization claim. The alias challenge tests the named "
            "mechanism and must not be reported as random-task performance."),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    lines = [
        "# U-B4.9 对 U-B4.7 配对封存验证", "",
        "> 六个全新随机完整任务用于广义回归；十二个预注册别名案例只用于机制压力测试。",
        "",
        "## 完整任务", "",
        (f"- U-B4.7：完整布局 {parent['complete_layouts']}/{parent['layouts']}，"
         f"物块 {parent['block_successes']}/{parent['block_trials']}。"),
        (f"- U-B4.9：完整布局 {candidate['complete_layouts']}/{candidate['layouts']}，"
         f"物块 {candidate['block_successes']}/{candidate['block_trials']}，"
         f"别名恢复 {candidate['alias_recovery_count']} 次。"),
        (f"- 配对：胜 {sum(p['outcome'] == 'win' for p in pairs)}，"
         f"平 {sum(p['outcome'] == 'tie' for p in pairs)}，"
         f"负 {sum(p['outcome'] == 'loss' for p in pairs)}。"),
        "", "## 别名机制压力测试", "",
        (f"- U-B4.7 找到 {challenge_parent}/{len(challenge_rows)} 条路线；"
         f"U-B4.9 找到 {challenge_candidate}/{len(challenge_rows)} 条路线。"),
        (f"- U-B4.9 恢复 {challenge_recoveries} 个父版本失败，"
         f"回归 {challenge_regressions} 个。"),
        "", "## 预注册结论", "",
        *[f"- {'通过' if value else '失败'}：{name}"
          for name, value in checks.items()],
        "", f"- 协议 SHA256：`{protocol_hash}`。",
        f"- 晋级安全门：{'通过' if promotion_gate else '未通过'}。",
        f"- 结论代码：`{verdict}`。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(_preflight_payload(), ensure_ascii=False, indent=2))
        return
    protocol, protocol_hash = freeze_protocol()
    print(json.dumps({
        "protocol_sha256": protocol_hash,
        "seeds": protocol["seeds"],
        "prior_recorded_seed_overlap": protocol[
            "prior_recorded_seed_overlap"],
        "challenge_case_count": len(
            protocol["challenge_design"]["cases"]),
    }, ensure_ascii=False, indent=2), flush=True)
    if args.freeze_only:
        return
    jobs = max(1, int(args.jobs))
    rows, failures = [], []
    # Parent phase is completed before candidate phase so paired layouts reuse
    # exactly the same pre-existing layout cache without cross-process races.
    for mode in MODES:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            future_map = {
                pool.submit(_run_one, mode, seed, protocol_hash): seed
                for seed in SEEDS}
            for future in concurrent.futures.as_completed(future_map):
                seed = future_map[future]
                row, failure = future.result()
                if row is not None:
                    rows.append(row)
                    print(
                        f"[task] {mode} seed={seed}: "
                        f"{row['block_successes']}/3", flush=True)
                if failure is not None:
                    failures.append(failure)
                    print(f"[task] {mode} seed={seed}: failed", flush=True)
    challenge_rows = _run_challenges(
        protocol["challenge_design"]["cases"])
    result = _write_results(
        protocol_hash, rows, failures, challenge_rows)
    print(json.dumps({
        "promotion_gate_passed": result["promotion_gate_passed"],
        "mechanism_specific_superiority_demonstrated": result[
            "mechanism_specific_superiority_demonstrated"],
        "broad_task_superiority_demonstrated": result[
            "broad_task_superiority_demonstrated"],
        "verdict": result["verdict"],
        "aggregates": result["aggregates"],
        "paired_results": result["paired_results"],
        "challenge": result["challenge"],
        "formal_checks": result["formal_checks"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
