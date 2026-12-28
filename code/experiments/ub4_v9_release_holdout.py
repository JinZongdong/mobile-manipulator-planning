"""Preregistered release holdout for U-B4.9-R1 versus U-B4.7.

This protocol qualifies a software release patch.  It does not redefine the
scientific U-B4.9 method or replace the earlier six-layout U-B4.9 holdout.
Six previously unrecorded layouts test task non-regression and safety; the
already frozen twelve-case alias set checks preservation of the named repair.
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
REPORTS = OUT / "reports_ub4_v9_release_holdout"
PROTOCOL = DATA / "ub4_v9_release_holdout_protocol.json"
PROTOCOL_SIDECAR = DATA / "ub4_v9_release_holdout_protocol.sha256"
OUTPUT = DATA / "ub4_v9_release_holdout.json"
OUTPUT_SIDECAR = DATA / "ub4_v9_release_holdout.sha256"
REPORT = OUT / "ub4_v9_release_holdout.md"
SEEDS = (101419, 101503, 101611, 101723, 101837, 101951)
MODES = {
    "ub4_7": {
        "entry": "main_ub4_7.py",
        "variant": "ub4_7_closed_loop_candidate",
    },
    "ub4_9_r1": {
        "entry": "main_ub4_9_release.py",
        "variant": "ub4_9_r1_final",
    },
}
OLD_PROTOCOL = DATA / "ub4_v9_paired_holdout_protocol.json"
OLD_PROTOCOL_SIDECAR = DATA / "ub4_v9_paired_holdout_protocol.sha256"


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
                    found.update(
                        item for item in child if isinstance(item, int))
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


def _source_paths():
    manifest = json.loads((
        DATA / "ub4_v7_dependency_manifest.json").read_text(
            encoding="utf-8"))
    sources = set(manifest["files"])
    sources.update({
        "main_ub4_9.py",
        "nav_ub4_9.py",
        "main_ub4_9_release.py",
        "nav_ub4_9_release.py",
        "run_project_final.py",
        "run_project_final.ps1",
        "validate_ub4_v9_release.py",
        "ub4_v9_release_holdout.py",
        "output/research/data/ub4_v9_release_validation.json",
        "output/research/data/ub4_v9_paired_holdout_protocol.json",
        "output/research/data/ub4_v9_paired_holdout_protocol.sha256",
        "output/research/data/ub4_v9_paired_holdout.json",
        "output/research/data/ub4_v9_paired_holdout_review.json",
        "output/research/data/ub4_v6_joint_model.json",
        "output/research/data/ub4_v7_dependency_manifest.json",
        "output/research/data/ub4_v7_dependency_manifest.sha256",
    })
    missing = sorted(path for path in sources if not (ROOT / path).is_file())
    if missing:
        raise RuntimeError(f"missing release sources: {missing}")
    return sorted(sources)


def _old_protocol_identity():
    expected = OLD_PROTOCOL_SIDECAR.read_text(
        encoding="ascii").strip()
    actual = _sha(OLD_PROTOCOL)
    if actual != expected:
        raise RuntimeError("frozen U-B4.9 evidence protocol hash mismatch")
    return actual


def _release_validation():
    payload = json.loads((
        DATA / "ub4_v9_release_validation.json").read_text(
            encoding="utf-8"))
    if not payload.get("passed"):
        raise RuntimeError("release contract validation has not passed")
    return payload


def _preflight_payload():
    previous = _previous_recorded_seeds()
    return {
        "seeds": list(SEEDS),
        "previous_recorded_seed_count": len(previous),
        "prior_recorded_seed_overlap": sorted(set(SEEDS) & previous),
        "source_count": len(_source_paths()),
        "old_u_b4_9_protocol_sha256": _old_protocol_identity(),
        "release_contract_validation_passed": bool(
            _release_validation().get("passed")),
    }


def freeze_protocol():
    if PROTOCOL.exists() or PROTOCOL_SIDECAR.exists():
        if not (PROTOCOL.exists() and PROTOCOL_SIDECAR.exists()):
            raise RuntimeError("release protocol/sidecar mismatch")
        digest = _sha(PROTOCOL)
        if digest != PROTOCOL_SIDECAR.read_text(
                encoding="ascii").strip():
            raise RuntimeError("release protocol hash mismatch")
        payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for relative, expected in payload["source_sha256"].items():
            if _sha(ROOT / relative) != expected:
                raise RuntimeError(
                    f"release source changed after freeze: {relative}")
        return payload, digest

    previous = _previous_recorded_seeds()
    overlap = sorted(set(SEEDS) & previous)
    if overlap:
        raise RuntimeError(f"release holdout seed overlap: {overlap}")
    validation = _release_validation()
    sources = _source_paths()
    old_protocol_hash = _old_protocol_identity()
    payload = {
        "schema_version": 1,
        "frozen_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "role": "fresh U-B4.9-R1 release qualification",
        "scientific_method": "U-B4.9",
        "release_candidate": "U-B4.9-R1",
        "research_question": (
            "Does the API-hardened U-B4.9 release preserve task and safety "
            "performance while retaining the previously verified alias "
            "repair under the restored 80000-state budget?"),
        "seeds": list(SEEDS),
        "prior_recorded_seed_overlap": overlap,
        "modes": MODES,
        "source_sha256": {
            relative: _sha(ROOT / relative) for relative in sources},
        "evidence_anchors": {
            "promoted_u_b4_9_protocol_sha256": old_protocol_hash,
            "promoted_u_b4_9_result_sha256": _sha(
                DATA / "ub4_v9_paired_holdout.json"),
            "promoted_u_b4_9_review_sha256": _sha(
                DATA / "ub4_v9_paired_holdout_review.json"),
            "release_contract_validation_sha256": _sha(
                DATA / "ub4_v9_release_validation.json"),
            "release_contract_validation_passed": bool(
                validation.get("passed")),
        },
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
        "primary_metrics": [
            "complete_layouts", "block_successes", "paired_wins_losses",
            "alias_trigger_count", "alias_recovery_count",
            "persistent_contact_loss_event_count",
            "raw_contact_transition_count", "max_wheel_ground_gap_m",
            "payload_drop_event_count", "numerical_abort_count",
            "invalid_control_observation_count",
            "max_predicted_safety_utilization",
        ],
        "acceptance": {
            "all_12_reports_present": True,
            "zero_infrastructure_failures": True,
            "release_complete_layouts_not_lower": True,
            "release_block_successes_not_lower": True,
            "release_has_no_paired_block_loss": True,
            "release_zero_physical_contact_or_payload_failures": True,
            "release_zero_numerical_or_observation_failures": True,
            "release_predicted_safety_utilization_at_most_one": True,
            "every_triggered_alias_is_recovered": True,
            "frozen_12_case_alias_regression_passes": True,
            "result_report_hash_manifest_complete": True,
        },
        "reporting_rules": {
            "all_layouts_remain_in_denominator": True,
            "same_seed_paired_across_methods": True,
            "run_parent_phase_before_release_phase": True,
            "no_post_holdout_tuning": True,
            "descriptive_small_sample": True,
            "random_holdout_need_not_contain_alias_event": True,
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    digest = _sha(PROTOCOL)
    PROTOCOL_SIDECAR.write_text(digest + "\n", encoding="ascii")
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
    identity = payload.get("ub4_v9_release_holdout_identity") or {}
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
    payload["ub4_v9_release_holdout_identity"] = {
        "protocol_sha256": protocol_hash,
        "mode": mode,
        "entry": MODES[mode]["entry"],
        "source_sha256": {
            relative: _sha(ROOT / relative) for relative in (
                "main_ub4_7.py", "main_ub4_9.py", "nav_ub4_9.py",
                "main_ub4_9_release.py", "nav_ub4_9_release.py")
            if (ROOT / relative).is_file()
        },
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return payload


def _row(mode, seed, payload, process_wall_s, returncode):
    summary = payload["summary"]
    planning = payload.get("planning") or {}
    records = planning.get("records") or []
    triggered = sum(bool(record.get("coarse_start_alias_triggered"))
                    for record in records)
    recovered = sum(bool(record.get("coarse_start_alias_recovered"))
                    for record in records)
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
        "alias_trigger_count": triggered,
        "alias_recovery_count": recovered,
        "all_triggered_aliases_recovered": triggered == recovered,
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
    if process.returncode != 0 or not path.exists():
        return None, {
            "mode": mode, "seed": seed,
            "reason": ("nonzero_returncode" if process.returncode != 0
                       else "missing_report"),
            "returncode": process.returncode,
            "stdout_tail": process.stdout[-2000:],
            "stderr_tail": process.stderr[-2000:]}
    _attach_identity(path, mode, protocol_hash)
    payload = _valid(path, mode, seed, protocol_hash)
    if payload is None:
        return None, {"mode": mode, "seed": seed,
                      "reason": "report_identity_mismatch"}
    return _row(mode, seed, payload, wall, process.returncode), None


def _run_alias_regression(cases):
    from main_ub4_7 import frozen_main
    from nav_ub4_9_release import ReleaseAliasSafeGridMap

    env = frozen_main.SimEnv(render=False)
    profile = env.mechanics_profile(
        nominal_speed_mps=0.18, nominal_turn_rate_rps=0.65,
        uncertainty_enabled=True)
    rows = []
    for case in cases:
        gmap = ReleaseAliasSafeGridMap(mechanics=profile)
        gmap.add_obstacles([(
            *case["obstacle_xy"], case["obstacle_radius_m"],
            "challenge_block")])
        path = gmap.plan(
            tuple(case["start_xy"]), tuple(case["goal_xy"]),
            case["start_yaw_rad"], planner="ustable")
        info = dict(gmap.last_plan_info or {})
        route = info.get("route_mechanics") or {}
        rows.append({
            "case_id": case["case_id"],
            "path_found": path is not None,
            "alias_triggered": bool(
                info.get("coarse_start_alias_triggered")),
            "alias_recovered": bool(
                info.get("coarse_start_alias_recovered")),
            "mechanics_feasible": bool(route.get("feasible", False)),
            "max_safety_utilization": (
                float(route["max_safety_utilization"])
                if route.get("max_safety_utilization") is not None else None),
        })
    return rows


def _aggregate(rows):
    aggregates = {}
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        aggregates[mode] = {
            "layouts": len(selected),
            "complete_layouts": sum(
                row["layout_complete"] for row in selected),
            "block_successes": sum(
                row["block_successes"] for row in selected),
            "block_trials": sum(row["block_trials"] for row in selected),
            "alias_trigger_count": sum(
                row["alias_trigger_count"] for row in selected),
            "alias_recovery_count": sum(
                row["alias_recovery_count"] for row in selected),
            "persistent_contact_loss_event_count": sum(
                row["persistent_contact_loss_event_count"]
                for row in selected),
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
                row["invalid_control_observation_count"]
                for row in selected),
            "max_predicted_safety_utilization": max(
                (row["max_predicted_safety_utilization"]
                 for row in selected), default=0.0),
        }
    return aggregates


def _paired(rows):
    indexed = {(row["mode"], row["seed"]): row for row in rows}
    pairs = []
    for seed in SEEDS:
        if (("ub4_7", seed) not in indexed or
                ("ub4_9_r1", seed) not in indexed):
            continue
        parent = indexed[("ub4_7", seed)]
        release = indexed[("ub4_9_r1", seed)]
        delta = release["block_successes"] - parent["block_successes"]
        pairs.append({
            "seed": seed,
            "ub4_7_block_successes": parent["block_successes"],
            "ub4_9_r1_block_successes": release["block_successes"],
            "block_success_delta": delta,
            "outcome": "win" if delta > 0 else "loss" if delta < 0 else "tie",
            "release_alias_trigger_count": release["alias_trigger_count"],
            "release_alias_recovery_count": release["alias_recovery_count"],
        })
    return pairs


def _write_results(protocol_hash, rows, failures, challenge_rows):
    aggregates = _aggregate(rows)
    pairs = _paired(rows)
    parent = aggregates["ub4_7"]
    release = aggregates["ub4_9_r1"]
    report_hashes = {
        str(_report_path(mode, seed).relative_to(ROOT)).replace("\\", "/"):
        _sha(_report_path(mode, seed))
        for mode in MODES for seed in SEEDS
        if _report_path(mode, seed).is_file()
    }
    checks = {
        "all_12_reports_present": len(rows) == len(SEEDS) * len(MODES),
        "zero_infrastructure_failures": not failures,
        "release_complete_layouts_not_lower": (
            release["complete_layouts"] >= parent["complete_layouts"]),
        "release_block_successes_not_lower": (
            release["block_successes"] >= parent["block_successes"]),
        "release_has_no_paired_block_loss": not any(
            pair["outcome"] == "loss" for pair in pairs),
        "release_zero_physical_contact_or_payload_failures": (
            release["persistent_contact_loss_event_count"] == 0 and
            release["max_wheel_ground_gap_m"] <= 0.00005 and
            release["payload_drop_event_count"] == 0),
        "release_zero_numerical_or_observation_failures": (
            release["numerical_abort_count"] == 0 and
            release["invalid_control_observation_count"] == 0),
        "release_predicted_safety_utilization_at_most_one": (
            release["max_predicted_safety_utilization"] <= 1.0),
        "every_triggered_alias_is_recovered": all(
            row["all_triggered_aliases_recovered"]
            for row in rows if row["mode"] == "ub4_9_r1"),
        "frozen_12_case_alias_regression_passes": (
            len(challenge_rows) == 12 and all(
                row["path_found"] and row["alias_triggered"] and
                row["alias_recovered"] and row["mechanics_feasible"] and
                row["max_safety_utilization"] <= 1.0
                for row in challenge_rows)),
        "result_report_hash_manifest_complete": (
            len(report_hashes) == len(SEEDS) * len(MODES)),
    }
    passed = bool(not failures and all(checks.values()))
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
        "alias_regression": {
            "case_count": len(challenge_rows),
            "rows": challenge_rows,
        },
        "report_sha256": report_hashes,
        "formal_checks": checks,
        "release_gate_passed": passed,
        "verdict": (
            "u_b4_9_r1_qualified_as_final_release" if passed else
            "u_b4_9_r1_not_qualified"),
        "interpretation_limit": (
            "This six-layout sample qualifies a narrow software patch. "
            "Scientific claims about the alias mechanism additionally rely "
            "on the earlier preregistered U-B4.9 protocol."),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    OUTPUT_SIDECAR.write_text(_sha(OUTPUT) + "\n", encoding="ascii")
    lines = [
        "# U-B4.9-R1 发布封存验证", "",
        "> 本测试用于发布补丁定型，不把软件硬化包装成新的力学算法。", "",
        "## 新布局完整任务", "",
        (f"- U-B4.7：{parent['complete_layouts']}/{parent['layouts']}个完整布局，"
         f"{parent['block_successes']}/{parent['block_trials']}个物块。"),
        (f"- U-B4.9-R1：{release['complete_layouts']}/{release['layouts']}个完整布局，"
         f"{release['block_successes']}/{release['block_trials']}个物块。"),
        (f"- 配对：胜{sum(p['outcome'] == 'win' for p in pairs)}、"
         f"平{sum(p['outcome'] == 'tie' for p in pairs)}、"
         f"负{sum(p['outcome'] == 'loss' for p in pairs)}。"),
        (f"- 发布版别名触发{release['alias_trigger_count']}次，"
         f"恢复{release['alias_recovery_count']}次。"),
        "", "## 安全与机制回归", "",
        (f"- 持续离地{release['persistent_contact_loss_event_count']}次，"
         f"逐步接触开闭{release['raw_contact_transition_count']}次，"
         f"掉落{release['payload_drop_event_count']}次，"
         f"数值终止{release['numerical_abort_count']}次。"),
        (f"- 最大预测安全利用率："
         f"{release['max_predicted_safety_utilization']:.6f}。"),
        (f"- 冻结别名案例："
         f"{sum(row['path_found'] for row in challenge_rows)}/"
         f"{len(challenge_rows)}通过。"),
        "", "## 决策", "",
        *[f"- {'通过' if value else '失败'}：{name}"
          for name, value in checks.items()],
        "", f"- 协议SHA256：`{protocol_hash}`。",
        f"- 发布门：{'通过' if passed else '未通过'}。",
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
    }, ensure_ascii=False, indent=2), flush=True)
    if args.freeze_only:
        return

    rows, failures = [], []
    jobs = max(1, int(args.jobs))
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
                    print(
                        f"[task] {mode} seed={seed}: failed", flush=True)
    old_protocol = json.loads(OLD_PROTOCOL.read_text(encoding="utf-8"))
    challenge_rows = _run_alias_regression(
        old_protocol["challenge_design"]["cases"])
    result = _write_results(
        protocol_hash, rows, failures, challenge_rows)
    print(json.dumps({
        "release_gate_passed": result["release_gate_passed"],
        "verdict": result["verdict"],
        "aggregates": result["aggregates"],
        "paired_results": result["paired_results"],
        "formal_checks": result["formal_checks"],
    }, ensure_ascii=False, indent=2))
    if not result["release_gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
