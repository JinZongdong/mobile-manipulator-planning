"""Preregistered matched task holdout for the U-B4.7 closed-loop question."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "research"
DATA = OUT / "data"
REPORTS = OUT / "reports_ub4_v7_closed_loop_holdout"
PROTOCOL = DATA / "ub4_v7_closed_loop_holdout_protocol.json"
SIDECAR = DATA / "ub4_v7_closed_loop_holdout_protocol.sha256"
OUTPUT = DATA / "ub4_v7_closed_loop_holdout.json"
REPORT = OUT / "ub4_v7_closed_loop_holdout.md"
DEPENDENCY_MANIFEST = DATA / "ub4_v7_dependency_manifest.json"
SEEDS = (71011, 72019, 73009, 74017)
MODES = {
    "geometry_open": {
        "entry": "main_ub4_7_open_loop.py", "planner": "hybrid",
        "variant": "ub4_7_open_loop_ablation"},
    "nominal_mechanics_open": {
        "entry": "main_ub4_7_open_loop.py", "planner": "stable",
        "variant": "ub4_7_open_loop_ablation"},
    "uncertainty_mechanics_open": {
        "entry": "main_ub4_7_open_loop.py", "planner": "ustable",
        "variant": "ub4_7_open_loop_ablation"},
    "uncertainty_mechanics_feedback": {
        "entry": "main_ub4_7.py", "planner": "ustable",
        "variant": "ub4_7_closed_loop_candidate"},
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_seed_values(value, key="") -> set[int]:
    found = set()
    if isinstance(value, dict):
        for child_key, child in value.items():
            if "seed" in str(child_key).lower():
                if isinstance(child, int):
                    found.add(child)
                elif isinstance(child, list):
                    found.update(item for item in child
                                 if isinstance(item, int))
            found.update(_extract_seed_values(child, str(child_key)))
    elif isinstance(value, list):
        for child in value:
            found.update(_extract_seed_values(child, key))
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


def freeze_protocol() -> tuple[dict, str]:
    if PROTOCOL.exists() or SIDECAR.exists():
        if not (PROTOCOL.exists() and SIDECAR.exists()):
            raise RuntimeError("holdout protocol/sidecar mismatch")
        digest = _sha(PROTOCOL)
        if digest != SIDECAR.read_text(encoding="ascii").strip():
            raise RuntimeError("holdout protocol hash mismatch")
        payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for relative, expected in payload["source_sha256"].items():
            if _sha(ROOT / relative) != expected:
                raise RuntimeError(f"source changed after protocol freeze: {relative}")
        return payload, digest

    previous = _previous_recorded_seeds()
    overlap = sorted(set(SEEDS) & previous)
    if overlap:
        raise RuntimeError(f"holdout seed overlap: {overlap}")
    sources = {
        "main_ub4_7.py", "main_ub4_7_open_loop.py",
        "main_ub4_7_state_estimation.py", "nav_ub4_7.py",
        "execution_observation_ub4_7.py", "ub4_v7_closed_loop_holdout.py",
        "scene.xml", "output/research/data/ub4_v6_joint_model.json",
        "output/research/data/ub4_v7_dependency_manifest.json",
        "output/research/data/ub4_v7_dependency_manifest.sha256",
    }
    payload = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "role": "fresh matched four-method task holdout; simulation only",
        "research_question": (
            "How do geometry, nominal mechanics, uncertainty mechanics and "
            "execution feedback change feasible route/speed decisions and task outcomes?"),
        "seeds": list(SEEDS),
        "prior_recorded_seed_overlap": overlap,
        "modes": MODES,
        "source_sha256": {
            relative: _sha(ROOT / relative) for relative in sorted(sources)},
        "dependency_manifest_sha256": _sha(DEPENDENCY_MANIFEST),
        "common_configuration": {
            "random_layout": True,
            "auto_three_block_task": True,
            "tracking": "stopgo",
            "task_planner": "full",
            "carry_mode": "assisted",
            "operation_hold": "brake",
            "retries": 1,
            "perception": "sim_truth_degraded_no_render",
            "task_layer": "U-B4.7 identical across methods",
        },
        "primary_metrics": [
            "complete_layouts", "block_successes", "persistent_contact_loss_s",
            "payload_drops", "maximum_lateral_slip_mps",
            "minimum_wheel_load_p05_n", "simulated_task_s",
            "task_planning_wall_s", "feedback_events"],
        "acceptance": {
            "all_16_reports_present": True,
            "zero_infrastructure_failures": True,
            "zero_feedback_numerical_aborts": True,
            "feedback_persistent_contact_loss_not_worse_than_open": True,
            "feedback_payload_drops_not_worse_than_open": True,
            "feedback_block_success_noninferiority_margin": 1,
        },
        "reporting_rules": {
            "all_layouts_remain_in_denominator": True,
            "same_seed_paired_across_methods": True,
            "report_reuse_requires_protocol_mode_and_source_identity": True,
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


def _report_path(mode: str, seed: int) -> Path:
    return REPORTS / f"{mode}_seed{seed}.json"


def _valid(path: Path, mode: str, seed: int, protocol_hash: str):
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    spec = MODES[mode]
    identity = payload.get("closed_loop_holdout_identity") or {}
    checks = (
        int(payload.get("seed", -1)) == seed,
        payload.get("software_variant") == spec["variant"],
        payload.get("planner_mode") == spec["planner"],
        payload.get("task_planner") == "full",
        payload.get("task_mode") == "auto",
        payload.get("random_layout") is True,
        (payload.get("v2_experiment") or {}).get("label") == mode,
        identity.get("protocol_sha256") == protocol_hash,
        identity.get("mode") == mode,
        identity.get("dependency_manifest_sha256") == _sha(
            DEPENDENCY_MANIFEST),
    )
    return payload if all(checks) else None


def _attach_identity(path: Path, mode: str, protocol_hash: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["closed_loop_holdout_identity"] = {
        "protocol_sha256": protocol_hash,
        "dependency_manifest_sha256": _sha(DEPENDENCY_MANIFEST),
        "mode": mode,
        "entry": MODES[mode]["entry"],
        "planner": MODES[mode]["planner"],
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _row(mode, seed, payload, process_wall_s, returncode):
    summary = payload["summary"]
    execution = (payload.get("planning") or {}).get(
        "execution_feedback") or {}
    events = execution.get("events") or []
    return {
        "mode": mode,
        "seed": seed,
        "layout_complete": int(summary.get("successes", 0) == 3),
        "block_successes": int(summary.get("successes", 0)),
        "block_trials": int(summary.get("trials", 0)),
        "simulated_task_s": summary.get("simulated_task_s"),
        "process_wall_s": process_wall_s,
        "task_planning_wall_s": summary.get("task_planning_wall_time_s"),
        "max_lateral_slip_mps": summary.get(
            "max_abs_lateral_slip_proxy_mps"),
        "minimum_wheel_load_p05_n": summary.get(
            "minimum_wheel_load_p05_n"),
        "persistent_contact_loss_s": summary.get(
            "total_wheel_contact_loss_s"),
        "payload_drop_count": summary.get("payload_drop_event_count"),
        "feedback_event_count": len(events),
        "feedback_slowdowns": sum(
            event.get("action") == "slow_down" for event in events),
        "feedback_stop_or_abort": sum(
            event.get("action") in {
                "stop_and_replan", "abort_task_for_payload_loss",
                "abort_task_for_state_uncertainty", "numerical_abort"}
            for event in events),
        "feedback_numerical_aborts": sum(
            event.get("action") == "numerical_abort" for event in events),
        "returncode": returncode,
    }


def _run_one(mode: str, seed: int, protocol_hash: str):
    path = _report_path(mode, seed)
    existing = _valid(path, mode, seed, protocol_hash)
    if existing is not None:
        return _row(mode, seed, existing, None, None), None
    spec = MODES[mode]
    command = [
        sys.executable, str(ROOT / spec["entry"]),
        "--no-render", "--auto", "--random", "--seed", str(seed),
        "--planner", spec["planner"], "--tracking", "stopgo",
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
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=1800)
    except subprocess.TimeoutExpired as exc:
        return None, {
            "mode": mode, "seed": seed, "reason": "timeout",
            "stdout_tail": (exc.stdout or "")[-1600:]}
    wall = time.perf_counter() - started
    if not path.exists():
        return None, {
            "mode": mode, "seed": seed, "reason": "missing_report",
            "returncode": process.returncode,
            "stdout_tail": process.stdout[-1600:],
            "stderr_tail": process.stderr[-1600:]}
    payload = _attach_identity(path, mode, protocol_hash)
    payload = _valid(path, mode, seed, protocol_hash)
    if payload is None:
        return None, {"mode": mode, "seed": seed,
                      "reason": "report_identity_mismatch"}
    return _row(mode, seed, payload, wall, process.returncode), None


def _aggregate(rows):
    result = {}
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        complete_times = [row["simulated_task_s"] for row in selected
                          if row["layout_complete"] and
                          row["simulated_task_s"] is not None]
        result[mode] = {
            "layouts": len(selected),
            "complete_layouts": sum(row["layout_complete"] for row in selected),
            "block_successes": sum(row["block_successes"] for row in selected),
            "block_trials": sum(row["block_trials"] for row in selected),
            "mean_simulated_task_s_complete": (
                sum(complete_times) / len(complete_times)
                if complete_times else None),
            "total_persistent_contact_loss_s": sum(
                float(row["persistent_contact_loss_s"] or 0.0)
                for row in selected),
            "payload_drops": sum(
                int(row["payload_drop_count"] or 0) for row in selected),
            "feedback_events": sum(
                row["feedback_event_count"] for row in selected),
            "feedback_numerical_aborts": sum(
                row["feedback_numerical_aborts"] for row in selected),
            "mean_max_lateral_slip_mps": (
                sum(float(row["max_lateral_slip_mps"] or 0.0)
                    for row in selected) / len(selected) if selected else None),
            "mean_minimum_wheel_load_p05_n": (
                sum(float(row["minimum_wheel_load_p05_n"] or 0.0)
                    for row in selected) / len(selected) if selected else None),
        }
    return result


def _write_results(protocol_hash, rows, failures):
    aggregates = _aggregate(rows)
    open_result = aggregates["uncertainty_mechanics_open"]
    feedback = aggregates["uncertainty_mechanics_feedback"]
    checks = {
        "all_16_reports_present": len(rows) == len(SEEDS) * len(MODES),
        "zero_infrastructure_failures": not failures,
        "zero_feedback_numerical_aborts": (
            feedback["feedback_numerical_aborts"] == 0),
        "feedback_persistent_contact_loss_not_worse_than_open": (
            feedback["total_persistent_contact_loss_s"] <=
            open_result["total_persistent_contact_loss_s"] + 1e-12),
        "feedback_payload_drops_not_worse_than_open": (
            feedback["payload_drops"] <= open_result["payload_drops"]),
        "feedback_block_success_within_registered_margin": (
            feedback["block_successes"] >=
            open_result["block_successes"] - 1),
    }
    payload = {
        "created_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "protocol_sha256": protocol_hash,
        "dependency_manifest_sha256": _sha(DEPENDENCY_MANIFEST),
        "complete": len(rows) == len(SEEDS) * len(MODES) and not failures,
        "execution_failures": failures,
        "rows": sorted(rows, key=lambda row: (row["seed"], row["mode"])),
        "aggregates": aggregates,
        "formal_checks": checks,
        "passed": bool(not failures and all(checks.values())),
        "interpretation_limit": (
            "Four fresh paired layouts provide descriptive closed-loop evidence, "
            "not a powered generalization claim."),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    lines = [
        "# U-B4.7 四方法新闭环任务封存测试", "",
        "> 四个预注册、与历史记录零重合的配对布局；小样本仅作描述性证据。", "",
    ]
    for mode, item in aggregates.items():
        lines.append(
            f"- {mode}：完整布局 {item['complete_layouts']}/{item['layouts']}，"
            f"物块 {item['block_successes']}/{item['block_trials']}，"
            f"持续离地 {item['total_persistent_contact_loss_s']:.3f} 轮·s，"
            f"掉落 {item['payload_drops']}，反馈事件 {item['feedback_events']}。")
    lines.extend([
        "", "## 预注册检查", "",
        *[f"- {'通过' if value else '失败'}：{name}"
          for name, value in checks.items()],
        "", f"- 协议 SHA256：`{protocol_hash}`。",
        f"- 总体验收：{'通过' if payload['passed'] else '未通过'}。",
    ])
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    protocol, protocol_hash = freeze_protocol()
    print(json.dumps({
        "protocol_sha256": protocol_hash,
        "seeds": protocol["seeds"],
        "prior_recorded_seed_overlap": protocol["prior_recorded_seed_overlap"],
    }, ensure_ascii=False, indent=2), flush=True)
    if args.freeze_only:
        return
    jobs = max(1, int(args.jobs))
    tasks = [(mode, seed) for seed in SEEDS for mode in MODES]
    rows, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        future_map = {
            pool.submit(_run_one, mode, seed, protocol_hash): (mode, seed)
            for mode, seed in tasks}
        for future in concurrent.futures.as_completed(future_map):
            mode, seed = future_map[future]
            row, failure = future.result()
            if row is not None:
                rows.append(row)
                print(f"[holdout] {mode} seed={seed}: "
                      f"{row['block_successes']}/3", flush=True)
            if failure is not None:
                failures.append(failure)
                print(f"[holdout] {mode} seed={seed}: failed", flush=True)
            _write_results(protocol_hash, rows, failures)
    result = _write_results(protocol_hash, rows, failures)
    print(json.dumps({
        "passed": result["passed"],
        "formal_checks": result["formal_checks"],
        "aggregates": result["aggregates"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
