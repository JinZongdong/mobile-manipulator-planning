"""Preregistered paired disturbance holdout for the U-B4.7 feedback loop.

The normal-task holdout can establish non-interference, but its nominal runs
do not necessarily exercise recovery.  This protocol therefore injects one
finite, unannounced yaw-response mismatch during loaded motion and compares
the otherwise identical U-B4.7 task stack with feedback disabled or enabled.
"""
from __future__ import annotations

import argparse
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
REPORTS = OUT / "reports_ub4_v7_disturbance_holdout"
PROTOCOL = DATA / "ub4_v7_disturbance_holdout_protocol.json"
SIDECAR = DATA / "ub4_v7_disturbance_holdout_protocol.sha256"
OUTPUT = DATA / "ub4_v7_disturbance_holdout.json"
REPORT = OUT / "ub4_v7_disturbance_holdout.md"
DEPENDENCY_MANIFEST = DATA / "ub4_v7_dependency_manifest.json"

SEEDS = (81173, 82301, 83609)
MODES = ("open_loop", "closed_loop")
YAW_GAIN = 3.0
PULSE_S = 2.0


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
    excluded = {PROTOCOL.resolve(), OUTPUT.resolve()}
    found = set()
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
            raise RuntimeError("disturbance protocol/sidecar mismatch")
        digest = _sha(PROTOCOL)
        if digest != SIDECAR.read_text(encoding="ascii").strip():
            raise RuntimeError("disturbance protocol hash mismatch")
        payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for relative, expected in payload["source_sha256"].items():
            if _sha(ROOT / relative) != expected:
                raise RuntimeError(
                    f"source changed after protocol freeze: {relative}")
        return payload, digest

    overlap = sorted(set(SEEDS) & _previous_recorded_seeds())
    if overlap:
        raise RuntimeError(f"disturbance holdout seed overlap: {overlap}")
    sources = {
        "ub4_v7_disturbance_holdout.py",
        "main_ub4_7.py",
        "nav_ub4_7.py",
        "nav_v6.py",
        "nav.py",
        "execution_observation_ub4_7.py",
        "scene.xml",
        "output/research/data/ub4_v6_joint_model.json",
        "output/research/data/ub4_v7_dependency_manifest.json",
        "output/research/data/ub4_v7_dependency_manifest.sha256",
    }
    payload = {
        "frozen_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "role": "fresh paired disturbance holdout; simulation only",
        "research_question": (
            "When loaded yaw response departs from the calibrated model, "
            "does execution feedback change the speed/route decision and "
            "complete a bounded recovery without worsening physical safety?"),
        "seeds": list(SEEDS),
        "prior_recorded_seed_overlap": overlap,
        "modes": list(MODES),
        "disturbance": {
            "type": "unannounced_loaded_yaw_gain_pulse",
            "yaw_gain": YAW_GAIN,
            "pulse_s": PULSE_S,
            "one_pulse_per_task": True,
        },
        "source_sha256": {
            relative: _sha(ROOT / relative) for relative in sorted(sources)},
        "dependency_manifest_sha256": _sha(DEPENDENCY_MANIFEST),
        "common_configuration": {
            "random_layout": True,
            "instruction": "把红色方块放到绿色区域",
            "planner": "ustable",
            "tracking": "stopgo",
            "task_planner": "full",
            "carry_mode": "assisted",
            "operation_hold": "brake",
            "retries": 1,
            "perception": "sim_truth_degraded_no_render",
            "task_layer": "U-B4.7 identical across paired modes",
        },
        "primary_metrics": [
            "task_success", "feedback_decision_changes",
            "replan_execution_success_count", "peak_lateral_slip_mps",
            "minimum_wheel_load_p05_n", "persistent_contact_loss_s",
            "payload_drop_count", "simulated_task_s"],
        "acceptance": {
            "all_6_reports_present": True,
            "zero_infrastructure_failures": True,
            "disturbance_applied_in_all_runs": True,
            "closed_loop_feedback_triggered_in_at_least_2_of_3": True,
            "closed_loop_replacement_execution_completed_in_at_least_2_of_3": True,
            "zero_numerical_abort": True,
            "zero_persistent_contact_loss": True,
            "zero_payload_drop": True,
            "closed_loop_success_noninferiority_margin_tasks": 1,
            "closed_loop_mean_peak_slip_not_worse_than_open": True,
        },
        "reporting_rules": {
            "all_tasks_remain_in_denominator": True,
            "same_seed_paired_across_modes": True,
            "no_post_holdout_tuning": True,
            "normal_task_holdout_reported_separately": True,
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


def _worker(mode: str, seed: int, report: Path,
            protocol_hash: str) -> None:
    # Imports are intentionally delayed: each worker is a clean process, so
    # module-level monkey patches cannot leak into its paired counterpart.
    import main_ub4_7
    from nav import KinematicDriver
    from nav_ub4_7 import ClosedLoopKinematicDriver

    base_env = main_ub4_7.frozen_main.SimEnv
    original_writer = main_ub4_7.frozen_main.write_report
    latest = {"env": None}

    class PulseYawGainEnv(base_env):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.disturbance_started_s = None
            self.disturbance_ended_s = None
            latest["env"] = self

        def set_wheel_vel(self, linear_mps, yaw_rate_rps):
            angular = float(yaw_rate_rps)
            if self.holding and abs(angular) > 0.01:
                now = float(self.data.time)
                if self.disturbance_started_s is None:
                    self.disturbance_started_s = now
                elapsed = now - self.disturbance_started_s
                if elapsed < PULSE_S:
                    angular *= YAW_GAIN
                elif self.disturbance_ended_s is None:
                    self.disturbance_ended_s = now
            return super().set_wheel_vel(linear_mps, angular)

    def write_report(*args, **kwargs):
        path = original_writer(*args, **kwargs)
        payload = json.loads(path.read_text(encoding="utf-8"))
        environment = latest["env"]
        payload["disturbance_holdout"] = {
            "protocol_sha256": protocol_hash,
            "dependency_manifest_sha256": _sha(DEPENDENCY_MANIFEST),
            "mode": mode,
            "seed": seed,
            "type": "unannounced_loaded_yaw_gain_pulse",
            "yaw_gain": YAW_GAIN,
            "pulse_s": PULSE_S,
            "started_at_sim_time_s": (
                None if environment is None else
                environment.disturbance_started_s),
            "ended_at_sim_time_s": (
                None if environment is None else
                environment.disturbance_ended_s),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8")
        return path

    main_ub4_7.frozen_main.SimEnv = PulseYawGainEnv
    main_ub4_7.frozen_main.KinematicDriver = (
        ClosedLoopKinematicDriver if mode == "closed_loop"
        else KinematicDriver)
    main_ub4_7.frozen_main.write_report = write_report
    main_ub4_7.main_v2._configure_v2_cli()
    sys.argv = [
        "ub4_v7_disturbance_holdout.py",
        "--instruction", "把红色方块放到绿色区域",
        "--random", "--seed", str(seed), "--no-render",
        "--planner", "ustable", "--tracking", "stopgo",
        "--task-planner", "full", "--carry-mode", "assisted",
        "--operation-hold", "brake", "--retries", "1",
        "--v2-experiment-label", f"disturbance_{mode}",
        "--report", str(report),
    ]
    main_ub4_7.frozen_main.main()


def _report_path(mode: str, seed: int) -> Path:
    return REPORTS / f"{mode}_seed{seed}.json"


def _valid(path: Path, mode: str, seed: int,
           protocol_hash: str) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    identity = payload.get("disturbance_holdout") or {}
    checks = (
        int(payload.get("seed", -1)) == seed,
        payload.get("planner_mode") == "ustable",
        payload.get("task_planner") == "full",
        payload.get("random_layout") is True,
        identity.get("protocol_sha256") == protocol_hash,
        identity.get("dependency_manifest_sha256") == _sha(
            DEPENDENCY_MANIFEST),
        identity.get("mode") == mode,
        int(identity.get("seed", -1)) == seed,
        float(identity.get("yaw_gain", -1.0)) == YAW_GAIN,
        float(identity.get("pulse_s", -1.0)) == PULSE_S,
    )
    return payload if all(checks) else None


def _row(mode: str, seed: int, payload: dict,
         process_wall_s: float | None, returncode: int | None) -> dict:
    summary = payload.get("summary") or {}
    feedback = (payload.get("planning") or {}).get(
        "execution_feedback") or {}
    events = feedback.get("events") or []
    identity = payload.get("disturbance_holdout") or {}
    return {
        "mode": mode,
        "seed": seed,
        "task_success": int(summary.get("successes", 0) == 1),
        "block_successes": int(summary.get("successes", 0)),
        "simulated_task_s": summary.get("simulated_task_s"),
        "process_wall_s": process_wall_s,
        "peak_lateral_slip_mps": summary.get(
            "max_abs_lateral_slip_proxy_mps"),
        "minimum_wheel_load_p05_n": summary.get(
            "minimum_wheel_load_p05_n"),
        "persistent_contact_loss_s": summary.get(
            "total_wheel_contact_loss_s"),
        "payload_drop_count": summary.get("payload_drop_event_count"),
        "disturbance_started_s": identity.get("started_at_sim_time_s"),
        "disturbance_ended_s": identity.get("ended_at_sim_time_s"),
        "feedback_slowdowns": sum(
            event.get("action") == "slow_down" for event in events),
        "feedback_stop_and_replan": sum(
            event.get("action") == "stop_and_replan"
            for event in events),
        "feedback_decision_changes": sum(
            event.get("action") in {"slow_down", "stop_and_replan"}
            for event in events),
        "minimum_feedback_scale": feedback.get(
            "minimum_feedback_scale"),
        "replan_request_count": int(
            feedback.get("replan_request_count", 0) or 0),
        "replan_attempt_count": int(
            feedback.get("replan_attempt_count", 0) or 0),
        "replan_plan_success_count": int(
            feedback.get("replan_plan_success_count", 0) or 0),
        "replan_execution_success_count": int(
            feedback.get("replan_execution_success_count", 0) or 0),
        "numerical_abort_count": int(
            feedback.get("numerical_abort_count", 0) or 0),
        "returncode": returncode,
    }


def _run_one(mode: str, seed: int, protocol_hash: str):
    path = _report_path(mode, seed)
    existing = _valid(path, mode, seed, protocol_hash)
    if existing is not None:
        return _row(mode, seed, existing, None, None), None
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker-mode", mode, "--worker-seed", str(seed),
        "--worker-report", str(path),
        "--worker-protocol-sha", protocol_hash,
    ]
    started = time.perf_counter()
    try:
        process = subprocess.run(
            command, cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=1200)
    except subprocess.TimeoutExpired as exc:
        return None, {
            "mode": mode, "seed": seed, "reason": "timeout",
            "stdout_tail": (exc.stdout or "")[-1600:]}
    wall = time.perf_counter() - started
    payload = _valid(path, mode, seed, protocol_hash)
    if payload is None:
        return None, {
            "mode": mode, "seed": seed,
            "reason": "missing_or_invalid_report",
            "returncode": process.returncode,
            "stdout_tail": process.stdout[-1600:],
            "stderr_tail": process.stderr[-1600:]}
    return _row(mode, seed, payload, wall, process.returncode), None


def _mean(rows: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else None


def _write_results(protocol_hash: str, rows: list[dict],
                   failures: list[dict]) -> dict:
    by_mode = {mode: [row for row in rows if row["mode"] == mode]
               for mode in MODES}
    aggregates = {}
    for mode, selected in by_mode.items():
        aggregates[mode] = {
            "tasks": len(selected),
            "task_successes": sum(row["task_success"] for row in selected),
            "disturbances_applied": sum(
                row["disturbance_started_s"] is not None
                for row in selected),
            "feedback_triggered_tasks": sum(
                row["feedback_decision_changes"] > 0
                for row in selected),
            "replacement_execution_completed_tasks": sum(
                row["replan_execution_success_count"] > 0
                for row in selected),
            "feedback_decision_changes": sum(
                row["feedback_decision_changes"] for row in selected),
            "mean_peak_lateral_slip_mps": _mean(
                selected, "peak_lateral_slip_mps"),
            "mean_minimum_wheel_load_p05_n": _mean(
                selected, "minimum_wheel_load_p05_n"),
            "mean_simulated_task_s": _mean(selected, "simulated_task_s"),
            "persistent_contact_loss_s": sum(
                float(row["persistent_contact_loss_s"] or 0.0)
                for row in selected),
            "payload_drops": sum(
                int(row["payload_drop_count"] or 0) for row in selected),
            "numerical_aborts": sum(
                row["numerical_abort_count"] for row in selected),
        }
    open_result = aggregates["open_loop"]
    closed = aggregates["closed_loop"]
    all_rows = len(rows) == len(SEEDS) * len(MODES)
    checks = {
        "all_6_reports_present": all_rows,
        "zero_infrastructure_failures": not failures,
        "disturbance_applied_in_all_runs": (
            all_rows and sum(item["disturbances_applied"]
                             for item in aggregates.values()) == 6),
        "closed_loop_feedback_triggered_in_at_least_2_of_3": (
            closed["feedback_triggered_tasks"] >= 2),
        "closed_loop_replacement_execution_completed_in_at_least_2_of_3": (
            closed["replacement_execution_completed_tasks"] >= 2),
        "zero_numerical_abort": sum(
            item["numerical_aborts"] for item in aggregates.values()) == 0,
        "zero_persistent_contact_loss": sum(
            item["persistent_contact_loss_s"]
            for item in aggregates.values()) <= 1e-12,
        "zero_payload_drop": sum(
            item["payload_drops"] for item in aggregates.values()) == 0,
        "closed_loop_success_within_registered_margin": (
            closed["task_successes"] >= open_result["task_successes"] - 1),
        "closed_loop_mean_peak_slip_not_worse_than_open": (
            closed["mean_peak_lateral_slip_mps"] is not None and
            open_result["mean_peak_lateral_slip_mps"] is not None and
            closed["mean_peak_lateral_slip_mps"] <=
            open_result["mean_peak_lateral_slip_mps"] + 1e-12),
    }
    paired = []
    for seed in SEEDS:
        left = next((row for row in by_mode["open_loop"]
                     if row["seed"] == seed), None)
        right = next((row for row in by_mode["closed_loop"]
                      if row["seed"] == seed), None)
        if left is None or right is None:
            continue
        paired.append({
            "seed": seed,
            "closed_minus_open_peak_slip_mps": (
                float(right["peak_lateral_slip_mps"]) -
                float(left["peak_lateral_slip_mps"])),
            "closed_minus_open_minimum_load_p05_n": (
                float(right["minimum_wheel_load_p05_n"]) -
                float(left["minimum_wheel_load_p05_n"])),
            "closed_minus_open_simulated_task_s": (
                float(right["simulated_task_s"]) -
                float(left["simulated_task_s"])),
            "closed_feedback_decision_changes": right[
                "feedback_decision_changes"],
            "closed_replacement_execution_completed": (
                right["replan_execution_success_count"] > 0),
        })
    payload = {
        "created_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "protocol_sha256": protocol_hash,
        "dependency_manifest_sha256": _sha(DEPENDENCY_MANIFEST),
        "complete": all_rows and not failures,
        "execution_failures": failures,
        "rows": sorted(rows, key=lambda row: (row["seed"], row["mode"])),
        "paired_effects": paired,
        "aggregates": aggregates,
        "formal_checks": checks,
        "passed": bool(not failures and all(checks.values())),
        "interpretation_limit": (
            "Three fresh paired simulated disturbances are descriptive "
            "evidence under truth-state feedback, not a powered robustness "
            "or real-sensor generalization claim."),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    lines = [
        "# U-B4.7 执行反馈扰动封存测试", "",
        "> 三个与历史记录零重合的随机布局，开环/闭环配对；小样本仅作描述性证据。",
        "",
    ]
    for mode, item in aggregates.items():
        lines.append(
            f"- {mode}：任务成功 {item['task_successes']}/{item['tasks']}，"
            f"反馈触发任务 {item['feedback_triggered_tasks']}，"
            f"替代路线执行完成 {item['replacement_execution_completed_tasks']}，"
            f"平均峰值侧滑 {item['mean_peak_lateral_slip_mps']} m/s，"
            f"持续离地 {item['persistent_contact_loss_s']:.3f} 轮·s，"
            f"掉落 {item['payload_drops']}。")
    lines.extend([
        "", "## 预注册检查", "",
        *[f"- {'通过' if value else '失败'}：{name}"
          for name, value in checks.items()],
        "", f"- 协议 SHA256：`{protocol_hash}`。",
        f"- 总体验收：{'通过' if payload['passed'] else '未通过'}。",
        "- 限定：反馈使用 MuJoCo 真值状态；车载估计属于条件扩展。",
    ])
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--worker-mode", choices=MODES)
    parser.add_argument("--worker-seed", type=int)
    parser.add_argument("--worker-report", type=Path)
    parser.add_argument("--worker-protocol-sha")
    args = parser.parse_args()
    if args.worker_mode is not None:
        if (args.worker_seed is None or args.worker_report is None or
                not args.worker_protocol_sha):
            parser.error("worker mode requires seed, report and protocol SHA")
        _worker(args.worker_mode, args.worker_seed, args.worker_report,
                args.worker_protocol_sha)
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
    for seed in SEEDS:
        for mode in MODES:
            row, failure = _run_one(mode, seed, protocol_hash)
            if row is not None:
                rows.append(row)
                print(
                    f"[disturbance] {mode} seed={seed}: "
                    f"success={row['task_success']} "
                    f"feedback={row['feedback_decision_changes']} "
                    f"recovery={row['replan_execution_success_count']}",
                    flush=True)
            if failure is not None:
                failures.append(failure)
                print(f"[disturbance] {mode} seed={seed}: failed",
                      flush=True)
            _write_results(protocol_hash, rows, failures)
    result = _write_results(protocol_hash, rows, failures)
    print(json.dumps({
        "passed": result["passed"],
        "formal_checks": result["formal_checks"],
        "aggregates": result["aggregates"],
        "paired_effects": result["paired_effects"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
