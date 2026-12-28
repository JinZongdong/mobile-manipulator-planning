"""Observed-seed feedback inheritance regression for U-B4.9-R1.

This is release smoke testing, not a new holdout.  It reuses one U-B4.7 case
that triggered recovery and one that correctly required no feedback action.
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
REPORTS = OUT / "reports_ub4_v9_release_feedback_regression"
OUTPUT = DATA / "ub4_v9_release_feedback_regression.json"
SEEDS = (84701, 86257)
YAW_GAIN = 3.0
PULSE_S = 2.0


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _worker(seed, report):
    import main_ub4_9_release as implementation

    base_env = implementation.frozen_main.SimEnv
    original_writer = implementation.frozen_main.write_report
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
        payload["ub4_v9_release_feedback_regression"] = {
            "role": "observed_seed_release_regression_not_holdout",
            "seed": seed,
            "yaw_gain": YAW_GAIN,
            "pulse_s": PULSE_S,
            "disturbance_started_s": (
                None if environment is None else
                environment.disturbance_started_s),
            "disturbance_ended_s": (
                None if environment is None else
                environment.disturbance_ended_s),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        return path

    implementation.frozen_main.SimEnv = PulseYawGainEnv
    implementation.frozen_main.write_report = write_report
    sys.argv = [
        "ub4_v9_release_feedback_regression.py",
        "--instruction", "把红色方块放到绿色区域",
        "--random", "--seed", str(seed), "--no-render",
        "--planner", "ustable", "--tracking", "stopgo",
        "--task-planner", "full", "--carry-mode", "assisted",
        "--operation-hold", "brake", "--retries", "1",
        "--v2-experiment-label", "ub4_9_r1_feedback_regression",
        "--report", str(report),
    ]
    implementation.main_v2._configure_v2_cli()
    implementation.frozen_main.main()


def _row(seed, path, wall_s, returncode):
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    feedback = (payload.get("planning") or {}).get(
        "execution_feedback") or {}
    events = feedback.get("events") or []
    identity = payload.get("ub4_v9_release_feedback_regression") or {}
    return {
        "seed": seed,
        "task_success": int(summary.get("successes", 0) == 1),
        "feedback_decision_changes": sum(
            event.get("action") in {"slow_down", "stop_and_replan"}
            for event in events),
        "replan_execution_success_count": int(
            feedback.get("replan_execution_success_count", 0) or 0),
        "persistent_contact_loss_event_count": int(
            summary.get("persistent_contact_loss_event_count", 0) or 0),
        "payload_drop_event_count": int(
            summary.get("payload_drop_event_count", 0) or 0),
        "numerical_abort_count": int(
            feedback.get("numerical_abort_count", 0) or 0),
        "invalid_control_observation_count": int(
            summary.get("invalid_control_observation_count", 0) or 0),
        "peak_lateral_slip_mps": summary.get(
            "max_abs_lateral_slip_proxy_mps"),
        "disturbance_started": identity.get(
            "disturbance_started_s") is not None,
        "process_wall_s": wall_s,
        "returncode": returncode,
        "report_sha256": _sha(path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-seed", type=int)
    parser.add_argument("--worker-report", type=Path)
    args = parser.parse_args()
    if args.worker_seed is not None:
        if args.worker_report is None:
            parser.error("worker seed requires report path")
        _worker(args.worker_seed, args.worker_report)
        return

    REPORTS.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for seed in SEEDS:
        path = REPORTS / f"seed{seed}.json"
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker-seed", str(seed), "--worker-report", str(path),
        ]
        started = time.perf_counter()
        try:
            process = subprocess.run(
                command, cwd=ROOT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=1200)
        except subprocess.TimeoutExpired as exc:
            failures.append({
                "seed": seed, "reason": "timeout",
                "stdout_tail": (exc.stdout or "")[-1600:]})
            continue
        if not path.exists():
            failures.append({
                "seed": seed, "reason": "missing_report",
                "returncode": process.returncode,
                "stdout_tail": process.stdout[-1600:],
                "stderr_tail": process.stderr[-1600:]})
            continue
        row = _row(
            seed, path, time.perf_counter() - started,
            process.returncode)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    indexed = {row["seed"]: row for row in rows}
    trigger = indexed.get(84701, {})
    quiet = indexed.get(86257, {})
    checks = {
        "both_reports_present": len(rows) == 2 and not failures,
        "both_tasks_succeed": all(
            row["task_success"] == 1 for row in rows),
        "disturbance_applied_both": all(
            row["disturbance_started"] for row in rows),
        "known_trigger_case_changes_decision": (
            trigger.get("feedback_decision_changes", 0) > 0),
        "known_trigger_case_completes_replacement": (
            trigger.get("replan_execution_success_count", 0) > 0),
        "known_quiet_case_has_no_false_action": (
            quiet.get("feedback_decision_changes") == 0),
        "zero_physical_or_numerical_failures": all(
            row["persistent_contact_loss_event_count"] == 0 and
            row["payload_drop_event_count"] == 0 and
            row["numerical_abort_count"] == 0 and
            row["invalid_control_observation_count"] == 0
            for row in rows),
    }
    payload = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "release": "U-B4.9-R1",
        "role": "observed-seed feedback inheritance regression",
        "source_sha256": {
            name: _sha(ROOT / name) for name in (
                "main_ub4_9_release.py", "nav_ub4_9_release.py",
                "main_ub4_9.py", "nav_ub4_9.py", "main_ub4_7.py",
                "nav_ub4_7.py", "ub4_v9_release_feedback_regression.py")},
        "u_b4_7_disturbance_result_sha256": _sha(
            DATA / "ub4_v7_disturbance_holdout_v2.json"),
        "rows": rows,
        "failures": failures,
        "formal_checks": checks,
        "passed": all(checks.values()),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT), "passed": payload["passed"],
        "formal_checks": checks,
    }, ensure_ascii=False, indent=2))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
