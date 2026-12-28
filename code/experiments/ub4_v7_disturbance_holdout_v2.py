"""Infrastructure-corrected U-B4.7 disturbance holdout.

The first preregistered runner exited before simulation because its worker
configured the V2-only CLI before installing the worker argument list.  This
successor keeps that failed protocol and result immutable, uses fresh seeds,
and fixes only the invocation order.  Experiment logic and acceptance gates
remain unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import ub4_v7_disturbance_holdout as v1


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "research"
DATA = OUT / "data"
REPORTS = OUT / "reports_ub4_v7_disturbance_holdout_v2"
PROTOCOL = DATA / "ub4_v7_disturbance_holdout_v2_protocol.json"
SIDECAR = DATA / "ub4_v7_disturbance_holdout_v2_protocol.sha256"
OUTPUT = DATA / "ub4_v7_disturbance_holdout_v2.json"
REPORT = OUT / "ub4_v7_disturbance_holdout_v2.md"
SEEDS = (84701, 85933, 86257)
MODES = v1.MODES

# Reuse the already reviewed aggregation and identity functions, but route
# every artifact to a new namespace so the failed v1 evidence is untouched.
v1.REPORTS = REPORTS
v1.PROTOCOL = PROTOCOL
v1.SIDECAR = SIDECAR
v1.OUTPUT = OUTPUT
v1.REPORT = REPORT
v1.SEEDS = SEEDS


def freeze_protocol() -> tuple[dict, str]:
    if PROTOCOL.exists() or SIDECAR.exists():
        if not (PROTOCOL.exists() and SIDECAR.exists()):
            raise RuntimeError("v2 disturbance protocol/sidecar mismatch")
        digest = v1._sha(PROTOCOL)
        if digest != SIDECAR.read_text(encoding="ascii").strip():
            raise RuntimeError("v2 disturbance protocol hash mismatch")
        payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for relative, expected in payload["source_sha256"].items():
            if v1._sha(ROOT / relative) != expected:
                raise RuntimeError(
                    f"source changed after protocol freeze: {relative}")
        return payload, digest

    overlap = sorted(set(SEEDS) & v1._previous_recorded_seeds())
    if overlap:
        raise RuntimeError(f"v2 disturbance holdout seed overlap: {overlap}")
    sources = {
        "ub4_v7_disturbance_holdout.py",
        "ub4_v7_disturbance_holdout_v2.py",
        "main_ub4_7.py", "nav_ub4_7.py", "nav_v6.py", "nav.py",
        "execution_observation_ub4_7.py", "scene.xml",
        "output/research/data/ub4_v6_joint_model.json",
        "output/research/data/ub4_v7_dependency_manifest.json",
        "output/research/data/ub4_v7_dependency_manifest.sha256",
    }
    payload = {
        "frozen_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "role": "fresh paired disturbance holdout v2; simulation only",
        "supersedes": {
            "protocol": "ub4_v7_disturbance_holdout_protocol.json",
            "reason": (
                "v1 worker rejected a V2-only CLI argument before simulation; "
                "no v1 task outcome was observed"),
            "scientific_configuration_changed": False,
            "fresh_seeds_used": True,
        },
        "research_question": (
            "When loaded yaw response departs from the calibrated model, "
            "does execution feedback change the speed/route decision and "
            "complete a bounded recovery without worsening physical safety?"),
        "seeds": list(SEEDS),
        "prior_recorded_seed_overlap": overlap,
        "modes": list(MODES),
        "disturbance": {
            "type": "unannounced_loaded_yaw_gain_pulse",
            "yaw_gain": v1.YAW_GAIN,
            "pulse_s": v1.PULSE_S,
            "one_pulse_per_task": True,
        },
        "source_sha256": {
            relative: v1._sha(ROOT / relative)
            for relative in sorted(sources)},
        "dependency_manifest_sha256": v1._sha(v1.DEPENDENCY_MANIFEST),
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
    digest = v1._sha(PROTOCOL)
    SIDECAR.write_text(digest + "\n", encoding="ascii")
    return payload, digest


def _worker(mode: str, seed: int, report: Path,
            protocol_hash: str) -> None:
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
                if elapsed < v1.PULSE_S:
                    angular *= v1.YAW_GAIN
                elif self.disturbance_ended_s is None:
                    self.disturbance_ended_s = now
            return super().set_wheel_vel(linear_mps, angular)

    def write_report(*args, **kwargs):
        path = original_writer(*args, **kwargs)
        payload = json.loads(path.read_text(encoding="utf-8"))
        environment = latest["env"]
        payload["disturbance_holdout"] = {
            "protocol_sha256": protocol_hash,
            "dependency_manifest_sha256": v1._sha(
                v1.DEPENDENCY_MANIFEST),
            "mode": mode,
            "seed": seed,
            "type": "unannounced_loaded_yaw_gain_pulse",
            "yaw_gain": v1.YAW_GAIN,
            "pulse_s": v1.PULSE_S,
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
    sys.argv = [
        "ub4_v7_disturbance_holdout_v2.py",
        "--instruction", "把红色方块放到绿色区域",
        "--random", "--seed", str(seed), "--no-render",
        "--planner", "ustable", "--tracking", "stopgo",
        "--task-planner", "full", "--carry-mode", "assisted",
        "--operation-hold", "brake", "--retries", "1",
        "--v2-experiment-label", f"disturbance_{mode}",
        "--report", str(report),
    ]
    # The argument vector must be installed before V2 consumes and removes its
    # private flags.  This is the sole infrastructure correction from v1.
    main_ub4_7.main_v2._configure_v2_cli()
    main_ub4_7.frozen_main.main()


def _run_one(mode: str, seed: int, protocol_hash: str):
    path = v1._report_path(mode, seed)
    existing = v1._valid(path, mode, seed, protocol_hash)
    if existing is not None:
        return v1._row(mode, seed, existing, None, None), None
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
    payload = v1._valid(path, mode, seed, protocol_hash)
    if payload is None:
        return None, {
            "mode": mode, "seed": seed,
            "reason": "missing_or_invalid_report",
            "returncode": process.returncode,
            "stdout_tail": process.stdout[-1600:],
            "stderr_tail": process.stderr[-1600:]}
    return v1._row(mode, seed, payload, wall, process.returncode), None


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
        "supersedes": protocol["supersedes"],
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
                    f"[disturbance-v2] {mode} seed={seed}: "
                    f"success={row['task_success']} "
                    f"feedback={row['feedback_decision_changes']} "
                    f"recovery={row['replan_execution_success_count']}",
                    flush=True)
            if failure is not None:
                failures.append(failure)
                print(f"[disturbance-v2] {mode} seed={seed}: failed",
                      flush=True)
            v1._write_results(protocol_hash, rows, failures)
    result = v1._write_results(protocol_hash, rows, failures)
    print(json.dumps({
        "passed": result["passed"],
        "formal_checks": result["formal_checks"],
        "aggregates": result["aggregates"],
        "paired_effects": result["paired_effects"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
