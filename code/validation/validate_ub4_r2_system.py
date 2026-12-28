"""Serial R2 qualification; all outputs are separate from frozen R1 evidence.

Recorded layouts are deliberately called regression, never fresh holdout.
Each worker is a fresh process. Existing reports are not silently reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/research/ub4_r2_repair"
CORE = ("main_ub4_9_r2.py", "nav_ub4_9_r2.py", "execution_safety_ub4_9_r2.py",
        "task_search_ub4_9_r2.py", "execution_boundary_ub4_r2.py", "run_project_ub4_r2.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def semantic_payload(report):
    """Compare decisions and physical results, not wall-clock telemetry."""
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()
                    if "wall" not in key.lower() and key not in {
                        "created_at", "elapsed_s", "planning_time_s", "search_elapsed_s"}}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return clean({
        "summary": report["summary"], "dynamics": report["dynamics"],
        "trials": report["trials"], "planning": report["planning"],
        "task_search": report["ub4_r2_task_search"],
        "manipulation": report.get("ub4_r2_manipulation_safety"),
        "terminal_events": report.get("terminal_task_planning_events"),
    })


def worker(args):
    import main_ub4_9_r2 as implementation
    if args.query_delay_ms:
        import task_search_ub4_9_r2 as search
        original = search._TaskSession.plan

        def delayed(self, *a, **kw):
            time.sleep(args.query_delay_ms / 1000.)
            return original(self, *a, **kw)

        search._TaskSession.plan = delayed
    if args.case == "feedback":
        base_env = implementation.frozen_main.SimEnv

        class PulseYawGainEnv(base_env):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.disturbance_started_s = None
                self.disturbance_ended_s = None

            def set_wheel_vel(self, linear, angular):
                angular = float(angular)
                if self.holding and abs(angular) > .01:
                    now = float(self.data.time)
                    if self.disturbance_started_s is None:
                        self.disturbance_started_s = now
                    if now - self.disturbance_started_s < 2.0:
                        angular *= 3.0
                    elif self.disturbance_ended_s is None:
                        self.disturbance_ended_s = now
                return super().set_wheel_vel(linear, angular)

        implementation.frozen_main.SimEnv = PulseYawGainEnv
        implementation.R2SimEnv = PulseYawGainEnv
        import main_ub4_7
        main_ub4_7.U_B4_7SimEnv = PulseYawGainEnv
    arguments = [str(Path(__file__)), "--random", "--seed", str(args.seed),
        "--planner", "ustable", "--tracking", "stopgo", "--task-planner", "full",
        "--carry-mode", "physical" if args.physical else "assisted",
        "--operation-hold", "brake", "--retries", "1",
        "--v2-experiment-label", args.label, "--report", str(args.report)]
    if not args.rgb:
        arguments.append("--no-render")
    if args.single or args.case == "feedback":
        arguments += ["--instruction", "move red block to green zone"]
    else:
        arguments.append("--auto")
    identity = {
        "case": args.case, "seed": args.seed, "single": args.single,
        "rgb": args.rgb, "physical": args.physical,
        "query_delay_ms": args.query_delay_ms,
        "python_hash_seed": args.hash_seed,
        "role": "observed_case_regression_not_fresh_holdout",
        "source_sha256": {name: sha(ROOT / name) for name in CORE},
        "validation_runner_sha256": sha(Path(__file__)),
        "arguments": arguments[1:],
    }
    sys.argv = arguments
    try:
        implementation.main_v2._configure_v2_cli()
        implementation.frozen_main.main()
    finally:
        if args.report.is_file():
            report = json.loads(args.report.read_text(encoding="utf-8"))
            report["ub4_r2_validation_identity"] = identity
            if args.case == "feedback":
                env = PulseYawGainEnv.latest_instance
                report["ub4_r2_injected_disturbance"] = {
                    "type": "yaw_gain_pulse", "gain": 3., "duration_s": 2.,
                    "started_s": env.disturbance_started_s,
                    "ended_s": env.disturbance_ended_s,
                    "not_a_sensor_estimation_or_hardware_test": True,
                }
            save(args.report, report)


def run_one(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        raise ValueError("label must be an ASCII filename-safe identifier")
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = out / f"{args.label}.json"
    if report.exists() or (out / f"{args.label}.result.json").exists():
        raise FileExistsError("Use a new label; do not overwrite or silently reuse results")
    command = [sys.executable, str(Path(__file__)), "--worker", "--case", args.case,
               "--seed", str(args.seed), "--label", args.label,
               "--report", str(report), "--query-delay-ms", str(args.query_delay_ms),
               "--hash-seed", str(args.hash_seed)]
    for option in ("rgb", "physical", "single"):
        if getattr(args, option):
            command.append("--" + option)
    before = {name: sha(ROOT / name) for name in CORE}
    started = time.perf_counter()
    process = subprocess.run(command, cwd=ROOT, env={**os.environ,
        "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": str(args.hash_seed)}, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=5400)
    wall = time.perf_counter() - started
    (out / f"{args.label}.log").write_text(process.stdout + "\n" + process.stderr,
                                            encoding="utf-8")
    result = {"label": args.label, "seed": args.seed, "case": args.case,
              "process_returncode": process.returncode, "wall_s": wall,
              "report_present": report.is_file(), "source_sha256": before,
              "source_unchanged_during_run": before == {name: sha(ROOT / name) for name in CORE}}
    if report.is_file():
        payload = json.loads(report.read_text(encoding="utf-8"))
        summary = payload["summary"]
        plan = payload["planning"]
        events = plan["execution_feedback"]
        result.update({
            "block_successes": summary["successes"], "block_trials": summary["trials"],
            "all_targets_complete": summary["successes"] == summary["trials"] == (
                1 if args.single or args.case == "feedback" else 3),
            "order": [trial["target_color"] for trial in payload["trials"]],
            "summary": summary,
            "speed_contract_fault_count": plan["speed_contract"]["fault_count"],
            "feedback_decision_count": sum(event.get("action") in {
                "slow_down", "stop_and_replan"} for event in events["events"]),
            "replan_execution_success_count": events["replan_execution_success_count"],
            "semantic_sha256": hashlib.sha256(json.dumps(
                semantic_payload(payload), ensure_ascii=False, sort_keys=True,
                allow_nan=False).encode("utf-8")).hexdigest(),
            "report_sha256": sha(report),
        })
        safe_fields = ("persistent_contact_loss_event_count", "payload_drop_event_count",
                       "invalid_control_observation_count")
        result["safety_checks_passed"] = bool(
            all(summary[key] == 0 for key in safe_fields) and
            events["numerical_abort_count"] == 0 and
            plan["speed_contract"]["fault_count"] == 0 and
            summary["max_predicted_safety_utilization"] <= 1.0 and
            not payload["ub4_r2_manipulation_safety"]["numerical_abort_latched"])
        result["passed"] = bool(result["all_targets_complete"] and
            result["safety_checks_passed"] and process.returncode == 0 and
            result["source_unchanged_during_run"])
    else:
        result["passed"] = False
        result["stderr_tail"] = process.stderr[-4000:]
    save(out / f"{args.label}.result.json", result)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"summary", "source_sha256"}}, ensure_ascii=False), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("task", "feedback"), default="task")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-root", type=Path, default=OUT / "qualification")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--query-delay-ms", type=float, default=0.)
    parser.add_argument("--hash-seed", type=int, default=0)
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    if args.query_delay_ms < 0 or not args.query_delay_ms < 1000:
        parser.error("query delay must be finite and within [0, 1000) ms")
    if args.worker:
        if args.report is None:
            parser.error("worker needs report")
        worker(args)
    else:
        run_one(args)


if __name__ == "__main__":
    main()
