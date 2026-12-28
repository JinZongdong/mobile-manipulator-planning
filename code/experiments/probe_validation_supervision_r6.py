"""Real short OS supervision probes, deliberately never a robot validation.

Exercises the reviewed strict wall, startup timing, owned worker tracking,
token/PID binding, timeout cleanup and temporary keep-awake APIs. It creates
no MuJoCo model and writes no native scientific task report.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

import validation_ub4_r6 as adapter


ROLE = "R6_infrastructure_probe_only_no_robot_no_dataset_no_qualification"


def child(args):
    adapter.save(args.handshake, {"role": ROLE, "run_token": args.run_token,
        "worker_pid": os.getpid(), "worker_parent_pid": os.getppid(),
        "python_executable": sys.executable, "python_prefix": sys.prefix})
    time.sleep(args.seconds)


def run(output_root):
    out = adapter.project_path(output_root)
    if out.exists():
        raise FileExistsError("Preserve all earlier OS probes")
    out.mkdir(parents=True, exist_ok=False)
    helpers = adapter.helpers
    cases, checks = [], {}
    before = adapter.supervisor_source_hashes()
    keep = helpers.TemporarySystemRequired()
    with keep:
        for label, seconds, budget, startup_delay in (("normal", .03, 5., 0.),
                ("owned_timeout", 10., .8, 0.), ("startup_counted", 10., .8, 1.0)):
            directory = out / label
            directory.mkdir()
            token = secrets.token_hex(24)
            handshake_path = directory / "worker.handshake.json"
            command = [sys.executable, str(Path(__file__).resolve()), "_worker",
                "--run-token", token, "--handshake", str(handshake_path), "--seconds", str(seconds)]
            tracker = adapter._tracker_class(subprocess.Popen, Path(__file__).resolve())
            environment = dict(os.environ)
            environment.pop("PYTHONHOME", None); environment.pop("PYTHONPATH", None)
            environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
            with (directory / "worker.log").open("x", encoding="utf-8") as stream:
                def launch():
                    if startup_delay: time.sleep(startup_delay)
                    return tracker(command, cwd=adapter.ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                monitor, process = helpers.watch_process(helpers.OwnedLauncher(launch),
                    adapter.engine.terminate_owned_worker, budget_s=budget)
            handshake = adapter.read_json(handshake_path) if handshake_path.is_file() else None
            owned = tracker.owned
            binding = bool(handshake and len(owned) == 1 and handshake.get("run_token") == token and
                owned[0][1].get("run_token") == token and owned[0][0].pid == monitor["launcher_pid"] and
                (handshake.get("worker_pid") == monitor["launcher_pid"] or handshake.get("worker_parent_pid") == monitor["launcher_pid"]))
            child_exited = helpers.process_alive(handshake["worker_pid"]) is False if binding else None
            launcher_exited = process is not None and process.poll() is not None
            killed = (monitor.get("termination") or {}).get("tree_termination_confirmed") is True
            clean = launcher_exited and (child_exited is True if binding else killed)
            checks[label + "_one_exact_owned_worker_handle"] = len(owned) == 1 and tracker.launch_attempt_count == 1
            checks[label + "_launcher_and_worker_cleaned"] = clean
            if label == "normal":
                checks["normal_token_and_actual_process_chain_bound"] = binding
                checks["normal_strict_wall_and_success"] = monitor.get("strict_wall_passed") is True and monitor.get("launcher_returncode") == 0
            else:
                checks[label + "_strict_budget_failed_without_subtraction"] = monitor.get("strict_wall_passed") is False and monitor.get("outer_timed_out") is True
            if label == "startup_counted":
                checks["startup_overrun_included_before_worker_execution"] = monitor["elapsed_s"] >= startup_delay and monitor["startup_included"] is True
            case = {"role": ROLE, "label": label, "monitor": monitor, "owned_handle_count": len(owned),
                "token_and_actual_process_binding": binding, "launcher_exited": launcher_exited,
                "bound_worker_exited": child_exited, "cleanup_confirmed": clean, "handshake": handshake,
                "test_timeout_s": budget, "test_startup_delay_s": startup_delay,
                "production_budget_is_unchanged_1800s": adapter.BUDGET_S == 1800.}
            adapter.save(directory / "probe.json", case)
            cases.append(case)
    checks["temporary_awake_requested_and_same_thread_cleared"] = all(keep.record.get(name) is True for name in (
        "request_succeeded", "clear_succeeded", "same_thread_clear"))
    checks["supervisor_source_unchanged"] = before == adapter.supervisor_source_hashes()
    result = {"schema_version": 1, "role": ROLE, "passed": all(checks.values()), "checks": checks,
        "cases": cases, "keep_awake": keep.record, "source_sha256": before,
        "probe_sha256": adapter.sha(__file__),
        "scope": "short real Windows processes only; private reviewed helper APIs, not complete R6 task-wrapper/native validation",
        "robot_runs": 0, "new_environment_claimed": False, "external_reproduction_claimed": False}
    adapter.save(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--output-root", type=Path, required=True)
    worker = sub.add_parser("_worker")
    worker.add_argument("--run-token", required=True)
    worker.add_argument("--handshake", type=Path, required=True)
    worker.add_argument("--seconds", type=float, required=True)
    args = parser.parse_args()
    if args.command == "_worker": child(args)
    else:
        result = run(args.output_root)
        print({"passed": result["passed"], "check_count": len(result["checks"]), "failed": [name for name, value in result["checks"].items() if not value]})
        if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
