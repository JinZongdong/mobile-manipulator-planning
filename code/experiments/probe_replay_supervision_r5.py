"""Short real Windows process/awake probes, not robot or holdout trials."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import controlled_replay_r5 as guard


def run_probe():
    if os.name != "nt":
        raise RuntimeError("This probe checks the Windows implementation")
    runner = guard.load_runner()
    frozen_before = runner.verify(guard.ROOT / "output/research/ub4_r5/paired_holdout/protocol.json")
    guard_before = guard.source_hashes()
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    body = (
        "import json,os,sys,time; "
        "print(json.dumps({'pid':os.getpid(),'parent':os.getppid(),"
        "'python':sys.executable,'prefix':sys.prefix}),flush=True); "
        "time.sleep(float(sys.argv[1]))"
    )
    cases = []
    keep = guard.TemporarySystemRequired()
    with keep:
        for label, delay, budget in (("normal_short_child", ".05", 30.),
                                     ("owned_tree_timeout", "10", .4)):
            command = [sys.executable, "-I", "-c", body, delay]
            launch = guard.OwnedLauncher(lambda: subprocess.Popen(
                command, cwd=guard.ROOT, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8"))
            record, process = guard.watch_process(
                launch, runner.engine.terminate_owned_worker, budget_s=budget)
            output = process.stdout.read() if process is not None and process.poll() is not None else ""
            if process is not None and process.stdout is not None:
                process.stdout.close()
            actual = None
            for line in output.splitlines():
                try:
                    value = json.loads(line)
                    if isinstance(value, dict) and type(value.get("pid")) is int:
                        actual = value
                except ValueError:
                    pass
            cases.append({"label": label, "command": command, "supervision": record,
                "launcher_handle_count": len(launch.owned), "child_stdout": output,
                "child_identity": actual,
                "actual_child_alive_after_exit": guard.process_alive(actual["pid"]) if actual else None,
                "launcher_exited": process is not None and process.poll() is not None})
            if (not cases[-1]["launcher_exited"] or
                    (label == "normal_short_child" and cases[-1]["actual_child_alive_after_exit"] is not False)):
                break
    if len(cases) != 2 or not all(case["launcher_exited"] for case in cases):
        return {"schema_version": 1, "created_at": guard.now(), "passed": False,
            "checks": {"both_diagnostic_children_launched_and_exit_confirmed": False},
            "cases": cases, "keep_awake": keep.record, "guard_source_sha256": guard_before,
            "probe_source_sha256": guard.sha(__file__),
            "scope": "Infrastructure probe failed closed; no further diagnostic child launched"}
    normal, timed = cases
    expected = normal["child_identity"] or {}
    checks = {
        "normal_child_observed_exit_within_unchanged_probe_budget": normal["supervision"]["strict_wall_passed"] is True
            and normal["supervision"]["launcher_returncode"] == 0 and normal["launcher_exited"],
        "normal_child_actual_venv_launch_chain_bound": type(expected.get("pid")) is int and
            (expected.get("pid") == normal["supervision"]["launcher_pid"]
             or expected.get("parent") == normal["supervision"]["launcher_pid"]),
        "normal_child_actual_interpreter_and_prefix": expected.get("python") == sys.executable
            and expected.get("prefix") == sys.prefix,
        "normal_actual_child_observed_not_alive": normal["actual_child_alive_after_exit"] is False,
        "timeout_not_misclassified_as_within_wall_budget": timed["supervision"]["outer_timed_out"] is True
            and timed["supervision"]["strict_wall_passed"] is False,
        "timeout_only_exact_owned_tree_killed_and_confirmed": timed["launcher_handle_count"] == 1
            and timed["launcher_exited"] and
            (timed["supervision"].get("termination") or {}).get("tree_termination_confirmed") is True,
        "timeout_actual_worker_not_known_alive": timed["actual_child_alive_after_exit"] is not True,
        "temporary_request_acknowledged_and_cleared_same_thread": keep.record.get("request_succeeded") is True
            and keep.record.get("clear_succeeded") is True and keep.record.get("same_thread_clear") is True,
        "frozen_robot_runner_identity_preserved": frozen_before.get("passed") is True
            and runner.verify(guard.ROOT / "output/research/ub4_r5/paired_holdout/protocol.json").get("passed") is True,
        "supervisor_source_unchanged_during_probe": guard.source_hashes() == guard_before,
    }
    return {"schema_version": 1, "created_at": guard.now(), "passed": all(checks.values()),
        "checks": checks, "cases": cases, "keep_awake": keep.record,
        "guard_source_sha256": guard_before, "probe_source_sha256": guard.sha(__file__),
        "scope": "Two self-created short diagnostic processes; no robot task, no seed sampling, no holdout replay",
        "not_proof_of": ["1800-second real-time scheduling guarantee", "absence of all host sleep",
                         "all mock interruption paths exercised on the real operating system"],
        "frozen_robot_files_changed": False, "original_formal_results_modified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = guard.project_path(args.output)
    if target.exists():
        raise FileExistsError("Preserve each earlier infrastructure probe")
    result = run_probe()
    guard.save(target, result)
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]),
                      "failed": [key for key, value in result["checks"].items() if not value]}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
