"""Run the fixed R2 qualification serially and retain every outcome."""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import freeze_ub4_r2 as protocol


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/research/ub4_r2_repair"
COMPONENTS = ("speed", "execution", "task_search", "boundaries", "alias", "coverage", "payload")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def component_worker(name, destination):
    if name in ("speed", "execution", "task_search", "boundaries"):
        module = importlib.import_module(f"validate_ub4_r2_{name}")
        sys.argv = [str(Path(__file__)), "--output", str(destination)]
    else:
        import main_ub4_9_r2 as impl
        if name == "alias":
            import validate_ub4_v9_release as module
        elif name == "coverage":
            import ub4_v7_feedback_coverage_validation as module
            module.ClosedLoopKinematicDriver = impl.R2KinematicDriver
        else:
            import ub4_v7_payload_feedback_validation as module
            module.candidate.U_B4_7SimEnv = impl.R2SimEnv
            module.candidate.U_B4_7Controller = impl.R2Controller
            module.candidate.ClosedLoopKinematicDriver = impl.R2KinematicDriver
        module.OUTPUT = destination
        sys.argv = [str(Path(__file__))]
    try:
        module.main()
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    payload = json.loads(destination.read_text(encoding="utf-8"))
    payload["active_release_under_test"] = "U-B4.9-R2"
    payload["component_adapter"] = {
        "component": name,
        "legacy_test_reused_with_R2_classes": name in ("alias", "coverage", "payload"),
        "frozen_test_source_edited": False,
    }
    save(destination, payload)


def run(command, log, timeout):
    started = time.perf_counter()
    try:
        child = subprocess.run(command, cwd=ROOT, env={**os.environ,
            "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"},
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        output, code = child.stdout + "\n" + child.stderr, child.returncode
    except subprocess.TimeoutExpired as exc:
        def decode(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
        output = decode(exc.stdout) + "\n" + decode(exc.stderr) + "\nQUALIFICATION TIMEOUT\n"
        code = -999
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(output, encoding="utf-8")
    return code, time.perf_counter() - started


def aggregate():
    frozen = json.loads(protocol.MANIFEST.read_text(encoding="utf-8"))
    components = {}
    for name in COMPONENTS:
        path = OUT / "components" / f"{name}.json"
        components[name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"passed": False}
    rows = {}
    for spec in frozen["cases"]:
        path = OUT / "qualification" / f"{spec['label']}.result.json"
        rows[spec["label"]] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"passed": False}
    six = [rows[f"task_{seed}"] for seed in (102107, 102223, 102337, 102451, 102563, 102679)]
    completed = sum(bool(row.get("all_targets_complete")) for row in six)
    replay, delayed = rows["task_102679"], rows["task_102679_delayed"]
    trigger, quiet = rows["feedback_84701"], rows["feedback_86257"]
    identity = protocol.verify()
    checks = {
        "original_R1_and_R2_identity_pass": identity["passed"],
        "all_component_contracts_pass": all(value.get("passed") is True for value in components.values()),
        "all_six_previous_layouts_complete": completed == 6,
        "anchors_complete": all(rows[label].get("passed") is True for label in ("task_81119", "task_71011")),
        "all_task_cases_complete_without_safety_failures": all(row.get("passed") is True for row in rows.values()),
        "repeated_102679_decisions_and_physics_equal": bool(replay.get("semantic_sha256")) and
            replay.get("semantic_sha256") == delayed.get("semantic_sha256"),
        "feedback_trigger_changes_decision_and_completes_replacement":
            trigger.get("passed") is True and trigger.get("feedback_decision_count", 0) > 0 and
            trigger.get("replan_execution_success_count", 0) > 0,
        "quiet_feedback_has_no_unnecessary_action": quiet.get("passed") is True and quiet.get("feedback_decision_count") == 0,
        "physical_grasp_truth_perception_example_complete": rows["physical_71011"].get("passed") is True,
    }
    summaries = [row["summary"] for row in six if "summary" in row]
    result = {
        "schema_version": 1, "release": "U-B4.9-R2",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "role": "observed-case correctness and reproducibility qualification; not new holdout",
        "protocol_sha256": protocol.sha(protocol.MANIFEST), "identity": identity,
        "checks": checks, "passed": all(checks.values()),
        "six_layouts": {"complete": completed, "total": 6,
            "block_successes": sum(s["successes"] for s in summaries),
            "block_trials": sum(s["trials"] for s in summaries),
            "all_reports_present": len(summaries) == 6,
            "safety_event_totals": {key: sum(s.get(key, 0) for s in summaries) for key in (
                "persistent_contact_loss_event_count", "raw_contact_transition_count",
                "payload_drop_event_count", "invalid_control_observation_count")},
            "max_wheel_ground_gap_m": max((s.get("max_wheel_ground_gap_m", 0) for s in summaries), default=None),
            "max_predicted_safety_utilization": max((s.get("max_predicted_safety_utilization", 0) for s in summaries), default=None),
        },
        "components": {name: {"passed": value.get("passed"), "artifact": f"components/{name}.json"}
                       for name, value in components.items()},
        "cases": rows,
        "additional_preflight_RGB_diagnostic": frozen["additional_preflight_diagnostic"],
        "limitations": ["No hardware executed", "No external independent reproducer",
                        "Observed-case regression does not establish fresh-test generalization",
                        "RGB physical seed71011 failed in both R1 and R2 because of near-grasp occlusion; this existing perception limitation is unresolved",
                        "The physical example uses simulator-truth perception, not RGB"],
    }
    save(OUT / "qualification_summary.json", result)
    return result


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--component-worker", choices=COMPONENTS)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_root.resolve()
    if args.component_worker:
        component_worker(args.component_worker, args.destination)
        return
    if args.aggregate_only:
        result = aggregate()
        print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, ensure_ascii=False))
        return
    checked = protocol.verify()
    if not checked["passed"]:
        raise RuntimeError(checked)
    frozen = json.loads(protocol.MANIFEST.read_text(encoding="utf-8"))
    state_path = OUT / "qualification_progress.json"
    if state_path.exists():
        raise FileExistsError("Qualification already started. Preserve its outcomes; do not overwrite.")
    state = {"protocol_sha256": protocol.sha(protocol.MANIFEST), "complete": False, "rows": []}
    save(state_path, state)
    for name in COMPONENTS:
        destination = OUT / "components" / f"{name}.json"
        if destination.exists():
            raise FileExistsError(destination)
        state["current"] = f"component_{name}"
        save(state_path, state)
        print(f"[start] component_{name}", flush=True)
        command = [sys.executable, str(Path(__file__)), "--component-worker", name,
                   "--destination", str(destination)]
        code, wall = run(command, destination.with_suffix(".log"), 2400)
        result = json.loads(destination.read_text(encoding="utf-8")) if destination.is_file() else {}
        row = {"case": f"component_{name}", "returncode": code,
               "passed": code == 0 and result.get("passed") is True, "wall_s": wall}
        state["rows"].append(row)
        save(state_path, state)
        print(json.dumps(row), flush=True)
        if not row["passed"]:
            state["stopped_before_task_qualification"] = True
            save(state_path, state)
            raise SystemExit(1)
    for spec in frozen["cases"]:
        checked = protocol.verify()
        if not checked["passed"]:
            raise RuntimeError(checked)
        state["current"] = spec["label"]
        save(state_path, state)
        print(f"[start] {spec['label']}", flush=True)
        command = [sys.executable, str(ROOT / "validate_ub4_r2_system.py"),
            "--case", spec["case"], "--seed", str(spec["seed"]), "--label", spec["label"],
            "--output-root", str(OUT / "qualification")]
        for option in ("query_delay_ms", "hash_seed"):
            if option in spec:
                command += ["--" + option.replace("_", "-"), str(spec[option])]
        for option in ("rgb", "physical", "single"):
            if spec.get(option):
                command.append("--" + option)
        code, wall = run(command, OUT / "qualification" / f"{spec['label']}.parent.log", 5500)
        row = {"case": spec["label"], "returncode": code, "wall_s": wall}
        state["rows"].append(row)
        save(state_path, state)
        print(json.dumps(row), flush=True)
    state["complete"] = True
    save(state_path, state)
    result = aggregate()
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
