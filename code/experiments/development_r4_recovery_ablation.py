"""Observed-layout R4 component ablations, never registered qualification.

Uses only the original two-attempt budget and existing safety gates. Explicit
component configuration is written by the R4 writer; disabled configurations
cannot pass the normal R4 qualification check. No frozen source is edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import validation_ub4_r4 as validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("nominal_only", "cleanup_only"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = validation.project_path(args.report)
    started = report.with_name(report.stem + ".started.json")
    result_path = report.with_name(report.stem + ".result.json")
    if any(path.exists() for path in (report, started, result_path)):
        raise FileExistsError("Never overwrite an earlier ablation")
    before = validation.source_snapshot()
    before[Path(__file__).name] = validation.sha(Path(__file__))
    identity = {"role": "observed_R4_component_ablation_not_registered_qualification",
        "variant": args.variant, "seed": args.seed, "expected_targets": 3,
        "perception": "RGB", "transport": "physical", "new_test_seed": False,
        "worker_pid": os.getpid(), "python_executable": sys.executable,
        "source_sha256": before, "started_at": validation.now()}
    validation.save(started, identity)
    import main_ub4_9_r4 as implementation
    if args.variant == "nominal_only":
        implementation.frozen_main._run_single = implementation.parent_run_single
        implementation.frozen_main.choose_target = implementation.parent_choose_target
    else:
        implementation.frozen_main.Controller = implementation.parent.R3Controller
    sys.argv = [__file__, "--auto", "--random", "--seed", str(args.seed),
        "--planner", "ustable", "--tracking", "stopgo", "--task-planner", "full",
        "--carry-mode", "physical", "--operation-hold", "brake", "--retries", "1",
        "--report", str(report)]
    started_wall = time.perf_counter()
    error = None
    try:
        implementation.main_v2._configure_v2_cli()
        implementation.frozen_main.main()
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        after = validation.source_snapshot()
        after[Path(__file__).name] = validation.sha(Path(__file__))
        result = {**identity, "source_unchanged": before == after,
            "wall_s": time.perf_counter() - started_wall, "error": error,
            "registered_qualification": False, "report_present": report.is_file()}
        if report.is_file():
            raw = validation.read_json(report)
            result.update({"report_sha256": validation.sha(report), "summary": raw.get("summary"),
                "task_complete": raw.get("summary", {}).get("successes") ==
                    raw.get("summary", {}).get("trials") == 3,
                "configuration": raw.get("ub4_r4_component_configuration"),
                "normal_R4_checks": validation.report_checks(raw, "rgb_physical", 3, "r3"),
                "decision_physics_sha256": hashlib.sha256(json.dumps(
                    validation.decision_physics_payload(raw), sort_keys=True,
                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()})
        validation.save(result_path, result)


if __name__ == "__main__":
    main()
