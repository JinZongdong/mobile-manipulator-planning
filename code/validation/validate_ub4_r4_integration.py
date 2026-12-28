"""R4 actual assembly, transparently adapting frozen R3 integration fixtures.

Synthetic injected events are software contracts, not hardware or complete
task evidence. Frozen R3 and its tests remain unchanged on disk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import main_ub4_9_r4 as implementation
import validate_ub4_r3_integration as legacy


def validate(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new integration result path")
    # The R3 fixture refers explicitly to R3-named attributes. Only its
    # in-memory facade is adapted; methods and test source are not rewritten.
    facade = SimpleNamespace(
        R3Controller=implementation.R4Controller,
        R3SimEnv=implementation.R4SimEnv,
        R3KinematicDriver=implementation.R4KinematicDriver,
        selector=implementation.parent.selector,
        frozen_main=implementation.frozen_main,
    )
    previous = legacy.implementation
    try:
        legacy.implementation = facade
        inherited = legacy.validate(output)
    finally:
        legacy.implementation = previous
    fixture = output.with_name(output.stem + "_boundary_sample_report.json")
    report = json.loads(fixture.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    checks = {
        "all_adapted_R3_contracts_pass_on_actual_R4_classes": inherited["passed"],
        "R4_controller_is_actual_runtime_binding": (
            implementation.frozen_main.Controller is implementation.R4Controller),
        "actual_R4_writer_emits_strict_JSON_and_correct_version": (
            report["report_schema_version"] == 19 and
            report["ub4_v9_release"]["version"] == "U-B4.9-R4" and
            report["software_variant"] == "ub4_9_r4_nominal_recovery_and_empty_hand_retraction"),
        "numerical_fixture_still_terminal_not_retried_or_recovered": (
            report["summary"]["r2_terminal_execution_abort_count"] == 1 and
            all(not event["method_invoked"] for event in
                report["ub4_r4_final_failure_recovery"]["events"])),
        "new_R4_provenance_blocks_present": all(name in report for name in (
            "ub4_r4_observation_recovery", "ub4_r4_final_failure_recovery")),
    }
    return {"release": "U-B4.9-R4", "scope": "assembled safety integration, artificial events",
        "not_complete_task_or_hardware_evidence": True,
        "adapter": {"frozen_test": "validate_ub4_r3_integration.py", "source_modified": False,
            "R3_fixture_implementation_facade": "R4Controller/R4Env/unchanged_R3_driver"},
        "checks": checks, "passed": all(checks.values()), "legacy_fixtures": inherited}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, ensure_ascii=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
