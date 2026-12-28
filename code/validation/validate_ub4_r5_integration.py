"""Actual R5 assembly contracts; artificial events, not physical evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import main_ub4_9_r5 as implementation
import validate_ub4_r3_integration as legacy


def validate(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new integration output path")
    facade = SimpleNamespace(
        R3Controller=implementation.R5Controller,
        R3SimEnv=implementation.R5SimEnv,
        R3KinematicDriver=implementation.R5KinematicDriver,
        selector=implementation.selector,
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
        "actual_inherited_per_step_and_speed_contracts_pass": inherited["passed"],
        "R5_grid_is_the_runtime_task_and_execution_binding": (
            implementation.frozen_main.GridMap is implementation.R5GridMap),
        "R4_controller_driver_and_observation_components_unchanged": (
            implementation.frozen_main.Controller is implementation.parent.R4Controller and
            issubclass(implementation.frozen_main.KinematicDriver, implementation.parent.R4KinematicDriver) and
            implementation.frozen_main.KinematicDriver is implementation.R5KinematicDriver and
            all(report["ub4_r4_component_configuration"].values())),
        "strict_report_identifies_actual_R5": (
            report["report_schema_version"] == 20 and
            report["ub4_v9_release"]["version"] == "U-B4.9-R5" and
            report["software_variant"] == "ub4_9_r5_certified_refined_navigation_recovery" and
            all(report["ub4_r5_component_configuration"].values())),
        "terminal_numerical_fixture_does_not_become_navigation_recovery": (
            report["summary"]["r2_terminal_execution_abort_count"] == 1 and
            report["ub4_r5_navigation_recovery"]["fallback_invoked_count"] == 0 and
            all(not event["method_invoked"] for event in
                report["ub4_r4_final_failure_recovery"]["events"])),
        "new_navigation_summary_has_independent_provenance": (
            report["ub4_r5_navigation_recovery"]["enabled"] is True and
            report["ub4_r5_navigation_recovery"]["detached"] is True),
    }
    return {"release": "U-B4.9-R5", "scope": "assembled inherited guards and strict writer, synthetic events",
        "not_complete_task_or_hardware_evidence": True,
        "checks": checks, "passed": all(checks.values()),
        "inherited_frozen_R3_fixture_source_unchanged": True, "inherited": inherited}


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
