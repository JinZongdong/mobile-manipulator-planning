"""R3 assembled-class safety integration, with transparent R2 test adapters.

This is software-contract evidence with artificial events, not actual object
drop detection or hardware stopping latency. Frozen R2 tests remain unchanged.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import main_ub4_9_r3 as implementation
from config import BLOCK_HALF


def actual_execution():
    class InjectedEnv(implementation.R3SimEnv):
        # R3SimEnv already contains ContactSnapshotSyncEnvMixin. Repeating it
        # here would create a contradictory MRO and would not test assembly.
        injection_step = None
        injection_kind = None

        def step(self, n=1):
            for _ in range(int(n)):
                super().step(1)
                if self._step_count == self.injection_step:
                    request = {"reason": "R3_controlled_latch_injection",
                               "time_s": float(self.data.time)}
                    if self.injection_kind == "payload":
                        self.payload_abort_request = request
                    elif self.injection_kind == "state":
                        self.state_confidence_abort_request = request

    env = InjectedEnv(render=False, operation_hold="brake", carry_mode="physical")
    try:
        env.step(400)
        controller = implementation.R3Controller(env)
        start = int(env._step_count)
        target = env.tool_pos().copy()
        target[2] += .015
        has_ik = controller.ik(target) is not None
        env.injection_step, env.injection_kind = start + 5, "payload"
        move_result = controller.move_tool(target)
        returned_at = int(env._step_count)
        request = env.payload_abort_request
        safety = controller.execution_safety_summary()
        initial_event = safety["events"][-1]
        held_target = bool(np.allclose(env.data.ctrl[env.ctrl_arm], env.qpos_arm(), atol=1e-12))

        env.injection_step, env.injection_kind = None, None
        recovery_lines = controller.recover_for_retry("red", 2. * BLOCK_HALF)
        after_reset = controller.execution_safety_summary()
        acknowledged_after_reset = bool(
            env.payload_abort_request is None and
            after_reset["controlled_reset_postcondition_passes"] == 1 and
            any(event.get("event") == "safe_release_precondition" and event.get("verified")
                for event in after_reset["events"]))

        state_start = int(env._step_count)
        env.injection_step, env.injection_kind = state_start + 5, "state"
        grip_result = controller.set_gripper(0., wait_steps=100)
        state_returned_at = int(env._step_count)
        checks = {
            "actual_R3_class_identity": type(controller) is implementation.R3Controller,
            "actual_target_has_IK": bool(has_ik),
            "payload_event_stops_actual_servo_at_injection_step": bool(
                move_result is False and returned_at == start + 5 and request is not None and
                initial_event["additional_steps_after_detection"] == 0),
            "abort_commands_hold_at_measured_joints": held_target,
            "controlled_reset_verifies_postconditions_before_acknowledgment": acknowledged_after_reset,
            "state_event_stops_actual_gripper_wait_at_injection_step": bool(
                grip_result is False and state_returned_at == state_start + 5 and
                env.state_confidence_abort_request is not None and env._hold_depth == 0),
            "R3_no_render_test_does_not_claim_RGB_recovery": (
                controller.rgb_recovery_summary()["active_recovery_count"] == 0),
        }
        return {"scope": "actual R3 assembled Env/Controller/IK, artificial payload/state latches",
            "perception": "no_render; not an RGB task test",
            "not_a_hardware_stop_or_payload_detection_latency_measurement": True,
            "environment_inheritance": [cls.__name__ for cls in InjectedEnv.__mro__],
            "payload_injected_at_physics_step": start + 5,
            "payload_action_returned_at_physics_step": returned_at,
            "state_injected_at_physics_step": state_start + 5,
            "state_action_returned_at_physics_step": state_returned_at,
            "initial_interruption": initial_event, "recovery_log": recovery_lines,
            "telemetry": controller.execution_safety_summary(),
            "checks": checks, "passed": all(checks.values())}
    finally:
        env.close_visual()


def validate(output):
    output = Path(output)
    fixture_report = output.with_name(output.stem + "_boundary_sample_report.json")
    if output.exists() or fixture_report.exists():
        raise FileExistsError("Use a new output path; do not overwrite integration evidence")
    output.parent.mkdir(parents=True, exist_ok=True)
    actual = actual_execution()

    import validate_ub4_r2_speed as speed_tests
    speed_tests.R2KinematicDriver = implementation.R3KinematicDriver
    speed = speed_tests.validate()
    speed["active_release_under_test"] = "U-B4.9-R3"
    speed["component_adapter"] = {
        "legacy_test_source": "validate_ub4_r2_speed.py",
        "source_modified": False,
        "in_memory_binding": "R2KinematicDriver -> main_ub4_9_r3.R3KinematicDriver",
        "legacy_field_names_preserved": True,
    }

    import validate_ub4_r2_boundaries as boundary_tests
    # The legacy fixture intentionally refers to these module attributes.
    # The actual classes are already defined and inherit the original R2
    # classes, so rebinding these pointers does not create recursive bases.
    parent = boundary_tests.implementation
    original_controller, original_driver = parent.R2Controller, parent.R2KinematicDriver
    try:
        parent.R2Controller = implementation.R3Controller
        parent.R2KinematicDriver = implementation.R3KinematicDriver
        fixture_search = {"sessions": [{"trace": [{"assessment": {
            "min_suspension_margin_m": float("inf"),
            "scope": "synthetic_geometric_only_not_a_physics_measurement"}}]}],
            "r3_performance": {"synthetic_fixture": True}}
        fixture_recovery = {"events": [{"time_s": float("nan"),
            "event": "synthetic_numerical_terminal_not_a_task_measurement"}]}
        with patch.object(implementation.selector, "summary", return_value=fixture_search), \
                patch.object(implementation.R3Controller, "rgb_recovery_summary",
                             return_value=fixture_recovery):
            boundaries = boundary_tests.validate(output.with_name(output.stem + "_boundary.json"))
    finally:
        parent.R2Controller, parent.R2KinematicDriver = original_controller, original_driver
    boundaries["active_release_under_test"] = "U-B4.9-R3"
    boundaries["component_adapter"] = {
        "legacy_test_source": "validate_ub4_r2_boundaries.py",
        "source_modified": False,
        "in_memory_bindings": {
            "implementation.R2Controller": "main_ub4_9_r3.R3Controller",
            "implementation.R2KinematicDriver": "main_ub4_9_r3.R3KinematicDriver"},
        "legacy_check_names_preserved": True,
        "actual_writer": "assembled R3 inherited writer chain",
    }
    serialized_fixture = json.loads(fixture_report.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    search_mirror = serialized_fixture["ub4_r3_task_search"]
    checks = {
        "assembled_R3_execution_checks_pass": actual["passed"],
        "adapted_speed_contracts_pass": speed["passed"],
        "36_actual_R3_state_scale_sequences": len(speed["state_scale_cases"]) == 36,
        "36_actual_R3_numerical_entry_combinations": len(speed["numerical_terminal_cases"]) == 36,
        "adapted_nine_mission_boundaries_pass": boundaries["passed"] and len(boundaries["checks"]) == 9,
        "R3_writer_preserves_parent_unknown_margin_policy_and_full_trace": (
            search_mirror == serialized_fixture["ub4_r2_task_search"] and
            search_mirror["sessions"][0]["trace"][0]["assessment"]["min_suspension_margin_m"] is None and
            search_mirror["sessions"][0]["trace"][0]["assessment"]["scope"] ==
                "synthetic_geometric_only_not_a_physics_measurement" and
            serialized_fixture["summary"]["r2_terminal_execution_abort_count"] == 1),
        "R3_new_telemetry_is_strict_JSON_without_erasing_terminal_failure": (
            serialized_fixture["ub4_r3_rgb_recovery"]["events"][0]["time_s"] is None and
            serialized_fixture["ub4_r3_rgb_recovery"]["events"][0]["event"] ==
                "synthetic_numerical_terminal_not_a_task_measurement" and
            serialized_fixture["summary"]["r2_terminal_execution_abort_count"] == 1),
        "final_assembled_classes_not_replaced_by_legacy_adapters": (
            implementation.frozen_main.Controller is implementation.R3Controller and
            implementation.frozen_main.KinematicDriver is implementation.R3KinematicDriver),
    }
    return {"release": "U-B4.9-R3", "active_release_under_test": "U-B4.9-R3",
        "scope": "assembled safety integration; artificial events and transparently adapted legacy fixtures",
        "frozen_test_sources_modified": False,
        "runtime": {"python_executable": sys.executable, "python": sys.version,
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
            "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE"),
            "versions": {name: importlib.metadata.version(name)
                         for name in ("mujoco", "numpy", "opencv-python")}},
        "checks": checks, "passed": all(checks.values()),
        "actual_execution": actual, "speed": speed, "boundaries": boundaries}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = validate(args.output)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "checks": payload["checks"],
                      "output": str(args.output)}, ensure_ascii=False))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
