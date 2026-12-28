"""Control-level injection test for the U-B4.7 payload-loss event chain."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

import main_ub4_7 as candidate
from config import BLOCK_TOP


ROOT = Path(__file__).resolve().parent
OUTPUT = (ROOT / "output" / "research" / "data" /
          "ub4_v7_payload_feedback_development.json")


def main() -> None:
    env = candidate.U_B4_7SimEnv(
        render=False, carry_mode="assisted", operation_hold="brake")
    try:
        env.reset()
        env.reset_dynamics_summary()
        gmap = candidate.frozen_main.GridMap(mechanics=env.mechanics_profile(
            uncertainty_enabled=True))
        driver = candidate.ClosedLoopKinematicDriver(
            env, gmap, tracking_mode="stopgo", planner_mode="ustable")
        controller = candidate.U_B4_7Controller(env)
        env.payload_abort_request = {
            "event": "payload_loss_abort",
            "time_s": float(env.data.time),
            "color": "red",
            "state_source": "synthetic_gripper_floor_monitor_injection",
            "reason": "floor_contact_while_tool_high",
            "action": "stop_current_action_then_safe_reset_reobserve_replan",
            "cleared_for_retry": False,
        }
        env._payload_abort_events.append(env.payload_abort_request)
        start = np.asarray(env.chassis_xy(), dtype=float)
        drive_ok = driver.drive_to(start + np.asarray([0.20, 0.0]))
        stopped_wheel_command = bool(np.allclose(
            env.data.ctrl[env.ctrl_wheels], 0.0, atol=1e-12))
        recovery_lines = controller.recover_for_retry("red", BLOCK_TOP)
        summary = driver.planning_summary()["execution_feedback"]
        events = list(summary["events"])
        checks = {
            "motion_rejected": drive_ok is False,
            "wheel_command_zeroed": stopped_wheel_command,
            "payload_abort_event_recorded": any(
                event.get("action") == "abort_task_for_payload_loss"
                for event in events),
            "payload_abort_not_counted_as_numerical_failure": (
                summary["numerical_abort_count"] == 0),
            "safe_recovery_cleared_latch": env.payload_abort_request is None,
            "recovery_policy_logged": any(
                "载荷失效" in line for line in recovery_lines),
        }
        payload = {
            "created_at": datetime.now().astimezone().isoformat(
                timespec="seconds"),
            "scope": "development control-event injection",
            "injection": "synthetic payload monitor event before direct drive",
            "drive_ok": bool(drive_ok),
            "feedback_summary": summary,
            "recovery_log": recovery_lines,
            "checks": checks,
            "passed": all(checks.values()),
            "limitation": (
                "This validates event-to-control wiring; physical drop "
                "incidence must be measured in dedicated physical-carry trials."),
        }
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(OUTPUT)
        print(json.dumps(checks, ensure_ascii=False))
        print("passed=", payload["passed"])
    finally:
        env.close_visual()


if __name__ == "__main__":
    main()
