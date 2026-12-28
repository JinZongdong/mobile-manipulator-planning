"""Exercise feedback coverage on direct drive, turn and reverse motions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import main_ub4_7
from nav import GridMap
from nav_ub4_7 import ClosedLoopKinematicDriver


ROOT = Path(__file__).resolve().parent
OUTPUT = (ROOT / "output" / "research" / "data" /
          "ub4_v7_feedback_coverage_development.json")
BaseEnv = main_ub4_7.frozen_main.SimEnv


class SnapshotPulseEnv(BaseEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pulse_started_s = None

    def dynamics_snapshot(self):
        snapshot = super().dynamics_snapshot()
        moving_command = bool(
            np.max(np.abs(self.data.ctrl[self.ctrl_wheels])) > 0.01)
        if moving_command and self._pulse_started_s is None:
            self._pulse_started_s = float(self.data.time)
        active = bool(
            self._pulse_started_s is not None and
            float(self.data.time) - self._pulse_started_s < 0.55)
        if active:
            snapshot["vx_body_mps"] = 0.10
            snapshot["yaw_rate_rps"] = 0.20
            snapshot["lateral_slip_proxy_mps"] = {
                name: 0.16 for name in ("fl", "fr", "rl", "rr")}
        return snapshot


def _run(action):
    env = SnapshotPulseEnv(
        render=False, carry_mode="assisted", operation_hold="brake")
    try:
        gmap = GridMap(mechanics=env.mechanics_profile(
            uncertainty_enabled=True))
        driver = ClosedLoopKinematicDriver(
            env, gmap, tracking_mode="stopgo", planner_mode="ustable")
        position, yaw = env.chassis_pose()
        if action == "drive_to":
            outcome = driver.drive_to(
                (float(position[0] + 0.10), float(position[1])),
                tol=0.04, timeout=4.0)
        elif action == "turn_to":
            outcome = driver.turn_to(float(yaw + 0.35), timeout=6.0)
        elif action == "back_up":
            outcome = driver.back_up(distance=0.08, timeout=4.0)
        else:
            raise ValueError(action)
        feedback = driver.planning_summary()["execution_feedback"]
        return {
            "action": action,
            "motion_returned_success": bool(outcome),
            "slowdown_count": int(feedback["slowdown_count"]),
            "stop_and_replan_count": int(
                feedback["stop_and_replan_count"]),
            "minimum_feedback_scale": float(
                feedback["minimum_feedback_scale"]),
            "feedback_event_count": len(feedback["events"]),
            "numerical_abort_count": int(feedback["numerical_abort_count"]),
        }
    finally:
        env.close_visual()


def main():
    rows = [_run(action) for action in ("drive_to", "turn_to", "back_up")]
    checks = {
        "all_motion_entries_observed": all(
            row["feedback_event_count"] >= 1 for row in rows),
        "all_motion_entries_slowed": all(
            row["slowdown_count"] >= 1 for row in rows),
        "no_numerical_abort": all(
            row["numerical_abort_count"] == 0 for row in rows),
    }
    result = {
        "scope": "synthetic snapshot-pulse development coverage test",
        "candidate": "U-B4.7-development",
        "rows": rows,
        "checks": checks,
        "passed": all(checks.values()),
        "interpretation": (
            "Return success is not an acceptance condition; the test only "
            "checks that each motion entry activates the same feedback monitor."),
    }
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
