"""Lightweight R2 speed contracts, using real unchanged navigation loops.

These synthetic planner/tracker tests prove software limit consistency, not
physical speed, stability, or hardware stopping performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import mujoco

from nav_ub4_7 import ClosedLoopKinematicDriver
from nav_ub4_9_r2 import R2KinematicDriver
from nav_v6 import SafetyReplan


class Env:
    def __init__(self, holding=False):
        self.holding = holding
        self.data = SimpleNamespace(time=0.0, qpos=np.zeros(3), qvel=np.zeros(3), ctrl=np.zeros(1))
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002))
        self.xy = np.zeros(3)
        self.stops = 0
        self.yaw, self.linear, self.angular = 0., 0., 0.
        self.commands = []
        self.step_calls = 0

    def payload_mass(self): return .05 if self.holding else 0.0
    def tool_pos(self): return np.array([.40, 0., .30])
    def arm_base_world(self): return np.zeros(3)
    def mechanics_profile(self, **kwargs): return kwargs
    def chassis_pose(self): return self.xy.copy(), self.yaw
    def chassis_xy(self): return self.xy[:2].copy()
    def chassis_yaw(self): return self.yaw
    def chassis_yaw_rate(self): return self.angular
    def ensure_chassis_released(self): return False
    def dynamics_snapshot(self):
        return {"time_s": float(self.data.time), "vx_body_mps": self.linear,
                "yaw_rate_rps": self.angular,
                "wheel_load_fraction": {wheel: .25 for wheel in ("fl", "fr", "rl", "rr")},
                "lateral_slip_proxy_mps": {wheel: 0. for wheel in ("fl", "fr", "rl", "rr")}}
    def set_wheel_vel(self, linear, angular):
        self.linear, self.angular = linear, angular
        self.commands.append((float(linear), float(angular)))
    def stop_wheels(self):
        self.stops += 1
        self.linear, self.angular = 0., 0.
    def step(self, n=1):
        self.step_calls += 1
        duration = n * self.model.opt.timestep
        self.data.time += duration
        self.xy[:2] += duration * self.linear * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        self.yaw += duration * self.angular


class Map:
    def __init__(self, recommendations):
        self.calls, self.last_plan_info = [], {}
        self.recommendations = list(recommendations)

    def set_mechanics(self, profile): self.mechanics = profile
    def plan(self, *args, **kwargs):
        scale = self.recommendations[min(len(self.calls), len(self.recommendations)-1)]
        self.calls.append({"profile": dict(self.mechanics), "recommendation": scale})
        self.last_plan_info = {"recommended_speed_scale": scale}
        return [(0., 0.), (.1, 0.)]
    def _resample_path(self, path, spacing): return path
    def free(self, *xy): return True
    def physical_clearance(self, *xy): return 1.


def run_sequence(cls, scales, holding=False, feedback=.7, transport=.85,
                 follow_outcomes=(False, True), feedback_per_round=None,
                 safety_recovery_on_first=False, goal_yaw=None):
    env, grid = Env(holding), Map(scales)
    driver = cls(env, grid, planner_mode="ustable")
    driver.feedback_speed_scale, driver.transport_speed_scale = feedback, transport
    executions, turns = [], []

    def follow(path, goal_yaw=None):
        index = len(executions)
        if feedback_per_round is not None:
            driver.feedback_speed_scale = feedback_per_round[index]
        executions.append(driver.nominal_motion_limits(holding))
        outcome = follow_outcomes[min(index, len(follow_outcomes)-1)]
        if outcome:
            env.xy = np.array([.1, 0., 0.])
        elif safety_recovery_on_first and index == 0:
            driver._recover_from_safety_replan()
        return outcome

    def turn(yaw, *args, **kwargs):
        turns.append(driver.nominal_motion_limits(holding))
        return True

    driver.follow_path, driver.turn_to = follow, turn
    ok, _ = driver.plan_and_drive((0., 0.), (.1, 0.), goal_yaw=goal_yaw)
    rows = []
    for planned, executed in zip(grid.calls, executions):
        scale = float(planned["recommendation"])
        expected = (planned["profile"]["nominal_speed_mps"] * scale,
                    planned["profile"]["nominal_turn_rate_rps"] * scale)
        rows.append({**planned, "evaluated_limits": expected,
                     "execution_limits": executed,
                     "bounded": bool(all(a <= b + 1e-12 for a, b in zip(executed, expected))),
                     "equal": bool(np.allclose(expected, executed, rtol=0., atol=1e-12))})
    return {"ok": bool(ok), "rows": rows, "turns": turns,
            "replan_requests": driver.replan_request_count,
            "replan_attempts": driver.replan_attempt_count,
            "replan_plan_successes": driver.replan_plan_success_count,
            "replan_execution_successes": driver.replan_execution_success_count,
            "feedback_scale_after_route": driver.feedback_speed_scale}, driver, grid, env


def numerical_terminal_cases():
    rows = []
    sources = ("nonfinite_qpos", "nonfinite_qvel", "nonfinite_ctrl", "nonfinite_time",
               "existing_latch", "mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL")
    for source in sources:
        for action in ("plan_and_drive", "drive_to", "turn_to", "back_up"):
            env, grid = Env(), Map([1.])
            if source.startswith("nonfinite_"):
                name = source.removeprefix("nonfinite_")
                if name == "time": env.data.time = float("nan")
                else: getattr(env.data, name)[0] = float("nan")
            elif source == "existing_latch":
                env.r2_numerical_abort_request = {"reason": "synthetic_existing_failure", "time_s": 0.}
            else:
                env.data.warning = [SimpleNamespace(number=0) for _ in range(20)]
                env.data.warning[int(getattr(mujoco.mjtWarning, source))].number = 1
            driver = R2KinematicDriver(env, grid, planner_mode="ustable")
            if action == "plan_and_drive": result = driver.plan_and_drive((0., 0.), (.1, 0.))[0]
            elif action == "drive_to": result = driver.drive_to((.1, 0.))
            elif action == "turn_to": result = driver.turn_to(.1)
            else: result = driver.back_up(.1)
            driver._recover_from_safety_replan()
            # A finite solver reset does not erase the terminal event.
            env.data.time = 0.
            env.data.qpos[:] = env.data.qvel[:] = env.data.ctrl[:] = 0.
            if hasattr(env.data, "warning"):
                for warning in env.data.warning: warning.number = 0
            repeated = driver.plan_and_drive((0., 0.), (.1, 0.))[0]
            rows.append({"source": source, "entry": action,
                         "rejected_before_movement": not result and env.step_calls == 0 and not env.commands,
                         "terminal_latched": driver._terminal_numerical_abort,
                         "not_ordinary_replan": driver.replan_request_count == 0 and driver.feedback_replan_count == 0,
                         "single_numerical_count": driver.numerical_abort_count == 1,
                         "finite_reset_does_not_resume": not repeated and len(grid.calls) == 0})
    return rows


def validate():
    parent, _, _, _ = run_sequence(ClosedLoopKinematicDriver, (.4, 1.))
    cases = []
    for holding in (False, True):
        for feedback in (.4, .7, 1.):
            for transport in (.55, 1.):
                for scales in ((.4, 1.), (1., .4), (.55, .7, 1.)):
                    outcomes = (False,) * (len(scales)-1) + (True,)
                    result, _, _, _ = run_sequence(
                        R2KinematicDriver, scales, holding=holding,
                        feedback=feedback, transport=transport,
                        follow_outcomes=outcomes, goal_yaw=.2)
                    result.update({"holding": holding, "feedback": feedback,
                                   "transport": transport, "scales": scales})
                    cases.append(result)

    recovery, _, _, _ = run_sequence(
        R2KinematicDriver, (.4, 1.), safety_recovery_on_first=True)
    failed, _, _, _ = run_sequence(R2KinematicDriver, (.4, 1., .7),
                                   follow_outcomes=(False, False, False))
    feedback_down, _, _, _ = run_sequence(
        R2KinematicDriver, (.7,), feedback=1.,
        feedback_per_round=(.4,), follow_outcomes=(True,))

    # A feedback restoration is allowed only between routes.  The previous
    # route's explicit caps remain conservative during subsequent direct trim.
    _, cap_driver, cap_map, cap_env = run_sequence(
        R2KinematicDriver, (.4,), feedback=.4, follow_outcomes=(True,))
    last = cap_driver.route_speed_contract
    cap_driver.feedback_speed_scale = 1.
    cap_driver.planning_speed_scale = 1.
    trim_limits = cap_driver.nominal_motion_limits(False)
    trim_bounded = bool(trim_limits[0] <= last.evaluated_linear_limit_mps + 1e-12 and
                        trim_limits[1] <= last.evaluated_angular_limit_rps + 1e-12)
    # Exercise the actual inherited motion loops against a deterministic fake
    # kinematic plant.  This checks emitted command limits, not physical safety.
    del cap_driver.turn_to
    direct_actions = {
        "direct_drive": cap_driver.drive_to((.16, 0.), tol=.02, timeout=12.),
        "direct_turn": cap_driver.turn_to(.25, timeout=12.),
        "reverse": cap_driver.back_up(.04, timeout=12.),
    }
    direct_commands_bounded = bool(cap_env.commands and all(
        abs(v) <= last.evaluated_linear_limit_mps + 1e-12 and
        abs(w) <= last.evaluated_angular_limit_rps + 1e-12
        for v, w in cap_env.commands))
    cap_map.recommendations = [1.]
    cap_map.calls = []
    # The next explicit model snapshot must be fresh, not capped by that trim.
    cap_driver._refresh_mechanics_for_current_limit()
    fresh_profile = dict(cap_map.mechanics)

    invalid = []
    for value in (float("nan"), float("inf"), -.1, 0., 1.1, None, "bad"):
        env, grid = Env(), Map([value])
        driver = R2KinematicDriver(env, grid, planner_mode="ustable")
        executed = []
        driver.follow_path = lambda *a, **k: executed.append(True)
        ok, _ = driver.plan_and_drive((0., 0.), (.1, 0.))
        direct_blocked = False
        try:
            driver.nominal_motion_limits(False)
        except SafetyReplan:
            direct_blocked = True
        invalid.append({"value": repr(value), "rejected": not ok and not executed,
                        "reason": grid.last_plan_info.get("failure_reason"),
                        "stopped": env.stops > 0,
                        "subsequent_direct_motion_blocked": direct_blocked})
    invalid_input = []
    for name in ("planning_speed_scale", "feedback_speed_scale", "transport_speed_scale"):
        for value in (float("nan"), float("inf"), -.1, 0., 1.1):
            env, grid = Env(), Map([1.])
            driver = R2KinematicDriver(env, grid, planner_mode="ustable")
            setattr(driver, name, value)
            ok, _ = driver.plan_and_drive((0., 0.), (.1, 0.))
            invalid_input.append({"name": name, "value": repr(value),
                                  "rejected_before_planning": not ok and len(grid.calls) == 0,
                                  "stopped": env.stops > 0})
    numerical = numerical_terminal_cases()
    checks = {
        "parent_counterexample_reproduced": not parent["rows"][1]["bounded"],
        "all_36_state_scale_sequences_complete": len(cases) == 36 and all(c["ok"] for c in cases),
        "all_state_scale_sequences_equal_evaluated_limits": all(
            r["equal"] for case in cases for r in case["rows"]),
        "all_goal_turns_within_final_route_contract": all(
            all(a <= b + 1e-12 for a, b in zip(turn, case["rows"][-1]["evaluated_limits"]))
            for case in cases for turn in case["turns"]),
        "safety_replan_counters_preserved": recovery["ok"] and all(recovery[key] == 1 for key in (
            "replan_requests", "replan_attempts", "replan_plan_successes", "replan_execution_successes")),
        "three_failed_rounds_remain_bounded": not failed["ok"] and len(failed["rows"]) == 3 and all(
            r["bounded"] for r in failed["rows"]),
        "feedback_slowdown_remains_bounded": feedback_down["ok"] and all(r["bounded"] for r in feedback_down["rows"]),
        "direct_trim_does_not_exceed_previous_contract_after_restore": trim_bounded,
        "real_motion_loops_complete_on_fake_plant": all(direct_actions.values()),
        "all_emitted_direct_motion_commands_bounded": direct_commands_bounded,
        "next_model_excludes_previous_route_cap": abs(fresh_profile["nominal_speed_mps"] - .18) < 1e-12,
        "all_invalid_recommendations_fail_closed": all(row["rejected"] and row["stopped"] and
            row["subsequent_direct_motion_blocked"] for row in invalid),
        "all_invalid_input_scales_fail_closed": all(row["rejected_before_planning"] and row["stopped"] for row in invalid_input),
        "all_36_numerical_entry_cases_stop_without_step_or_retry": len(numerical) == 36 and all(
            all(row[key] for key in ("rejected_before_movement", "terminal_latched", "not_ordinary_replan",
                                     "single_numerical_count", "finite_reset_does_not_resume"))
            for row in numerical),
    }
    return {"release": "U-B4.9-R2-development", "scope": "synthetic interface contracts, real navigation loop",
            "not_physical_incident_or_hardware_test": True, "safety_thresholds_changed": False,
            "checks": checks, "passed": all(checks.values()), "parent_counterexample": parent,
            "state_scale_cases": cases, "recovery_case": recovery,
            "failed_rounds": failed, "feedback_slowdown": feedback_down,
            "direct_trim_limits": trim_limits, "next_fresh_profile": fresh_profile,
            "fake_plant_direct_actions": direct_actions,
            "fake_plant_emitted_command_count": len(cap_env.commands),
            "invalid_recommendations": invalid, "invalid_input_scales": invalid_input,
            "numerical_terminal_cases": numerical}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(
        "output/research/ub4_r2_development/speed_contract.json"))
    args = parser.parse_args()
    payload = validate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "checks": payload["checks"],
                      "output": str(args.output)}, ensure_ascii=False))
    raise SystemExit(0 if payload["passed"] else 1)


if __name__ == "__main__":
    main()
