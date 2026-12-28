"""Mission abort integration tests, not complete-task or hardware evidence."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import argparse

import mujoco
import numpy as np

import main_ub4_9_r2 as implementation
from config import BLOCK_HALF, LIFT_Z
from execution_boundary_ub4_r2 import TERMINAL_CODE, SKIPPED_CODE
from validate_ub4_r2_execution import SyntheticEnv
from validate_ub4_r2_speed import Map


class BoundaryEnv(SyntheticEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.chassis_distance_m, self.chassis_abs_turn_rad = 0., 0.
        self.carry_mode = "physical"

    def payload_mass(self): return 0.
    def mechanics_profile(self, **kwargs): return kwargs
    def place_pos(self): return np.array([.7, .7, 0.])
    def dynamics_snapshot(self):
        return {"time_s": self.data.time, "vx_body_mps": 0., "yaw_rate_rps": 0.}


def fixture_args(path):
    return SimpleNamespace(
        auto=True, instruction="boundary validation fixture", no_render=True,
        operation_hold="brake", tracking="stopgo", planner="ustable",
        task_planner="full", carry_mode="physical", seed=0, random=False,
        retries=3, report=str(path), save_frames=False)


def fixture_components(**kwargs):
    env = BoundaryEnv(**kwargs)
    ctrl = implementation.R2Controller(env)
    # The mid-trajectory test uses the assembled controller and its original
    # trajectory/guard, but an explicitly synthetic always-reachable IK.
    ctrl.ik = lambda target: np.zeros(4)
    driver = implementation.R2KinematicDriver(env, Map([1.]), planner_mode="ustable")
    return env, ctrl, driver


def loop_case(kind):
    env, ctrl, driver = fixture_components(
        event="numerical" if kind == "arm_mid_trajectory" else None,
        at_step=3 if kind == "arm_mid_trajectory" else None)
    stats = {"parent_calls": 0, "attempts": 0, "ordinary_retries": 0}
    if kind == "preflight":
        env.r2_numerical_abort_request = {"reason": "test_preflight", "time_s": 0.}
    elif kind == "pre_navigation_nominal":
        original_limits = driver.nominal_motion_limits

        def inject_at_nominal(*args, **kwargs):
            env.r2_numerical_abort_request = {"reason": "test_at_pre_nav_nominal", "time_s": 0.}
            return original_limits(*args, **kwargs)

        driver.nominal_motion_limits = inject_at_nominal
    elif kind == "driver_internal_finite_reset":
        original_plan = driver.gmap.plan

        def inject_in_plan(*args, **kwargs):
            path = original_plan(*args, **kwargs)
            env.data.warning = [SimpleNamespace(number=0)
                                for _ in range(int(mujoco.mjtWarning.mjNWARNING))]
            env.data.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number = 1
            return path

        driver.gmap.plan = inject_in_plan
        driver.follow_path = lambda *args, **kwargs: True

    def parent_loop(env, per, ctrl, driver, args, target_color, zone, seq,
                    mission_plan=None):
        stats["parent_calls"] += 1
        for _ in range(args.retries + 1):
            stats["attempts"] += 1
            if kind == "pre_navigation_nominal":
                _, ok = implementation.frozen_main.navigate_to(env, driver, (.4, 0.))
            elif kind == "driver_internal_finite_reset":
                ok, _ = driver.plan_and_drive((0., 0.), (0., 0.))
            else:
                ok = ctrl.move_tool([.24, 0., LIFT_Z])
            if ok:
                return True, {"success": True}
            stats["ordinary_retries"] += 1
            ctrl.recover_for_retry(target_color, 2. * BLOCK_HALF)
        return False, {"success": False}

    manager = implementation.execution_boundary
    manager.events.clear()
    wrapped = manager.wrap_run_single(parent_loop)
    ok, record = wrapped(env, None, ctrl, driver,
                         fixture_args(Path("unused_boundary_fixture.json")), "red", "green", 1)
    valid = bool(not ok and record.get("failure_code") == TERMINAL_CODE and
                 stats["parent_calls"] == (0 if kind == "preflight" else 1) and
                 stats["attempts"] == (0 if kind == "preflight" else 1) and
                 stats["ordinary_retries"] == 0 and driver._terminal_numerical_abort and
                 driver.numerical_abort_count == 1 and
                 (kind != "arm_mid_trajectory" or env.steps == 3))
    return {"case": kind, "passed": valid, "call_counts": stats,
            "steps": env.steps, "record": deepcopy(record),
            "scope": "synthetic parent retry loop + actually assembled R2 components"}, record, driver


def validate(output):
    rows = []
    records = {}
    for kind in ("preflight", "pre_navigation_nominal", "driver_internal_finite_reset", "arm_mid_trajectory"):
        row, record, driver = loop_case(kind)
        rows.append(row)
        records[kind] = record

    env, ctrl, driver = fixture_components(event=None, at_step=None)
    env.r2_numerical_abort_request = {"reason": "outside_mission", "time_s": 0.}
    result = implementation.frozen_main.navigate_to(env, driver, (.4, 0.))
    outside_navigation = bool(result == (None, False) and env.steps == 0)
    direct_result = ctrl.move_tool([.24, 0., LIFT_Z])
    outside_component = direct_result is False and env.steps == 0

    env, ctrl, driver = fixture_components(event=None, at_step=None)
    def programming_error(*args, **kwargs):
        raise RuntimeError("deliberate_unrelated_programming_error")
    raised = False
    try:
        implementation.execution_boundary.wrap_run_single(programming_error)(
            env, None, ctrl, driver, fixture_args(output), "red", "green", 1)
    except RuntimeError as exc:
        raised = str(exc) == "deliberate_unrelated_programming_error"
    methods_restored = bool("pick" not in ctrl.__dict__ and
                            "plan_and_drive" not in driver.__dict__ and
                            "nominal_motion_limits" not in driver.__dict__)
    normal_statistics = {"mean_attempts": 1.5, "recovery_attempts": 2,
                         "recovery_successes": 1, "recovery_success_rate": .5}
    normal_fixture = {
        "trials": [{"target_color": "red", "success": True, "attempt_count": 2,
                    "attempts": [{"success": False}, {"success": True}]}],
        "summary": dict(normal_statistics),
        "failure_taxonomy": {key: value for key, value in normal_statistics.items()
                             if key.startswith("recovery_")},
    }
    normal_report = implementation.execution_boundary.annotate_report(normal_fixture)
    normal_statistics_unchanged = bool(
        all(normal_report["summary"][key] == value for key, value in normal_statistics.items()) and
        all(normal_report["failure_taxonomy"][key] == value
            for key, value in normal_statistics.items() if key.startswith("recovery_")) and
        not normal_report["ub4_r2_execution_boundary"]["unavailable_statistics"])

    # Real environment / real entry / real writer-chain integration.  No
    # physics rollout is needed: the injected terminal latch stops preflight.
    actual_env = implementation.R2SimEnv(
        render=False, carry_mode="physical", operation_hold="brake")
    report_path = output.with_name(output.stem + "_sample_report.json")
    try:
        actual_ctrl = implementation.R2Controller(actual_env)
        actual_driver = implementation.R2KinematicDriver(
            actual_env, implementation.frozen_main.GridMap(), planner_mode="ustable")
        actual_env.r2_numerical_abort_request = {
            "reason": "controlled_real_environment_preflight_latch",
            "time_s": float(actual_env.data.time)}
        before_time, before_steps = float(actual_env.data.time), actual_env._step_count
        ok, actual_record = implementation.frozen_main._run_single(
            actual_env, None, actual_ctrl, actual_driver, fixture_args(report_path),
            "red", "green", 1, mission_plan=None)
        actual_preflight = bool(not ok and actual_record.get("failure_code") == TERMINAL_CODE and
            actual_record["attempt_count"] == 0 and
            float(actual_env.data.time) == before_time and actual_env._step_count == before_steps)

        # Include an unwound mid-action fixture with unknown attempts to prove
        # the entire inherited writer chain accepts None without inventing it.
        report_records = [deepcopy(records["arm_mid_trajectory"])]
        report_records += [{"trial": i, "target_color": color, "success": False,
                            "attempt_count": 0, "attempts": [],
                            "failure_reason": "目标未识别或没有可达停车点"}
                           for i, color in enumerate(("blue", "yellow"), start=2)]
        written = implementation.frozen_main.write_report(
            fixture_args(report_path), None, "green", report_records, .01,
            dynamics=actual_env.dynamics_summary(), planning=actual_driver.planning_summary())
        text = written.read_text(encoding="utf-8")
        report = json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        real_writer_passed = bool(
            report["trials"][0]["failure_code"] == TERMINAL_CODE and
            report["trials"][0]["attempt_count"] is None and
            all(trial["failure_code"] == SKIPPED_CODE for trial in report["trials"][1:]) and
            report["summary"]["mean_attempts"] is None and
            all(report["summary"][key] is None and report["failure_taxonomy"][key] is None
                for key in ("recovery_attempts", "recovery_successes", "recovery_success_rate")) and
            report["summary"]["r2_terminal_execution_abort_count"] == 1 and
            report["summary"]["r2_skipped_after_terminal_count"] == 2)
    finally:
        actual_env.close_visual()
    checks = {
        "actual_R2_class_assembly": implementation.frozen_main.Controller is implementation.R2Controller and
                                   implementation.frozen_main.KinematicDriver is implementation.R2KinematicDriver,
        "all_four_mission_fault_positions_terminate_without_retry": all(row["passed"] for row in rows),
        "outside_mission_navigation_returns_controlled_failure": outside_navigation,
        "outside_mission_controller_still_returns_false": outside_component,
        "unrelated_programming_error_is_not_swallowed": raised,
        "instance_method_wrappers_restored_after_error": methods_restored,
        "normal_report_attempt_and_recovery_statistics_remain_unchanged": normal_statistics_unchanged,
        "real_environment_actual_run_single_preflight_stops_without_step": actual_preflight,
        "actual_inherited_R2_writer_chain_accepts_unknown_attempt_count_and_emits_strict_JSON": real_writer_passed,
    }
    return {"scope": "mission-boundary integration, with synthetic fault sources and one actual-env preflight",
            "not_complete_task_or_hardware_evidence": True,
            "no_frozen_source_or_results_modified": True,
            "checks": checks, "passed": all(checks.values()), "cases": rows,
            "actual_preflight_record": actual_record,
            "actual_writer_fixture_report": str(report_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(
        "output/research/revalidation_20261024_r2/boundary_validation.json"))
    args = parser.parse_args()
    payload = validate(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "checks": payload["checks"],
                      "output": str(args.output)}, ensure_ascii=False))
    raise SystemExit(0 if payload["passed"] else 1)


if __name__ == "__main__":
    main()
