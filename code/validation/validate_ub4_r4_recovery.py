"""Synthetic R4 recovery wiring tests; no MuJoCo physics or task evidence."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from config import CARRY_FRONT, LIFT_Z
from recovery_ub4_9_r4 import install_final_failure_recovery
from validate_ub4_r2_execution import PatchedProbe, SyntheticEnv


class InjectedFailure(RuntimeError):
    pass


class CountingProbe(PatchedProbe):
    def __init__(self, env):
        super().__init__(env)
        self.recovery_calls = 0

    def recover_for_retry(self, *args, **kwargs):
        self.recovery_calls += 1
        return super().recover_for_retry(*args, **kwargs)


class UnretractedProbe(CountingProbe):
    """A false-positive parent event must not override measured arm reach."""
    def recover_for_retry(self, target_color, block_top_z):
        self.recovery_calls += 1
        self._r2_recovery_interrupted = False
        self.env.r2_execution_events.append({"event": "safe_reset_postcondition",
                                             "target_color": target_color, "verified": True})
        return ["synthetic claimed reset, no physical motion"]


class MissingPostconditionProbe(CountingProbe):
    def recover_for_retry(self, *args, **kwargs):
        self.recovery_calls += 1
        self._r2_recovery_interrupted = False
        self.env.tool[:] = [CARRY_FRONT, 0., LIFT_Z]
        return []


class ExplodingProbe(CountingProbe):
    def recover_for_retry(self, *args, **kwargs):
        self.recovery_calls += 1
        raise InjectedFailure("programming error must propagate")


def setup(probe=CountingProbe, event=None, at_step=None, success=False, record=None):
    env = SyntheticEnv(event=event, at_step=at_step)
    env.tool[:] = [.45, 0., LIFT_Z]
    env.desired_tool = env.tool.copy()
    env.data.qpos[:3] = env.tool
    ctrl = probe(env)
    driver = SimpleNamespace(_terminal_numerical_abort=False)
    original_record = deepcopy(record) if record is not None else {
        "success": success, "target_color": "yellow", "attempt_count": 2,
        "attempts": [{"attempt": 1, "success": False}, {"attempt": 2, "success": False}],
        "failure_reason": None if success else "manipulation.pick.probe_lift_failed",
        "failure_code": None if success else "manipulation.pick.probe_lift_failed",
        "failure_stage": None if success else "manipulation.pick"}
    choose_calls = []
    expected_choice = ("red", {"_selected_plan": {"color": "red", "frozen_order": [1, 2, 3]}})

    def parent_run(*args, **kwargs):
        return success, original_record

    def parent_choose(*args, **kwargs):
        choose_calls.append((args, kwargs))
        return expected_choice

    module = SimpleNamespace(_run_single=parent_run, choose_target=parent_choose)
    manager = install_final_failure_recovery(module)
    return SimpleNamespace(env=env, ctrl=ctrl, driver=driver, module=module,
                           manager=manager, record=original_record, choose_calls=choose_calls,
                           expected_choice=expected_choice)


def execute(case, keyword=False):
    if keyword:
        return case.module._run_single(env=case.env, per=None, ctrl=case.ctrl,
            driver=case.driver, args=SimpleNamespace(), target_color="yellow", zone="green", seq=2)
    return case.module._run_single(case.env, None, case.ctrl, case.driver,
                                   SimpleNamespace(), "yellow", "green", 2)


def run_validation():
    checks, details = {}, {}
    protected = [Path(name) for name in ("main_ub4_9_r2.py", "main_ub4_9_r3.py",
        "task_search_ub4_9_r3.py", "nav_ub4_9_r3.py", "observation_ub4_9_r3.py",
        "execution_safety_ub4_9_r2.py", "output/research/data/ub4_v6_joint_model.json")]
    before_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}

    case = setup()
    original = deepcopy(case.record)
    result, record = execute(case)
    event = record["final_failure_recovery"]
    checks["final_normal_empty_failure_invokes_existing_recovery_once"] = (
        result is False and case.ctrl.recovery_calls == 1 and event["method_invoked"])
    checks["new_parent_postcondition_and_measured_tuck_are_both_verified"] = (
        event["verified"] and event["postcondition"]["parent_safe_reset_postcondition_verified"] and
        event["postcondition"]["planar_arm_reach_m"] <= CARRY_FRONT + .035 and
        event["postcondition"]["tool_z_m"] >= LIFT_Z - .02)
    checks["existing_R2_per_step_guard_performs_every_reset_step"] = (
        case.env.steps > 0 and case.ctrl._r2_guarded_physical_steps == case.env.steps and
        event["physical_steps"] == case.env.steps)
    checks["failed_trial_fields_and_attempt_count_preserved"] = all(
        record[key] == value for key, value in original.items())
    checks["no_additional_grasp_attempt_or_fake_success"] = (
        event["additional_grasp_attempts"] == 0 and len(record["attempts"]) == 2 and
        record["success"] is False and result is False)
    choice = case.module.choose_target(case.env, None, None, {"blue"}, {"yellow"})
    checks["verified_reset_leaves_parent_choice_and_order_unchanged"] = (
        choice is case.expected_choice and len(case.choose_calls) == 1)
    summary = case.manager.summary()
    checks["summary_records_requested_invoked_verified_separately"] = (
        summary["requested_count"] == summary["method_invoked_count"] == summary["verified_count"] == 1)
    details["normal_reset"] = summary

    case = setup(success=True)
    original = deepcopy(case.record)
    execute(case)
    checks["success_does_not_trigger_reset_or_physics"] = case.ctrl.recovery_calls == case.env.steps == 0
    checks["successful_trial_preserves_exact_parent_record_without_not_required_field"] = case.record == original
    checks["success_parent_choose_identity_unchanged"] = (
        case.module.choose_target(case.env) is case.expected_choice)
    checks["installer_is_idempotent"] = install_final_failure_recovery(case.module) is case.manager

    for held, carry, name in ((True, None, "holding"), (False, (.1, .0, .0), "carry")):
        case = setup()
        case.env.holding, case.env._carry = held, carry
        case.env.block_pos = lambda color: (_ for _ in ()).throw(AssertionError("do not infer held state from truth"))
        execute(case)
        checks[f"{name}_prevents_extra_release_without_querying_object_truth"] = (
            case.ctrl.recovery_calls == case.env.steps == case.env.carry_off_count == 0 and
            case.env._carry == carry and case.env.holding == held)

    for name, configure in (
        ("latched_numerical", lambda c: setattr(c.env, "r2_numerical_abort_request", {"reason": "test"})),
        ("nonfinite_qpos", lambda c: c.env.data.qpos.__setitem__(0, np.nan)),
        ("driver_terminal", lambda c: setattr(c.driver, "_terminal_numerical_abort", True)),
        ("state_confidence", lambda c: setattr(c.env, "state_confidence_abort_request", {"reason": "test"})),
        ("state_estimation", lambda c: setattr(c.env, "state_estimation_abort_request", {"reason": "test"})),
        ("missing_qvel", lambda c: setattr(c.env.data, "qvel", None)),
        ("missing_qpos", lambda c: setattr(c.env.data, "qpos", None)),
        ("missing_time", lambda c: delattr(c.env.data, "time")),
        ("missing_holding", lambda c: delattr(c.env, "holding")),
        ("unknown_attempt_count", lambda c: c.record.__setitem__("attempt_count", None)),
        ("missing_attempt_count", lambda c: c.record.pop("attempt_count")),
        ("terminal_record", lambda c: c.record.__setitem__("r2_terminal_execution", {"reason": "test"})),
    ):
        case = setup()
        configure(case)
        execute(case)
        next_choice = case.module.choose_target(case.env)
        checks[f"{name}_zero_recovery_steps_and_no_next_normal_choose"] = (
            case.ctrl.recovery_calls == case.env.steps == 0 and
            case.record["final_failure_recovery"]["status"] == "blocked" and
            next_choice[0] is None and not case.choose_calls)

    case = setup()
    case.env.data.warning = [SimpleNamespace(number=0) for _ in range(int(mujoco.mjtWarning.mjNWARNING))]
    case.env.data.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number = 1
    execute(case)
    checks["finite_solver_reset_warning_still_prevents_reset"] = case.ctrl.recovery_calls == case.env.steps == 0

    for probe, name in ((UnretractedProbe, "claimed_parent_success_but_extended_arm"),
                        (MissingPostconditionProbe, "no_fresh_parent_postcondition")):
        case = setup(probe=probe)
        execute(case)
        blocked = case.module.choose_target(case.env)
        checks[f"{name}_cannot_be_marked_verified"] = (
            case.ctrl.recovery_calls == 1 and not case.record["final_failure_recovery"]["verified"] and
            blocked[0] is None and not case.choose_calls)

    for kind in ("numerical", "state"):
        case = setup(event=kind, at_step=3)
        execute(case)
        event = case.record["final_failure_recovery"]
        stop_steps = case.env.steps
        next_choice = case.module.choose_target(case.env)
        checks[f"{kind}_during_reset_interrupts_at_detection_and_latches_stop"] = (
            stop_steps == 3 and case.env.steps == stop_steps and
            case.ctrl.recovery_calls == 1 and event["status"] == "blocked" and
            not event["verified"] and next_choice[0] is None and not case.choose_calls and
            case.env.carry_off_count == 1)
        details[f"{kind}_during_recovery"] = case.manager.summary()

    case = setup(probe=ExplodingProbe)
    propagated = False
    try:
        execute(case)
    except InjectedFailure:
        propagated = True
    checks["unexpected_recovery_exception_propagates_and_keeps_failure_latched"] = (
        propagated and case.record["final_failure_recovery"]["exception_type"] == "InjectedFailure" and
        case.module.choose_target(case.env)[0] is None)

    case = setup()
    def raises_before_normal_result(*args, **kwargs):
        raise InjectedFailure("parent mission error")
    case.module._run_single = case.manager.wrap_run_single(raises_before_normal_result)
    propagated = False
    try:
        execute(case)
    except InjectedFailure:
        propagated = True
    checks["unexpected_parent_exception_never_triggers_recovery_and_propagates"] = (
        propagated and case.ctrl.recovery_calls == case.env.steps == 0 and not case.manager.events)

    case = setup()
    execute(case, keyword=True)
    checks["keyword_mission_interface_supported"] = case.record["final_failure_recovery"]["verified"]
    checks["summary_is_strict_JSON_and_detached_copy"] = bool(json.dumps(case.manager.summary(), allow_nan=False))
    copied = case.manager.summary()
    copied["events"][0]["status"] = "modified"
    checks["summary_does_not_expose_mutable_internal_event"] = case.manager.summary()["events"][0]["status"] == "verified"
    checks["all_frozen_sources_and_mechanics_model_unchanged"] = all(
        hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
        for name, digest in before_hashes.items())
    return {"scope": "synthetic component contract; no MuJoCo physical simulation, task or holdout evidence",
            "passed": all(checks.values()), "checks": checks,
            "unchanged_frozen_source_sha256": before_hashes, "details": details}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("output/research/ub4_r4_development/components/recovery.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve earlier evidence; use a new output path")
    result = run_validation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
