"""Isolated execution-component tests; no frozen result is overwritten."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from config import BLOCK_HALF, LIFT_Z
from control import Controller
from execution_observation_ub4_7 import ObservationControllerMixin
from execution_safety_ub4_9_r2 import (
    ContactSnapshotSyncEnvMixin, InterruptibleControllerMixin)


class SyntheticEnv:
    """Deterministic event source, not a physical simulator or latency model."""

    def __init__(self, event="payload", at_step=3):
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002))
        self.data = SimpleNamespace(time=0., qpos=np.zeros(8), qvel=np.zeros(8), ctrl=np.zeros(5))
        self.ctrl_arm, self.ctrl_grip = np.arange(4), 4
        self.steps = self._step_count = 0
        self._hold_depth = 0
        self.event, self.event_at = event, at_step
        self.payload_abort_request = None
        self.state_confidence_abort_request = None
        self.r2_numerical_abort_request = None
        self.r2_execution_events = []
        self.stop_calls = 0
        self.arm_command_count = 0
        self.clear_count = 0
        self.carry_off_count = 0
        self.holding = False
        self._carry = None
        self.tool = np.asarray([.22, 0., LIFT_Z])
        self.desired_tool = self.tool.copy()
        self.block = np.asarray([.22, 0., BLOCK_HALF])

    def tool_pos(self): return self.tool.copy()
    def arm_base_world(self): return np.zeros(3)
    def chassis_pose(self): return np.asarray([0., 0., .02]), 0.
    def chassis_yaw(self): return 0.
    def qpos_arm(self): return self.data.qpos[:4].copy()
    def block_pos(self, color): return self.block.copy()
    def carry_offset(self): return self._carry
    def carry_off(self):
        self._carry = None
        self.carry_off_count += 1
    def hold_chassis(self): self._hold_depth += 1
    def release_chassis(self): self._hold_depth -= 1
    def stop_wheels(self): self.stop_calls += 1

    def clear_payload_abort(self):
        if self.payload_abort_request is None:
            return False
        self.payload_abort_request["cleared_for_retry"] = True
        self.payload_abort_request = None
        self.clear_count += 1
        return True

    def step(self, n=1):
        for _ in range(int(n)):
            self.steps += 1
            self._step_count += 1
            self.data.time += .002
            self.tool = self.desired_tool.copy()
            self.data.qpos[:3] = self.tool
            if self.steps == self.event_at:
                if self.event == "payload":
                    self.payload_abort_request = {"reason": "synthetic_payload_loss", "time_s": self.data.time}
                elif self.event == "state":
                    self.state_confidence_abort_request = {"reason": "synthetic_state_uncertainty"}
                elif self.event == "numerical":
                    self.data.qpos[0] = np.nan


class OriginalProbe(ObservationControllerMixin, Controller):
    def ik(self, target):
        return np.r_[np.asarray(target, dtype=float), 0.]

    def _set_arm_ctrl(self, q):
        self.env.arm_command_count += 1
        self.env.desired_tool = np.asarray(q[:3], dtype=float).copy()
        self.env.data.ctrl[:4] = q


class PatchedProbe(InterruptibleControllerMixin, OriginalProbe):
    pass


def synthetic_tests():
    rows = []

    def row(name, passed, **details):
        rows.append({"case": name, "passed": bool(passed), **details})

    original_env = SyntheticEnv()
    old_ok = OriginalProbe(original_env).move_tool([.42, 0., LIFT_Z])
    env = SyntheticEnv()
    ctrl = PatchedProbe(env)
    ok = ctrl.move_tool([.42, 0., LIFT_Z])
    event = ctrl.execution_safety_summary()["events"][-1]
    row("trajectory_loss_interrupts_same_step", ok is False and env.steps == 3 and
        original_env.steps > env.steps and old_ok is False and env.payload_abort_request is not None and
        env._hold_depth == 0 and event["detected_at_physics_step"] == event["stop_command_at_physics_step"],
        old_step_count=original_env.steps, patched_step_count=env.steps,
        nominal_extra_sim_seconds_after_event=(env.steps - 3) * .002,
        note="Synthetic event and IK, real frozen trajectory; not hardware stop latency")

    env = SyntheticEnv(at_step=None)
    env.payload_abort_request = {"reason": "already_latched"}
    ctrl = PatchedProbe(env)
    ok = ctrl.move_tool([.42, 0., LIFT_Z])
    row("preexisting_loss_fails_before_motion", ok is False and env.steps == 0 and env.arm_command_count == 1,
        steps=env.steps, note="One hold-at-measured-state command is the abort response")

    env = SyntheticEnv(at_step=4)
    ctrl = PatchedProbe(env)
    ok = ctrl._wait_reach([.5, 0., LIFT_Z])
    row("arrival_wait_is_interruptible", ok is False and env.steps == 4 and env._hold_depth == 0,
        steps=env.steps)

    env = SyntheticEnv(at_step=5)
    ctrl = PatchedProbe(env)
    ok = ctrl.set_gripper(1., wait_steps=200)
    row("batched_gripper_wait_is_interruptible", ok is False and env.steps == 5 and env._hold_depth == 0,
        requested_steps=200, actual_steps=env.steps)

    env = SyntheticEnv(at_step=3)
    ctrl = PatchedProbe(env)
    ok, _ = ctrl.pick([.42, 0.], "red", 2. * BLOCK_HALF)
    row("pick_stabilization_wait_is_interruptible", ok is False and env.steps == 3, steps=env.steps)

    env = SyntheticEnv(at_step=3)
    env._carry, env.holding = (.0, .0, .0), True
    ctrl = PatchedProbe(env)
    ok, _ = ctrl.place([.42, 0.], "red")
    row("place_stabilization_wait_is_interruptible", ok is False and env.steps == 3, steps=env.steps)

    baseline_env = SyntheticEnv(event=None, at_step=None)
    baseline_ok = OriginalProbe(baseline_env).move_tool([.42, 0., LIFT_Z])
    env = SyntheticEnv(event=None, at_step=None)
    ctrl = PatchedProbe(env)
    ok = ctrl.move_tool([.42, 0., LIFT_Z])
    row("normal_trajectory_and_step_count_unchanged", ok is baseline_ok is True and
        env.steps == baseline_env.steps and np.array_equal(env.tool, baseline_env.tool) and env._hold_depth == 0,
        old_steps=baseline_env.steps, patched_steps=env.steps)

    env = SyntheticEnv(event=None, at_step=None)
    request = {"reason": "old_loss_for_safe_reset"}
    env.payload_abort_request = request
    ctrl = PatchedProbe(env)
    with ctrl.controlled_recovery("test_safe_retreat"):
        ok = ctrl.move_tool([.24, 0., LIFT_Z])
    steps_after_recovery = env.steps
    blocked = ctrl.move_tool([.42, 0., LIFT_Z])
    row("explicit_recovery_allows_old_latch_but_does_not_clear_it", ok is True and blocked is False and
        env.payload_abort_request is request and env.clear_count == 0 and env.steps == steps_after_recovery,
        steps=env.steps)

    env = SyntheticEnv(event="payload", at_step=3)
    old_request = {"reason": "old_loss"}
    env.payload_abort_request = old_request
    ctrl = PatchedProbe(env)
    with ctrl.controlled_recovery("test_new_loss_must_stop"):
        ok = ctrl.move_tool([.42, 0., LIFT_Z])
    row("new_loss_not_exempted_during_recovery", ok is False and env.steps == 3 and
        env.payload_abort_request is not old_request, steps=env.steps)

    for recovery in (False, True):
        env = SyntheticEnv(event="state", at_step=3)
        ctrl = PatchedProbe(env)
        if recovery:
            env.payload_abort_request = {"reason": "old_loss"}
            with ctrl.controlled_recovery("state_confidence_never_exempted"):
                ok = ctrl.move_tool([.42, 0., LIFT_Z])
        else:
            ok = ctrl.move_tool([.42, 0., LIFT_Z])
        row(f"state_confidence_interrupts_recovery_{recovery}", ok is False and env.steps == 3,
            steps=env.steps)

    env = SyntheticEnv(event="numerical", at_step=3)
    ctrl = PatchedProbe(env)
    ok = ctrl.move_tool([.42, 0., LIFT_Z])
    row("nonfinite_state_is_terminal", ok is False and env.steps == 3 and
        env.r2_numerical_abort_request is not None, steps=env.steps)

    env = SyntheticEnv(event=None, at_step=None)
    env.data.warning = [SimpleNamespace(number=0) for _ in range(int(mujoco.mjtWarning.mjNWARNING))]
    env.data.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number = 1
    ctrl = PatchedProbe(env)
    ok = ctrl.move_tool([.42, 0., LIFT_Z])
    row("finite_reset_with_bad_state_warning_still_fails_closed", ok is False and env.steps == 0 and
        env.r2_numerical_abort_request is not None, steps=env.steps)

    env = SyntheticEnv(event=None, at_step=None)
    request = {"reason": "loss_for_verified_reset"}
    env.payload_abort_request = request
    ctrl = PatchedProbe(env)
    lines = ctrl.recover_for_retry("red", 2. * BLOCK_HALF)
    summary = ctrl.execution_safety_summary()
    row("safe_reset_verifies_then_explicitly_acknowledges_latch", env.payload_abort_request is None and
        env.clear_count == 1 and request.get("cleared_for_retry") is True and
        summary["controlled_reset_postcondition_passes"] == 1 and env._hold_depth == 0,
        summary=summary, log=lines)

    env = SyntheticEnv(event=None, at_step=None)
    request = {"reason": "loss_for_unverified_reset"}
    env.payload_abort_request = request
    env.block[2] = BLOCK_HALF + .10
    ctrl = PatchedProbe(env)
    ctrl.recover_for_retry("red", 2. * BLOCK_HALF)
    summary = ctrl.execution_safety_summary()
    row("unverified_safe_reset_retains_latch", env.payload_abort_request is request and
        env.clear_count == 0 and summary["controlled_reset_postcondition_passes"] == 0,
        summary=summary)

    class UnreachableDescent(PatchedProbe):
        def ik(self, target):
            return None if target[2] < LIFT_Z - .02 else super().ik(target)

    class ArrivalTimeout(PatchedProbe):
        def _wait_reach(self, *args, **kwargs):
            return False

    class RetractionFailure(PatchedProbe):
        def ik(self, target):
            return None

    for name, probe in (("descent_ik_failure", UnreachableDescent),
                        ("descent_arrival_timeout", ArrivalTimeout)):
        env = SyntheticEnv(event=None, at_step=None)
        request = {"reason": "payload_lost_but_high_object_still_present"}
        env.payload_abort_request = request
        env._carry, env.holding = (0., 0., 0.), True
        env.block[2] = BLOCK_HALF + .10
        env.data.ctrl[env.ctrl_grip] = .02
        ctrl = probe(env)
        ctrl.recover_for_retry("red", 2. * BLOCK_HALF)
        summary = ctrl.execution_safety_summary()
        row(f"{name}_blocks_carry_off_and_gripper_open", env.carry_off_count == 0 and
            env.data.ctrl[env.ctrl_grip] == .02 and env.payload_abort_request is request and
            env.clear_count == 0 and summary["controlled_reset_postcondition_passes"] == 0 and
            any(event["event"] == "required_recovery_action_failed" for event in summary["events"]),
            carry_off_count=env.carry_off_count, summary=summary)

    env = SyntheticEnv(event=None, at_step=None)
    request = {"reason": "high_object_despite_completed_arm_descent"}
    env.payload_abort_request = request
    env._carry, env.holding = (0., 0., 0.), True
    env.block[2] = BLOCK_HALF + .10
    env.data.ctrl[env.ctrl_grip] = .02
    ctrl = PatchedProbe(env)
    ctrl.recover_for_retry("red", 2. * BLOCK_HALF)
    row("release_requires_actual_low_object_observation", env.carry_off_count == 0 and
        env.data.ctrl[env.ctrl_grip] == .02 and env.payload_abort_request is request and
        env.clear_count == 0, summary=ctrl.execution_safety_summary())

    env = SyntheticEnv(event=None, at_step=None)
    request = {"reason": "retraction_failure_even_if_final_pose_happens_to_look_safe"}
    env.payload_abort_request = request
    ctrl = RetractionFailure(env)
    ctrl.recover_for_retry("red", 2. * BLOCK_HALF)
    row("required_retreat_failure_cannot_be_acknowledged_from_final_pose_alone",
        env.carry_off_count == 1 and env.payload_abort_request is request and env.clear_count == 0 and
        ctrl.execution_safety_summary()["controlled_reset_postcondition_passes"] == 0,
        summary=ctrl.execution_safety_summary())

    class FailedGripperBase(OriginalProbe):
        def set_gripper(self, *args, **kwargs):
            return False

    class FailedGripper(InterruptibleControllerMixin, FailedGripperBase):
        pass

    env = SyntheticEnv(event=None, at_step=None)
    request = {"reason": "failed_gripper_reset"}
    env.payload_abort_request = request
    ctrl = FailedGripper(env)
    ctrl.recover_for_retry("red", 2. * BLOCK_HALF)
    row("failed_required_gripper_action_does_not_clear_latch", env.payload_abort_request is request and
        env.clear_count == 0 and env.steps == 0 and
        ctrl.execution_safety_summary()["controlled_reset_postcondition_passes"] == 0,
        summary=ctrl.execution_safety_summary())

    for name in ("latched_numerical", "finite_badqacc_warning", "nonfinite_ctrl", "nonfinite_time"):
        env = SyntheticEnv(event=None, at_step=None)
        env.r2_numerical_abort_request = None
        old_request = {"reason": "original_numerical_fault", "time_s": 0.}
        if name == "latched_numerical":
            env.r2_numerical_abort_request = old_request
        elif name == "finite_badqacc_warning":
            env.data.warning = [SimpleNamespace(number=0) for _ in range(int(mujoco.mjtWarning.mjNWARNING))]
            env.data.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number = 1
        elif name == "nonfinite_ctrl":
            env.data.ctrl[0] = np.nan
        elif name == "nonfinite_time":
            env.data.time = np.inf
        with patch("execution_safety_ub4_9_r2.mujoco.mj_forward") as forward:
            ContactSnapshotSyncEnvMixin._r2_refresh_contact_snapshot(env, "numerical_negative_test")
            row(f"contact_refresh_skips_forward_for_{name}", forward.call_count == 0 and
                env.r2_numerical_abort_request is not None and
                (name != "latched_numerical" or env.r2_numerical_abort_request is old_request),
                mj_forward_calls=forward.call_count,
                retained_original_reason=name != "latched_numerical" or env.r2_numerical_abort_request is old_request)

    return rows


def contact_tests():
    import main_ub4_9_release as release

    class PatchedEnv(ContactSnapshotSyncEnvMixin, release.frozen_main.SimEnv):
        pass

    env = PatchedEnv(render=False, operation_hold="brake", carry_mode="physical")

    def snapshot():
        _, contacts, frictions, _ = env.wheel_contact_state()
        profile = env.mechanics_profile(nominal_speed_mps=.16, nominal_turn_rate_rps=.5,
                                        uncertainty_enabled=True)
        return {
            "time_s": float(env.data.time), "hold_depth": int(env._hold_depth),
            "all_wheels_contact": all(v > 0 for v in contacts.values()),
            "pair_mu": env.model.pair_friction[env.wheel_floor_pair_ids, :2].tolist(),
            "contact_mu": {w: None if frictions[w] is None else float(frictions[w][0]) for w in contacts},
            "profile_mu": float(profile.friction_coefficient),
        }

    try:
        env.step(400)
        baseline = snapshot()
        env.hold_chassis()
        initial_hold = snapshot()
        env.step(5)
        env.hold_chassis()
        nested = snapshot()
        before_qpos = env.data.qpos.copy()
        before_qvel = env.data.qvel.copy()
        before_time = float(env.data.time)
        env.release_chassis()
        partial = snapshot()
        env.release_chassis()
        released = snapshot()
        release_no_physics_change = bool(float(env.data.time) == before_time and
            np.array_equal(env.data.qpos, before_qpos) and np.array_equal(env.data.qvel, before_qvel))
        count_before = env.r2_contact_refresh_count
        idempotent_result = env.ensure_chassis_released()
        idempotent_unchanged = count_before == env.r2_contact_refresh_count

        env.hold_chassis()
        env._hold_depth = 0  # Isolated adversarial interrupted-release bookkeeping.
        count_before = env.r2_contact_refresh_count
        residual_found = env.ensure_chassis_released()
        repaired_residual = snapshot()
        residual_refreshed = env.r2_contact_refresh_count == count_before + 1
        checks = {
            "all_stages_have_four_wheel_contact": all(state["all_wheels_contact"] for state in (
                baseline, initial_hold, nested, partial, released, repaired_residual)),
            "hold_snapshot_immediately_matches_parked_model": abs(initial_hold["profile_mu"] - .85) < 1e-12,
            "nested_hold_does_not_release_outer_brake": nested["hold_depth"] == 2 and
                partial["hold_depth"] == 1 and abs(partial["profile_mu"] - .85) < 1e-12,
            "final_release_snapshot_immediately_matches_driving_model":
                abs(released["profile_mu"] - baseline["profile_mu"]) < 1e-12 and
                all(abs(v - .55) < 1e-12 for v in released["contact_mu"].values()),
            "release_does_not_advance_time_or_change_qpos_qvel": release_no_physics_change,
            "idempotent_release_is_noop": idempotent_result is False and idempotent_unchanged,
            "residual_depth_zero_backup_restored_and_refreshed": bool(residual_found and residual_refreshed and
                repaired_residual["hold_depth"] == 0 and abs(repaired_residual["profile_mu"] - .55) < 1e-12),
            "parking_friction_policy_not_changed": baseline["pair_mu"] == released["pair_mu"] ==
                repaired_residual["pair_mu"] and initial_hold["pair_mu"] == nested["pair_mu"],
        }
        return {"scope": "actual MuJoCo separate environment; not a complete task",
                "snapshots": {"baseline": baseline, "initial_hold": initial_hold,
                    "nested": nested, "partial_release": partial, "released": released,
                    "repaired_residual": repaired_residual},
                "checks": checks, "passed": all(checks.values()),
                "telemetry": env.contact_snapshot_sync_summary()}
    finally:
        env.close_visual()


def actual_controller_tests():
    """Real IK/servo/physics, with an explicitly artificial latched event."""
    import main_ub4_9_release as release

    class InjectedEnv(ContactSnapshotSyncEnvMixin, release.frozen_main.SimEnv):
        injection_step = None
        injection_kind = None

        def step(self, n=1):
            for _ in range(int(n)):
                super().step(1)
                if self._step_count == self.injection_step:
                    request = {"reason": "controlled_latch_injection", "time_s": float(self.data.time)}
                    if self.injection_kind == "payload":
                        self.payload_abort_request = request
                    elif self.injection_kind == "state":
                        self.state_confidence_abort_request = request

    class ActualController(InterruptibleControllerMixin, release.frozen_main.Controller):
        pass

    env = InjectedEnv(render=False, operation_hold="brake", carry_mode="physical")
    try:
        env.step(400)
        ctrl = ActualController(env)
        start_step = int(env._step_count)
        target = env.tool_pos().copy()
        target[2] += .015
        target_has_ik = ctrl.ik(target) is not None
        env.injection_step, env.injection_kind = start_step + 5, "payload"
        ok = ctrl.move_tool(target)
        after_step = int(env._step_count)
        retained_request = env.payload_abort_request
        arm_holds_measured = bool(np.allclose(env.data.ctrl[env.ctrl_arm], env.qpos_arm(), atol=1e-12))
        stopped_at_detection = bool(ok is False and after_step == env.injection_step and
            retained_request is not None and env._hold_depth == 0)
        first_interruption = ctrl.execution_safety_summary()["events"][-1]

        # No real block was dropped: this only tests the guarded physical
        # reset trajectory with a known old loss latch and a grounded target.
        env.injection_step, env.injection_kind = None, None
        recovery_lines = ctrl.recover_for_retry("red", 2. * BLOCK_HALF)
        recovered = bool(env.payload_abort_request is None and
            ctrl.execution_safety_summary()["controlled_reset_postcondition_passes"] == 1)

        state_start = int(env._step_count)
        env.injection_step, env.injection_kind = state_start + 5, "state"
        grip_result = ctrl.set_gripper(0., wait_steps=100)
        state_stopped = bool(grip_result is False and env._step_count == env.injection_step and
                             env.state_confidence_abort_request is not None and env._hold_depth == 0)
        checks = {
            "actual_target_has_ik": bool(target_has_ik),
            "payload_latch_interrupts_real_motion_at_injection_step": stopped_at_detection,
            "arm_servo_is_commanded_to_hold_measured_joints": arm_holds_measured,
            "real_reset_postconditions_pass_before_acknowledging_latch": recovered,
            "state_latch_interrupts_real_gripper_wait": state_stopped,
        }
        return {
            "scope": "actual released controller + MuJoCo + IK; manually injected latch, no real dropped object",
            "not_a_hardware_stop_latency_or_payload_detection_delay_measurement": True,
            "payload_injected_at_physics_step": start_step + 5,
            "payload_action_returned_at_physics_step": after_step,
            "initial_interruption": first_interruption,
            "checks": checks, "passed": all(checks.values()),
            "recovery_log": recovery_lines, "telemetry": ctrl.execution_safety_summary(),
        }
    finally:
        env.close_visual()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
        default=Path("output/research/revalidation_20261024_r2/execution_validation.json"))
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    rows = synthetic_tests()
    contact = None if args.synthetic_only else contact_tests()
    actual_controller = None if args.synthetic_only else actual_controller_tests()
    payload = {
        "scope": "R2 execution-component validation; no frozen implementation/data modified",
        "synthetic_cases": rows, "contact_snapshot": contact,
        "actual_controller": actual_controller,
        "passed": all(row["passed"] for row in rows) and (contact is None or contact["passed"]) and
            (actual_controller is None or actual_controller["passed"]),
        "not_a_hardware_latency_measurement": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "synthetic_passed": sum(row["passed"] for row in rows),
                      "synthetic_cases": len(rows), "contact_passed": None if contact is None else contact["passed"],
                      "actual_controller_passed": None if actual_controller is None else actual_controller["passed"],
                      "output": str(args.output)}, ensure_ascii=False))
    if not payload["passed"]:
        for row in rows:
            if not row["passed"]:
                print(json.dumps(row, ensure_ascii=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
