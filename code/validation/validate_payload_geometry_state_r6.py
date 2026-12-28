"""Pure contracts for latest payload-relative geometry; zero physics steps."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import payload_geometry_state_r6 as payload

ROOT = Path(__file__).resolve().parent


def run_checks():
    checks = {}
    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise AssertionError(name)
    def rejects(function):
        try:
            function()
        except (ValueError, TypeError):
            return True
        return False
    def sample(pos=(.004, -.003, -.014), angle=.4):
        return {"relative_pos": np.asarray(pos, dtype=float),
            "relative_quat": np.asarray([np.cos(angle/2.), 0., 0., np.sin(angle/2.)]),
            "contacts": {"finger_left_pad_g", "finger_right_pad_g"},
            "touch": {"left": 1.2, "right": 1.1}, "floor_contact": False,
            "block_pos": [987., 654., 321.], "grip_pos": [123., 456., 789.]}
    class Base:
        def __init__(self):
            self.data = SimpleNamespace(time=1., ctrl=np.asarray([.05]), site_xmat=np.eye(3).reshape(1, 9))
            self.ctrl_grip, self.grip_site_id = 0, 0
            self._step_count = 500
            self._carry = ("red", (0., 0., 0.), object())
            self._active_payload_transport = {"color": "red", "initial_relative_pos_m": [-.02, -.03, -.04],
                                               "initial_relative_quat": [1., 0., 0., 0.]}
            self.sample, self.existing_grasp_calls, self.object_queries = sample(), 0, 0
            self.payload_abort_request = None
            self._reset_dynamics_summary()
        def _reset_dynamics_summary(self):
            return "parent_reset"
        def grasp_state(self, color):
            self.existing_grasp_calls += 1
            return self.sample
        def carry_off(self):
            self._carry = None
            return "parent_release"
        def block_pos(self, *args):
            self.object_queries += 1
            raise AssertionError("new object world XY read")
        def tool_pos(self):
            return np.asarray([.4, -.2, .1])
    class Env(payload.R6PayloadGeometryStateMixin, Base):
        pass
    def fresh():
        env = Env()
        state = env.grasp_state("red")
        return env, state
    env, state = fresh()
    check("mixin_returns_the_exact_existing_state_object", state is env.sample)
    check("mixin_makes_exactly_one_inherited_grasp_call", env.existing_grasp_calls == 1)
    check("producer_and_consumer_add_no_object_world_queries", env.object_queries == 0)
    current = payload.latest_payload_geometry(env)
    check("descriptor_uses_current_relative_position_not_initial_pose", current["offset_tool_m"] == env.sample["relative_pos"].tolist() and
          current["offset_tool_m"] != env._active_payload_transport["initial_relative_pos_m"])
    expected = [[np.cos(.4), -np.sin(.4), 0.], [np.sin(.4), np.cos(.4), 0.], [0., 0., 1.]]
    check("descriptor_uses_current_relative_quaternion_not_initial_attitude", np.allclose(current["rotation_tool"], expected))
    check("retains_previous_2mm_geometric_padding", current["uncertainty_m"] == .002)
    check("source_declares_simulation_relative_truth_not_RGB_or_hardware", current["source"] == payload.SOURCE and
          current["pose_is_current_simulation_relative_truth"] and not current["full_state_sensor_estimated"])
    check("freshness_is_software_rule_not_statistical_coverage", current["maximum_age_s"] == .020 and
          current["software_freshness_gate_is_not_statistical_coverage"])
    check("future_motion_is_explicitly_not_guaranteed", current["future_motion_and_intersample_slip_not_guaranteed"])
    check("cache_contains_no_block_world_coordinates", "block_pos" not in env.r6_payload_geometry_observation and
          "grip_pos" not in env.r6_payload_geometry_observation)
    check("original_timestamp_and_step_are_preserved", current["measurement_timestamp_s"] == 1. and env.r6_payload_geometry_observation["physics_step"] == 500)
    current["offset_tool_m"][0] = 123.
    check("consumer_copy_cannot_mutate_cached_measurement", payload.latest_payload_geometry(env)["offset_tool_m"][0] == .004)
    env.sample["relative_pos"][0] = 456.
    check("producer_copy_cannot_follow_later_return_buffer_changes", payload.latest_payload_geometry(env)["offset_tool_m"][0] == .004)
    env.data.time = 1.020
    check("20ms_boundary_is_allowed", abs(payload.latest_payload_geometry(env)["age_s"]-.020) < 1e-12)
    env.data.time = 1.0201
    calls = env.existing_grasp_calls
    check("stale_measurement_rejected_without_new_query", rejects(lambda: payload.latest_payload_geometry(env)) and env.existing_grasp_calls == calls)
    env.data.time = .999
    check("future_measurement_rejected_without_retiming", rejects(lambda: payload.latest_payload_geometry(env)) and
          env.r6_payload_geometry_observation["measurement_timestamp_s"] == 1.)
    env.data.time = 1.
    check("caller_cannot_widen_software_freshness_limit", rejects(lambda: payload.latest_payload_geometry(env, maximum_age_s=.021)))
    env.data.time = 1.002
    check("caller_can_require_a_stricter_freshness_limit", rejects(lambda: payload.latest_payload_geometry(env, maximum_age_s=.001)))
    env, _ = fresh()
    old_generation = payload.latest_payload_geometry(env)["carry_generation"]
    env._carry = ("red", (0., 0., 0.), object())
    check("same_color_new_carry_cannot_reuse_old_relative_pose", rejects(lambda: payload.latest_payload_geometry(env)))
    env.data.time = 1.01
    env.grasp_state("red")
    check("new_matching_observation_gets_new_carry_generation", payload.latest_payload_geometry(env)["carry_generation"] == old_generation + 1)
    old = deepcopy(env.r6_payload_geometry_observation)
    env.grasp_state("blue")
    check("unrelated_color_observation_cannot_replace_current_carry", env.r6_payload_geometry_observation == old)
    env._carry = ("blue", (0., 0., 0.), object())
    check("changed_payload_color_rejects_old_measurement", rejects(lambda: payload.latest_payload_geometry(env)))
    env.grasp_state("blue")
    check("new_payload_color_is_explicitly_bound", payload.latest_payload_geometry(env)["color"] == "blue")
    env, _ = fresh()
    env.sample["touch"] = {"left": 0., "right": 0.}
    env.sample["contacts"] = set()
    env.data.time += .01
    env.grasp_state("red")
    check("one_missing_touch_sample_is_not_relabelled_as_drop", env.payload_abort_request is None and
          payload.latest_payload_geometry(env)["contact_observation"]["touch_N"] == {"left": 0., "right": 0.})
    env.sample["floor_contact"] = True
    env.grasp_state("red")
    check("floor_observation_is_copied_without_rewriting_old_drop_gate", payload.latest_payload_geometry(env)["contact_observation"]["floor_contact"] and env.payload_abort_request is None)
    for name, mutate in (
        ("nonfinite_relative_position_invalidates_cache", lambda s: s.update(relative_pos=[float('nan'), 0., 0.])),
        ("zero_relative_quaternion_invalidates_cache", lambda s: s.update(relative_quat=[0., 0., 0., 0.])),
        ("negative_touch_force_invalidates_cache", lambda s: s.update(touch={"left": -1., "right": 1.})),
        ("malformed_contact_identity_invalidates_cache", lambda s: s.update(contacts={1})),
        ("malformed_floor_flag_invalidates_cache", lambda s: s.update(floor_contact="false"))):
        candidate, _ = fresh()
        mutate(candidate.sample)
        returned = candidate.grasp_state("red")
        check(name, returned is candidate.sample and rejects(lambda: payload.latest_payload_geometry(candidate)))
    env, _ = fresh()
    env.data.time = -1.
    env.grasp_state("red")
    check("invalid_producer_clock_never_becomes_fresh_measurement", rejects(lambda: payload.latest_payload_geometry(env)))
    env, _ = fresh()
    env.data.time += .01
    env.sample = sample(pos=(.014, -.003, -.014), angle=.8)
    env.grasp_state("red")
    summary = payload.payload_geometry_summary(env)
    check("observed_step_changes_are_recorded_but_not_claimed_as_bounds", abs(summary["counters"]["maximum_observed_step_translation_m"]-.01) < 1e-12 and
          summary["observed_step_maxima_are_not_motion_or_statistical_bounds"])
    check("geometry_uses_updated_pose_after_drift", payload.latest_payload_geometry(env)["offset_tool_m"] == [.014, -.003, -.014])
    check("summary_preserves_no_external_estimator_claim", summary["payload_geometry_uses_sim_relative_truth"] and not summary["full_state_sensor_estimated"])
    from manipulation_guard_r6 import registered_release_forecast, R6ManipulationControllerMixin
    before_calls = env.existing_grasp_calls
    forecast = registered_release_forecast(env, "red")
    check("release_forecast_uses_latest_relative_pose", np.allclose(forecast["xy_m"], [.414, -.203]) and
          forecast["held_pose_source"] == payload.SOURCE)
    check("release_forecast_preserves_pose_measurement_timestamp", forecast["held_pose_measurement_timestamp_s"] == 1.01 and forecast["carry_generation"] == payload.latest_payload_geometry(env)["carry_generation"])
    check("release_forecast_never_adds_object_or_grasp_queries", env.existing_grasp_calls == before_calls and env.object_queries == 0)
    check("release_forecast_rejects_mismatched_color", rejects(lambda: registered_release_forecast(env, "blue")))
    controller = SimpleNamespace(env=env, _r6_target_color="red", _r6_operation="place", _r6_provisional_context=None)
    with patch("manipulation_observation_r6.validated_observed_positions", return_value={"blue": [.8, .8], "yellow": [-.8, .8]}), \
         patch("manipulation_geometry_r6.snapshot_proprioception", return_value={"source": "robot_only_fixture"}):
        arguments = R6ManipulationControllerMixin._r6_geometry_arguments(controller)
        check("runtime_geometry_helper_consumes_latest_not_registered_initial_pose", arguments["held_payload"]["offset_tool_m"] == [.014, -.003, -.014] and
              arguments["held_payload"]["source"] == payload.SOURCE)
        env.data.time += .021
        check("runtime_geometry_helper_fails_closed_for_stale_payload_pose", rejects(lambda: R6ManipulationControllerMixin._r6_geometry_arguments(controller)))
    env, _ = fresh()
    calls = env.existing_grasp_calls
    check("carry_off_preserves_parent_release_result", env.carry_off() == "parent_release")
    check("carry_off_invalidates_latest_without_extra_query", rejects(lambda: payload.latest_payload_geometry(env)) and env.existing_grasp_calls == calls)
    env, _ = fresh()
    check("dynamics_reset_preserves_parent_return", env._reset_dynamics_summary() == "parent_reset")
    check("reset_does_not_reuse_old_relative_pose", rejects(lambda: payload.latest_payload_geometry(env)))
    env, _ = fresh()
    env.r6_payload_geometry_observation["source"] = "fixed_rgb"
    check("relative_simulation_truth_cannot_be_relabelled_as_RGB", rejects(lambda: payload.latest_payload_geometry(env)))
    pick_token = {"original_z_m": .034, "resolved_z_m": .0435}
    unregistered = {"color": "red", "timestamp_s": 1.,
        "relative_pos": [.009732, 0., -.0155385],
        "relative_quat": [np.cos(.35), 0., 0., np.sin(.35)],
        "contacts": ["finger_left_pad_g", "finger_right_pad_g"],
        "touch": {"left": .773, "right": .826}, "floor_contact": False,
        "grip_z_m": .08, "block_z_m": .0644615,
        "source": payload.PROVISIONAL_FEEDBACK_SOURCE, "additional_object_queries": 0}
    def provisional(observation=None, **changes):
        arguments = {"expected_color": "red", "observation_pick_token": pick_token,
            "expected_pick_token": pick_token, "now": 1.}
        arguments.update(changes)
        return payload.provisional_payload_descriptor(unregistered if observation is None else observation, **arguments)
    descriptor = provisional()
    check("failed_centering_is_geometry_only_not_a_new_verified_grasp", descriptor["offset_tool_m"][2] < -.015 and
          not descriptor["registered_transport"] and not descriptor["grasp_verification_granted"])
    check("high_provisional_descriptor_does_not_authorize_release", not descriptor["support_feedback"]["low_support_condition_satisfied"] and
          not descriptor["release_authorization_granted"] and descriptor["recovery_use"] == "vertical_lower_then_verify_support")
    check("provisional_descriptor_preserves_2mm_margin_and_simulation_source", descriptor["uncertainty_m"] == .002 and
          descriptor["source"] == payload.PROVISIONAL_SOURCE and not descriptor["full_state_sensor_estimated"])
    check("provisional_pose_has_a_valid_normalized_relative_rotation", np.allclose(np.asarray(descriptor["rotation_tool"]).T @ np.asarray(descriptor["rotation_tool"]), np.eye(3)))
    check("different_pick_object_cannot_reuse_provisional_pose", rejects(lambda: provisional(observation_pick_token=dict(pick_token))))
    check("missing_pick_identity_cannot_construct_provisional_pose", rejects(lambda: provisional(expected_pick_token=None)))
    check("different_color_cannot_use_provisional_pose", rejects(lambda: provisional(expected_color="blue")))
    check("stale_provisional_pose_rejected", rejects(lambda: provisional(now=1.0201)))
    check("future_provisional_pose_rejected", rejects(lambda: provisional(now=.999)))
    check("provisional_freshness_cannot_be_extended", rejects(lambda: provisional(maximum_age_s=.03)))
    for name, change in (
        ("provisional_zero_quaternion_rejected", {"relative_quat": [0., 0., 0., 0.]}),
        ("provisional_nonfinite_relative_pose_rejected", {"relative_pos": [0., float('nan'), 0.]}),
        ("provisional_nonfinite_height_rejected", {"block_z_m": float('nan')}),
        ("provisional_wrong_source_rejected", {"source": "fixed_rgb"}),
        ("provisional_visual_finger_is_not_pad_contact", {"contacts": ["finger_left_vis", "finger_right_vis"]}),
        ("provisional_touch_boolean_rejected", {"touch": {"left": True, "right": True}}),
        ("provisional_original_touch_threshold_is_strict", {"touch": {"left": .02, "right": .03}})):
        check(name, rejects(lambda change=change: provisional({**unregistered, **change})))
    low_feedback = {**unregistered, "block_z_m": .042, "grip_z_m": .0575385,
                    "contacts": [], "touch": {"left": 0., "right": 0.}}
    supported_descriptor = provisional(low_feedback, require_bilateral=False)
    check("supported_low_object_can_unload_touch_only_for_fixed_pose_opening", supported_descriptor["recovery_use"] == "supported_fixed_pose_opening_only" and
          supported_descriptor["support_feedback"]["maximum_low_release_center_z_m"] == .045)
    check("high_unilateral_object_cannot_be_lowered_even_with_support_option", rejects(lambda: provisional(
        {**unregistered, "touch": {"left": 0., "right": .826}}, require_bilateral=False)))
    on_floor = provisional({**low_feedback, "block_z_m": .055, "floor_contact": True}, require_bilateral=False)
    check("floor_contact_preserves_original_alternative_low_support_condition", on_floor["support_feedback"]["low_support_condition_satisfied"])
    env, _ = fresh()
    env._carry = None
    old_registered = deepcopy(env.r6_payload_geometry_observation)
    check("provisional_extension_keeps_registered_no_carry_record_false", payload.record_existing_grasp_state(env, "red", sample()) is False and
          env.r6_payload_geometry_observation == old_registered)
    scope = {"purpose": "failed_probe_vertical_low_support_reset", "pick_request": pick_token,
             "color": "red", "started_time_s": 1., "maximum_duration_s": 4., "phase": "lower"}
    control = SimpleNamespace(_r6_operation="pick", _r6_target_color="red", _r6_grasp_request=pick_token,
                              _r6_provisional_context=scope)
    scoped_env = SimpleNamespace(data=SimpleNamespace(time=1.), _carry=None, holding=False,
        execution_safety_controller=control, r6_failed_probe_reset_scope=scope,
        r6_precarry_grasp_feedback=deepcopy(unregistered), _r6_precarry_request_token=pick_token)
    def no_query(*args, **kwargs):
        raise AssertionError("provisional consumer must not query object/grasp state")
    scoped_env.block_pos = scoped_env.grasp_state = no_query
    scoped = payload.latest_provisional_payload_geometry(scoped_env, "red", reset_scope=scope)
    check("dedicated_reset_scope_can_read_without_any_new_query", scoped["additional_queries_by_this_helper"] == 0 and
          scoped_env._carry is None and scoped_env.holding is False)
    check("copied_scope_cannot_authorize_a_recovery", rejects(lambda: payload.latest_provisional_payload_geometry(scoped_env, "red", reset_scope=dict(scope))))
    control._r6_operation = "navigation"
    check("ordinary_navigation_cannot_consume_provisional_payload", rejects(lambda: payload.latest_provisional_payload_geometry(scoped_env, "red", reset_scope=scope)))
    control._r6_operation = "pick"
    scoped_env.r6_failed_probe_reset_scope = None
    check("scope_exit_immediately_revokes_provisional_geometry", rejects(lambda: payload.latest_provisional_payload_geometry(scoped_env, "red", reset_scope=scope)))
    scoped_env.r6_failed_probe_reset_scope = scope
    control._r6_grasp_request = dict(pick_token)
    check("next_pick_request_cannot_reuse_reset_scope_or_feedback", rejects(lambda: payload.latest_provisional_payload_geometry(scoped_env, "red", reset_scope=scope)))
    control._r6_grasp_request = pick_token
    scoped_env._carry = ("red", (), object())
    check("registered_transport_must_use_registered_latest_helper", rejects(lambda: payload.latest_provisional_payload_geometry(scoped_env, "red", reset_scope=scope)))
    scoped_env._carry = None
    scoped_env.data.time = 5.001
    scoped_env.r6_precarry_grasp_feedback["timestamp_s"] = 5.001
    check("fresh_feedback_cannot_extend_expired_reset_scope", rejects(lambda: payload.latest_provisional_payload_geometry(scoped_env, "red", reset_scope=scope)))
    return {"schema_version": 1, "role": "pure_payload_relative_state_contract_no_robot_physics",
        "passed": all(checks.values()), "check_count": len(checks), "checks": checks,
        "physics_steps": 0, "robot_trials": 0, "extra_object_queries": 0,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
            "payload_geometry_state_r6.py", "validate_payload_geometry_state_r6.py", "manipulation_guard_r6.py")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    target = ROOT / args.output
    if target.exists():
        raise FileExistsError("preserve earlier checks; use a new output")
    result = run_checks()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "checks": result["check_count"], "output": str(target)}))


if __name__ == "__main__":
    main()
