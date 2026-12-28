"""Pure synthetic R4 nominal-request recovery contracts, not physics evidence.

No MuJoCo step or new task layout is run here. The servo-bias fixture exists
solely to distinguish a commanded target from a measured tracking-biased pose.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
from types import SimpleNamespace

import numpy as np

import control
from config import BLOCK_TOP, GRIPPER_MAX_TRAVEL
from execution_observation_ub4_7 import BlockObservation
from observation_ub4_9_r3 import R3ControllerMixin
from observation_ub4_9_r4 import R4NominalRecoveryMixin, _json_diagnostic
from validate_ub4_r3_rgb import FakeEnv, Perception


NOMINAL = np.asarray([.45, 0., BLOCK_TOP - .03 + .004])


class SyntheticEnv(FakeEnv):
    def __init__(self):
        super().__init__()
        self.position = NOMINAL.copy()
        self.data.qpos = np.asarray([.02, .02])
        self.ctrl_arm = np.arange(4)
        self.gripper_qpos_idx = np.arange(2)
        self.reference_variant = 0
        self.reference_queries = 0

    def qpos_arm(self):
        return np.asarray([.01, -.2, .8, -.6])

    def grasp_state(self, color):
        # Independent evaluator fixture only: no controller branch may depend
        # on this deliberately changeable object-relative "ground truth".
        self.reference_queries += 1
        return {"relative_pos": [float(self.reference_variant), .001, .002],
            "relative_quat": [1., 0., 0., 0.],
            "contacts": {"floor"} if self.reference_variant else {"left_pad", "right_pad"},
            "touch": {"left": 100. * self.reference_variant, "right": 0.},
            "floor_contact": bool(self.reference_variant)}


class SyntheticMotion(R3ControllerMixin):
    """Controlled fixture with no IK, contact, grasp or success claim."""

    def __init__(self, env):
        self.env = env
        self.moves = []
        self.sweeps = []
        self.duration_s = 1.
        self.synthetic_z_bias_m = .0033
        self.failed_move_numbers = set()
        self.raised_move_numbers = set()
        self.rejected_sweep_numbers = set()
        self.before_reveal = None
        self.realign_xy = None
        self.close_after_resume = False
        self.returned_observation = None
        self.context_after_recovery = None
        self.recovery_move_count = None

    def move_tool(self, target, **kwargs):
        self.moves.append(np.asarray(target, float).tolist())
        self.env.data.time += self.duration_s
        number = len(self.moves)
        if number in self.raised_move_numbers:
            raise RuntimeError("synthetic interrupted move")
        if number in self.failed_move_numbers:
            return False
        self.env.position[:] = np.asarray(target, float) + [0., 0., -self.synthetic_z_bias_m]
        return True

    def _r3_segment_clear(self, start, finish, target_xy):
        self.sweeps.append({"start": list(start), "finish": list(finish), "target_xy": list(target_xy)})
        return len(self.sweeps) not in self.rejected_sweep_numbers

    def set_gripper(self, ratio, **kwargs):
        self.env.data.ctrl[self.env.ctrl_grip] = ratio * GRIPPER_MAX_TRAVEL

    def pick(self, target_xy, target_color, block_top_z, lift_z=None):
        self.set_gripper(0.)
        initial = np.asarray([*target_xy, block_top_z - .03 + .004])
        if not self.move_tool([*target_xy, .22]) or not self.move_tool(initial):
            return False, ["synthetic descent failed"]
        if self.realign_xy is not None:
            # Same pattern as frozen control.pick: a valid RGB coordinate
            # leads to a raised lateral move, then a second grasp descent.
            observed = self.env.execution_observer.observe_block(target_color, "near_grasp_realign")
            if not self.move_tool([*initial[:2], .12]):
                return False, ["synthetic realign lift failed"]
            if not self.move_tool([*observed.xy_m, .12]):
                return False, ["synthetic realign lateral failed"]
            if not self.move_tool([*self.realign_xy, initial[2]]):
                return False, ["synthetic realign descent failed"]
        if self.before_reveal is not None:
            self.before_reveal(self)
        self.recovery_move_count = len(self.moves)
        self.returned_observation = self._r3_reveal_observe_return(
            target_color, self.env.execution_observer)
        self.context_after_recovery = deepcopy(getattr(self, "_r4_pick_context", None))
        if self.returned_observation is not None and self.close_after_resume:
            self.set_gripper(1.)
        return self.returned_observation is not None, ["synthetic observation-only fixture"]


class R4Fixture(R4NominalRecoveryMixin, SyntheticMotion):
    pass


def make_case(*, readings=None, hook=None, color="red", cls=R4Fixture):
    env = SyntheticEnv()
    env.execution_observer = Perception(env, readings if readings is not None else [(.45, 0.)])
    actor = cls(env)
    actor.before_reveal = hook
    actor.fixture_color = color
    return actor


def execute(actor, color=None):
    return actor.pick(NOMINAL[:2], color or actor.fixture_color, BLOCK_TOP)[0]


def events(actor, name):
    return [row for row in actor.nominal_recovery_summary()["events"] if row["event"] == name]


def reveal_ast_contract():
    """Whitelist exactly the three changed return-point expressions."""
    old = ast.parse(textwrap.dedent(inspect.getsource(R3ControllerMixin._r3_reveal_observe_return)))
    new = ast.parse(textwrap.dedent(inspect.getsource(R4NominalRecoveryMixin._r4_reveal_from_reference)))
    function = old.body[0]
    function.name = "_r4_reveal_from_reference"
    function.args.args.append(ast.arg(arg="nominal"))
    counts = {"above_target": 0, "return_sweep": 0, "return_command": 0}
    for node in ast.walk(old):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and
                isinstance(node.targets[0], ast.Name) and node.targets[0].id == "above"):
            node.value = ast.parse("np.asarray([*nominal[:2], max(float(actual[2]), float(nominal[2]))])",
                mode="eval").body
            counts["above_target"] += 1
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (node.func.attr == "_r3_segment_clear" and len(node.args) > 1 and
                    isinstance(node.args[0], ast.Name) and node.args[0].id == "above" and
                    isinstance(node.args[1], ast.Name) and node.args[1].id == "current"):
                node.args[1] = ast.Name(id="nominal", ctx=ast.Load())
                counts["return_sweep"] += 1
            if (node.func.attr == "move_tool" and node.args and
                    isinstance(node.args[0], ast.Name) and node.args[0].id == "current"):
                node.args[0] = ast.Name(id="nominal", ctx=ast.Load())
                counts["return_command"] += 1
    return ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False), counts


def contracts():
    checks = {}
    details = {}
    okay, diff = reveal_ast_contract()
    checks["R3_body_changes_are_exactly_three_nominal_return_point_expressions"] = (
        okay and diff == {"above_target": 1, "return_sweep": 1, "return_command": 1})
    details["AST_whitelist_replacements"] = diff
    module_ast = ast.parse(Path(inspect.getfile(R4NominalRecoveryMixin)).read_text(encoding="utf-8"))
    checks["new_module_has_no_object_position_truth_call"] = not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "block_pos"
        for node in ast.walk(module_ast))
    checks["new_module_has_no_measured_tool_position_assignment_or_pose_writeback"] = not any(
        isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and any(
            isinstance(part, ast.Attribute) and part.attr in {"tool_pos", "position", "qpos", "xpos"}
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            for part in ast.walk(target)) for node in ast.walk(module_ast))
    checks["original_12mm_grasp_tracking_gate_is_not_changed"] = control.GRASP_MOVE_TOL == .012
    control_ast = ast.parse(textwrap.dedent(inspect.getsource(control.Controller.pick)))
    checks["original_trial_lift_8mm_relative_drift_gate_remains_in_frozen_pick"] = any(
        isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "rel_drift" and
        len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt) and len(node.comparators) == 1 and
        isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value == .008
        for node in ast.walk(control_ast))

    actor = make_case()
    checks["current_successful_nominal_grasp_reference_resumes"] = execute(actor)
    checks["tracking_biased_measurement_does_not_become_new_return_request"] = np.array_equal(
        np.asarray(actor.moves[-1]), NOMINAL)
    accepted = events(actor, "nominal_reference_accepted")[0]
    completed = events(actor, "nominal_recovery_completed")[0]
    checks["measured_tracking_error_is_logged_not_overwritten"] = np.allclose(
        accepted["reference"]["pre_recovery_nominal_minus_measured_m"], [0., 0., .0033])
    checks["return_still_uses_measured_servo_result_and_reports_error"] = np.allclose(
        completed["return_nominal_minus_measured_m"], [0., 0., .0033])
    context = actor.context_after_recovery
    checks["internal_withdrawal_requests_do_not_overwrite_last_successful_descent"] = (
        context["last_success"]["request_id"] == 2 and context["last_attempt"]["request_id"] == 2 and
        actor._r4_request_counter == 6)
    checks["return_nominal_leg_is_explicitly_sweep_checked"] = np.array_equal(
        actor.sweeps[-1]["finish"], NOMINAL)
    checks["fresh_measurement_original_time_survives_physical_return"] = (
        actor.returned_observation.timestamp_s < actor.env.data.time and
        actor.returned_observation.timestamp_s == actor.env.execution_observer.control_observations[-1]["timestamp_s"])
    checks["pick_session_is_cleared_on_success"] = actor._r4_pick_context is None
    checks["no_reference_leaks_outside_current_pick"] = (
        actor._r3_reveal_observe_return("red", actor.env.execution_observer) is None and len(actor.moves) == 6)
    checks["tool_joint_gripper_and_object_evaluation_diagnostics_are_recorded"] = all(
        key in accepted["before"] for key in ["tool_xyz_measured_m", "arm_joints_measured_rad",
            "arm_joint_control_targets_rad", "gripper_joints_measured_m", "gripper_command_m",
            "reference_evaluation_only"])
    checks["object_relative_contact_diagnostics_are_marked_evaluation_only"] = (
        accepted["before"]["reference_evaluation_only"]["used_to_choose_or_authorize_recovery"] is False)
    checks["set_contacts_and_nonfinite_diagnostics_serialize_as_strict_JSON"] = bool(json.dumps(
        _json_diagnostic({"summary": actor.nominal_recovery_summary(), "diagnostic": float("nan")}), allow_nan=False))
    details["normal_recovery_fixture"] = {"scope": "synthetic servo tracking bias only, not physical grasp",
        "nominal_grasp_request_m": NOMINAL.tolist(), "R4_requested_return_m": actor.moves[-1],
        "tracking_bias_m": .0033, "recovery_only_move_count": len(actor.moves) - 2}

    legacy = make_case(cls=SyntheticMotion)
    legacy_result = execute(legacy)
    checks["frozen_R3_fixture_returns_to_measured_point_without_modifying_R3"] = (
        legacy_result and np.allclose(legacy.moves[-1], NOMINAL - [0., 0., .0033]))
    details["normal_recovery_fixture"]["R3_requested_return_m"] = legacy.moves[-1]

    poisoned = make_case()
    poisoned.env.reference_variant = 25
    checks["evaluation_only_target_pose_and_contact_changes_cannot_change_commands"] = (
        execute(poisoned) and poisoned.moves == actor.moves and
        poisoned.returned_observation.xy_m == actor.returned_observation.xy_m)
    checks["RGB_controller_never_queries_object_position_truth"] = (
        actor.env.truth_queries == poisoned.env.truth_queries == legacy.env.truth_queries == 0)

    unknown = make_case(color="green")
    checks["unknown_target_fails_before_any_command"] = not execute(unknown) and not unknown.moves
    bad_geometry = make_case()
    checks["nonfinite_pick_geometry_fails_before_any_command"] = (
        not bad_geometry.pick([np.nan, 0.], "red", BLOCK_TOP)[0] and not bad_geometry.moves)

    def fail_and_check(label, hook):
        item = make_case(hook=hook)
        result = execute(item)
        checks[label] = not result and len(item.moves) == item.recovery_move_count
        checks[label + "_session_closed"] = item._r4_pick_context is None
        return item

    def mutate_request(item, **updates):
        for key in ("last_attempt", "last_success"):
            item._r4_pick_context[key].update(deepcopy(updates))

    fail_and_check("last_failed_request_cannot_reuse_an_older_success", lambda item: (
        item.failed_move_numbers.add(len(item.moves) + 1), item.move_tool(NOMINAL)))
    fail_and_check("successful_high_approach_cannot_impersonate_grasp_descent",
        lambda item: item.move_tool([*NOMINAL[:2], .22]))
    fail_and_check("arbitrary_low_XY_request_is_not_authorized_grasp_descent",
        lambda item: item.move_tool([NOMINAL[0] + .05, NOMINAL[1], NOMINAL[2]]))
    fail_and_check("nominal_reference_past_20s_is_rejected", lambda item: setattr(item.env.data,
        "time", item.env.data.time + 20.000001))
    fail_and_check("future_completed_request_is_rejected", lambda item: mutate_request(item,
        completed_time_s=item.env.data.time + 1.))
    fail_and_check("missing_completed_request_time_is_rejected", lambda item: mutate_request(item, completed_time_s=None))
    fail_and_check("string_completed_request_time_is_rejected", lambda item: mutate_request(item, completed_time_s="2"))
    fail_and_check("nonfinite_completed_request_time_is_rejected", lambda item: mutate_request(item, completed_time_s=float("nan")))
    fail_and_check("reference_from_different_session_is_rejected", lambda item: mutate_request(item, session_id=999))
    fail_and_check("reference_from_different_color_is_rejected", lambda item: mutate_request(item, color="blue"))
    fail_and_check("reference_with_different_request_id_is_rejected", lambda item: item._r4_pick_context[
        "last_success"].update(request_id=999))
    fail_and_check("reference_nominal_geometry_mismatch_is_rejected", lambda item: mutate_request(item,
        request_xyz_m=[NOMINAL[0] + .001, 0., NOMINAL[2]]))
    fail_and_check("attempt_identity_cannot_be_mixed_with_last_success", lambda item: item._r4_pick_context[
        "last_attempt"].update(session_id=999))
    fail_and_check("missing_nominal_authorization_fails_closed", lambda item: mutate_request(item,
        target_authorization=None))
    fail_and_check("invalid_nominal_authorization_XY_fails_closed", lambda item: mutate_request(item,
        target_authorization={"xy_m": None}))
    fail_and_check("pre_recovery_12mm_tracking_gate_is_not_relaxed", lambda item: setattr(item.env,
        "position", NOMINAL - [0., 0., .012001]))
    fail_and_check("invalid_measured_tool_point_fails_closed", lambda item: setattr(item.env,
        "position", np.asarray([float("nan"), 0., NOMINAL[2]])))
    fail_and_check("closed_gripper_does_not_withdraw_unregistered_payload", lambda item: setattr(
        item.env.data, "ctrl", np.asarray([0., 0., 0., 0., GRIPPER_MAX_TRAVEL])))
    fail_and_check("registered_payload_does_not_withdraw", lambda item: setattr(item.env, "holding", True))

    stale_boundary = make_case(hook=lambda item: setattr(item.env.data, "time", item.env.data.time + 20.))
    checks["original_20s_reference_boundary_is_inclusive"] = execute(stale_boundary)
    tracking_boundary = make_case(hook=lambda item: setattr(item.env, "position", NOMINAL - [0., 0., .012]))
    checks["original_12mm_tracking_boundary_is_inclusive"] = execute(tracking_boundary)

    # Fail the checked *new nominal* return leg. The old measured point would
    # pass this predicate, preventing the test from crediting a stale gate.
    nominal_blocked = make_case()
    original_clear = nominal_blocked._r3_segment_clear
    def block_nominal_leg(start, finish, target_xy):
        clear = original_clear(start, finish, target_xy)
        return clear and not np.array_equal(np.asarray(finish), NOMINAL)
    nominal_blocked._r3_segment_clear = block_nominal_leg
    checks["new_nominal_return_collision_rejects_before_return_motion"] = (
        not execute(nominal_blocked) and len(nominal_blocked.moves) == 4 and
        nominal_blocked.rgb_recovery_summary()["events"][-1]["event"] == "return_path_rejected")
    no_sweep = make_case()
    no_sweep.rejected_sweep_numbers = set(range(1, 7))
    checks["all_withdrawal_sweep_failures_mean_no_new_motion"] = not execute(no_sweep) and len(no_sweep.moves) == 2
    for number, label in [(3, "withdraw_lift"), (4, "withdraw_lateral"), (5, "return_above"), (6, "return_descent")]:
        failed = make_case()
        failed.failed_move_numbers.add(number)
        checks[f"mandatory_{label}_failure_stops_transaction"] = not execute(failed) and len(failed.moves) == number
    interrupted = make_case()
    interrupted.raised_move_numbers.add(3)
    try:
        execute(interrupted)
        raised = False
    except RuntimeError:
        raised = True
    checks["step_guard_exception_propagates_without_creating_a_valid_session"] = (
        raised and interrupted._r4_pick_context is None and interrupted._r4_reveal_depth == 0)

    expired = make_case()
    expired.duration_s = 11.
    checks["cache_age_is_rechecked_after_return_without_retimestamping"] = (
        not execute(expired) and len(expired.moves) == 6 and
        expired.rgb_recovery_summary()["events"][-1]["event"] == "return_observation_expired")
    moved = make_case(readings=[(.70, 0.)])
    checks["target_movement_past_original_15cm_gate_requires_replan"] = (
        not execute(moved) and len(moved.moves) == 4 and
        moved.rgb_recovery_summary()["events"][-1]["event"] == "target_movement_requires_replan")
    blocked = make_case(readings=[None, None, None])
    checks["three_unobservable_views_exhaust_bounded_candidates_without_fake_resume"] = (
        not execute(blocked) and len(blocked.moves) == 8 and
        blocked.rgb_recovery_summary()["events"][-1]["event"] == "no_clear_reobservation_view")

    for name, reading in {
        "wrong_color": BlockObservation("blue", "synthetic", "fixed_rgb", 4., (.45, 0.), 1., True, "fixture"),
        "nonfinite_XY": BlockObservation("red", "synthetic", "fixed_rgb", 4., (np.nan, 0.), 1., True, "fixture"),
        "future_timestamp": BlockObservation("red", "synthetic", "fixed_rgb", 400., (.45, 0.), 1., True, "fixture"),
        "truth_source": BlockObservation("red", "synthetic", "sim_truth_degraded_no_render", 4., (.45, 0.), 1., True, "fixture"),
    }.items():
        malformed = make_case()
        malformed.env.execution_observer.observe_block = lambda *args, value=reading: value
        checks[f"malformed_reobservation_{name}_rejected_before_return"] = (
            not execute(malformed) and len(malformed.moves) == 4)

    realign = make_case(readings=[(.47, .01), (.47, .01)])
    realign.realign_xy = [.47, .01]
    checks["current_target_valid_RGB_realignment_descent_is_accepted"] = execute(realign)
    realign_reference = events(realign, "nominal_reference_accepted")[0]["reference"]
    checks["realignment_nominal_request_matches_the_validated_RGB_not_initial_XY"] = (
        realign.moves[-1] == [.47, .01, NOMINAL[2]] and
        realign_reference["target_authorization"]["source"] == "current_pick_validated_RGB_realign")
    details["realigned_reference_fixture"] = realign_reference

    def realign_with_mutation(label, mutate):
        item = make_case(readings=[(.47, .01), (.47, .01)])
        item.realign_xy = [.47, .01]
        observe = item.env.execution_observer.observe_block
        def mutated_observe(*args):
            value = observe(*args)
            mutate(item.env.execution_observer.control_observations[-1], item)
            return value
        item.env.execution_observer.observe_block = mutated_observe
        checks[f"realignment_{label}_cannot_authorize_recovery"] = not execute(item) and len(item.moves) == 5

    realign_with_mutation("wrong_color", lambda row, item: row.update(color="blue"))
    realign_with_mutation("different_control_purpose", lambda row, item: row.update(purpose="debug_only"))
    realign_with_mutation("truth_source", lambda row, item: row.update(source="sim_truth_degraded_no_render"))
    realign_with_mutation("low_confidence", lambda row, item: row.update(confidence=.3499))
    realign_with_mutation("invalid_sample", lambda row, item: row.update(valid=False))
    realign_with_mutation("future_measurement", lambda row, item: row.update(timestamp_s=999., measurement_timestamp_s=999.))
    realign_with_mutation("pre_session_request", lambda row, item: row.update(request_timestamp_s=-1.))
    realign_with_mutation("fresh_timestamp_laundering", lambda row, item: row.update(request_timestamp_s=2.1))
    realign_with_mutation("nonfinite_XY", lambda row, item: row.update(xy_m=(np.nan, .01)))
    realign_with_mutation("different_XY", lambda row, item: row.update(xy_m=(.48, .01)))
    out_of_range = make_case(readings=[(.61, 0.), (.61, 0.)])
    out_of_range.realign_xy = [.61, 0.]
    checks["realignment_past_15cm_is_not_an_authorized_descent"] = not execute(out_of_range) and len(out_of_range.moves) == 5
    cached_realign = make_case(readings=[(.47, .01), (.47, .01)])
    cached_realign.realign_xy = [.47, .01]
    cached_observe = cached_realign.env.execution_observer.observe_block
    def cache_result(*args):
        value = cached_observe(*args)
        if len(cached_realign.moves) == 2:
            cached_realign.env.execution_observer.reuse_observation(value, "near_grasp_realign")
        return value
    cached_realign.env.execution_observer.observe_block = cache_result
    checks["properly_timed_original_RGB_cache_may_authorize_existing_realign"] = execute(cached_realign)
    expired_authorization = make_case(readings=[(.47, .01)])
    expired_authorization.realign_xy = [.47, .01]
    expired_authorization.before_reveal = lambda item: setattr(item.env.data, "time", item.env.data.time + 18.)
    checks["RGB_realign_authorization_is_rechecked_at_recovery_entry"] = (
        not execute(expired_authorization) and len(expired_authorization.moves) == 5 and
        events(expired_authorization, "nominal_reference_rejected")[-1]["reason"] ==
            "nominal_RGB_authorization_expired_or_invalid")

    actor = make_case()
    actor.close_after_resume = True
    checks["gripper_telemetry_preserves_underlying_requested_command"] = (
        execute(actor) and actor.env.data.ctrl[actor.env.ctrl_grip] == GRIPPER_MAX_TRAVEL and
        len(events(actor, "gripper_action_before")) == 2 and len(events(actor, "gripper_action_after")) == 2)
    first_session = events(actor, "nominal_reference_accepted")[0]["reference"]["session_id"]
    actor.env.execution_observer.readings = [(.45, 0.)]
    checks["subsequent_pick_uses_a_new_session_and_request_identity"] = (
        execute(actor) and events(actor, "nominal_reference_accepted")[-1]["reference"]["session_id"] == first_session + 1 and
        events(actor, "nominal_reference_accepted")[-1]["reference"]["request_id"] > 2)

    return {"scope": "pure synthetic API, AST, timing, provenance and fail-closed recovery contracts; no physical success claim",
        "fixtures_are_synthetic": True, "physics_steps_run": 0, "new_layouts_run": 0,
        "R3_frozen_files_modified": False, "safety_thresholds_relaxed": False,
        "checks": checks, "check_count": len(checks), "passed_count": sum(checks.values()),
        "passed": all(checks.values()), "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing evidence: {output}")
    files = [Path(__file__), Path(inspect.getfile(R4NominalRecoveryMixin)),
        Path(inspect.getfile(R3ControllerMixin)), Path(inspect.getfile(control.Controller))]
    before = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    result = contracts()
    after = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    result["source_hashes"] = before
    result["source_stable_during_component_run"] = before == after
    result["passed"] = result["passed"] and result["source_stable_during_component_run"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(_json_diagnostic(result), stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"passed": result["passed"], "checks": result["check_count"],
        "passed_count": result["passed_count"], "failed": [key for key, value in result["checks"].items() if not value],
        "output": str(output)}, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
