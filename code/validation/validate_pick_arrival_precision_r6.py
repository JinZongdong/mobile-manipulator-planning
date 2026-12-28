"""Pure orchestration checks for the bounded native pick-arrival component.

No model, simulator, renderer, original worker, route or physical task is run.
The recorded pose is a fixture from an already-closed development case.
"""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pick_arrival_precision_r6 as p


OBSERVED_FIXTURE = {
    "case": "observed_truth_1956860508",
    "scope": "already_observed_development_case_not_new_test_data",
    "target_xy_m": [.6894210539196591, -.006708749156606686],
    "planned_pick_xy_m": [.9864059020180089, -.3036935972549567],
    "first_actual_stop_xy_m": [1.017741779542835, -.34288588992536656],
    "actual_stop_provenance": "next_original_planning_record.start_xy_after_first_successful_route",
    "log_observation": "actual_stop_near_straight_arm_singularity_rejected",
    "existing_robust_radial_offset_m": .04,
}


def scenario(*, rgb=False, copied_context=True):
    target, goal = OBSERVED_FIXTURE["target_xy_m"], OBSERVED_FIXTURE["planned_pick_xy_m"]
    env = SimpleNamespace(data=SimpleNamespace(time=1., qpos=np.zeros(2), ctrl=np.zeros(1)),
        gripper_qpos_idx=[0, 1], ctrl_grip=0, _carry=None, holding=False,
        position=np.asarray([*OBSERVED_FIXTURE["first_actual_stop_xy_m"], .2]), yaw=2.356194490192345,
        velocity=np.zeros(3))
    env.chassis_pose = lambda: (env.position.copy(), env.yaw)
    env.tool_pos = lambda: np.asarray([env.position[0]+.22, env.position[1], .24])
    env.arm_base_world = lambda: np.asarray([*env.position[:2], .2])
    env.block_pos = lambda *_: (_ for _ in ()).throw(AssertionError("No object truth query"))
    controller = SimpleNamespace(env=env)
    controller._r2_abort_reason = lambda: getattr(env, "test_parent_abort", None)
    action = {"color": "yellow", "pick_spot": list(goal), "drop_spot": [-.4, .2],
        "drop_xy": [-.45, .66], "transport": {"front_m": .22, "speed_scale": .85},
        "transport_profile": "verified", "adaptive_drop_offset": [0., 0.],
        "execution_route_check": {"passed": True, "pick_goal_yaw_rad": env.yaw,
                                  "delivery_goal_yaw_rad": .3}}
    context = {"target_color": "yellow", "mission_plan": deepcopy(action) if copied_context else action,
               "args": SimpleNamespace(no_render=not rgb, retries=1)}
    env.r6_task_context = context
    state = {"fine_calls": [], "validation_calls": 0, "native_continuation_calls": 0,
             "refresh_calls": 0, "goal_robust": True, "never_robust": False,
             "validation_reject": None, "fine_result": True, "fine_hook": None,
             "validation_hook": None, "observation_hook": None}
    active = {"value": action}
    driver = SimpleNamespace(env=env, planner_mode="ustable", route_speed_contract=object())
    env.r6_driver = driver
    rows = {name: {"color": name, "xy_m": list(point), "source": "fixed_rgb" if rgb else "ground_truth",
        "timestamp_s": env.data.time, "measurement_id": "native_initial_"+name,
        "area_px": 246., "is_new_measurement": True} for name, point in (
            ("yellow", target), ("red", [-.55, .49]), ("blue", [-.45, .47]))}
    def read(_env, refresh):
        if refresh:
            state["refresh_calls"] += 1
            for name, row in rows.items():
                row["timestamp_s"] = env.data.time
                row["measurement_id"] = "native_refresh_" + str(state["refresh_calls"]) + name
            if state["observation_hook"] is not None:
                state["observation_hook"]()
        return deepcopy(rows)
    def robust(_env, spot, point, yaw, *, carried):
        if carried or not state["goal_robust"]:
            return False
        return bool(not state["never_robust"] and np.array_equal(np.asarray(spot), np.asarray(goal)))
    def validate(spot, yaw, point):
        state["validation_calls"] += 1
        if state["validation_hook"] is not None:
            state["validation_hook"]()
        if state["validation_reject"] is not None:
            return None, state["validation_reject"]
        return deepcopy(action), None
    def fine(spot, *, goal_yaw, tol, timeout):
        state["fine_calls"].append({"spot": np.asarray(spot).tolist(), "goal_yaw": goal_yaw,
                                    "tol": tol, "timeout": timeout})
        env.data.time += .2
        env.position[:2] = spot
        env.yaw = goal_yaw
        if state["fine_hook"] is not None:
            state["fine_hook"]()
        return state["fine_result"]
    driver.drive_to = fine
    def snapshot(_env):
        return {"time": env.data.time, "position": env.position.copy(), "yaw": env.yaw,
                "qpos": env.data.qpos.copy(), "ctrl": env.data.ctrl.copy(), "velocity": env.velocity.copy()}
    scope = p.NativePickArrivalPrecisionScope(controller, target, get_active=lambda: active["value"],
        main=SimpleNamespace(LIFT_Z=.24, CARRY_FRONT=.22),
        v2=SimpleNamespace(_parking_pose_robust=robust), numerical=lambda _: None,
        observation_reader=read, validate_action=validate, snapshot=snapshot)
    return SimpleNamespace(env=env, ctrl=controller, driver=driver, scope=scope, action=action,
        active=active, context=context, state=state, rows=rows, target=target, goal=goal,
        original=(True, [list(goal)]))


def successful_original_route(s):
    previous = s.driver.route_speed_contract
    s.driver.route_speed_contract = object()
    return p.refine_native_pick_arrival(s.driver, s.goal, s.action["execution_route_check"]["pick_goal_yaw_rad"],
                                       s.original, previous_contract=previous)


class Contracts(unittest.TestCase):
    def test_observed_first_stop_exceeds_original_radial_tracking_band(self):
        goal = np.asarray(OBSERVED_FIXTURE["planned_pick_xy_m"])
        target = np.asarray(OBSERVED_FIXTURE["target_xy_m"])
        actual = np.asarray(OBSERVED_FIXTURE["first_actual_stop_xy_m"])
        radial = (goal-target)/np.linalg.norm(goal-target)
        self.assertGreater(float(np.dot(actual-goal, radial)), .049)
        self.assertGreater(float(np.dot(actual-goal, radial)), OBSERVED_FIXTURE["existing_robust_radial_offset_m"])
        self.assertGreater(float(np.linalg.norm(actual-goal)), .05)

    def test_closed_first_stop_fixture_gets_one_strict_correction(self):
        s = scenario()
        with s.scope:
            self.assertTrue(s.scope.admitted)
            self.assertEqual(successful_original_route(s), s.original)
        self.assertEqual(s.state["fine_calls"], [{"spot": s.goal, "goal_yaw": s.action["execution_route_check"]["pick_goal_yaw_rad"], "tol": .02, "timeout": 20.}])
        self.assertEqual(s.scope.precision_count, 1)
        self.assertIsNone(getattr(s.env, p.SCOPE_ATTRIBUTE))
        self.assertFalse(s.scope.events[-1]["whole_native_navigation_success_claimed"])
        self.assertTrue(s.scope.events[-1]["actual_after_original_robust"])

    def test_original_R6_copied_context_and_same_object_context_both_bind(self):
        for copied in (False, True):
            s = scenario(copied_context=copied)
            with s.scope:
                self.assertTrue(s.scope.admitted)
                self.assertTrue(successful_original_route(s)[0])

    def test_driver_success_does_not_override_whole_parent_actual_gate(self):
        s = scenario()
        def whole_parent():
            result = successful_original_route(s)
            self.assertTrue(result[0])
            s.state["native_continuation_calls"] += 1
            return None, False  # Parent's actual IK/singularity/clearance gate.
        with s.scope:
            final = whole_parent()
        self.assertEqual(final, (None, False))
        self.assertEqual(s.state["native_continuation_calls"], 1)

    def test_native_scope_cannot_recursively_serve_helper_routes(self):
        s = scenario()
        self.assertEqual(successful_original_route(s), s.original)
        self.assertEqual(s.state["fine_calls"], [])
        with s.scope:
            s.driver._r6_recovery_request_authorized = object()
            self.assertEqual(successful_original_route(s), s.original)
        self.assertEqual(s.state["fine_calls"], [])

    def test_already_robust_stop_does_not_move_or_revalidate_again(self):
        s = scenario(); s.env.position[:2] = s.goal
        with s.scope:
            self.assertEqual(successful_original_route(s), s.original)
        self.assertEqual(s.state["fine_calls"], [])
        self.assertEqual(s.state["validation_calls"], 0)

    def test_parent_route_failure_never_gets_precision_or_fake_success(self):
        s = scenario()
        with s.scope:
            for bad in ((False, None), None, (True,), (1, [])):
                self.assertIs(p.refine_native_pick_arrival(s.driver, s.goal, s.env.yaw, bad,
                    previous_contract=object()), bad)
        self.assertEqual(s.state["fine_calls"], [])

    def test_wrong_goal_or_missing_or_different_yaw_is_not_authorized(self):
        s = scenario()
        with s.scope:
            for spot, yaw in (([.1, .1], s.env.yaw), (s.goal, None), (s.goal, np.nextafter(s.env.yaw, np.inf))):
                self.assertEqual(p.refine_native_pick_arrival(s.driver, spot, yaw, s.original,
                    previous_contract=object()), s.original)
        self.assertEqual(s.state["fine_calls"], [])

    def test_no_extra_budget_after_first_failed_fine(self):
        s = scenario(); s.state["fine_result"] = False
        with s.scope:
            self.assertFalse(successful_original_route(s)[0])
            s.env.position[:2] = OBSERVED_FIXTURE["first_actual_stop_xy_m"]
            self.assertEqual(successful_original_route(s), s.original)
        self.assertEqual(len(s.state["fine_calls"]), 1)

    def test_precision_actual_robust_failure_returns_navigation_failure(self):
        s = scenario()
        # Preserve the planned-goal gate before movement, refuse actual after.
        s.state["fine_hook"] = lambda: s.state.__setitem__("goal_robust", False)
        with s.scope:
            self.assertFalse(successful_original_route(s)[0])
        self.assertFalse(s.scope.events[-1]["actual_after_original_robust"])

    def test_nominal_goal_current_model_robust_failure_forbids_motion(self):
        s = scenario(); s.state["goal_robust"] = False
        with s.scope:
            self.assertFalse(successful_original_route(s)[0])
        self.assertEqual(s.state["fine_calls"], [])

    def test_full_action_mechanics_rejection_is_not_precision_permission(self):
        s = scenario(); s.state["validation_reject"] = "pick_goal_yaw_turn_rejected_by_mechanics"
        with s.scope:
            self.assertFalse(successful_original_route(s)[0])
        self.assertEqual(s.state["fine_calls"], [])

    def test_remaining_drop_transport_speed_and_yaw_must_stay_locked(self):
        for field in ("drop_xy", "transport", "delivery_yaw"):
            s = scenario()
            def wrong(_spot, _yaw, _target):
                action = deepcopy(s.action)
                if field == "delivery_yaw":
                    action["execution_route_check"]["delivery_goal_yaw_rad"] += .01
                elif field == "transport":
                    action["transport"]["speed_scale"] = .1
                else:
                    action[field][0] += .01
                return action, None
            s.scope.validate_action = wrong
            with s.scope:
                self.assertFalse(successful_original_route(s)[0])
            self.assertEqual(s.state["fine_calls"], [])

    def test_stale_missing_or_wrong_source_observation_cannot_authorize(self):
        for change in (lambda s: s.rows.pop("blue"),
                       lambda s: s.rows["yellow"].__setitem__("source", "ground_truth"),
                       lambda s: s.rows["yellow"].__setitem__("timestamp_s", -100.)):
            s = scenario(rgb=True)
            change(s)
            with s.scope:
                self.assertFalse(s.scope.admitted)
                self.assertEqual(successful_original_route(s), s.original)
            self.assertEqual(s.state["fine_calls"], [])

    def test_fresh_target_or_neighbor_shift_forbids_old_route_fine(self):
        for color, shift in (("yellow", .001), ("yellow", .081), ("blue", .001)):
            s = scenario()
            s.state["observation_hook"] = lambda: s.rows[color]["xy_m"].__setitem__(0, s.rows[color]["xy_m"][0]+shift)
            with s.scope:
                self.assertFalse(successful_original_route(s)[0])
            self.assertEqual(s.state["fine_calls"], [])

    def test_rgb_keeps_native_identity_area_and_source_without_truth_lookup(self):
        s = scenario(rgb=True)
        with s.scope:
            self.assertTrue(successful_original_route(s)[0])
        observed = s.scope.events[-1]["qualified_target_after"]
        self.assertEqual(observed["source"], "fixed_rgb")
        self.assertEqual(observed["area_px"], 246.)
        self.assertTrue(observed["measurement_id"].startswith("native_refresh_"))

    def test_reused_old_or_replaced_new_contract_refuses(self):
        s = scenario()
        with s.scope:
            contract = s.driver.route_speed_contract
            self.assertFalse(p.refine_native_pick_arrival(s.driver, s.goal, s.env.yaw,
                s.original, previous_contract=contract)[0])
        self.assertEqual(s.state["fine_calls"], [])
        s = scenario()
        s.state["fine_hook"] = lambda: setattr(s.driver, "route_speed_contract", object())
        with s.scope:
            self.assertFalse(successful_original_route(s)[0])

    def test_validation_cannot_mutate_live_state_or_replace_contract(self):
        for change in (lambda s: setattr(s.env.data, "time", s.env.data.time+.002),
                       lambda s: s.env.velocity.__setitem__(0, .001),
                       lambda s: setattr(s.driver, "route_speed_contract", object())):
            s = scenario(); s.state["validation_hook"] = lambda: change(s)
            with s.scope:
                self.assertFalse(successful_original_route(s)[0])
            self.assertEqual(s.state["fine_calls"], [])

    def test_held_delivery_is_inactive_instead_of_an_empty_pick_abort(self):
        s = scenario(); s.env.holding = True; s.env._carry = ("yellow",)
        with s.scope:
            self.assertFalse(s.scope.admitted)
            self.assertEqual(successful_original_route(s), s.original)
        self.assertEqual(s.state["fine_calls"], [])

    def test_empty_open_compact_and_higher_protections_are_required(self):
        for field in ("state_confidence_abort_request", "payload_abort_request",
                      "r6_replan_request", "r6_manipulation_abort_request", "arm_tracking_abort_request"):
            s = scenario()
            with s.scope:
                setattr(s.env, field, {"reason": "new_abort"})
                with self.assertRaises(p.HigherPrioritySafetyAbort): successful_original_route(s)
            self.assertIsNone(getattr(s.env, p.SCOPE_ATTRIBUTE))
            self.assertEqual(s.state["fine_calls"], [])
        s = scenario()
        with s.scope:
            s.env.data.ctrl[0] = .01
            with self.assertRaises(p.HigherPrioritySafetyAbort): successful_original_route(s)
        self.assertEqual(s.state["fine_calls"], [])

    def test_driver_fault_is_terminal_not_ordinary_precision_exhaustion(self):
        s = scenario()
        with s.scope:
            s.driver._speed_contract_fault = "configuration_fault"
            with self.assertRaises(p.HigherPrioritySafetyAbort): successful_original_route(s)
        self.assertEqual(s.state["fine_calls"], [])

    def test_changed_mission_or_equal_but_replaced_active_object_cannot_refine(self):
        for change in (lambda s: setattr(s.env, "r6_task_context", deepcopy(s.context)),
                       lambda s: s.active.__setitem__("value", deepcopy(s.action))):
            s = scenario()
            with s.scope:
                change(s)
                self.assertEqual(successful_original_route(s), s.original)
            self.assertEqual(s.state["fine_calls"], [])

    def test_scope_cleanup_on_exception_and_no_nested_or_reused_scope(self):
        s = scenario()
        with self.assertRaisesRegex(RuntimeError, "native"):
            with s.scope:
                with self.assertRaises(ValueError): s.scope.__enter__()
                raise RuntimeError("native parent failed")
        self.assertIsNone(getattr(s.env, p.SCOPE_ATTRIBUTE))
        # An object used once cannot acquire a second physical-motion budget.
        with self.assertRaises(ValueError):
            with s.scope:
                pass
        self.assertEqual(s.scope.precision_count, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("A previous component result cannot be overwritten")
    sources = [HERE/"pick_arrival_precision_r6.py", Path(__file__), HERE/"pick_navigation_recovery_r6.py"]
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    before = {str(path.relative_to(HERE)): sha(path) for path in sources}
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    after = {str(path.relative_to(HERE)): sha(path) for path in sources}
    report = {"role": "native_pick_arrival_precision_pure_contract_not_task_qualification",
        "component_root": str(HERE), "passed": result.wasSuccessful() and before == after,
        "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "source_before": before, "source_after": after, "source_unchanged": before == after,
        "physics_steps": 0, "robot_environment_created": False,
        "new_venv_created": False, "validator_installs_or_rebinds_core": False,
        "observed_fixture": OBSERVED_FIXTURE, "policy": deepcopy(p.PRECISION_POLICY),
        "old_development_results_reclassified": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
