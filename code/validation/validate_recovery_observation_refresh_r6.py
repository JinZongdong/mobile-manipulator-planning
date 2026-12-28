"""Production recovery/entry regression with a simulated observation clock.

No Env, renderer, layout generation, physics step or route is constructed.
Motion/whole-action results are explicit fakes; the real recovery loop, native
observation freshness validator and entry exception/ContextVar boundaries run.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import main_ub4_9_r6 as entry
import pick_navigation_recovery_r6 as recovery
from manipulation_observation_r6 import record_observations, validated_observed_positions
from grasp_parking_recovery_r6 import planning_positions
from validate_pick_navigation_recovery_r6 import scenario


ROOT = Path(__file__).resolve().parent


def observed_scene(item, target=None):
    return {"red": [-.5, .6], "blue": list(item.target if target is None else target),
            "yellow": [-.6, -.4]}


class RecoveryFixture:
    def __init__(self, *, count=3, missing_after_failure=False, exception_after_failure=None,
                 fault_after_failure=False, moved_after_failure=0., fail_all_routes=False,
                 initial_shift=0.):
        self.item = item = scenario()
        self.receipt = recovery.ResetReceipt.capture(item.ctrl, "blue", item.context)
        self.events = []
        self.routes = self.validations = self.observations = 0
        self.fine = 0
        self.failed = False
        self.validation_targets = []
        record_observations(item.env, observed_scene(item), source="fixed_rgb")
        item.driver.gmap = SimpleNamespace(clear_dynamic=lambda: self.events.append(("clear", item.env.data.time)),
            add_obstacles=lambda _: None)

        def observe(*args):
            self.observations += 1
            self.events.append(("observe", item.env.data.time))
            if self.failed and fault_after_failure:
                item.env.data.qpos[0] = np.nan
            if self.failed and exception_after_failure:
                raise exception_after_failure("explicit unavailable native observation input")
            if self.failed and missing_after_failure:
                return [], ["red"]
            target = np.asarray(item.target) + [initial_shift + (moved_after_failure if self.failed else 0.), 0.]
            record_observations(item.env, observed_scene(item, target), source="fixed_rgb")
            return [], []

        def validate(spot, yaw, target):
            self.validations += 1
            self.events.append(("full", item.env.data.time))
            records = validated_observed_positions(item.env, refresh=False)
            self.validation_targets.append(np.asarray(target).tolist())
            if not np.array_equal(np.asarray(records["blue"]["xy_m"]), target):
                raise AssertionError("full action used stale target instead of same refreshed map")
            checked = deepcopy(item.action)
            checked["pick_spot"] = np.asarray(spot).tolist()
            checked["execution_route_check"]["pick_goal_yaw_rad"] = float(yaw)
            return checked, "explicit fake complete action passed"

        def route(start, spot, *, goal_yaw):
            self.routes += 1
            self.events.append(("route", item.env.data.time))
            if self.routes == 1 or fail_all_routes:
                item.env.data.time += 21.4
                self.failed = True
                self.events.append(("route_failed", item.env.data.time))
                return False, None
            item.env.data.time += .2
            item.env.position[:2] = spot
            item.env.yaw = goal_yaw
            item.driver.route_speed_contract = object()
            return True, None

        def fine(*args, **kwargs):
            self.fine += 1
            raise AssertionError("no arrival-only rejection authorizes precision in this fixture")

        item.driver.plan_and_drive, item.driver.drive_to = route, fine
        self.v2 = SimpleNamespace(_frozen_parking_candidates=lambda *a, **k:
            [(i, [.1 + .02*i, .01*i]) for i in range(count)],
            _best_parking_yaw=lambda *a, **k: .2)
        self.main = SimpleNamespace(LIFT_Z=.24, CARRY_FRONT=.22, ARM_OFFSET=[0., 0., .29])
        self.observe, self.validate = observe, validate

    def run(self):
        return recovery.bounded_failed_probe_replan(self.item.ctrl, "blue", self.item.target,
            self.receipt, main=self.main, v2=self.v2, observe=self.observe,
            numerical=entry.numerical_abort_reason, validate_action=self.validate,
            current_positions=lambda env: planning_positions(validated_observed_positions(env, refresh=False)))


class CandidateRefreshContracts(unittest.TestCase):
    def test_21_4_second_failed_route_is_followed_by_fresh_scene_before_next_full(self):
        fixture = RecoveryFixture(moved_after_failure=.005)
        result = fixture.run()
        self.assertTrue(result["passed"])
        failure = fixture.events.index(("route_failed", 22.4))
        later = fixture.events[failure + 1:]
        self.assertEqual(later[0], ("observe", 22.4))
        self.assertEqual(later[2], ("full", 22.4))
        self.assertAlmostEqual(fixture.validation_targets[1][0], .405)
        self.assertEqual((fixture.routes, fixture.fine), (2, 0))
        self.assertIs(fixture.item.env.r6_task_context, fixture.receipt.mission)
        self.assertFalse(fixture.item.env.r6_failed_probe_reset_success["original_probe_passed"])

    def test_missing_scene_after_failed_route_stops_before_old_xy_full_or_next_motion(self):
        fixture = RecoveryFixture(missing_after_failure=True)
        result = fixture.run()
        self.assertFalse(result["passed"])
        self.assertTrue(result["reobserve_required"])
        self.assertFalse(result["physical_unsafety_inferred"])
        self.assertEqual((fixture.routes, fixture.validations, fixture.fine), (1, 1, 0))

    def test_known_native_observation_input_errors_remain_structured_ordinary_failure(self):
        for error in (ValueError, KeyError, TypeError):
            with self.subTest(error=error):
                fixture = RecoveryFixture(exception_after_failure=error)
                result = fixture.run()
                self.assertFalse(result["passed"])
                self.assertTrue(result["reobserve_required"])
                self.assertEqual(fixture.validations, 1)
                self.assertEqual(result["events"][-1]["event"], "ordinary_observation_input_rejected")

    def test_new_numeric_fault_wins_over_observation_exception(self):
        fixture = RecoveryFixture(exception_after_failure=ValueError, fault_after_failure=True)
        with self.assertRaises(recovery.HigherPrioritySafetyAbort):
            fixture.run()
        self.assertEqual((fixture.routes, fixture.validations), (1, 1))

    def test_new_numeric_fault_wins_even_when_observe_only_reports_missing(self):
        fixture = RecoveryFixture(missing_after_failure=True, fault_after_failure=True)
        with self.assertRaises(recovery.HigherPrioritySafetyAbort):
            fixture.run()

    def test_original_80mm_target_gate_remains_fixed_across_candidates(self):
        fixture = RecoveryFixture(initial_shift=.079, moved_after_failure=.002)
        result = fixture.run()
        self.assertFalse(result["passed"])
        self.assertIn("80mm_gate", result["reason"])
        self.assertEqual((fixture.routes, fixture.validations), (1, 1))

    def test_initial_accepted_80mm_target_gate_also_remains_fixed(self):
        fixture = RecoveryFixture(initial_shift=-.04, moved_after_failure=.081)
        result = fixture.run()
        self.assertFalse(result["passed"])
        self.assertIn("80mm_gate", result["reason"])
        self.assertEqual((fixture.routes, fixture.validations), (1, 1))

    def test_two_route_and_one_precision_per_route_budgets_are_not_increased(self):
        fixture = RecoveryFixture(count=20, fail_all_routes=True)
        result = fixture.run()
        self.assertFalse(result["passed"])
        self.assertEqual(result["route_count"], 2)
        self.assertEqual((fixture.routes, fixture.fine), (2, 0))
        self.assertEqual(recovery.MAXIMUM_CANDIDATES, 8)
        self.assertEqual(recovery.MAXIMUM_PRECISION_PER_ROUTE, 1)

    def test_nonfinite_refreshed_measurement_is_not_an_ordinary_rgb_miss(self):
        fixture = RecoveryFixture()
        def invalid(*args):
            fixture.item.env.r6_observation_records["red"]["xy_m"][0] = np.nan
            raise ValueError("native coordinates must be finite")
        fixture.observe = invalid
        with self.assertRaises(recovery.HigherPrioritySafetyAbort):
            fixture.run()
        self.assertEqual(fixture.routes, 0)


class RetryEntryContracts(unittest.TestCase):
    def setUp(self):
        self.item = item = scenario()
        item.context["zone_xy"] = [-.5, .5]
        record_observations(item.env, observed_scene(item), source="fixed_rgb")
        self.ctrl = object.__new__(entry.R6Controller)
        self.ctrl.env = item.env
        self.ctrl._r2_abort_reason = lambda: None
        self.constructed = []
        owner = self
        class FakeSession:
            def __init__(self, *args):
                owner.constructed.append(self)
                self.trace, self.record, self.work, self.cache_stats = [], {}, {}, {}
            def ensure_control_ready(self, where):
                self.trace.append({"ensure": where})
            def validate(self, positions, zone, start, start_yaw, action, forced):
                owner.captured = (deepcopy(positions), deepcopy(action), deepcopy(forced))
                result = deepcopy(action)
                result["execution_route_check"]["pick_goal_yaw_rad"] = forced["pick"]
                return result, "explicit fake whole action passed"
            def assert_snapshot(self, where):
                self.trace.append({"snapshot": where})
            def end_effector_cache_metrics(self):
                return {"fixture": True}
        self.Session = FakeSession
        self.original_scope = entry.r3_task._ACTIVE_SCOPE.get()

    def call(self):
        return self.ctrl._r6_validate_retry_pick_action(self.item.target, "blue", [.1, .02], .2)

    def audit(self):
        return self.ctrl._r6_pick_action_revalidation_events[-1]

    def test_real_entry_stale_map_returns_reobserve_event_without_session_or_scope_leak(self):
        self.item.env.data.time += 21.4
        with patch.object(entry, "R6TaskSession", self.Session):
            checked, reason = self.call()
        self.assertIsNone(checked)
        self.assertTrue(reason.startswith("reobserve_required:ValueError:"))
        self.assertEqual(self.constructed, [])
        self.assertIs(entry.r3_task._ACTIVE_SCOPE.get(), self.original_scope)
        self.assertTrue(self.audit()["reobserve_required"])
        self.assertFalse(self.audit()["original_session_created"])
        self.assertEqual(self.audit()["event"], "retry_pick_observation_input_rejected")

    def test_missing_scene_is_structured_by_real_observation_validator(self):
        del self.item.env.r6_observation_records["red"]
        checked, reason = self.call()
        self.assertIsNone(checked)
        self.assertIn("Missing neighboring", reason)
        self.assertTrue(self.audit()["reobserve_required"])

    def test_expected_key_and_type_input_errors_are_contained_in_input_domain(self):
        for error in (KeyError, TypeError):
            with self.subTest(error=error), patch.object(entry, "validated_observed_positions", side_effect=error("missing input")):
                checked, reason = self.call()
                self.assertIsNone(checked)
                self.assertTrue(reason.startswith("reobserve_required:" + error.__name__))
                self.assertIs(entry.r3_task._ACTIVE_SCOPE.get(), self.original_scope)

    def test_nonfinite_native_state_prevents_observation_access(self):
        self.item.env.data.qpos[0] = np.nan
        with patch.object(entry, "validated_observed_positions") as observations:
            with self.assertRaises(recovery.HigherPrioritySafetyAbort):
                self.call()
        observations.assert_not_called()
        self.assertFalse(self.audit()["reobserve_required"])

    def test_new_numeric_fault_during_input_error_is_not_swallowed(self):
        def unavailable(*args, **kwargs):
            self.item.env.data.qpos[0] = np.nan
            raise ValueError("ordinary-looking unavailable observation")
        with patch.object(entry, "validated_observed_positions", side_effect=unavailable):
            with self.assertRaises(recovery.HigherPrioritySafetyAbort):
                self.call()
        self.assertFalse(self.audit()["reobserve_required"])
        self.assertEqual(self.constructed, [])

    def test_payload_abort_has_priority_over_stale_observation(self):
        self.item.env.data.time += 21.4
        self.item.env.payload_abort_request = {"reason": "new physical loss"}
        with self.assertRaises(recovery.HigherPrioritySafetyAbort):
            self.call()
        self.assertFalse(self.audit()["reobserve_required"])

    def test_nonfinite_observation_is_not_relabelled_missing(self):
        self.item.env.r6_observation_records["red"]["xy_m"][0] = np.nan
        with self.assertRaises(recovery.HigherPrioritySafetyAbort):
            self.call()
        self.assertFalse(self.audit()["reobserve_required"])

    def test_nonfinite_action_pose_is_not_relabelled_missing(self):
        with self.assertRaises(recovery.HigherPrioritySafetyAbort):
            self.ctrl._r6_validate_retry_pick_action([np.nan, .4], "blue", [.1, .02], .2)
        self.assertFalse(self.audit()["reobserve_required"])

    def test_valid_input_reaches_whole_action_and_preserves_remaining_yaw_transport(self):
        original = deepcopy(self.item.action)
        with patch.object(entry, "R6TaskSession", self.Session):
            checked, _ = self.call()
        self.assertIsNotNone(checked)
        self.assertEqual(checked["drop_xy"], original["drop_xy"])
        self.assertEqual(checked["drop_spot"], original["drop_spot"])
        self.assertEqual(checked["transport"], original["transport"])
        self.assertEqual(self.captured[2], {"pick": .2, "delivery": .3})
        self.assertEqual(self.item.context["mission_plan"], original)
        self.assertIs(entry.r3_task._ACTIVE_SCOPE.get(), self.original_scope)
        self.assertTrue(self.audit()["original_session_created"])
        self.assertTrue(self.audit()["passed"])

    def test_unexpected_session_error_is_not_swallowed_as_observation_error(self):
        with patch.object(entry, "R6TaskSession", side_effect=ValueError("unexpected internal session error")):
            with self.assertRaisesRegex(ValueError, "internal session"):
                self.call()
        self.assertIs(entry.r3_task._ACTIVE_SCOPE.get(), self.original_scope)
        self.assertFalse(self.audit()["reobserve_required"])

    def test_unexpected_validation_error_restores_existing_contextvar(self):
        with patch.object(entry, "R6TaskSession", self.Session), \
                patch.object(self.Session, "validate", side_effect=ValueError("internal validation error")):
            with self.assertRaisesRegex(ValueError, "internal validation"):
                self.call()
        self.assertIs(entry.r3_task._ACTIVE_SCOPE.get(), self.original_scope)
        self.assertFalse(self.audit()["reobserve_required"])


def hashes():
    # This validator also runs at the actual workspace root and in a clean
    # release extraction. Never infer another checkout from a fixed depth.
    import validation_ub4_r6 as validation
    sources = validation.source_snapshot()
    original = validation.old_source_pins()
    if len(original) != 339 or any(sources.get(name) != value for name, value in original.items()):
        raise ValueError("An original frozen dependency changed")
    return {"current_source_sha256": sources, "protected_original339": original}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = (ROOT/args.output).resolve()
    if not target.is_relative_to(ROOT) or target.exists():
        raise ValueError("Use a fresh output inside this isolated candidate")
    before = hashes()
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    after = hashes()
    report = {"schema_version": 1, "role": "candidate_recovery_observation_refresh_contract_not_robot_result",
        "passed": result.wasSuccessful() and before == after, "tests_run": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors), "physics_steps": 0, "robot_trials": 0,
        "source_sha256_before": before, "source_sha256_after": after,
        "source_and_original339_unchanged_during_tests": before == after,
        "source_root": str(ROOT), "fresh_environment_or_holdout_claimed": False,
        "original_safety_thresholds_and_retry_budgets_changed": False}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "tests_run": result.testsRun}))
    raise SystemExit(0 if report["passed"] else 1)
