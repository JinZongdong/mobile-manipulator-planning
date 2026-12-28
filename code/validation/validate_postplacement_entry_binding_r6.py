"""Actual R6 mission-boundary contracts for a post-placement RGB epoch.

The inherited parent task and acquisition seam are explicit fake results.
The real R6 entry, context lifetime, branch selection and original verdict
identity run. No Env, rendering, FK, route or physics is executed here.
This new file is not a runtime installer or an independent robot evaluation.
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
import manipulation_observation_r6 as observation
import rgb_visibility_r6 as visibility
import postplacement_rgb_epoch_r6 as epoch


ROOT = Path(__file__).resolve().parent


class TruthPoison(dict):
    """A native result may contain truth for reporting, never epoch admission."""
    forbidden = frozenset(("target_truth_xy", "final_state_xyz", "final_position_xyz", "final_offset_m"))

    def __getitem__(self, name):
        if name in self.forbidden:
            raise AssertionError("Epoch branch read a reporting-only truth field")
        return super().__getitem__(name)

    def get(self, name, *args):
        if name in self.forbidden:
            raise AssertionError("Epoch branch read a reporting-only truth field")
        return super().get(name, *args)


def completed_record(*, success=True, color="red"):
    attempt = TruthPoison(attempt=1, success=success, controller_success=success,
        visual_verification_success=success, final_visual_estimate_xy=[-.45, .49],
        target_truth_xy="poison", final_state_xyz="poison")
    return TruthPoison(trial=1, target_color=color, success=success, attempt_count=1,
        attempts=[attempt], final_position_xyz="poison", final_offset_m="poison")


class PostplacementEntryContracts(unittest.TestCase):
    def setUp(self):
        self.outside_context = {"outside": True}
        self.env = SimpleNamespace(data=SimpleNamespace(time=12., qpos=np.zeros(2),
            qvel=np.zeros(2), ctrl=np.zeros(2)), chassis_distance_m=0., chassis_abs_turn_rad=0.,
            r6_task_context=self.outside_context, holding=False, _carry=None)
        self.env.stop_wheels = Mock()
        self.env.block_pos = Mock(side_effect=AssertionError("Reporting truth must not enter epoch admission"))
        self.env.render = Mock(side_effect=AssertionError("Acquisition must remain inside its explicit seam"))
        self.env.step = Mock(side_effect=AssertionError("No physics in entry tests"))
        self.ctrl = SimpleNamespace(env=self.env, _r2_abort_reason=lambda: None)
        self.driver = SimpleNamespace()
        self.per = SimpleNamespace(fixed_zone_xy=[-.45, .55])
        self.options = SimpleNamespace(no_render=False)
        self.plan = {"color": "red", "pick_spot": [.2, .1], "drop_spot": [-.3, .4],
            "drop_xy": [-.45, .49], "adaptive_drop_offset": [0., -.06],
            "transport_profile": "compact", "transport": deepcopy(entry.FIXED_TRANSPORT_POLICY["profiles"]["compact"]),
            "execution_route_check": {"passed": True, "pick_goal_yaw_rad": .2, "delivery_goal_yaw_rad": .3}}
        self.args = (self.env, self.per, self.ctrl, self.driver, self.options, "red", "green", 1)
        self.record = completed_record()
        self.observed_context = None

    def invoke(self, *, parent_success=True, native_record=None, epoch_passed=True,
               positional=False, parent_error=None, hook=None):
        record = self.record if native_record is None else native_record
        native_return = (parent_success, record)
        def parent(*args, **kwargs):
            self.assertEqual(len(args), 8)
            self.assertIs(kwargs["mission_plan"], self.plan)
            self.observed_context = self.env.r6_task_context
            self.assertEqual(self.observed_context["target_color"], "red")
            self.assertEqual(self.observed_context["mission_plan"], self.plan)
            if parent_error is not None:
                raise parent_error
            return native_return
        def seam(env, per, ctrl, driver, options, color, mission_context, result_record):
            self.assertIs(env, self.env); self.assertIs(per, self.per)
            self.assertIs(ctrl, self.ctrl); self.assertIs(driver, self.driver)
            self.assertIs(options, self.options); self.assertEqual(color, "red")
            self.assertIs(result_record, record)
            self.assertIs(mission_context, self.observed_context)
            self.assertIs(self.env.r6_task_context, mission_context)
            self.assertIs(self.options.no_render, False)
            if hook is not None:
                hook()
            return {"passed": epoch_passed, "reference_committed": epoch_passed,
                "reason": "explicit fake acquisition outcome", "extra_render_count": 1,
                "extra_low_level_locate_count": 1, "motion_authorized": False}
        with patch.object(entry, "_parent_run_single", side_effect=parent) as parent_mock, \
                patch.object(entry, "_r6_postplacement_epoch", side_effect=seam) as epoch_mock:
            if positional:
                result = entry.frozen_main._run_single(*self.args, self.plan)
            else:
                result = entry.frozen_main._run_single(*self.args, mission_plan=self.plan)
        parent_mock.assert_called_once()
        self.assertIs(self.env.r6_task_context, self.outside_context)
        self.env.block_pos.assert_not_called(); self.env.render.assert_not_called(); self.env.step.assert_not_called()
        return result, native_return, epoch_mock

    def test_successful_RGB_parent_calls_epoch_with_same_live_mission_and_record(self):
        result, native, hook = self.invoke()
        self.assertEqual(hook.call_count, 1)
        self.assertIs(result, native)
        self.assertIs(result[1], self.record)

    def test_false_RGB_parent_cannot_issue_completed_placement_epoch(self):
        result, native, hook = self.invoke(parent_success=False, native_record=completed_record(success=False))
        self.assertIs(result, native); hook.assert_not_called()

    def test_false_parent_even_with_inconsistent_true_record_cannot_issue_epoch(self):
        result, native, hook = self.invoke(parent_success=False)
        self.assertIs(result, native); hook.assert_not_called()

    def test_true_parent_but_failed_record_cannot_issue_epoch(self):
        result, native, hook = self.invoke(native_record=completed_record(success=False))
        self.assertIs(result, native); hook.assert_not_called()

    def test_truth_visual_success_branch_does_not_call_RGB_epoch(self):
        self.options.no_render = True
        result, native, hook = self.invoke()
        self.assertIs(result, native); hook.assert_not_called()

    def test_no_render_false_branch_with_truth_poison_does_not_read_reporting_truth(self):
        result, native, hook = self.invoke()
        self.assertIs(result, native); hook.assert_called_once()

    def test_failed_epoch_keeps_original_success_verdict_and_record_object(self):
        result, native, hook = self.invoke(epoch_passed=False)
        self.assertIs(result, native); self.assertIs(result[0], True)
        self.assertIs(result[1], self.record); hook.assert_called_once()

    def test_ninth_positional_plan_reaches_same_epoch_and_parent_without_rewrite(self):
        before = deepcopy(self.plan)
        result, native, hook = self.invoke(positional=True)
        self.assertIs(result, native); self.assertEqual(self.plan, before); hook.assert_called_once()

    def test_parent_exception_is_original_exception_and_context_is_restored_without_epoch(self):
        failure = RuntimeError("original parent failure")
        with patch.object(entry, "_parent_run_single", side_effect=failure), \
                patch.object(entry, "_r6_postplacement_epoch") as hook:
            with self.assertRaises(RuntimeError) as captured:
                entry.frozen_main._run_single(*self.args, mission_plan=self.plan)
        self.assertIs(captured.exception, failure)
        self.assertIs(self.env.r6_task_context, self.outside_context)
        hook.assert_not_called()

    def test_epoch_is_attempted_before_mission_receipt_cleanup(self):
        captured = []
        self.ctrl._r6_native_pick_navigation = SimpleNamespace(revoke_mission=lambda context: captured.append(context))
        result, native, hook = self.invoke(hook=lambda: self.assertEqual(captured, []))
        self.assertIs(result, native); hook.assert_called_once()
        self.assertEqual(len(captured), 1)
        self.assertIs(captured[0], self.observed_context)

    def test_policy_does_not_lower_native_area_or_extend_observation_age(self):
        self.assertEqual(entry.R6Perception.RGB_AREA_POLICY.minimum_visible_area_fraction, .8)
        self.assertEqual(visibility.MAXIMUM_CACHED_AGE_S, 20.)
        self.assertEqual(observation.MAXIMUM_AGE_S, 20.)


class SameFramePublicationContracts(unittest.TestCase):
    """Real capture/publication, with an explicitly synthetic coverage model.

    The synthetic scene coverage does not qualify the actual MuJoCo model.
    Production ModelProjectionCoverage has separate model/FK contracts.
    """
    def setUp(self):
        eye = lambda: SimpleNamespace(pos=np.array([0., 0., 2.]), forward=np.array([0., 0., -1.]),
            up=np.array([0., 1., 0.]), frustum_near=1., frustum_top=.5, orthographic=False)
        self.env = env = SimpleNamespace(data=SimpleNamespace(time=12., qpos=np.zeros(2),
            qvel=np.zeros(2), ctrl=np.zeros(5)), model=object(), _step_count=0,
            renderer=SimpleNamespace(scene=SimpleNamespace(camera=[eye(), eye()])),
            f_px=100., cx=50., cy=50., ctrl_grip=0, gripper_qpos_idx=[0, 1], ctrl_wheels=[1, 2, 3, 4],
            holding=False, _carry=None, r6_navigation_blocked=False)
        self.image = np.full((100, 100, 3), 255, dtype=np.uint8)
        self.image[43:59, 43:59] = (0, 0, 255)
        env.render = Mock(side_effect=lambda: self.image.copy())
        env.cam_pose = Mock(return_value=(np.array([0., 0., 2.]), np.eye(3), 53.13010235415598))
        for name in ("block_pos", "step", "sense"):
            setattr(env, name, Mock(side_effect=AssertionError("No object truth, physics or extra sense")))
        self.controller = SimpleNamespace(env=env, _r2_abort_reason=lambda: None,
            _r6_operation=None, _r6_target_color=None)
        self.driver = SimpleNamespace(env=env)
        self.options = SimpleNamespace(no_render=False)
        self.mission = {"target_color": "blue", "mission_plan": {"color": "blue"}}
        env.r6_task_context = self.mission
        self.saved_latest = entry.parent.R5Perception.latest_instance
        own_latest = entry.R6Perception.__dict__.get("latest_instance")
        had_own_latest = "latest_instance" in entry.R6Perception.__dict__
        self.per = entry.R6Perception(env)
        self.addCleanup(setattr, entry.parent.R5Perception, "latest_instance", self.saved_latest)
        self.addCleanup(lambda: setattr(entry.R6Perception, "latest_instance", own_latest)
            if had_own_latest else delattr(entry.R6Perception, "latest_instance"))
        self.per.end_calibration()
        self.per._rgb_visibility_states = {}
        records = {}
        for color, point in {"blue": [.8, .9], "red": [-.7, .8], "yellow": [-.7, -.7]}.items():
            measured = visibility.native_measurement(color, point, 296.5, 10.,
                camera_id=self.per.RGB_CAMERA_ID, plane_z_m=.06, scope_id="old_" + color)
            self.per._rgb_visibility_states[color] = visibility.establish_ground_reference(measured, now=10.,
                context={"phase": "initial_ground_scene", "known_ground_task_object": True, "gripper_open": True,
                    "active_place": False, "registered_held_color": None, "active_target_color": None})
            records[color] = {**deepcopy(measured), "measurement_id": "old_native_" + color,
                "support_z_m": 0., "is_new_measurement": True}
        self.per._rgb_visibility_native_records = deepcopy(records)
        env.r6_observation_records = deepcopy(records)
        env.r6_observed_positions = deepcopy(records)
        self.old = self.maps()
        self.record = completed_record(color="blue")
        self.native_calls = []
        self.overlap = False
        owner = self
        class SyntheticCoverage:
            signature = "explicit_synthetic_robot_static_coverage_not_actual_MuJoCo_qualification"
            background = []
            def snapshot(self, env):
                return {"timestamp_s": env.data.time, "qpos": env.data.qpos.tolist(),
                    "qvel": env.data.qvel.tolist(), "fixture_only": True}
            def robot_tool_and_base(self, snapshot):
                return np.array([.2, 0., .26]), np.array([0., 0., .29])
            def geometry(self, snapshot, *, target_color, observed_records, now, camera_id):
                # Exercise the real neighboring-object age/provenance checker.
                observation.validated_observed_positions(owner.env, refresh=False)
                owner.assertEqual(observed_records, owner.old[2])
                owner.assertEqual(target_color, "blue")
                owner.assertEqual(camera_id, owner.per.RGB_CAMERA_ID)
                return [{"name": "explicit_synthetic_robot_box", "category": "robot",
                    "source": "robot_proprioception_FK", "center_world_m": [0., 0., 1.] if owner.overlap else [-1.5, 0., 1.],
                    "rotation_world": np.eye(3).tolist(), "half_size_m": [.1, .1, .1]}]
        self.coverage = SyntheticCoverage()

    def maps(self):
        return deepcopy((self.per._rgb_visibility_states, self.per._rgb_visibility_native_records,
                         self.env.r6_observation_records, self.env.r6_observed_positions))

    def invoke(self, *, record=None, mission=None, options=None):
        original = epoch._BASE_LOCATE
        def counted(*args, **kwargs):
            self.native_calls.append((args, kwargs))
            return original(*args, **kwargs)
        with patch.object(epoch, "ModelProjectionCoverage", return_value=self.coverage), \
                patch.object(epoch, "_BASE_LOCATE", side_effect=counted), \
                patch.object(self.per, "locate", side_effect=AssertionError("No inherited fallback")), \
                patch.object(self.per, "_rgb_publish", side_effect=AssertionError("No old zero-extra publisher")):
            result = epoch.apply_completed_placement_epoch(self.env, self.per, self.controller, self.driver,
                self.options if options is None else options, "blue", self.mission if mission is None else mission,
                self.record if record is None else record)
        for name in ("block_pos", "step", "sense"):
            getattr(self.env, name).assert_not_called()
        return result

    def assert_uncommitted(self, result):
        self.assertFalse(result["passed"])
        self.assertFalse(result["reference_committed"])
        self.assertEqual(self.maps(), self.old)
        self.assertEqual(self.env.r6_observation_records["blue"]["timestamp_s"], 10.)

    def test_actual_capture_commits_one_unique_same_frame_measurement_without_fallback(self):
        result = self.invoke()
        self.assertTrue(result["passed"], result["reason"])
        self.assertTrue(result["reference_committed"])
        self.assertEqual(self.env.render.call_count, 1)
        self.assertEqual(len(self.native_calls), 1)
        # Only the original base locate obtains one camera pose; the adapter
        # itself reads cached renderer camera arrays without another update.
        self.assertEqual(self.env.cam_pose.call_count, 1)
        row = self.env.r6_observation_records["blue"]
        self.assertEqual(row, self.env.r6_observed_positions["blue"])
        self.assertEqual(row, self.per._rgb_visibility_native_records["blue"])
        self.assertEqual(row["measurement_id"], result["measurement"]["measurement_id"])
        self.assertNotEqual(row["measurement_id"], "old_native_blue")
        self.assertEqual(row["RGB_frame_sha256"], hashlib.sha256(self.image.tobytes()).hexdigest())
        self.assertEqual(row["timestamp_s"], 12.)
        self.assertEqual(row["projection_plane_z_m"], .06)
        self.assertEqual(row["additional_render_count"], 1)
        self.assertEqual(row["original_base_locate_calls"], 1)
        self.assertEqual(row["extra_mask_evaluations"], 1)
        self.assertFalse(row["no_extra_render_sense_or_object_pose_queries"])
        self.assertFalse(row["native_fallback_used"])
        self.assertLess(row["area_px"], .8 * self.old[0]["blue"]["reference"]["area_px"])
        for kind in ("reference", "qualified"):
            measured = self.per._rgb_visibility_states["blue"][kind]
            self.assertEqual(measured["measurement_id"], row["measurement_id"])
            self.assertEqual(measured["xy_m"], row["xy_m"])
            self.assertEqual(measured["timestamp_s"], row["timestamp_s"])
            self.assertEqual(measured["additional_render_count"], 1)
            self.assertEqual(measured["measurement_producer"], "one_additional_render_original_base_locate_no_fallback")
        summary = epoch.postplacement_epoch_summary(self.per)
        self.assertEqual(summary["counts"]["extra_render_calls"], 1)
        self.assertEqual(summary["counts"]["original_base_locate_calls"], 1)
        self.assertEqual(summary["counts"]["extra_mask_evaluations"], 1)

    def test_only_completed_color_changes_and_other_original_times_are_preserved(self):
        result = self.invoke()
        self.assertTrue(result["passed"], result["reason"])
        after = self.maps()
        for old_map, new_map in zip(self.old, after):
            for color in ("red", "yellow"):
                self.assertEqual(new_map[color], old_map[color])
        self.assertEqual(self.env.r6_observation_records["red"]["timestamp_s"], 10.)

    def test_failed_modeled_projection_preserves_original_maps_and_original_time(self):
        self.overlap = True
        result = self.invoke()
        self.assert_uncommitted(result)
        self.assertEqual(self.env.render.call_count, 1)
        self.assertEqual(len(self.native_calls), 1)

    def test_missing_new_native_detection_does_not_refresh_old_measurement(self):
        self.image[:] = 255
        result = self.invoke()
        self.assert_uncommitted(result)
        self.assertEqual(self.env.render.call_count, 1)
        self.assertEqual(len(self.native_calls), 1)

    def test_only_RGB_success_receipt_is_accepted_not_truth_success(self):
        result = self.invoke(options=SimpleNamespace(no_render=True))
        self.assert_uncommitted(result)
        self.env.render.assert_not_called()
        self.assertEqual(self.native_calls, [])

    def test_visual_false_receipt_cannot_be_promoted_to_reference_epoch(self):
        record = completed_record(color="blue")
        record["attempts"][-1]["visual_verification_success"] = False
        result = self.invoke(record=record)
        self.assert_uncommitted(result)
        self.env.render.assert_not_called()

    def test_equal_mission_copy_is_not_completed_mission_authority(self):
        result = self.invoke(mission=deepcopy(self.mission))
        self.assert_uncommitted(result)
        self.env.render.assert_not_called()

    def test_held_or_active_manipulation_cannot_start_reference_acquisition(self):
        self.env.holding = True
        self.env._carry = ("blue", object())
        result = self.invoke()
        self.assert_uncommitted(result)
        self.env.render.assert_not_called()

    def test_same_completed_mission_has_at_most_one_extra_render_even_after_rejection(self):
        self.overlap = True
        first = self.invoke()
        self.assert_uncommitted(first)
        self.overlap = False
        second = self.invoke()
        self.assert_uncommitted(second)
        self.assertEqual(self.env.render.call_count, 1)
        self.assertEqual(len(self.native_calls), 1)
        summary = epoch.postplacement_epoch_summary(self.per)
        self.assertEqual(summary["counts"]["requests"], 2)
        self.assertEqual(summary["counts"]["extra_render_calls"], 1)
        self.assertEqual(summary["counts"]["original_base_locate_calls"], 1)
        self.assertEqual(summary["counts"]["commits"], 0)

    def test_new_epoch_retains_point_eight_area_gate_and_original_twenty_second_cache_gate(self):
        result = self.invoke()
        self.assertTrue(result["passed"], result["reason"])
        state = self.per._rgb_visibility_states["blue"]
        reference = state["reference"]
        context = {"phase": "open_pick", "known_ground_task_object": True, "gripper_open": True,
            "active_place": False, "registered_held_color": None, "active_target_color": "blue"}
        measurement = lambda ratio, now: visibility.native_measurement("blue", reference["xy_m"],
            reference["area_px"] * ratio, now, camera_id=reference["camera_id"],
            plane_z_m=reference["plane_z_m"], scope_id=reference["scope_id"])
        _, low = visibility.assess_candidate(state, measurement(.799, 13.), now=13., context=context,
            policy=self.per.RGB_AREA_POLICY)
        _, bound = visibility.assess_candidate(state, measurement(.8, 13.), now=13., context=context,
            policy=self.per.RGB_AREA_POLICY)
        self.assertFalse(low["accepted_new_measurement"])
        self.assertTrue(bound["accepted_new_measurement"])
        _, last = visibility.assess_candidate(state, measurement(.1, 32.), now=32., context=context,
            policy=self.per.RGB_AREA_POLICY)
        self.assertIsNotNone(last["record"])
        after = float(np.nextafter(32., np.inf))
        _, expired = visibility.assess_candidate(state, measurement(.1, after), now=after, context=context,
            policy=self.per.RGB_AREA_POLICY)
        self.assertIsNone(expired["record"])
        self.assertFalse(expired["accepted_new_measurement"])


def source_hashes():
    names = ("main_ub4_9_r6.py", "rgb_perception_r6.py", "rgb_visibility_r6.py",
             "manipulation_observation_r6.py", "postplacement_rgb_epoch_r6.py", Path(__file__).name)
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = (ROOT/args.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        raise ValueError("Use a fresh isolated-candidate output")
    before = source_hashes()
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    after = source_hashes()
    report = {"schema_version": 1, "role": "postplacement_actual_entry_pure_contract_not_robot_result",
        "passed": result.wasSuccessful() and before == after, "tests_run": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors), "physics_steps": 0,
        "robot_trials": 0, "source_sha256_before": before, "source_sha256_after": after,
        "source_unchanged_during_tests": before == after, "source_root": str(ROOT),
        "new_holdout_or_external_reproduction_claimed": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "tests_run": result.testsRun}))
    raise SystemExit(0 if report["passed"] else 1)
