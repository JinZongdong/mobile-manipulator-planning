"""Fake-native data-flow tests for the UNBOUND RGB mixin; no robot imports."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import unittest

from rgb_visibility_r6 import AreaQualityPolicy
from rgb_perception_r6 import (RGBVisibilityPerceptionMixin, REQUIRED_INITIAL_ASSUMPTIONS,
                               preserve_same_native_measurement_metadata)


class FakeNativePerception:
    def __init__(self, env):
        self.env, self.calls, self.native_result, self.original_exception = env, [], (1., 2., 246.), None

    def locate(self, rgb, color, *args, **kwargs):
        self.calls.append((rgb, color, args, kwargs))
        if self.original_exception is not None:
            raise self.original_exception
        return self.native_result


class Candidate(RGBVisibilityPerceptionMixin, FakeNativePerception):
    RGB_AREA_POLICY = AreaQualityPolicy(.75)  # Synthetic test setting, NOT selected for production.
    RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS = {name: True for name in REQUIRED_INITIAL_ASSUMPTIONS}


def environment():
    controller = SimpleNamespace(_r6_operation=None, _r6_target_color=None,
        _r4_reveal_depth=0, _r4_pick_context=None)
    env = SimpleNamespace(data=SimpleNamespace(time=10., ctrl=[0.] * 5, qpos=[0., 0.]),
        ctrl_grip=4, ctrl_wheels=[0, 1, 2, 3], gripper_qpos_idx=[0, 1],
        _carry=None, holding=False, r6_active_manipulation_color=None,
        execution_safety_controller=controller, r6_observation_records={}, r6_observed_positions={})
    env.render = env.step = env.block_pos = lambda *a, **k: (_ for _ in ()).throw(AssertionError("extra render/physics/truth query"))
    return env


class RGBMixinTests(unittest.TestCase):
    def setUp(self):
        self.env = environment()
        self.per = Candidate(self.env)
        self.rgb = object()

    def calibrated_red(self):
        original = (-.755199751, .256175797, 246.)
        self.per.native_result = original
        self.assertIs(self.per.locate(self.rgb, "red"), original)
        self.per.end_calibration()
        return original

    def test_original_called_once_with_same_arguments_and_return_identity(self):
        original = self.per.native_result
        result = self.per.locate(self.rgb, "red", .06)
        self.assertIs(result, original)
        self.assertEqual(len(self.per.calls), 1)
        self.assertIs(self.per.calls[0][0], self.rgb)
        self.assertEqual(self.per.calls[0][2], (.06,))
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["xy_m"], list(original[:2]))
        self.assertEqual(row["timestamp_s"], 10.)
        self.assertEqual(row["area_px"], 246.)
        self.assertEqual(row["measurement_id"], "native_locate_1")

    def test_original_exception_object_propagates_unchanged(self):
        original = LookupError("native exception")
        self.per.original_exception = original
        with self.assertRaises(LookupError) as caught: self.per.locate(self.rgb, "red")
        self.assertIs(caught.exception, original)
        self.assertEqual(len(self.per.calls), 1)

    def test_subclass_policy_is_required_and_bootstrap_assumptions_are_explicit(self):
        class NoPolicy(RGBVisibilityPerceptionMixin, FakeNativePerception): pass
        with self.assertRaises(ValueError): NoPolicy(environment())
        class NoAssumptions(RGBVisibilityPerceptionMixin, FakeNativePerception):
            RGB_AREA_POLICY = AreaQualityPolicy(.75)
        per = NoAssumptions(environment())
        self.assertIsNone(per.locate(self.rgb, "red"))
        self.assertEqual(per.rgb_visibility_summary()["counts"]["ground_reference_uncalibrated_deferred"], 1)

    def test_end_calibration_does_not_silently_initialize_missing_objects(self):
        self.calibrated_red()
        self.per.native_result = (3., 4., 270.)
        self.assertIsNone(self.per.locate(self.rgb, "blue"))
        self.assertNotIn("blue", self.env.r6_observation_records)

    def test_nonzero_base_commands_prevent_initial_reference(self):
        self.env.data.ctrl[0] = .1
        self.assertIsNone(self.per.locate(self.rgb, "red"))
        self.assertFalse(self.per.rgb_visibility_summary()["reference_states"])

    def test_low_area_returns_none_not_old_tuple_and_preserves_timestamp(self):
        original = self.calibrated_red()
        self.env.data.time = 12.
        self.per.native_result = (-.736424067, .256175797, 90.)  # synthetic uncalibrated partial area
        self.assertIsNone(self.per.locate(self.rgb, "red"))
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["xy_m"], list(original[:2]))
        self.assertEqual(row["timestamp_s"], 10.)
        self.assertFalse(row["is_new_measurement"])
        self.assertEqual(self.per.rgb_visibility_summary()["last_accepted_native_records"]["red"]["area_px"], 246.)

    def test_current_good_native_xy_time_reaches_both_caller_and_geometry_map(self):
        self.calibrated_red()
        self.env.data.time = 13.
        changed = (-.70, .28, 242.)
        self.per.native_result = changed
        self.assertIs(self.per.locate(self.rgb, "red"), changed)
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["xy_m"], list(changed[:2]))
        self.assertEqual(row["timestamp_s"], 13.)
        self.assertEqual(row["area_px"], changed[2])
        self.assertTrue(row["is_new_measurement"])

    def test_held_closed_pick_and_post_carryoff_place_do_not_update_floor_records(self):
        self.calibrated_red()
        before = deepcopy(self.env.r6_observation_records)
        reference = deepcopy(self.per.rgb_visibility_summary()["reference_states"])
        self.env.data.time = 15.
        huge = (9., 9., 1200.)
        self.per.native_result = huge
        ctrl = self.env.execution_safety_controller
        for mode in ("closed", "held", "place_after_carryoff"):
            with self.subTest(mode=mode):
                self.env._carry = ("red",) if mode == "held" else None
                ctrl._r6_target_color = "red"
                ctrl._r6_operation = "place" if mode == "place_after_carryoff" else "pick"
                self.env.data.ctrl[4] = .05 if mode == "closed" else 0.
                self.env.r6_active_manipulation_color = "red" if mode == "place_after_carryoff" else None
                self.assertIsNone(self.per.locate(self.rgb, "red"))
                self.assertEqual(self.env.r6_observation_records["red"]["xy_m"], before["red"]["xy_m"])
                self.assertEqual(self.env.r6_observation_records["red"]["timestamp_s"], before["red"]["timestamp_s"])
                self.assertFalse(self.env.r6_observation_records["red"]["is_new_measurement"])
                self.assertEqual(self.per.rgb_visibility_summary()["reference_states"], reference)

    def test_non_ground_projection_returns_original_without_polluting_floor_reference(self):
        self.calibrated_red()
        before = deepcopy(self.env.r6_observation_records)
        native = (7., 8., 800.)
        self.per.native_result = native
        self.assertIs(self.per.locate(self.rgb, "red", plane_z=.064), native)
        self.assertEqual(self.env.r6_observation_records, before)

    def test_missing_native_detection_preserves_cached_identity_without_timestamp_renewal(self):
        self.calibrated_red()
        self.env.data.time = 20.
        self.per.native_result = None
        self.assertIsNone(self.per.locate(self.rgb, "red"))
        row = self.env.r6_observation_records["red"]
        self.assertEqual(row["timestamp_s"], 10.)
        self.assertEqual(row["measurement_id"], "native_locate_1")
        self.assertFalse(row["is_new_measurement"])

    def test_every_neighbor_identity_and_original_timestamp_is_preserved(self):
        self.per.locate(self.rgb, "blue")
        self.per.locate(self.rgb, "yellow")
        neighbors = deepcopy(self.env.r6_observation_records)
        self.calibrated_red()
        self.env.data.time = 12.
        self.per.native_result = (0., 0., 60.)
        self.per.locate(self.rgb, "red")
        for color in ("blue", "yellow"):
            self.assertEqual(self.env.r6_observation_records[color], neighbors[color])

    def test_late_clear_view_ground_reference_needs_explicit_matching_R4_session(self):
        self.per.end_calibration()
        self.assertIsNone(self.per.locate(self.rgb, "red"))
        ctrl = self.env.execution_safety_controller
        ctrl._r6_operation, ctrl._r6_target_color = "pick", "red"
        ctrl._r4_pick_context = {"session_id": 2, "color": "red"}
        ctrl._r4_reveal_depth = 1
        with self.assertRaises(ValueError):
            with self.per.clear_view_ground_reference("red", session_id=3): pass
        with self.per.clear_view_ground_reference("red", session_id=2):
            self.assertIs(self.per.locate(self.rgb, "red"), self.per.native_result)
        self.assertEqual(self.env.r6_observation_records["red"]["measurement_context"], "clear_view_ground_target")
        self.assertIsNone(self.per._rgb_clear_reference_scope)

    def test_clear_view_scope_cleanup_survives_native_exception(self):
        ctrl = self.env.execution_safety_controller
        ctrl._r6_operation, ctrl._r6_target_color = "pick", "red"
        ctrl._r4_pick_context, ctrl._r4_reveal_depth = {"session_id": 2, "color": "red"}, 1
        self.per.original_exception = LookupError("native")
        with self.assertRaises(LookupError):
            with self.per.clear_view_ground_reference("red", session_id=2): self.per.locate(self.rgb, "red")
        self.assertIsNone(self.per._rgb_clear_reference_scope)

    def test_clear_view_scope_rejects_changed_active_color_or_mutated_pick_color(self):
        self.per.end_calibration()
        ctrl = self.env.execution_safety_controller
        ctrl._r6_operation, ctrl._r6_target_color = "pick", "red"
        ctrl._r4_pick_context, ctrl._r4_reveal_depth = {"session_id": 2, "color": "red"}, 1
        for field in ("active_target", "pick_color"):
            with self.subTest(field=field):
                ctrl._r6_target_color, ctrl._r4_pick_context["color"] = "red", "red"
                with self.per.clear_view_ground_reference("red", session_id=2):
                    if field == "active_target": ctrl._r6_target_color = "blue"
                    else: ctrl._r4_pick_context["color"] = "blue"
                    self.assertIsNone(self.per.locate(self.rgb, "red"))
                self.assertNotIn("red", self.env.r6_observation_records)
        ctrl._r6_target_color, ctrl._r4_pick_context["color"] = "blue", "red"
        with self.assertRaises(ValueError):
            with self.per.clear_view_ground_reference("red", session_id=2): pass

    def test_unknown_claimed_unregistered_holding_state_cannot_publish_ground_pose(self):
        self.calibrated_red()
        before = deepcopy(self.env.r6_observation_records["red"])
        self.env.data.time, self.env.holding = 12., True
        self.per.native_result = (8., 9., 1200.)
        self.assertIsNone(self.per.locate(self.rgb, "red"))
        self.assertEqual(self.env.r6_observation_records["red"]["xy_m"], before["xy_m"])
        self.assertEqual(self.env.r6_observation_records["red"]["timestamp_s"], before["timestamp_s"])
        # The legitimate carry_off -> open phase has an identified active place.
        ctrl = self.env.execution_safety_controller
        ctrl._r6_operation, ctrl._r6_target_color = "place", "red"
        self.env.r6_active_manipulation_color = "red"
        self.assertIsNone(self.per.locate(self.rgb, "red"))
        self.assertIs(self.per.locate(self.rgb, "red", plane_z=.064), self.per.native_result)

    def test_same_identity_metadata_helper_restores_only_extras_for_one_measurement(self):
        self.calibrated_red()
        native = self.per.rgb_visibility_summary()["last_accepted_native_records"]
        original = native["red"]
        # Emulates existing core record_observations, WITHOUT changing/importing it.
        rebuilt = {"red": {key: deepcopy(original[key]) for key in
            ("xy_m", "timestamp_s", "source", "support_z_m", "is_new_measurement")},
            "blue": {"xy_m": [3., 4.], "timestamp_s": 5., "source": "fixed_rgb", "is_new_measurement": False}}
        restored = preserve_same_native_measurement_metadata(rebuilt, native)
        self.assertEqual(restored["red"]["area_px"], 246.)
        self.assertEqual(restored["blue"], rebuilt["blue"])
        for key, value in (("xy_m", [8., 8.]), ("timestamp_s", 11.), ("source", "sim_truth"), ("is_new_measurement", False)):
            changed = deepcopy(rebuilt); changed["red"][key] = value
            self.assertNotIn("area_px", preserve_same_native_measurement_metadata(changed, native)["red"])
        self.assertNotIn("area_px", rebuilt["red"])

    def test_module_and_fake_native_do_not_bind_or_query_robot_core(self):
        self.calibrated_red()
        result = self.per.rgb_visibility_summary()
        self.assertFalse(result["core_binding_installed_by_module"])
        self.assertFalse(result["motion_authorization_granted"])
        self.assertEqual((result["extra_render_calls"], result["extra_sense_calls"], result["extra_object_pose_queries"]), (0, 0, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RGBMixinTests))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump({"passed": result.wasSuccessful(), "tests_run": result.testsRun,
                "source_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                    for name in ("rgb_visibility_r6.py", "rgb_perception_r6.py", Path(__file__).name)},
                "role": "unbound_native_RGB_mixin_fake_dataflow_only", "core_modified_or_bound": False,
                "production_policy_selected": False, "actual_bias_frame_area_used": False,
                "extra_render_sense_or_simulation": False}, handle, indent=2, ensure_ascii=False)
    if not result.wasSuccessful(): raise SystemExit(1)


if __name__ == "__main__": main()
