"""Pure, isolated prototype tests; no real threshold calibration or core bind."""
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import unittest

import rgb_visibility_r6 as visibility


def context(**changes):
    return {"phase": "initial_ground_scene", "known_ground_task_object": True,
        "gripper_open": True, "active_place": False, "registered_held_color": None,
        "active_target_color": "red", **changes}


def measurement(color="red", *, area=246., stamp=10., xy=(-.755199751, .256175797), **changes):
    return visibility.native_measurement(color, xy, area, stamp, camera_id="fixed_camera",
        plane_z_m=.06, scope_id="synthetic_ground_task", **changes)


class VisibilityPrototypeTests(unittest.TestCase):
    def setUp(self):
        self.state = visibility.establish_ground_reference(measurement(), now=10., context=context())
        # Synthetic parameter for contract tests only, not a project choice.
        self.policy = visibility.AreaQualityPolicy(.75)

    def assess(self, candidate, *, state=None, now=12., task=None):
        return visibility.assess_candidate(state or self.state, candidate, now=now,
            context=task or context(phase="open_pick"), policy=self.policy)

    def test_threshold_is_mandatory_and_invalid_values_reject(self):
        with self.assertRaises(TypeError): visibility.AreaQualityPolicy()
        for value in (None, True, 0., -1., 1.01, float("nan")):
            with self.assertRaises(ValueError): visibility.AreaQualityPolicy(value)

    def test_partial_centroid_cannot_silently_overwrite_ground_reference(self):
        # 246px is recorded v6 entry area. 90px is a SYNTHETIC partial blob;
        # actual biased-frame area awaits the transparent passive recording.
        changed = measurement(area=90., stamp=12., xy=(-.736424067, .256175797))
        state, result = self.assess(changed)
        self.assertEqual(state, self.state)
        self.assertEqual(result["record"]["xy_m"], self.state["qualified"]["xy_m"])
        self.assertEqual(result["record"]["timestamp_s"], 10.)
        self.assertTrue(result["requires_clear_view_reobservation"])
        self.assertFalse(result["motion_authorized"])

    def test_reliable_fresh_target_motion_is_not_hidden_by_old_xy(self):
        changed = measurement(area=244., stamp=12., xy=(-.70, .27))
        state, result = self.assess(changed)
        self.assertTrue(result["accepted_new_measurement"])
        self.assertEqual(result["record"]["xy_m"], [-.70, .27])
        self.assertEqual(state["reference"]["xy_m"], self.state["reference"]["xy_m"])
        self.assertFalse(result["motion_authorized"])

    def test_area_reference_does_not_ratchet_down_with_successive_partial_views(self):
        first, accepted = self.assess(measurement(area=210., stamp=12.))
        self.assertTrue(accepted["accepted_new_measurement"])
        second, rejected = self.assess(measurement(area=170., stamp=13.), state=first, now=13.)
        self.assertFalse(rejected["accepted_new_measurement"])
        self.assertEqual(second["reference"]["area_px"], 246.)
        self.assertEqual(second["qualified"]["area_px"], 210.)

    def test_no_implicit_area_max_reference(self):
        state, result = self.assess(measurement(area=500., stamp=12.))
        self.assertTrue(result["accepted_new_measurement"])
        self.assertEqual(state["reference"]["area_px"], 246.)

    def test_closed_pick_transport_and_active_place_do_not_pollute_ground_area(self):
        contexts = (context(phase="closed_pick", gripper_open=False),
            context(phase="open_pick", gripper_open=False),
            context(phase="transport", registered_held_color="red"),
            context(phase="place", active_place=True, registered_held_color="red"),
            context(phase="place", active_place=True, registered_held_color=None))
        for task in contexts:
            with self.subTest(task=task):
                state, result = self.assess(measurement(area=1200., stamp=12.), task=task)
                self.assertEqual(state, self.state)
                self.assertFalse(result["accepted_new_measurement"])
                with self.assertRaises(ValueError):
                    visibility.establish_ground_reference(measurement(area=1200., stamp=12.), now=12., context=task)

    def test_unknown_closed_or_post_carryoff_place_identity_fails_closed(self):
        for task in (context(phase="closed_pick", active_target_color=None),
                     context(phase="place", active_place=True, active_target_color=None)):
            with self.assertRaises(ValueError): self.assess(measurement(area=1200., stamp=12.), task=task)

    def test_out_of_order_candidate_does_not_replace_newer_qualified_measurement(self):
        current, _ = self.assess(measurement(stamp=12.))
        state, result = self.assess(measurement(stamp=11., xy=(-.70, .28)), state=current, now=13.)
        self.assertFalse(result["accepted_new_measurement"])
        self.assertEqual(state["qualified"]["timestamp_s"], 12.)

    def test_known_ground_context_and_open_gripper_are_required_for_reference(self):
        for task in (context(known_ground_task_object=False), context(gripper_open=False),
                     context(phase="unknown"), context(active_place=True)):
            with self.assertRaises(ValueError):
                visibility.establish_ground_reference(measurement(), now=10., context=task)

    def test_miss_retains_original_stamp_and_expires_after_twenty_seconds(self):
        _, kept = self.assess(None, now=30.)
        self.assertEqual(kept["record"]["timestamp_s"], 10.)
        self.assertEqual(kept["record"]["original_measurement_age_s"], 20.)
        self.assertFalse(kept["record"]["is_new_measurement"])
        _, expired = self.assess(None, now=30.001)
        self.assertIsNone(expired["record"])
        self.assertEqual(self.state["qualified"]["timestamp_s"], 10.)

    def test_invalid_future_wrong_source_and_nan_fail_closed(self):
        variants = (measurement(stamp=13.), {**measurement(), "source": "sim_truth"},
                    {**measurement(), "xy_m": [float("nan"), 0.]})
        for item in variants:
            with self.assertRaises(ValueError): self.assess(item)

    def test_camera_plane_or_scope_change_requires_explicit_new_reference(self):
        for key, value in (("camera_id", "another"), ("plane_z_m", .08), ("scope_id", "another")):
            item = {**measurement(stamp=12.), key: value}
            state, result = self.assess(item)
            self.assertFalse(result["accepted_new_measurement"])
            self.assertEqual(state, self.state)

    def test_returned_mutations_do_not_change_inputs(self):
        old = deepcopy(self.state)
        state, result = self.assess(None)
        state["qualified"]["xy_m"][0] = 99.
        result["record"]["xy_m"][0] = 88.
        self.assertEqual(self.state, old)

    def test_scene_neighbor_identities_and_missing_records_are_preserved(self):
        blue = visibility.establish_ground_reference(measurement("blue", area=270.), now=10., context=context())
        states = {"red": self.state, "blue": blue}
        updated, decisions = visibility.assess_map(states, {"red": measurement(area=90., stamp=12.)},
            now=12., context=context(phase="open_pick"), policy=self.policy)
        self.assertEqual(set(updated), {"red", "blue"})
        self.assertEqual(updated, states)
        self.assertEqual(decisions["blue"]["record"]["timestamp_s"], 10.)
        with self.assertRaises(ValueError):
            visibility.assess_map(states, {"green": measurement()}, now=12., context=context(), policy=self.policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VisibilityPrototypeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump({"passed": result.wasSuccessful(), "tests_run": result.testsRun,
                "source_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                    for name in ("rgb_visibility_r6.py", Path(__file__).name)},
                "role": "isolated_unbound_area_quality_heuristic_pure_prototype",
                "production_threshold_selected": False, "actual_biased_frame_area_known": False,
                "core_bound_or_modified": False, "simulation_run": False,
                "synthetic_ratio_parameters_are_not_calibrated": True}, handle, ensure_ascii=False, indent=2)
    if not result.wasSuccessful(): raise SystemExit(1)


if __name__ == "__main__": main()
