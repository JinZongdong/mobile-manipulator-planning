"""Synthetic RGB/receipt contracts, not clear-view or robot validation."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import mujoco

import postplacement_rgb_epoch_r6 as epoch
import rgb_visibility_r6 as visibility
from perception import Perception
from rgb_perception_r6 import RGBVisibilityPerceptionMixin


ROOT = Path(__file__).resolve().parent


def context(**changes):
    return {"phase": "completed_placement_reference", "perception_mode": "rgb",
        "holding": False, "carry_registration": None, "active_pick": False,
        "active_place": False, "active_carry": False, "arm_compact": True,
        "gripper_open": True, "gripper_command": 0., "gripper_qpos_m": [0., 0.],
        "wheel_commands": [0.] * 4, "wheels_stopped": True, "navigation_blocked": False,
        "robot_snapshot": "synthetic_unchanged_robot_state",
        **{name: None for name in epoch._ABORT_FIELDS}, **changes}


def record():
    return {"trial": 1, "target_color": "blue", "success": True, "attempts": [{"attempt": 1,
        "success": True, "controller_success": True, "visual_verification_success": True,
        "final_visual_estimate_xy": [.1, .2]}]}


class FakeEnvironment:
    def __init__(self):
        self.data = SimpleNamespace(time=12.)
        self.f_px, self.cx, self.cy = 100., 50., 50.
        self.render_calls, self.camera_calls = 0, 0
        self.image = np.full((100, 100, 3), 255, dtype=np.uint8)
        self.image[43:59, 43:59] = (0, 0, 255)
        self.camera_position = np.array([0., 0., 2.])
        self.renderer = SimpleNamespace(scene=SimpleNamespace(camera=[SimpleNamespace(
            pos=self.camera_position, forward=np.array([0., 0., -1.]), up=np.array([0., 1., 0.]),
            frustum_near=1., frustum_top=np.tan(np.radians(45.) / 2.), orthographic=False) for _ in range(2)]))

    def render(self):
        self.render_calls += 1
        return self.image.copy()

    def cam_pose(self):
        self.camera_calls += 1
        return self.camera_position.copy(), np.eye(3), 45.

    def step(self, *args, **kwargs):
        raise AssertionError("Prototype may not step physics")

    def block_pos(self, *args, **kwargs):
        raise AssertionError("Prototype may not read object-world pose")

    def sense(self, *args, **kwargs):
        raise AssertionError("Prototype may not make an extra sense call")


class EpochContracts(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnvironment()
        self.token = object()
        self.completed = record()
        self.receipt = epoch.issue_completed_placement_receipt(self.completed,
            mission_token=self.token, mission_scope_id="synthetic_completed_blue_1",
            color="blue", postcondition_source="native_fixed_RGB_visual_postcondition")
        measurement = visibility.native_measurement("blue", [.8, .9], 296.5, 10.,
            camera_id="actual_fixed_renderer", plane_z_m=.06, scope_id="old_ground_epoch")
        self.previous = visibility.establish_ground_reference(measurement, now=10.,
            context={"phase": "initial_ground_scene", "known_ground_task_object": True,
                "gripper_open": True, "active_place": False, "registered_held_color": None,
                "active_target_color": None})
        self.robot = context()
        self.certificates_seen = []

    def certify(self, frame, metadata):
        self.assertFalse(frame.flags.writeable)
        self.certificates_seen.append(deepcopy(metadata))
        occluders = [ProjectionContracts.geometry("robot", [-.7, 0., 1.]),
                     ProjectionContracts.geometry("static_obstacle", [.7, 0., 1.])]
        return epoch.certify_modeled_projection_clear(frame_sha256=metadata["sha256"],
            frame_shape=metadata["shape"], timestamp_s=metadata["timestamp_s"],
            camera_id=metadata["camera_id"], renderer_camera=metadata["renderer_camera"],
            target_color=metadata["target_color"], native_roi=metadata["native_roi"],
            occluders=occluders, required_occluder_names=[item["name"] for item in occluders],
            coverage_id="synthetic_declared_coverage")

    def propose(self, **changes):
        arguments = {"receipt": self.receipt, "expected_mission_token": self.token, "color": "blue",
            "previous_state": self.previous, "robot_context_reader": lambda: deepcopy(self.robot),
            "clear_view_certifier": self.certify, "camera_id": "actual_fixed_renderer",
            "fixed_camera_declared": True, **changes}
        return epoch.propose_postplacement_epoch(self.env, **arguments)

    def assert_preserved(self, result):
        self.assertFalse(result["passed"])
        self.assertEqual(result["state"], self.previous)
        self.assertEqual(result["state"]["qualified"]["timestamp_s"], 10.)
        self.assertIsNone(result["measurement"])
        self.assertFalse(result["motion_authorized"])
        self.assertFalse(result["reference_committed"])

    def test_one_actual_extra_frame_base_locate_once_and_no_map_commit(self):
        previous = deepcopy(self.previous)
        original = epoch._BASE_LOCATE
        calls = []
        def counted(perception, rgb, color, **kwargs):
            calls.append((type(perception), rgb.copy(), color, kwargs))
            return original(perception, rgb, color, **kwargs)
        with patch.object(epoch, "_BASE_LOCATE", counted), \
                patch.object(RGBVisibilityPerceptionMixin, "locate", side_effect=AssertionError("no mixin fallback")):
            result = self.propose()
        self.assertTrue(result["passed"], result["reason"])
        self.assertEqual(self.env.render_calls, 1)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], SimpleNamespace)  # private receiver delegates the unchanged real native methods
        self.assertEqual(calls[0][3], {"plane_z": .06})
        np.testing.assert_array_equal(calls[0][1], self.env.image)
        self.assertEqual(result["extra_render_count"], 1)
        self.assertEqual(result["extra_low_level_locate_count"], 1)
        self.assertEqual(self.env.camera_calls, 1)  # only original pixel_to_plane, no extra update
        self.assertEqual(result["frame"]["native_roi"]["bbox_px"], [43, 43, 58, 58])
        self.assertEqual(result["extra_mask_evaluations"], 1)
        self.assertEqual(result["measurement"]["timestamp_s"], 12.)
        self.assertEqual(result["measurement"]["xy_m"], result["native_result"][:2])
        self.assertEqual(result["measurement"]["area_px"], result["native_result"][2])
        self.assertEqual(result["state"]["reference"]["timestamp_s"], 12.)
        self.assertEqual(result["state"]["reference"]["area_px"], result["native_result"][2])
        self.assertEqual(self.previous, previous)
        self.assertFalse(hasattr(self.env, "r6_observation_records"))
        self.assertFalse(result["reference_committed"])

    def test_failed_or_non_rgb_postcondition_cannot_issue_receipt(self):
        for key in ("success", "controller_success", "visual_verification_success"):
            broken = record(); broken["attempts"][-1][key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                epoch.issue_completed_placement_receipt(broken, mission_token=self.token,
                    mission_scope_id="scope", color="blue", postcondition_source="native_fixed_RGB_visual_postcondition")
        with self.assertRaises(ValueError):
            epoch.issue_completed_placement_receipt(record(), mission_token=self.token,
                mission_scope_id="scope", color="blue", postcondition_source="truth_postcondition")

    def test_record_truth_fields_are_never_read_or_hashed(self):
        class Forbidden:
            def __deepcopy__(self, memo): raise AssertionError("truth must not be copied")
            def __float__(self): raise AssertionError("truth must not be read")
        self.completed["final_position_xyz"] = Forbidden()
        self.completed["attempts"][-1]["target_truth_xy"] = Forbidden()
        self.assertTrue(self.propose()["passed"])

    def test_different_color_mission_or_changed_completed_record_rejects_before_render(self):
        for kind in ("color", "token", "record"):
            self.setUp()
            arguments = {}
            if kind == "color": arguments["color"] = "red"
            elif kind == "token": arguments["expected_mission_token"] = object()
            else: self.completed["attempts"][-1]["visual_verification_success"] = False
            with self.subTest(kind=kind):
                self.assert_preserved(self.propose(**arguments))
                self.assertEqual(self.env.render_calls, 0)

    def test_active_pick_carry_failed_or_unknown_robot_context_rejects_before_render(self):
        invalid = [("holding", True), ("carry_registration", "blue"), ("active_pick", True),
            ("active_place", True), ("active_carry", True), ("arm_compact", False),
            ("gripper_command", .05), ("gripper_qpos_m", [.01, .01]), ("gripper_open", False),
            ("wheel_commands", [0., 0., .1, 0.]), ("wheels_stopped", False),
            ("navigation_blocked", True), ("phase", "open_pick"), ("perception_mode", "truth")]
        invalid += [(name, "new_abort") for name in epoch._ABORT_FIELDS]
        for field, value in invalid:
            with self.subTest(field=field):
                self.robot = context(**{field: value})
                self.assert_preserved(self.propose())
                self.assertEqual(self.env.render_calls, 0)

    def test_fixed_camera_declaration_and_prior_same_color_are_required(self):
        self.assert_preserved(self.propose(fixed_camera_declared=False))
        other = deepcopy(self.previous); other["color"] = "red"
        result = self.propose(previous_state=other)
        self.assertFalse(result["passed"])
        self.assertEqual(result["state"], other)
        self.assertEqual(self.env.render_calls, 0)

    def test_missing_native_detection_keeps_old_timestamp_and_has_no_fallback(self):
        self.env.image[:] = 255
        self.assert_preserved(self.propose())
        self.assertEqual(self.env.render_calls, 1)
        self.assertEqual(len(self.certificates_seen), 0)

    def test_missing_or_inconclusive_clear_certificate_never_resets_area(self):
        for kind in ("missing", "robot", "neighbor", "integer_flag", "failed_certificate"):
            self.setUp()
            def certificate(rgb, meta):
                if kind == "missing": return None
                cert = self.certify(rgb, meta)
                if kind == "failed_certificate":
                    cert["passed"] = False
                    return cert
                cert["robot_projection_clear" if kind in ("robot", "integer_flag") else "static_obstacle_projection_clear"] = 1 if kind == "integer_flag" else False
                return cert
            with self.subTest(kind=kind): self.assert_preserved(self.propose(clear_view_certifier=certificate))

    def test_certificate_must_match_exact_frame_camera_time_and_target(self):
        bad = {"frame_sha256": "f" * 64, "renderer_camera_sha256": "e" * 64,
            "camera_id": "scene.cam_top", "timestamp_s": 11., "target_color": "red",
            "source": "object_world_truth", "evidence_id": "", "algorithm_id": ""}
        for field, value in bad.items():
            self.setUp()
            def certificate(rgb, meta): return {**self.certify(rgb, meta), field: value}
            with self.subTest(field=field): self.assert_preserved(self.propose(clear_view_certifier=certificate))

    def test_moving_camera_or_robot_time_cannot_reuse_a_clear_frame(self):
        for kind in ("camera", "robot", "time", "receipt"):
            self.setUp()
            def certificate(rgb, meta):
                cert = self.certify(rgb, meta)
                if kind == "camera": self.env.camera_position[0] += .01
                elif kind == "robot": self.robot["robot_snapshot"] = "changed"
                elif kind == "time": self.env.data.time += .002
                else: self.receipt.mission_token = object()
                return cert
            with self.subTest(kind=kind): self.assert_preserved(self.propose(clear_view_certifier=certificate))

    def test_every_receipt_has_at_most_one_acquisition_attempt_even_after_a_miss(self):
        self.env.image[:] = 255
        self.assert_preserved(self.propose())
        self.env.image[43:59, 43:59] = (0, 0, 255)
        self.assert_preserved(self.propose())
        self.assertEqual(self.env.render_calls, 1)

    def test_clear_view_epoch_does_not_lower_existing_area_gate_or_extend_age(self):
        proposal = self.propose()
        self.assertTrue(proposal["passed"])
        state = proposal["state"]
        reference = state["reference"]
        rejected = visibility.native_measurement("blue", [.2, .3], reference["area_px"] * .799,
            12.1, camera_id=reference["camera_id"], plane_z_m=.06, scope_id=reference["scope_id"])
        task = {"phase": "open_pick", "known_ground_task_object": True, "gripper_open": True,
            "active_place": False, "registered_held_color": None, "active_target_color": "red"}
        updated, decision = visibility.assess_candidate(state, rejected, now=12.1,
            context=task, policy=visibility.AreaQualityPolicy(.8))
        self.assertFalse(decision["accepted_new_measurement"])
        self.assertEqual(updated["qualified"]["timestamp_s"], 12.)
        _, decision = visibility.assess_candidate(updated, None, now=32.001,
            context=task, policy=visibility.AreaQualityPolicy(.8))
        self.assertIsNone(decision["record"])
        self.assertEqual(visibility.MAXIMUM_CACHED_AGE_S, 20.)


class ProjectionContracts(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnvironment()
        self.camera = epoch.renderer_camera_readback(self.env)
        self.arguments = {"frame_sha256": "a" * 64, "frame_shape": [100, 100, 3],
            "timestamp_s": 12., "camera_id": "actual_fixed_renderer", "renderer_camera": self.camera,
            "target_color": "blue", "native_roi": {"source": "same_original_native_color_segmentation",
                "frame_sha256": "a" * 64, "timestamp_s": 12., "target_color": "blue",
                "bbox_px": [43., 43., 58., 58.], "centroid_px": [50.5, 50.5]},
            "occluders": [self.geometry("robot", [-.7, 0., 1.]), self.geometry("static_obstacle", [.7, 0., 1.])],
            "required_occluder_names": ["robot", "static_obstacle"], "coverage_id": "synthetic_declared_coverage",
            "declared_background": [{"name": "floor", "kind": "known_floor_background", "source": "known_static_model_geometry"}]}

    @staticmethod
    def geometry(category, center):
        return {"name": category, "category": category, "center_world_m": center,
            "rotation_world": np.eye(3).tolist(), "half_size_m": [.05, .05, .05],
            "source": "robot_proprioception_FK" if category == "robot" else "known_static_model_geometry"}

    def certify(self, **changes):
        return epoch.certify_modeled_projection_clear(**{**self.arguments, **changes})

    def test_declared_OBBs_disjoint_in_actual_camera_projection_only(self):
        result = self.certify()
        self.assertTrue(result["passed"], result["reason"])
        self.assertFalse(result["full_visibility_proven"])
        self.assertEqual(result["visibility_scope"], epoch.CERTIFICATE_SCOPE)
        self.assertTrue(all(row["object_ROI_disjoint"] for row in result["projection_proof"]["projections"]))
        epoch._certificate(result, frame="a" * 64, color="blue", stamp=12., camera=self.camera,
                           camera_id="actual_fixed_renderer")

    def test_robot_or_static_overlap_rejects_even_when_behind_the_target(self):
        for index in (0, 1):
            occluders = deepcopy(self.arguments["occluders"])
            occluders[index]["center_world_m"] = [0., 0., .5]
            with self.subTest(index=index): self.assertFalse(self.certify(occluders=occluders)["passed"])

    def test_projected_rectangle_touching_native_ROI_is_not_clear(self):
        occluders = deepcopy(self.arguments["occluders"])
        first = self.certify()
        self.assertTrue(first["passed"])
        projected = first["projection_proof"]["projections"][0]["bbox_px"]
        roi = deepcopy(self.arguments["native_roi"])
        # Use an in-frame OBB and select a native ROI with its left boundary
        # exactly on the OBB's maximal projected x, not a positive gap.
        occluders[0]["center_world_m"] = [-.1, 0., 1.]
        corners = np.asarray(list(epoch.product((-1., 1.), repeat=3))) * .05 + np.array([-.1, 0., 1.])
        depth = 2. - corners[:, 2]
        right = float((50. + 100. * corners[:, 0] / depth).max())
        roi["bbox_px"] = [right, 43., 58., 58.]
        roi["centroid_px"] = [(right + 58.) / 2., 50.5]
        self.assertFalse(self.certify(occluders=occluders, native_roi=roi)["passed"])

    def test_all_vertices_need_positive_depth_not_only_OBB_center(self):
        occluders = deepcopy(self.arguments["occluders"])
        occluders[0]["center_world_m"][2] = 1.98
        self.assertFalse(self.certify(occluders=occluders)["passed"])

    def test_unknown_category_or_free_object_truth_is_never_a_projector_input(self):
        for field, value in (("category", "free_object"), ("source", "object_world_truth")):
            occluders = deepcopy(self.arguments["occluders"])
            occluders[0][field] = value
            with self.subTest(field=field): self.assertFalse(self.certify(occluders=occluders)["passed"])

    def test_missing_modeled_geometry_or_unknown_background_rejects(self):
        self.assertFalse(self.certify(occluders=self.arguments["occluders"][:1])["passed"])
        self.assertFalse(self.certify(declared_background=[{"name": "blue", "kind": "free_object",
            "source": "known_static_model_geometry"}])["passed"])

    def test_changed_camera_input_with_old_fingerprint_and_wrong_ROI_frame_reject(self):
        camera = deepcopy(self.camera); camera["position_m"][0] += .1
        self.assertFalse(self.certify(renderer_camera=camera)["passed"])
        roi = deepcopy(self.arguments["native_roi"]); roi["frame_sha256"] = "b" * 64
        self.assertFalse(self.certify(native_roi=roi)["passed"])

    def test_rotated_OBB_projection_uses_all_eight_corners(self):
        occluders = deepcopy(self.arguments["occluders"])
        angle = .7
        occluders[0]["rotation_world"] = [[np.cos(angle), -np.sin(angle), 0.],
            [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]]
        self.assertTrue(self.certify(occluders=occluders)["passed"])

    def test_one_extra_frame_adapter_accepts_pure_projector_certificate_with_native_ROI(self):
        contracts = EpochContracts(); contracts.setUp()
        def certifier(frame, metadata):
            arguments = deepcopy(self.arguments)
            arguments.update(frame_sha256=metadata["sha256"], frame_shape=metadata["shape"],
                camera_id=metadata["camera_id"], renderer_camera=metadata["renderer_camera"],
                timestamp_s=metadata["timestamp_s"], target_color=metadata["target_color"])
            arguments["native_roi"] = deepcopy(metadata["native_roi"])
            return epoch.certify_modeled_projection_clear(**arguments)
        result = contracts.propose(clear_view_certifier=certifier)
        self.assertTrue(result["passed"], result["reason"])
        self.assertEqual(contracts.env.render_calls, 1)


class HullRefinementContracts(unittest.TestCase):
    # This is the independently reconstructed CLOSED B412 red epoch geometry,
    # not an original saved-frame byte claim, task run or a new trial.
    recorded_roi = [442., 348., 460., 366.]
    recorded_chassis_vertices = [
        [459.83283586868725, 288.6860677371118],
        [465.30522352314176, 288.63368463969846],
        [502.1548356273138, 237.07163722924147],
        [509.2183301693321, 235.02567380199565],
        [539.6890991603638, 355.1644494471418],
        [548.3578146258089, 357.7265839301648],
        [581.7947174661513, 302.536006685147],
        [592.036071909012, 303.02392280924323]]

    @staticmethod
    def box(x0, y0, x1, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]] * 2, dtype=float)

    def test_closed_rotated_chassis_AABB_false_negative_has_large_unit_axis_gap(self):
        points = np.asarray(self.recorded_chassis_vertices)
        self.assertLess(points[:, 0].min(), self.recorded_roi[2])
        self.assertGreater(points[:, 1].max(), self.recorded_roi[1])
        result = epoch._projected_hull_separation(points, self.recorded_roi)
        self.assertTrue(result["passed"], result)
        axis = result["separating_axis"]
        self.assertAlmostEqual(np.linalg.norm(axis["unit_normal_axis"]), 1., places=14)
        self.assertGreater(axis["strict_separating_gap_px"], 45.)
        self.assertGreater(axis["strict_separating_gap_px"], axis["required_numerical_reserve_px"])
        self.assertTrue(result["all_eight_vertices_used_for_axis_extrema"])

    def test_crossing_without_either_polygon_vertex_inside_still_rejects(self):
        points = self.box(-20., -1., 20., 1.)
        self.assertFalse(epoch._projected_hull_separation(points, [-1., -20., 1., 20.])["passed"])

    def test_both_containment_directions_reject(self):
        for points, roi in ((self.box(-10., -10., 10., 10.), [-1., -1., 1., 1.]),
                            (self.box(-1., -1., 1., 1.), [-10., -10., 10., 10.])):
            with self.subTest(roi=roi):
                self.assertFalse(epoch._projected_hull_separation(points, roi)["passed"])

    def test_exact_edge_corner_and_plus_minus_numerical_band_reject(self):
        for gap in (0., -5e-7, 5e-7):
            with self.subTest(gap=gap):
                self.assertFalse(epoch._projected_hull_separation(self.box(1. + gap, -1., 2. + gap, 1.), [-1., -1., 1., 1.])["passed"])
        self.assertFalse(epoch._projected_hull_separation(self.box(1., 1., 2., 2.), [-1., -1., 1., 1.])["passed"])
        self.assertTrue(epoch._projected_hull_separation(self.box(1.0001, -1., 2., 1.), [-1., -1., 1., 1.])["passed"])

    def test_one_extreme_input_vertex_cannot_be_discarded_by_hull_order(self):
        points = self.box(10., 10., 11., 11.)
        points[-1] = [0., 0.]
        for shift in range(8):
            self.assertFalse(epoch._projected_hull_separation(np.roll(points, shift, axis=0), [-1., -1., 1., 1.])["passed"])

    def test_degenerate_near_collinear_nonfinite_and_outside_numeric_domain_reject(self):
        examples = [np.zeros((8, 2)), np.array([[i, 0.] for i in range(8)]),
            np.array([[i, (i % 2) * 1e-12] for i in range(8)]),
            self.box(1e8, 1e8, 1e8 + 10., 1e8 + 10.)]
        for value in (np.nan, np.inf):
            points = self.box(10., 10., 11., 11.); points[0, 0] = value; examples.append(points)
        for index, points in enumerate(examples):
            with self.subTest(index=index):
                self.assertFalse(epoch._projected_hull_separation(points, [-1., -1., 1., 1.])["passed"])

    def test_near_zero_positive_camera_depth_and_nonfinite_geom_reject(self):
        prior = ProjectionContracts(); prior.setUp()
        for center, half in (([0., 0., 2. - 1e-10], [1e-12] * 3), ([0., np.nan, 1.], [.05] * 3)):
            geom = deepcopy(prior.arguments["occluders"])
            geom[0].update(center_world_m=center, half_size_m=half)
            self.assertFalse(prior.certify(occluders=geom)["passed"])

    def test_all_declared_geometries_are_checked_even_after_first_true_overlap(self):
        prior = ProjectionContracts(); prior.setUp()
        rows = []
        for index in range(44):
            geom = prior.geometry("robot", [-.7, 0., 1.]); geom["name"] = "robot_" + str(index)
            if index == 0: geom["center_world_m"] = [0., 0., 1.]
            rows.append(geom)
        result = prior.certify(occluders=rows, required_occluder_names=[g["name"] for g in rows])
        self.assertFalse(result["passed"])
        self.assertEqual(result["validated_geometry_count"], 44)
        self.assertEqual(len(result["projection_inputs"]["occluders"]), 44)
        self.assertIn("robot_0", result["reason"])
        self.assertFalse(prior.certify(occluders=rows[:-1], required_occluder_names=[g["name"] for g in rows])["passed"])

    def test_success_on_original_AABB_fast_path_has_explicit_numerical_reserve(self):
        prior = ProjectionContracts(); prior.setUp(); result = prior.certify()
        self.assertTrue(result["passed"])
        for row in result["projection_proof"]["projections"]:
            self.assertTrue(row["AABB_fast_path_certified"])
            self.assertGreater(row["AABB_unit_axis_gap_px"], row["AABB_required_numerical_reserve_px"])

    def test_projection_failure_reason_and_actual_inputs_survive_strict_consumer(self):
        prior = EpochContracts(); prior.setUp()
        def blocked(frame, metadata):
            cert = prior.certify(frame, metadata)
            inputs = deepcopy(cert["projection_inputs"])
            inputs["occluders"][0]["center_world_m"] = [0., 0., 1.]
            return epoch.certify_modeled_projection_clear(**inputs)
        result = prior.propose(clear_view_certifier=blocked)
        prior.assert_preserved(result)
        producer = result["clear_view_producer_certificate"]
        self.assertFalse(producer["passed"])
        self.assertIn("robot", producer["reason"])
        self.assertEqual(producer["projection_inputs"]["target_color"], "blue")
        self.assertEqual(producer["projection_inputs"]["native_roi"], result["frame"]["native_roi"])

    def test_report_publishes_producer_failure_without_committing_or_reclassifying(self):
        env = FakeEnvironment(); mission = {"target_color": "blue"}; env.r6_task_context = mission
        value = {"passed": False, "reference_committed": False, "reason": "consumer_rejected",
            "clear_view_producer_certificate": {"passed": False, "reason": "one_real_geom_overlap", "projection_inputs": {"occluders": ["declared_input"]}}}
        per = SimpleNamespace()
        with patch.object(epoch, "refresh_completed_placement_ground_epoch", return_value=deepcopy(value)):
            result = epoch.apply_completed_placement_epoch(env, per, object(), object(), object(), "blue", mission, record())
        event = per._rgb_postplacement_epoch_report["events"][-1]
        self.assertEqual(event["clear_view_producer_certificate"], value["clear_view_producer_certificate"])
        self.assertFalse(event["reference_committed"])
        self.assertFalse(event["postcondition_task_success_overridden"])

    def test_original_eight_vertex_support_contains_projected_convex_combinations(self):
        rng = np.random.default_rng(9142)
        for _ in range(32):
            angle = rng.uniform(-np.pi, np.pi)
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
            corners = np.asarray(list(epoch.product((-1., 1.), repeat=3))) * [.3, .15, .2]
            camera = corners @ rotation.T + [1., .5, -2.]
            points = camera[:, :2] / -camera[:, 2, None]
            weights = rng.random((50, 8)); weights /= weights.sum(axis=1, keepdims=True)
            inside = weights @ camera
            projected = inside[:, :2] / -inside[:, 2, None]
            axis = np.array([np.cos(angle), np.sin(angle)])
            bounds, probes = points @ axis, projected @ axis
            self.assertGreaterEqual(probes.min(), bounds.min() - 1e-12)
            self.assertLessEqual(probes.max(), bounds.max() + 1e-12)

    def test_closed_robot_pose_full_44_original_OBBs_pass_without_step_or_free_pose(self):
        qpos = [-.8279506845014559, .2292475955994233, -.009919796754638123,
            -.34332621111907297, .0007456180723396874, -.00033002655099509875, -.9392158686344616,
            .00843669448771304, 103.98458819776766, .00846951885256909, 60.14677153878211,
            .00802595758686159, 106.31752601044825, .008058885895796822, 57.66257976409243,
            -.016736870276096903, -1.1097744386267963, 2.371058054134184, -1.2607457885096862,
            1.0553116039095808e-6, -1.055312076541135e-6]
        stamp = 396.4140000011647
        camera = {"source": "actual_cached_renderer_scene_camera_readback",
            "position_m": [0., .209173783659935, 2.4908673763275146],
            "world_to_camera_R": [[-1.0000000000000002, -6.123233535366112e-17, -3.394774990768523e-25],
                [6.099932780285829e-17, -.9961946981138379, .08715574249514317],
                [-5.3367499906456224e-18, .08715574249514316, .9961946981138379]],
            "fovy_deg": 44.99999902627058, "f_px": 579.4112688952607, "cx": 320., "cy": 240.}
        camera["sha256"] = epoch._digest(camera)
        frame = "7cc77a75644708e7cca86a9a128603c71efff7aedf9fe8689d01a8df72b5d427"
        roi = {"source": "same_original_native_color_segmentation", "target_color": "red",
            "frame_sha256": frame, "timestamp_s": stamp, "bbox_px": self.recorded_roi,
            "centroid_px": [450.7459259259259, 357.00666666666666]}
        neighbors = {color: {"color": color, "source": "fixed_rgb", "camera_id": "fixed_rgb_camera",
            "support_z_m": 0., "measurement_id": "closed_recorded_" + color,
            "timestamp_s": 395.08400000115836, "xy_m": xy} for color, xy in
            (("blue", [-.4417433353284256, .4634557259303599]),
             ("yellow", [.5558254921248885, .0007273300686394812]))}
        fail = AssertionError("Private FK test must never step or forward")
        with patch.object(mujoco, "mj_step", side_effect=fail), patch.object(mujoco, "mj_forward", side_effect=fail):
            model = mujoco.MjModel.from_xml_string((ROOT / "scene.xml").read_text(encoding="utf-8"))
            data = mujoco.MjData(model); coverage = epoch.ModelProjectionCoverage(model)
            free_before = data.qpos[:21].copy()
            data.qpos[coverage.qpos_indices] = qpos; data.time = stamp
            snapshot = coverage.snapshot(SimpleNamespace(model=model, data=data))
            rows = coverage.geometry(snapshot, target_color="red", observed_records=neighbors, now=stamp, camera_id="fixed_rgb_camera")
            arguments = dict(frame_sha256=frame, frame_shape=[480, 640, 3], timestamp_s=stamp,
                camera_id="fixed_rgb_camera", renderer_camera=camera, target_color="red", native_roi=roi,
                occluders=rows, required_occluder_names=[g["name"] for g in rows],
                coverage_id=coverage.signature, declared_background=coverage.background)
            result = epoch.certify_modeled_projection_clear(**arguments)
            self.assertTrue(result["passed"], result["reason"])
            self.assertEqual(result["validated_geometry_count"], 44)
            chassis = next(g for g in result["projection_proof"]["projections"] if g["name"] == "chassis_g")
            self.assertEqual(chassis["projected_OBB_vertices_px"], self.recorded_chassis_vertices)
            self.assertFalse(chassis["original_AABB_disjoint"])
            self.assertGreater(chassis["projected_hull_SAT"]["separating_axis"]["strict_separating_gap_px"], 45.)
            self.assertTrue(np.array_equal(free_before, data.qpos[:21]))
            rows = deepcopy(rows)
            next(g for g in rows if g["name"] == "chassis_g")["center_world_m"] = [-.5410686302473324, .4825612173857978, .06]
            rejected = epoch.certify_modeled_projection_clear(**{**arguments, "occluders": rows})
            self.assertFalse(rejected["passed"])
            self.assertEqual(rejected["validated_geometry_count"], 44)


class ModelCoverageContracts(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path("scene.xml")
        self.data = mujoco.MjData(self.model)
        self.env = SimpleNamespace(model=self.model, data=self.data)
        self.coverage = epoch.ModelProjectionCoverage(self.model)
        self.records = {color: {"color": color, "xy_m": [1., .8] if color == "red" else [-1., -.8],
            "timestamp_s": 0., "source": "fixed_rgb", "camera_id": "actual_fixed_renderer",
            "support_z_m": 0., "measurement_id": "synthetic_" + color} for color in visibility.COLORS}

    def geometry(self):
        return self.coverage.geometry(self.coverage.snapshot(self.env), target_color="blue",
            observed_records=self.records, now=float(self.data.time), camera_id="actual_fixed_renderer")

    def test_actual_model_complete_robot_static_and_observed_neighbor_coverage_no_step(self):
        before_qpos, before_qvel = self.data.qpos.copy(), self.data.qvel.copy()
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("no physics")):
            geometries = self.geometry()
        self.assertEqual({row["category"] for row in geometries}, {"robot", "static_obstacle", "observed_neighbor"})
        self.assertEqual({row["name"] for row in geometries if row["category"] == "observed_neighbor"},
                         {"observed_ground_red", "observed_ground_yellow"})
        self.assertFalse(any(row["name"].startswith("block_") for row in geometries))
        self.assertEqual({row["name"] for row in self.coverage.background}, {"floor", "place_area"})
        np.testing.assert_array_equal(self.data.qpos, before_qpos)
        np.testing.assert_array_equal(self.data.qvel, before_qvel)
        self.assertEqual(float(self.data.time), 0.)

    def test_free_object_qpos_and_live_geom_world_positions_are_not_consumed(self):
        reference = self.geometry()
        for color in visibility.COLORS:
            joint = self.model.body("block_" + color).jntadr[0]
            address = int(self.model.jnt_qposadr[joint])
            self.data.qpos[address:address + 7] = np.nan
        self.data.geom_xpos[:] = np.nan
        self.data.geom_xmat[:] = np.nan
        self.assertEqual(self.geometry(), reference)

    def test_missing_stale_truth_or_non_ground_neighbor_rejects(self):
        for kind in ("missing", "stale", "truth", "support", "camera"):
            original = deepcopy(self.records)
            if kind == "missing": del self.records["red"]
            elif kind == "stale": self.records["red"]["timestamp_s"] = -20.001
            elif kind == "truth": self.records["red"]["source"] = "sim_truth"
            elif kind == "support": self.records["red"]["support_z_m"] = .1
            else: self.records["red"]["camera_id"] = "other"
            with self.subTest(kind=kind), self.assertRaises(ValueError): self.geometry()
            self.records = original

    def test_robot_nonfinite_or_model_sameframe_ref_drift_rejects(self):
        for field in ("site_sameframe", "geom_sameframe", "body_sameframe", "robot_qpos0"):
            self.setUp()
            if field == "robot_qpos0": self.model.qpos0[self.coverage.qpos_indices[-1]] += .001
            else:
                array = getattr(self.model, field)
                index = len(array) - 1
                array[index] = (int(array[index]) + 1) % 4
            with self.subTest(field=field), self.assertRaises(ValueError): self.coverage.snapshot(self.env)
        self.setUp()
        self.data.qpos[self.coverage.qpos_indices[-1]] = np.nan
        with self.assertRaises(ValueError): self.coverage.snapshot(self.env)

    def test_unknown_free_obstacle_and_unsupported_shape_reject_before_FK(self):
        xml = (ROOT / "scene.xml").read_text(encoding="utf-8")
        extra = '<body name="unobserved_free"><freejoint/><geom name="unobserved_g" type="sphere" size=".03"/></body>'
        unknown = mujoco.MjModel.from_xml_string(xml.replace("</worldbody>", extra + "</worldbody>"))
        with self.assertRaises(ValueError): epoch.ModelProjectionCoverage(unknown)
        self.model.geom_type[self.model.geom("obs1").id] = int(mujoco.mjtGeom.mjGEOM_MESH)
        with self.assertRaises(ValueError): epoch.ModelProjectionCoverage(self.model)


def closed_frame_audit(directory):
    """One recorded frame + robot-index extraction; no live control or physics."""
    directory = Path(directory).resolve(strict=True)
    def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
    def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    paths = [directory / name for name in ("native_rgb_trace.json", "native_rgb_buffers_index.json",
        "native_rgb_buffers.npz", "task_report.json", "frame_states/capture_trace.json",
        "frame_states/capture_arrays.npz", "frame_states/capture_manifest.json")]
    before = {str(path): digest(path) for path in paths}
    index = read(directory / "native_rgb_buffers_index.json")
    manifest = read(directory / "frame_states/capture_manifest.json")
    if index["npz_sha256"] != digest(directory / "native_rgb_buffers.npz") or \
            manifest["npz_sha256"] != digest(directory / "frame_states/capture_arrays.npz"):
        raise ValueError("Closed diagnostic numeric/RGB archive changed")
    def decode(value, arrays):
        if isinstance(value, list): return [decode(item, arrays) for item in value]
        if isinstance(value, dict):
            if "__npz__" in value:
                result = arrays[value["__npz__"]]
                if (hashlib.sha256(result.tobytes()).hexdigest() != value["sha256"]
                        or list(result.shape) != value["shape"] or result.dtype.str != value["dtype"]):
                    raise ValueError("Closed diagnostic state array identity changed")
                return result.copy()
            if "__tuple__" in value: return tuple(decode(item, arrays) for item in value["__tuple__"])
            return {key: decode(item, arrays) for key, item in value.items()}
        return value
    with np.load(directory / "frame_states/capture_arrays.npz", allow_pickle=False) as arrays:
        captured = decode(read(directory / "frame_states/capture_trace.json"), arrays)
    packet = next(row for row in captured["frames"] if row["render_id"] == 140)
    state = packet["state"]
    with np.load(directory / "native_rgb_buffers.npz", allow_pickle=False) as arrays:
        rgb = arrays["rgb_140"].copy()
    if hashlib.sha256(rgb.tobytes()).hexdigest() != packet["RGB_sha256"]:
        raise ValueError("Closed RGB frame did not bind to its recorded render state")
    raw = read(directory / "task_report.json")
    model = mujoco.MjModel.from_xml_path("scene.xml")
    coverage, data = epoch.ModelProjectionCoverage(model), mujoco.MjData(model)
    # Only robot indices from the diagnostic archive enter the producer.
    # No captured block/free-object qpos or geom_xpos enters this env/data.
    data.qpos[coverage.qpos_indices] = state["full_sim_qpos"][coverage.qpos_indices]
    data.qvel[coverage.qvel_indices] = state["full_sim_qvel"][coverage.qvel_indices]
    data.ctrl[:] = state["ctrl"]  # all model actuators belong to the robot
    data.time = state["render_time_s"]
    env = FakeEnvironment(); env.model, env.data, env.image = model, data, rgb
    camera = state["camera"]
    env.renderer.scene.camera = [SimpleNamespace(**eye) for eye in camera["actual_eye_records"]]
    env.f_px, env.cx, env.cy = (camera["native_intrinsics"][key] for key in ("f_px", "cx", "cy"))
    def original_camera():
        actual = epoch.renderer_camera_readback(env)
        return np.asarray(actual["position_m"]), np.asarray(actual["world_to_camera_R"]), actual["fovy_deg"]
    env.cam_pose = original_camera
    env._step_count, env._carry, env.holding, env.r6_active_manipulation_color = 0, None, False, None
    env.ctrl_grip = int(model.actuator("a_grip").id)
    env.ctrl_wheels = [int(model.actuator("a_" + wheel).id) for wheel in ("fl", "fr", "rl", "rr")]
    env.gripper_qpos_idx = [int(model.jnt_qposadr[model.joint("gripper_" + side).id]) for side in ("l", "r")]
    env.r6_task_context = {"target_color": "blue"}
    records = raw["ub4_r6_rgb_visibility"]["last_accepted_native_records"]
    env.r6_observation_records, env.r6_observed_positions = deepcopy(records), deepcopy(records)
    from main_v2 import V2Perception
    per = V2Perception(env)
    per.RGB_CAMERA_ID = "fixed_rgb_camera"
    per.RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS = {"known_fixed_camera": True}
    per._rgb_visibility_states = deepcopy(raw["ub4_r6_rgb_visibility"]["reference_states"])
    per._rgb_visibility_native_records = deepcopy(records)
    ctrl = SimpleNamespace(env=env, _r2_abort_reason=lambda: None, _r6_operation=None)
    driver = SimpleNamespace(env=env)
    record_blue = next(row for row in raw["trials"] if row["target_color"] == "blue")
    original_map = deepcopy(env.r6_observation_records)
    with patch.object(mujoco, "mj_step", side_effect=AssertionError("no physics")):
        result = epoch.refresh_completed_placement_ground_epoch(env, per, ctrl, driver,
            record=record_blue, mission_token=env.r6_task_context, mission_scope_id="closed_native_trial_blue",
            options=SimpleNamespace(no_render=False), commit=True, coverage=coverage)
    after = {str(path): digest(path) for path in paths}
    checks = {"closed_frame_and_sources_unchanged": before == after,
        "actual_modeled_projection_and_epoch_passed": result.get("passed") is True,
        "own_color_reference_committed": result.get("reference_committed") is True,
        "native_postplacement_area_232_preserved": (result.get("measurement") or {}).get("area_px") == 232.,
        "neighbors_unchanged": all(env.r6_observation_records[color] == original_map[color] for color in ("red", "yellow")),
        "one_stored_frame_acquisition_no_physics": env.render_calls == 1 and float(data.time) == state["render_time_s"],
        "old_two_of_three_result_preserved": raw["summary"]["successes"] == 2,
        "no_captured_free_object_pose_passed_to_producer": True}
    return {"role": "closed_frame_replay_model_FK_and_original_RGB_projection_only_not_new_task_run",
        "passed": all(checks.values()), "checks": checks, "input_sha256_before": before, "input_sha256_after": after,
        "reason": result.get("reason"), "native_measurement": result.get("measurement"),
        "clear_view_certificate": result.get("clear_view_certificate"),
        "robot_context": result.get("robot_only_snapshot"), "new_robot_simulation_runs": 0,
        "physics_steps": 0, "new_real_camera_renders": 0,
        "original_captured_object_truth_used_for_projection_or_localization": False,
        "fresh_robot_runtime_integration_validated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--closed-capture", type=Path)
    args = parser.parse_args()
    names = ("postplacement_rgb_epoch_r6.py", Path(__file__).name, "perception.py",
             "rgb_visibility_r6.py", "rgb_perception_r6.py", "config.py", "scene.xml", "main_v2.py",
             "output/research/ub4_r5/paired_holdout/protocol.json")
    before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    from validation_ub4_r6 import source_snapshot
    full_before = source_snapshot()
    frozen = json.loads((ROOT / "output/research/ub4_r5/paired_holdout/protocol.json").read_text(encoding="utf-8"))["source_sha256"]
    original_before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in frozen}
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(group)
        for group in (EpochContracts, ProjectionContracts, HullRefinementContracts, ModelCoverageContracts))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    full_after = source_snapshot()
    original_after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in frozen}
    offline = closed_frame_audit(args.closed_capture) if args.closed_capture else None
    report = {"role": "postplacement_RGB_epoch_contracts_and_optional_closed_frame_FK_not_new_task_evidence",
        "passed": result.wasSuccessful() and before == after and full_before == full_after
            and original_before == original_after == frozen, "tests": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "source_before": before, "source_after": after, "source_unchanged": before == after,
        "full_source_before": full_before, "full_source_after": full_after,
        "full_source_unchanged": full_before == full_after,
        "original339_unchanged": original_before == original_after == frozen,
        "actual_robot_simulator_instances": 0, "private_MjData_kinematics_only": True, "physics_steps": 0,
        "validator_installs_runtime_hooks": False,
        "actual_same_native_ROI_and_model_coverage_adapter_implemented": True,
        "synthetic_extra_render_is_counted_not_claimed_zero": True,
        "area_fraction_threshold_changed": False, "cached_age_limit_changed": False,
        "object_world_pose_queried": False, "actual_task_recovery_or_safety_pass_claimed": False,
        "closed_frame_replay": offline}
    report["passed"] = report["passed"] and (offline is None or offline["passed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    if not report["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
