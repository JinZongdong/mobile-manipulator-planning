"""Pure reference/scope and private-FK path tests; no Env or physics."""
from __future__ import annotations
import argparse
import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

import main_ub4_9_r6 as entry
import release_center_r6 as center
from manipulation_geometry_r6 import ManipulatorGeometry, snapshot_proprioception, evaluate_manipulation
from manipulation_guard_r6 import validated_place_request, resolved_placement_target

ROOT = Path(__file__).resolve().parent


def payload():
    from release_pose_r6 import _rotation
    return {"color": "red", "source": "simulation_current_relative_pose_telemetry",
        "offset_tool_m": [-.00038023440601541917, -.012417475286384752, -.017601676800989452],
        "rotation_tool": _rotation([-.7216004738141394, .014247845687488356, -.014858666945766355, -.69200359471687], "synthetic relative rotation").tolist(),
        "uncertainty_m": .002, "measurement_timestamp_s": 0., "carry_generation": 1}


class Harness:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path("scene.xml")
        self.data = mujoco.MjData(self.model)
        chassis = int(self.model.body_jntadr[self.model.body("chassis").id])
        address = int(self.model.jnt_qposadr[chassis])
        self.data.qpos[address:address + 7] = [-.9, -.8, -.01, 1., 0., 0., 0.]
        for index, angle in enumerate(np.radians([0., -80.5, 126.9, -46.4])):
            self.data.qpos[int(self.model.jnt_qposadr[self.model.joint("j" + str(index)).id])] = angle
        grip_indices = [int(self.model.jnt_qposadr[self.model.joint("gripper_" + side).id]) for side in ("l", "r")]
        self.data.qpos[grip_indices] = .013
        self.geometry = ManipulatorGeometry(self.model)
        self.env = SimpleNamespace(model=self.model, data=self.data, gripper_qpos_idx=grip_indices,
            ctrl_grip=int(self.model.actuator("a_grip").id), _carry=("red",), holding=True,
            r6_task_context={"target_color": "red"}, r6_active_manipulation_color="red")
        self.data.ctrl[self.env.ctrl_grip] = .05
        self.env.chassis_pose = lambda: (self.data.qpos[address:address + 3].copy(), 0.)
        self.proprio = snapshot_proprioception(self.env)
        self.env.arm_base_world = lambda: np.asarray(self.geometry.tool_pose(proprioception=self.proprio)["arm_base_position_m"])
        self.env.arm_base_rotation = lambda: np.asarray(self.geometry.tool_pose(proprioception=self.proprio)["arm_base_rotation_world"])
        self.actual_tool = np.asarray(self.geometry.tool_pose(proprioception=self.proprio)["position_m"])
        self.env.tool_pos = lambda: self.actual_tool.copy()
        self.env.qpos_arm = lambda: np.asarray(self.proprio["arm_qpos"]).copy()
        self.env.r6_driver = SimpleNamespace()
        self.obstacles = {"blue": [1.1, .9], "yellow": [1.1, -.9]}
        self.payload = payload()
        self.ctrl = object.__new__(entry.R6Controller)
        self.ctrl.env = self.env
        self.ctrl._r6_geometry = lambda: self.geometry
        self.ctrl._r6_geometry_arguments = lambda: {"proprioception": self.proprio,
            "observed_obstacles": deepcopy(self.obstacles), "allowed_target": "red", "held_payload": self.payload,
            "clearance_m": .012, "floor_clearance_m": .002}
        self.ctrl._r2_abort_reason = lambda: None
        self.ctrl._r6_operation, self.ctrl._r6_target_color = "place", "red"
        self.ctrl._r6_place_request_mission_context = self.env.r6_task_context
        self.target = [-.5, -.8]
        self.request = self.ctrl._r6_resolve_release_request(self.target, "red")
        self.ctrl._r6_place_request = self.request

    def released(self):
        self.env._carry, self.env.holding = None, False
        self.data.ctrl[self.env.ctrl_grip] = 0.
        self.data.qpos[self.env.gripper_qpos_idx] = 0.
        self.env.r6_release_forecast = {"color": "red", "source": "registered_release_forecast",
            "held_pose_source": "simulation_current_relative_pose_telemetry", "carry_generation": 1,
            "timestamp_s": float(self.data.time), "is_prediction": True}
        self.actual_tool = np.r_[np.asarray(self.request["resolved_tool_xy_m"]) + [.0004, -.0003], self.request["resolved_z_m"]]


class PureReferenceContracts(unittest.TestCase):
    def test_actual_controller_has_no_duplicate_method_definitions(self):
        module = ast.parse((ROOT / "main_ub4_9_r6.py").read_text(encoding="utf-8-sig"))
        controller = next(node for node in module.body
            if isinstance(node, ast.ClassDef) and node.name == "R6Controller")
        names = [node.name for node in controller.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        self.assertEqual(len(names), len(set(names)), "A later method must not silently replace the original guard chain")
        self.assertEqual(names.count("move_tool"), 1)

    def test_same_object_goal_and_6D_offset_are_not_tool_goal_aliases(self):
        value = center.compute_release_center_goal(payload(), object_target_xy_m=[-.55, .49],
            tool_rotation_world=np.eye(3), expected_color="red")
        self.assertTrue(value["passed"])
        np.testing.assert_allclose(np.asarray(value["resolved_tool_xy_m"]) + np.asarray(payload()["offset_tool_m"])[:2], [-.55, .49], atol=1e-15)
        self.assertGreater(value["tool_z_m"], .052)
        self.assertEqual(value["release_geometry"]["payload_model_padding_m"], .002)
        self.assertFalse(value["release_authorization_granted"])

    def test_zero_horizontal_offset_preserves_XY(self):
        data = payload(); data["offset_tool_m"] = [0., 0., -.014]
        value = center.compute_release_center_goal(data, object_target_xy_m=[.1, .2], tool_rotation_world=np.eye(3))
        self.assertTrue(value["passed"])
        self.assertEqual(value["resolved_tool_xy_m"], [.1, .2])

    def test_tilted_tool_and_payload_use_world_transformed_offset_and_height(self):
        angle = .3
        rotation = np.array([[math.cos(angle), 0., math.sin(angle)], [0., 1., 0.], [-math.sin(angle), 0., math.cos(angle)]])
        data = payload()
        value = center.compute_release_center_goal(data, object_target_xy_m=[.1, .2], tool_rotation_world=rotation)
        expected = np.array([.1, .2]) - (rotation @ np.asarray(data["offset_tool_m"]))[:2]
        self.assertTrue(value["passed"])
        np.testing.assert_allclose(value["resolved_tool_xy_m"], expected, atol=1e-15)
        verified = center.verify_release_center_goal(data, object_target_xy_m=[.1, .2],
            tool_position_m=value["tool_target_xyz_m"], tool_rotation_world=rotation)
        self.assertTrue(verified["passed"])

    def test_invalid_pose_goal_or_provisional_source_is_not_a_reference(self):
        for source in ("initial_grasp_relative_pose", "simulation_unregistered_probe_relative_telemetry"):
            data = payload(); data["source"] = source
            self.assertFalse(center.compute_release_center_goal(data, object_target_xy_m=[.1, .2], tool_rotation_world=np.eye(3))["passed"])
        for goal in ([float("nan"), .2], [True, .2]):
            self.assertFalse(center.compute_release_center_goal(payload(), object_target_xy_m=goal, tool_rotation_world=np.eye(3))["passed"])

    def test_actual_FK_center_error_is_checked_not_self_reported(self):
        value = center.compute_release_center_goal(payload(), object_target_xy_m=[.1, .2], tool_rotation_world=np.eye(3))
        point = np.asarray(value["tool_target_xyz_m"]); point[0] += .002
        self.assertFalse(center.verify_release_center_goal(payload(), object_target_xy_m=[.1, .2],
            tool_position_m=point, tool_rotation_world=np.eye(3))["passed"])


class IntegratedContracts(unittest.TestCase):
    def setUp(self): self.h = Harness()

    def test_private_FK_solver_preserves_target_and_bounded_height_all_original_margins(self):
        h = self.h
        request = validated_place_request(h.ctrl, place_xy=h.target)
        self.assertIs(request, h.request)
        self.assertLessEqual(request["height_resolution_iterations"], 6)
        self.assertLessEqual(request["release_center_geometry"]["object_center_reference_error_m"], 1e-6)
        self.assertEqual(request["place_xy_m"], h.target)
        self.assertNotEqual(request["resolved_tool_xy_m"], h.target)
        self.assertGreaterEqual(request["goal_FK_payload_bottom_z_m"], .024)

    def test_full_descent_opening_and_withdrawal_private_geometry_uses_two_distinct_goals(self):
        h = self.h; before = h.data.qpos.copy()
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("no physics")):
            assessment = evaluate_manipulation(h.env, base_xy=h.env.chassis_pose()[0][:2], base_yaw=0.,
                target_xy=h.request["resolved_tool_xy_m"], placed_object_xy=h.target, stage="place",
                obstacles=h.obstacles, target_color="red", low_tool_z=h.request["resolved_z_m"],
                geometry=h.geometry, gripper_qpos=h.data.qpos[h.env.gripper_qpos_idx], held_payload=h.payload)
        self.assertTrue(assessment["passed"], str(assessment.get("rejection", assessment.get("detail"))))
        self.assertEqual(assessment["tool_target_xy_m"], h.request["resolved_tool_xy_m"])
        self.assertEqual(assessment["placed_object_xy_m"], h.target)
        self.assertEqual(len(assessment["stages"]), 3)
        self.assertTrue(all(stage["continuous_free_space_certified"] for stage in assessment["stages"]))
        self.assertTrue(all(stage["max_samples"] == 1025 for stage in assessment["stages"]))
        np.testing.assert_array_equal(h.data.qpos, before)

    def test_runtime_descent_certificate_calls_IK_on_compensated_column(self):
        h = self.h; seen = []
        native_ik = h.ctrl.ik
        h.ctrl.ik = lambda target: (seen.append(list(target)), native_ik(target))[1]
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("no physics")):
            value = h.ctrl._r6_placement_certificate(h.target)
        self.assertTrue(value["passed"], str(value))
        self.assertTrue(seen)
        self.assertTrue(all(np.array_equal(row[:2], h.request["resolved_tool_xy_m"]) for row in seen))

    def test_withdrawal_forecast_uses_object_goal_and_rejects_object_under_open_pad(self):
        h = self.h
        seen = []
        native = h.geometry.check_path
        def checked(*args, **kwargs):
            seen.append(deepcopy(kwargs)); return native(*args, **kwargs)
        h.geometry.check_path = checked
        original = evaluate_manipulation(h.env, base_xy=[-.9, -.8], base_yaw=0.,
            target_xy=h.request["resolved_tool_xy_m"], placed_object_xy=h.target, stage="place",
            obstacles=h.obstacles, target_color="red", low_tool_z=h.request["resolved_z_m"],
            geometry=h.geometry, gripper_qpos=h.data.qpos[h.env.gripper_qpos_idx], held_payload=h.payload)
        self.assertTrue(original["passed"])
        self.assertIsNone(seen[-1]["held_payload"])
        self.assertEqual(seen[-1]["observed_obstacles"]["red"]["xy_m"], h.target)
        self.assertNotEqual(h.target, h.request["resolved_tool_xy_m"])
        rotation = np.asarray(h.request["goal_tool_rotation_world"])
        geom = int(h.model.geom("finger_right_pad_g").id)
        body = int(h.model.geom_bodyid[geom])
        local = h.model.body_pos[body] + h.model.geom_pos[geom] - h.model.site_pos[h.geometry.site]
        under_open_pad = np.asarray(h.request["resolved_tool_xy_m"]) + (rotation @ local)[:2]
        bad = evaluate_manipulation(h.env, base_xy=[-.9, -.8], base_yaw=0.,
            target_xy=h.request["resolved_tool_xy_m"], placed_object_xy=under_open_pad, stage="place",
            obstacles=h.obstacles, target_color="red", low_tool_z=h.request["resolved_z_m"],
            geometry=h.geometry, gripper_qpos=h.data.qpos[h.env.gripper_qpos_idx], held_payload=h.payload)
        self.assertFalse(bad["passed"])
        self.assertTrue(any(row["pair"]["obstacle"] == "block_red_g"
            for row in bad["rejection"]["violations"]))

    def test_high_transfer_is_resolved_before_native_arc_generator(self):
        h = self.h
        owner = next(cls for cls in type(h.ctrl).__mro__[1:] if "move_xy" in cls.__dict__)
        seen = []
        def native(self, x1, y1, x2, y2, z, *args, **kwargs):
            seen.append([x1, y1, x2, y2, z]); return True
        with patch.object(owner, "move_xy", native):
            self.assertTrue(h.ctrl.move_xy(-.7, -.8, *h.target, .24))
        np.testing.assert_array_equal(seen[0][2:4], h.request["resolved_tool_xy_m"])

    def test_target_mapping_is_idempotent_and_low_tracking_uses_resolved_XY(self):
        h = self.h
        mapped = resolved_placement_target(h.ctrl, [*h.target, h.request["original_z_m"]])
        self.assertTrue(np.array_equal(mapped, resolved_placement_target(h.ctrl, mapped)))
        np.testing.assert_array_equal(mapped[:2], h.request["resolved_tool_xy_m"])
        self.assertEqual(mapped[2], h.request["resolved_z_m"])
        changed = deepcopy(h.request); changed["goal_FK_payload_center_xy_m"][0] += .002
        h.ctrl._r6_place_request = changed
        with self.assertRaises(ValueError): validated_place_request(h.ctrl)

    def test_one_post_release_withdrawal_column_fixed_through_nested_mapper_then_revoked(self):
        h = self.h; h.released(); desired = [*h.target, .24]
        initial = h.actual_tool[:2].copy()
        with center.placement_motion_scope(h.ctrl, desired):
            mapped = resolved_placement_target(h.ctrl, desired)
            h.actual_tool[:2] += .002
            repeated = resolved_placement_target(h.ctrl, desired)
            np.testing.assert_array_equal(mapped[:2], initial)
            np.testing.assert_array_equal(repeated, mapped)
            np.testing.assert_array_equal(resolved_placement_target(h.ctrl, mapped), mapped)
        self.assertIsNone(h.ctrl._r6_release_motion_scope)
        with self.assertRaises(center.PlacementReferenceError):
            with center.placement_motion_scope(h.ctrl, desired): pass

    def test_actual_entry_keeps_withdrawal_scope_around_original_super_chain(self):
        for holding in (False, True):
            with self.subTest(native_holding=holding):
                h = Harness(); h.released(); h.env.holding = holding
                desired = [*h.target, .24]
                initial = h.actual_tool[:2].copy(); verdict = object()
                def original_chain(target, *args, **kwargs):
                    self.assertIs(target, desired)
                    self.assertEqual((h.ctrl._r6_target_color, h.ctrl._r6_operation), ("red", "place"))
                    self.assertEqual(kwargs, {"n_seg": 6})
                    np.testing.assert_array_equal(resolved_placement_target(h.ctrl, target)[:2], initial)
                    self.assertTrue(h.ctrl._r6_release_motion_scope["valid"])
                    self.assertIs(h.ctrl._r6_release_motion_scope["native_holding_flag_at_entry"], holding)
                    self.assertFalse(h.ctrl._r6_release_motion_scope["holding_flag_is_transport_registration_or_grasp_success_proof"])
                    self.assertIs(h.env.holding, holding)
                    return verdict
                with patch.object(entry.GravityCompensatedArmMixin, "move_tool", side_effect=original_chain) as native:
                    self.assertIs(h.ctrl.move_tool(desired, n_seg=6), verdict)
                native.assert_called_once_with(desired, n_seg=6)
                self.assertIsNone(h.ctrl._r6_release_motion_scope)
                self.assertIs(h.env.holding, holding)
                evidence = h.env.r6_manipulation_events[-1]
                self.assertEqual(evidence["event"], "native_post_release_withdrawal_admitted")
                self.assertIs(evidence["native_holding_flag_at_entry"], holding)
                self.assertFalse(evidence["holding_flag_is_grasp_registration_or_support_proof"])
                self.assertFalse(evidence["holding_flag_rewritten"])

    def test_native_holding_flag_must_be_explicit_boolean_not_unknown_or_numeric(self):
        for flag in (None, 0, 1, "True", np.bool_(True)):
            h = Harness(); h.released(); h.env.holding = flag
            with self.subTest(flag=repr(flag)), self.assertRaises(center.PlacementReferenceError):
                with center.placement_motion_scope(h.ctrl, [*h.target, .24]): pass

    def test_legacy_true_flag_cannot_replace_same_release_identity_or_open_jaws(self):
        for change in (lambda h: setattr(h.env, "r6_release_forecast", None),
                lambda h: h.env.r6_release_forecast.update(carry_generation=2),
                lambda h: h.data.qpos.__setitem__(h.env.gripper_qpos_idx, .013),
                lambda h: h.data.ctrl.__setitem__(h.env.ctrl_grip, .05),
                lambda h: setattr(h.env, "r6_task_context", {"target_color": "red"}),
                lambda h: setattr(h.env, "r6_manipulation_abort_request", {"reason": "original_abort"})):
            h = Harness(); h.released(); h.env.holding = True; change(h)
            with self.subTest(change=change), self.assertRaises(center.PlacementReferenceError):
                with center.placement_motion_scope(h.ctrl, [*h.target, .24]): pass
            self.assertIs(h.env.holding, True)

    def test_active_withdraw_scope_rejects_flag_flip_or_registration_without_old_goal_fallback(self):
        for change in (lambda h: setattr(h.env, "holding", False),
                lambda h: setattr(h.env, "holding", None),
                lambda h: setattr(h.env, "_carry", ("red",)),
                lambda h: setattr(h.env, "r6_task_context", {"target_color": "red"})):
            h = Harness(); h.released(); h.env.holding = True
            with self.subTest(change=change):
                with center.placement_motion_scope(h.ctrl, [*h.target, .24]):
                    change(h)
                    with self.assertRaises(ValueError):
                        resolved_placement_target(h.ctrl, [*h.target, .24])
                self.assertIsNone(h.ctrl._r6_release_motion_scope)

    def test_legacy_true_actual_entry_exception_retains_original_and_clears_scope(self):
        h = self.h; h.released(); h.env.holding = True
        original = LookupError("native withdrawal failure")
        with patch.object(entry.GravityCompensatedArmMixin, "move_tool", side_effect=original) as native:
            with self.assertRaises(LookupError) as caught:
                h.ctrl.move_tool([*h.target, .24], n_seg=6)
        self.assertIs(caught.exception, original)
        native.assert_called_once_with([*h.target, .24], n_seg=6)
        self.assertIsNone(h.ctrl._r6_release_motion_scope)
        self.assertIs(h.env.holding, True)

    def test_withdrawal_requires_empty_open_same_release_task_and_clear_guards(self):
        for change in (lambda h: setattr(h.env, "holding", None),
                lambda h: h.data.ctrl.__setitem__(h.env.ctrl_grip, .05),
                lambda h: h.env.r6_release_forecast.update(carry_generation=2),
                lambda h: setattr(h.env, "r6_task_context", {"target_color": "red"}),
                lambda h: setattr(h.env.r6_driver, "_speed_contract_fault", "fault")):
            h = Harness(); h.released(); change(h)
            with self.subTest(change=change), self.assertRaises(center.PlacementReferenceError):
                with center.placement_motion_scope(h.ctrl, [*h.target, .24]): pass

    def test_withdraw_scope_exception_or_different_action_never_restores_old_scope(self):
        h = self.h; h.released()
        with self.assertRaises(LookupError):
            with center.placement_motion_scope(h.ctrl, [*h.target, .24]): raise LookupError("original parent failure")
        self.assertIsNone(h.ctrl._r6_release_motion_scope)
        h = Harness(); h.released()
        with center.placement_motion_scope(h.ctrl, [*h.target, .24]) as old:
            with center.placement_motion_scope(h.ctrl, [-.8, -.8, .24]):
                self.assertFalse(old["valid"])
                self.assertIsNone(h.ctrl._r6_release_motion_scope)
        self.assertIsNone(h.ctrl._r6_release_motion_scope)

    def test_nonplacement_reference_and_post_release_retract_are_unmapped(self):
        h = self.h; h.released()
        normal = [-.7, -.8, .24]
        np.testing.assert_array_equal(resolved_placement_target(h.ctrl, normal), normal)
        h.ctrl._r6_operation = None
        low = [*h.target, .052]
        np.testing.assert_array_equal(resolved_placement_target(h.ctrl, low), low)

    def test_new_object_forecast_input_rejects_nonfinite_or_wrong_stage(self):
        h = self.h
        for stage, goal in (("pick", h.target), ("place", [float("nan"), 0.])):
            value = evaluate_manipulation(h.env, base_xy=[-.9, -.8], base_yaw=0., target_xy=h.target,
                placed_object_xy=goal, stage=stage, obstacles=h.obstacles, target_color="red", geometry=h.geometry)
            self.assertFalse(value["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = (Path(__file__).name, "release_center_r6.py", "main_ub4_9_r6.py", "manipulation_guard_r6.py",
             "arm_tracking_r6.py", "manipulation_geometry_r6.py", "release_pose_r6.py", "scene.xml")
    before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(group)
        for group in (PureReferenceContracts, IntegratedContracts))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    report = {"role": "same_object_target_XYZ_tool_reference_pure_and_private_FK_contract_not_physical_task_success",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "errors": len(result.errors), "failures": len(result.failures), "source_before": before, "source_after": after,
        "source_unchanged": before == after, "physics_steps": 0, "robot_Env_instances": 0,
        "relative_payload_numbers_from_closed109_are_a_synthetic_FK_test_not_109_stop_pose_reconstruction": True,
        "original_12mm_clearance_2mm_padding_and_1025_samples_preserved": True,
        "original_object_drop_target_and_postcondition_preserved": True,
        "new_actual_task_or_holdout_pass_claimed": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    if not report["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
