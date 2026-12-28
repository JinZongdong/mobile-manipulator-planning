"""Pure R6 guard contract tests; the explicit stress subcommand runs physics.

The stress fixture restores a recorded pre-unloading configuration, not a
new task or a new holdout sample. Only the author/root should schedule it
serially with other MuJoCo experiments.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import manipulation_guard_r6 as guard
from execution_safety_ub4_9_r2 import ExecutionInterrupted, InterruptibleControllerMixin


ROOT = Path(__file__).resolve().parent


def healthy_sample():
    return {"time_s": 0., "contacts": {}, "floor_gaps_m": {"pad": .02},
        "minimum_floor_gap_m": .02, "wheel_contacts": dict.fromkeys(("fl", "fr", "rl", "rr"), 1),
        "minimum_wheel_load_fraction": .20}


def place_request_fixture(controller, xy=(.5, 0.), resolved_z=.068):
    from payload_geometry_state_r6 import SOURCE
    from release_pose_r6 import verify_release_pose
    payload = {"color": "red", "offset_tool_m": [0., 0., -.014],
        "rotation_tool": np.eye(3).tolist(), "uncertainty_m": .002, "source": SOURCE}
    geometry = verify_release_pose(payload, tool_rotation_world=np.eye(3), tool_z_m=resolved_z,
        minimum_tool_z_m=.052, expected_color="red")
    request = {"color": "red", "place_xy_m": list(xy), "original_z_m": .052,
        "resolved_z_m": resolved_z, "selected_goal_tool_z_m": resolved_z,
        "created_time_s": float(controller.env.data.time), "release_geometry": geometry,
        "goal_FK_payload_bottom_z_m": geometry["predicted_payload_bottom_z_m"]}
    controller._r6_target_color, controller._r6_operation = "red", "place"
    controller._r6_place_request = request
    return request


class FakeEnv:
    def __init__(self):
        self.data = SimpleNamespace(time=0., qpos=np.zeros(6), qvel=np.zeros(6), ctrl=np.zeros(5))
        self.data.site_xmat = np.eye(3).reshape(1, 9)
        self.grip_site_id = 0
        self.ctrl_grip, self.ctrl_arm, self.gripper_qpos_idx = 4, np.arange(4), [4, 5]
        self.gripper_ids = [0, 1]
        self.model = SimpleNamespace(actuator_trnid=np.zeros((5, 2), dtype=int), tendon_adr=[0], tendon_num=[2],
            wrap_objid=[0, 1], wrap_prm=[1., 1.], jnt_range=np.array([[0., .025], [0., .025]]))
        self._carry = None
        self.holding = False
        self.r2_execution_events = []
        self.r6_manipulation_events = []
        self.r6_manipulation_abort_request = None
        self.r6_replan_request = None
        self.r6_navigation_blocked = False
        self.sample = healthy_sample()
        self.tool = np.array([.4, 0., .20])
        self.steps = 0
        self.commands = []
        self.block_reads = 0
        self.on_step = None

    def qpos_arm(self): return self.data.qpos[:4].copy()
    def tool_pos(self): return self.tool.copy()
    def stop_wheels(self): self.commands.append("stop_wheels")
    def carry_offset(self): return None if self._carry is None else np.asarray(self._carry[1])
    def block_pos(self, color):
        self.block_reads += 1
        raise AssertionError("The new guard must not query live object world XY")
    def step(self, n=1):
        for _ in range(n):
            self.data.time += .002
            self.steps += 1
            if self.on_step is not None: self.on_step(self)
            self.execution_safety_controller._r6_after_physical_step()


class FakeGeometry:
    def __init__(self):
        self.paths = []
        self.passed = True
        self.inspections = []
        self.inspection_sequence = []
        self.escape_monotone = True
    def inspect(self, **kwargs):
        self.inspections.append(kwargs)
        return deepcopy(self.inspection_sequence.pop(0)) if self.inspection_sequence else {"passed": self.passed, "violations": [], "pairs": []}
    def check_path(self, qs, grips, **kwargs):
        self.paths.append((deepcopy(qs), deepcopy(grips), kwargs))
        return {"passed": self.passed, "reason": "fixture_geometry", "sample_minima": [],
            "escape_certificate": {"separation_nondecreasing_at_samples": self.escape_monotone,
                "new_deficient_pairs_allowed": False}}


class FakeLeaf:
    def __init__(self, env):
        self.env = env
        env.execution_safety_controller = self
        self.geometry = FakeGeometry()
        self.actual_targets = []
        self.leaf_recovery_calls = 0
    def ik(self, target): return np.asarray([*target, 0.])
    def _set_arm_ctrl(self, q): self.env.data.ctrl[self.env.ctrl_arm] = q
    def move_tool(self, target, *args, **kwargs):
        self.actual_targets.append(np.asarray(target).copy())
        self.env.step(1)
        self.env.tool = np.asarray(target).copy()
        self.env.data.qpos[:4] = self.ik(target)
        return True
    def set_gripper(self, ratio, wait_steps=60):
        self.env.commands.append(("gripper", ratio))
        self.env.data.ctrl[self.env.ctrl_grip] = ratio * .05
        self.env.step(wait_steps)
    def pick(self, xy, color, top, lift_z=None):
        self._r4_pick_context = {"session_id": 1, "nominal_grasp_z_m": top - .03 + .004}
        try:
            # Deliberately model the old coarse-descent False continuation.
            self.move_tool([*xy, top - .03 + .004])
            self.set_gripper(1., wait_steps=1)
            self.move_tool([*xy, top - .03 + .004 + .035])
            return True, []
        finally:
            self.last_nominal_context = deepcopy(self._r4_pick_context)
            self._r4_pick_context = None
    def place(self, xy, color): return True, []
    def recover_for_retry(self, color, top):
        self.leaf_recovery_calls += 1
        self.env.commands.append("legacy_release")
        return []
    @staticmethod
    def _finger_contact_flags(state):
        return tuple(name in state["contacts"] and state["touch"][side] > .02 for name,side in
            (("finger_left_pad_g","left"),("finger_right_pad_g","right")))


class FakeController(guard.R6ManipulationControllerMixin, InterruptibleControllerMixin, FakeLeaf):
    def _r6_sample(self):
        result = deepcopy(self.env.sample)
        result["time_s"] = self.env.data.time
        return result
    def _r6_geometry(self): return self.geometry
    def _r6_geometry_arguments(self): return {"fixture": True}
    def _r6_intended_pad_contacts(self): return getattr(self.env, "sensed_pad_pairs", set())


class NativeResetEnv(FakeEnv):
    def __init__(self):
        super().__init__()
        self.model.opt = SimpleNamespace(timestep=.002)
        self.relative_d = .0155
        self.lose_contact = False
    def grasp_state(self, color):
        opened = float(self.data.ctrl[self.ctrl_grip]) == 0.
        z = .03 if opened else float(self.tool[2]) - self.relative_d
        return {"relative_pos":[.005,.005,z-float(self.tool[2])],"relative_quat":[1.,0.,0.,0.],
            "contacts":["floor"] if opened or self.lose_contact else ["finger_left_pad_g","finger_right_pad_g"],
            "touch":{"left":0. if opened or self.lose_contact else .4,"right":0. if opened or self.lose_contact else .5},
            "floor_contact":opened,"grip_pos":self.tool.copy(),"block_pos":np.asarray([.405,.005,z])}


class ResetEnv(guard.R6ManipulationEnvMixin, NativeResetEnv):
    pass


def select_red_place_contact_fixture(trace):
    """Bind a contact fixture to the recorded target and action, not time guess."""
    def red_place_descent(phase):
        return (any(row.get("operation") == "controller.place" and row.get("color") == "red" for row in phase)
            and any(row.get("operation") == "controller.move_tool" and row.get("hint")
                    and abs(float(row["hint"][0][2]) - .052) < 1e-10 for row in phase))
    pairs = [row for row in trace["contact_pair_events"] if row["event"] == "begin"
        and set((row["geom1"], row["geom2"])) == {"block_blue_g", "finger_right_pad_g"}
        and red_place_descent(row.get("phase_at_begin", []))]
    if not pairs:
        raise ValueError("No recorded red-placement descent/blue contact episode")
    first_pair = min(pairs, key=lambda row: row["time_s"])
    frame = min(trace["episode_frames"], key=lambda row: abs(row["time_s"] - first_pair["time_s"]))
    checks = {
        "pair_begin_is_red_place_descent": red_place_descent(first_pair["phase_at_begin"]),
        "frame_matches_pair_begin_within_one_physical_step": abs(frame["time_s"] - first_pair["time_s"]) < .002 + 1e-12,
        "frame_is_red_place_descent": red_place_descent(frame.get("phase", [])),
        "frame_records_red_payload": frame.get("registered_payload_color") == "red",
        "red_block_is_near_tool": float(np.linalg.norm(np.asarray(frame["block_xyz_world_m"]["red"])
            - np.asarray(frame["tool_xyz_world_m"]))) < .02,
        "gripper_is_commanded_closed": frame["gripper_ctrl_command_m"] > .025,
        "all_four_wheels_initially_contact_floor": set(frame["wheel_floor_contact_count"]) == {"fl", "fr", "rl", "rr"}
            and all(value > 0 for value in frame["wheel_floor_contact_count"].values()),
        "frame_contains_blue_right_pad_force": any(set((row["geom1"], row["geom2"]))
            == {"block_blue_g", "finger_right_pad_g"} and row["normal_force_N"] > .1 for row in frame["contacts"])}
    if not all(checks.values()):
        raise ValueError("Invalid contact fixture selection: " + str(checks))
    return frame, first_pair, checks


class GuardContracts(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.ctrl = FakeController(self.env)

    def forbidden(self, **kw):
        values = dict(robot1=False, robot2=False, floor1=False, floor2=False,
            wheel1=False, wheel2=False, block1=None, block2=None,
            gripper1=False, gripper2=False, target_color="red")
        values.update(kw)
        return guard.contact_is_forbidden(**values)

    def test_normal_target_pad_allowed(self):
        self.assertFalse(self.forbidden(robot2=True, gripper2=True, block1="red"))
    def test_neighbour_pad_contact_rejected(self):
        self.assertTrue(self.forbidden(robot2=True, gripper2=True, block1="blue"))
    def test_target_wrist_contact_rejected(self):
        self.assertTrue(self.forbidden(robot2=True, block1="red"))
    def test_wheel_floor_allowed(self):
        self.assertFalse(self.forbidden(robot2=True, wheel2=True, floor1=True))
    def test_pad_floor_rejected(self):
        self.assertTrue(self.forbidden(robot2=True, gripper2=True, floor1=True))
    def test_held_target_other_block_rejected(self):
        self.assertTrue(self.forbidden(block1="red", block2="blue"))
    def test_unrelated_block_pair_not_manipulation_contact(self):
        self.assertFalse(self.forbidden(block1="yellow", block2="blue"))
    def test_arm_block_rejected_in_both_orders(self):
        self.assertTrue(self.forbidden(robot1=True, block2="red"))
        self.assertTrue(self.forbidden(robot2=True, block1="red"))
    def test_robot_fixed_obstacle_contact_is_rejected(self):
        self.assertTrue(self.forbidden(robot1=True))
        self.assertTrue(self.forbidden(robot2=True))
    def test_emitted_robot_self_contact_is_rejected(self):
        self.assertTrue(self.forbidden(robot1=True, robot2=True))

    def test_two_ms_contact_latches_and_blocks_navigation(self):
        self.env.sample["contacts"] = {"blue|pad": {"pair": ["blue", "pad"], "normal_force_N": 33., "minimum_distance_m": -.0001}}
        self.env.data.time = .002
        self.ctrl._r6_after_physical_step()
        self.assertEqual(self.env.r6_manipulation_abort_request["reason"], "unexpected_manipulator_contact")
        self.assertTrue(self.env.r6_navigation_blocked)
    def test_floor_warning_precedes_actual_contact(self):
        self.env.sample["minimum_floor_gap_m"] = .0015
        self.ctrl._r6_after_physical_step()
        self.assertEqual(self.env.r6_manipulation_abort_request["reason"], "manipulator_floor_clearance_warning")
    def test_single_low_load_step_does_not_latch(self):
        self.env.sample["minimum_wheel_load_fraction"] = 0.
        self.ctrl._r6_after_physical_step()
        self.env.data.time += .002
        self.env.sample["minimum_wheel_load_fraction"] = .2
        self.ctrl._r6_after_physical_step()
        self.assertIsNone(self.env.r6_manipulation_abort_request)
    def test_ten_ms_low_load_latches(self):
        self.env.sample["minimum_wheel_load_fraction"] = 0.
        for i in range(6):
            self.env.data.time = i * .002
            self.ctrl._r6_after_physical_step()
        self.assertEqual(self.env.r6_manipulation_abort_request["reason"], "persistent_manipulation_wheel_unloading")
    def test_same_timestamp_never_advances_persistence(self):
        self.env.sample["minimum_wheel_load_fraction"] = 0.
        for _ in range(100): self.ctrl._r6_after_physical_step()
        self.assertIsNone(self.env.r6_manipulation_abort_request)
    def test_numeric_abort_has_priority_over_r6(self):
        self.ctrl._r6_latch("collision")
        self.env.data.qpos[0] = np.nan
        self.assertEqual(self.ctrl._r2_abort_reason()[0], "numerical_state_abort")
    def test_state_abort_has_priority_over_r6(self):
        self.ctrl._r6_latch("collision")
        self.env.state_confidence_abort_request = {"reason": "uncertain"}
        self.assertEqual(self.ctrl._r2_abort_reason()[0], "state_confidence_abort")
    def test_payload_abort_has_priority_over_r6(self):
        self.ctrl._r6_latch("collision")
        self.env.payload_abort_request = {"reason": "drop"}
        self.assertEqual(self.ctrl._r2_abort_reason()[0], "payload_loss_abort")
    def test_latch_object_preserved_on_repeated_contact(self):
        request = self.ctrl._r6_latch("first")
        self.assertIs(self.ctrl._r6_latch("second"), request)

    def test_cartesian_path_uses_ik_of_intermediate_points(self):
        self.ctrl._r6_path_certificate([.5, .1, .04])
        qs, grips, _ = self.ctrl.geometry.paths[-1]
        self.assertGreaterEqual(len(qs), 18)
        self.assertEqual(len(qs), len(grips))
        np.testing.assert_allclose(qs[-1], [.5, .1, .04, 0.])
    def test_open_sweep_covers_both_slider_ranges(self):
        self.env.data.qpos[4:6] = [.012, .013]
        self.ctrl._r6_check_gripper_preflight(0.)
        qs, grips, _ = self.ctrl.geometry.paths[-1]
        np.testing.assert_allclose(grips[0], [.012, .013])
        np.testing.assert_allclose(grips[-1], [0., 0.])
        self.assertGreater(len(qs), 2)
    def test_close_sweep_uses_half_tendon_stroke_per_slide(self):
        self.ctrl._r6_check_gripper_preflight(1.)
        _, grips, _ = self.ctrl.geometry.paths[-1]
        np.testing.assert_allclose(grips[-1], [.025, .025])
        self.assertAlmostEqual(float(sum(grips[-1])), .05)
        self.assertIs(self.ctrl.geometry.paths[-1][2]["commanded_target_pad_contact"], True)
    def test_open_sweep_does_not_waive_target_pad_penetration(self):
        self.ctrl._r6_check_gripper_preflight(0.)
        self.assertIs(self.ctrl.geometry.paths[-1][2]["commanded_target_pad_contact"], False)
    def opening_fixture(self, final_gap=.01):
        pair = {"moving_geom": "finger_left_pad_g", "obstacle": "block_red_g"}
        row = {"pair": pair, "gap_m": -.012, "required_clearance_m": -.004,
            "category": "explicit_target_pad_contact"}
        self.ctrl._r6_target_color = "red"
        self.ctrl._r6_operation = "pick"
        self.ctrl._r6_grasp_request = {"resolved_z_m": .043}
        self.env._r6_precarry_request_token = self.ctrl._r6_grasp_request
        self.env.r6_precarry_grasp_feedback = {"color":"red", "timestamp_s":0., "floor_contact":True,"block_z_m":.03}
        self.env.data.ctrl[4] = .05
        self.env.data.qpos[4:6] = [.012, .012]
        self.env.sensed_pad_pairs = {("finger_left_pad_g", "block_red_g")}
        self.ctrl.geometry.inspection_sequence = [
            {"passed": False, "violations": [row], "pairs": [row]},
            {"passed": True, "violations": [], "pairs": [{**row, "gap_m": final_gap}]}]
        return pair
    def test_sensed_intended_target_pad_can_only_escape_to_full_open(self):
        pair = self.opening_fixture()
        certificate = self.ctrl._r6_check_gripper_preflight(0.)
        self.assertTrue(certificate["passed"])
        self.assertEqual(self.ctrl.geometry.paths[-1][2]["escape_pairs"], [pair])
        self.assertFalse(certificate["opening_egress"]["neighbor_palm_wrist_and_floor_exemptions"])
        self.assertEqual(certificate["opening_egress"]["full_open_joint_positions_m"], [0., 0.])
    def test_opening_without_actual_target_pad_contact_gets_no_exemption(self):
        self.opening_fixture()
        self.env.sensed_pad_pairs = set()
        self.ctrl.geometry.passed = False
        with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_check_gripper_preflight(0.)
        self.assertNotIn("escape_pairs", self.ctrl.geometry.paths[-1][2])
    def test_opening_nonmonotone_exit_is_rejected(self):
        self.opening_fixture()
        self.ctrl.geometry.escape_monotone = False
        with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_check_gripper_preflight(0.)
    def test_opening_must_finish_without_proxy_penetration(self):
        self.opening_fixture(final_gap=-.001)
        with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_check_gripper_preflight(0.)
    def test_opening_does_not_exempt_palm_neighbor_or_floor(self):
        target_pair = self.opening_fixture()
        initial = self.ctrl.geometry.inspection_sequence[0]
        for pair in ({"moving_geom":"palm_g","obstacle":"block_red_g"},
                     {"moving_geom":"finger_left_pad_g","obstacle":"block_blue_g"},
                     {"moving_geom":"finger_left_pad_g","obstacle":"floor"}):
            initial["violations"].append({"pair":pair,"gap_m":-.001,"category":"explicit_target_pad_contact"})
        self.ctrl.geometry.passed = False
        with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_check_gripper_preflight(0.)
        self.assertEqual(self.ctrl.geometry.paths[-1][2]["escape_pairs"], [target_pair])
    def test_offfloor_unregistered_cleanup_keeps_grip_and_blocks_release(self):
        self.opening_fixture()
        self.env.r6_precarry_grasp_feedback.update(floor_contact=False, block_z_m=.065)
        before = self.env.data.ctrl[4]
        with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_check_gripper_preflight(0.)
        self.assertEqual(self.env.data.ctrl[4], before)
        request = self.env.r6_manipulation_abort_request
        self.assertEqual(request["reason"], "unsupported_unregistered_release")
        self.assertFalse(self.ctrl._r6_retract_once(request))
        self.assertEqual(self.env.steps, 0)
    def test_unregistered_low_release_uses_original_45mm_bound(self):
        self.opening_fixture()
        self.env.r6_precarry_grasp_feedback.update(floor_contact=False, block_z_m=.044)
        self.ctrl._r6_unregistered_release_precondition()
        self.assertIsNone(self.env.r6_manipulation_abort_request)
    def test_provisional_release_rejects_stale_or_wrong_request_feedback(self):
        self.opening_fixture()
        self.env.data.time = .022
        with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_unregistered_release_precondition()
        self.env.r6_manipulation_abort_request = None
        self.env.data.time = 0.
        self.env._r6_precarry_request_token = dict(self.ctrl._r6_grasp_request)
        with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_unregistered_release_precondition()
    def test_same_grasp_return_is_cached_without_additional_query(self):
        state={"relative_pos":[0.,0.,-.014],"relative_quat":[1.,0.,0.,0.],
            "contacts":{"finger_left_pad_g","finger_right_pad_g"},"touch":{"left":.3,"right":.5},
            "floor_contact":False,"grip_pos":[1.,2.,.078],"block_pos":[1.,2.,.064]}
        class Physical:
            def grasp_state(self, color):
                self.calls += 1
                return state
        class Observed(guard.R6ManipulationEnvMixin, Physical): pass
        env=Observed();env.calls=0;env.data=SimpleNamespace(time=1.);env._carry=None
        token={"resolved_z_m":.043}
        env.execution_safety_controller=SimpleNamespace(_r6_operation="pick",_r6_target_color="red",_r6_grasp_request=token)
        self.assertIs(env.grasp_state("red"),state)
        self.assertEqual(env.calls,1)
        self.assertIs(env._r6_precarry_request_token,token)
        self.assertNotIn("block_pos",env.r6_precarry_grasp_feedback)
        self.assertAlmostEqual(env.r6_precarry_grasp_feedback["block_z_m"],.064)
    def test_unknown_tendon_coupling_fails_closed(self):
        self.env.model.wrap_prm = [1., 2.]
        with self.assertRaises(ValueError): guard.gripper_sweep_target(self.env, 1.)
    def test_safe_grasp_and_probe_requests_share_resolved_nominal_context(self):
        from manipulation_geometry_r6 import GRASP_TOOL_Z
        success, _ = self.ctrl.pick([.4, 0.], "red", .06)
        self.assertTrue(success)
        self.assertAlmostEqual(self.ctrl.actual_targets[0][2], GRASP_TOOL_Z)
        self.assertAlmostEqual(self.ctrl.actual_targets[-1][2], GRASP_TOOL_Z + .035)
        self.assertAlmostEqual(self.ctrl.last_nominal_context["nominal_grasp_z_m"], GRASP_TOOL_Z)
    def test_dynamic_place_height_maps_only_same_point_and_keeps_caller_unchanged(self):
        request = place_request_fixture(self.ctrl)
        target = [.5, 0., .052]
        self.assertTrue(self.ctrl.move_tool(target))
        np.testing.assert_array_equal(self.ctrl.actual_targets[-1], [.5, 0., request["resolved_z_m"]])
        self.assertEqual(target, [.5, 0., .052])
        self.assertEqual(self.env.block_reads, 0)
        self.assertTrue(any(row["event"] == "place_height_resolved" for row in self.env.r6_manipulation_events))
    def test_dynamic_place_certificate_uses_resolved_z_and_preserves_floor_gate(self):
        request = place_request_fixture(self.ctrl)
        with patch.object(self.ctrl, "_r6_geometry_arguments", return_value={"floor_clearance_m": .002, "clearance_m": .012}):
            certificate = self.ctrl._r6_placement_certificate([.5, 0.])
        self.assertTrue(certificate["passed"])
        self.assertAlmostEqual(certificate["resolved_tool_z_m"], request["resolved_z_m"])
        self.assertAlmostEqual(self.ctrl.geometry.paths[0][0][-1][2], request["resolved_z_m"])
        self.assertTrue(all(row[2]["floor_clearance_m"] == .002 for row in self.ctrl.geometry.paths))
    def test_dynamic_height_does_not_change_high_motion_or_leak_outside_place(self):
        place_request_fixture(self.ctrl)
        self.assertTrue(self.ctrl.move_tool([.3, .1, .24]))
        np.testing.assert_array_equal(self.ctrl.actual_targets[-1], [.3, .1, .24])
        self.ctrl._r6_operation = "pick"
        self.ctrl._r6_place_request = {"invalid_stale_token": True}
        self.assertTrue(self.ctrl.move_tool([.5, 0., .052]))
        np.testing.assert_array_equal(self.ctrl.actual_targets[-1], [.5, 0., .052])
    def test_other_color_or_drop_point_cannot_consume_height_mapping(self):
        for change, target in (({"color": "blue"}, [.5, 0., .052]), ({}, [.5000000001, 0., .052])):
            env, ctrl = FakeEnv(), None
            ctrl = FakeController(env)
            place_request_fixture(ctrl).update(change)
            with patch.object(ctrl, "_r6_retract_once", return_value=False):
                self.assertFalse(ctrl.move_tool(target))
            self.assertEqual(ctrl.actual_targets, [])
            self.assertEqual(env.steps, 0)
            self.assertEqual(env.r6_manipulation_abort_request["reason"], "invalid_placement_height_request")
    def test_active_place_missing_or_invalid_reference_stops_before_actuation(self):
        for change in (None, {"resolved_z_m": .051}, {"selected_goal_tool_z_m": .069},
                       {"created_time_s": 1.}, {"resolved_z_m": float("nan")}):
            env = FakeEnv(); ctrl = FakeController(env)
            request = place_request_fixture(ctrl)
            if change is None:
                ctrl._r6_place_request = None
            else:
                request.update(change)
            with patch.object(ctrl, "_r6_retract_once", return_value=False):
                self.assertFalse(ctrl.move_tool([.5, 0., .052]))
            self.assertEqual(ctrl.actual_targets, [])
            self.assertTrue(env.r6_navigation_blocked)
    def test_invalid_fk_bottom_or_clearance_proof_cannot_authorize_mapping(self):
        for change in ({"verification_checks": {"unsafe": False}}, {"payload_model_padding_m": .001},
                       {"verified_tool_z_m": .067}, {"support_z_m": .003},
                       {"original_release_clearance_m": .017}, {"predicted_payload_bottom_z_m": .020},
                       {"required_payload_bottom_z_m": .020}):
            request = place_request_fixture(self.ctrl)
            request["release_geometry"].update(change)
            with self.assertRaises(ValueError): guard.validated_place_request(self.ctrl)
    def test_selected_height_may_exceed_computed_minimum_after_verified_fk_iteration(self):
        request = place_request_fixture(self.ctrl, resolved_z=.0681)
        self.assertGreater(request["resolved_z_m"], request["release_geometry"]["tool_z_m"])
        self.assertIs(guard.validated_place_request(self.ctrl), request)
    def test_private_fk_reference_residual_is_distinct_from_physical_clearance(self):
        from payload_geometry_state_r6 import SOURCE
        from release_pose_r6 import verify_release_pose
        for residual, accepted in ((-1.0421051998e-7, True), (-.999e-6, True), (-1e-5, False)):
            request = place_request_fixture(self.ctrl, resolved_z=.0681)
            payload = {"color": "red", "offset_tool_m": [0., 0., -.014],
                "rotation_tool": np.eye(3).tolist(), "uncertainty_m": .002, "source": SOURCE}
            geometry = verify_release_pose(payload, tool_rotation_world=np.eye(3),
                tool_z_m=request["resolved_z_m"] + residual, minimum_tool_z_m=.052, expected_color="red")
            self.assertTrue(geometry["passed"])
            request["release_geometry"] = geometry
            request["goal_FK_payload_bottom_z_m"] = geometry["predicted_payload_bottom_z_m"]
            if accepted:
                self.assertIs(guard.validated_place_request(self.ctrl), request)
            else:
                with self.assertRaises(ValueError): guard.validated_place_request(self.ctrl)
        self.assertEqual(guard.FLOOR_WARNING_M, .002)
        self.assertEqual(guard.FK_REFERENCE_NUMERICAL_TOLERANCE_M, 1e-6)
    def registered_release_fixture(self, tool_z):
        from payload_geometry_state_r6 import record_existing_grasp_state
        place_request_fixture(self.ctrl)
        self.env._carry = ("red", (0., 0., -.014), (1., 0., 0., 0.))
        self.env.tool = np.array([.5, 0., tool_z])
        self.env.data.ctrl[4] = .05
        record_existing_grasp_state(self.env, "red", {"relative_pos": [0., 0., -.014],
            "relative_quat": [1., 0., 0., 0.], "contacts": ["finger_left_pad_g", "finger_right_pad_g"],
            "touch": {"left": .5, "right": .5}, "floor_contact": False})
    def test_actual_release_may_consume_reserve_but_keeps_original_18mm(self):
        self.registered_release_fixture(.0675)
        evidence = self.ctrl._r6_verify_actual_release_height()
        self.assertTrue(evidence["passed"])
        self.assertAlmostEqual(evidence["predicted_entity_bottom_z_m"], .0235)
        self.assertAlmostEqual(evidence["required_entity_bottom_z_m"], .022)
        self.assertAlmostEqual(evidence["remaining_model_padding_reserve_m"], .0015)
        self.assertEqual(self.env.block_reads, 0)
    def test_actual_release_too_low_or_stale_never_clears_grip_or_registration(self):
        for stale in (False, True):
            self.env, self.ctrl = FakeEnv(), None
            self.ctrl = FakeController(self.env)
            self.registered_release_fixture(.068 if stale else .064)
            carry = self.env._carry
            if stale: self.env.data.time += .022
            with self.assertRaises(ExecutionInterrupted): self.ctrl._r6_verify_actual_release_height()
            self.assertIs(self.env._carry, carry)
            self.assertEqual(self.env.data.ctrl[4], .05)
            self.assertEqual(self.env.steps, 0)
            self.assertEqual(self.env.r6_manipulation_abort_request["reason"], "actual_release_height_unverified")
    def test_native_carry_clear_is_called_only_after_current_release_height_and_opening_pass(self):
        class Native(FakeEnv):
            def carry_off(self):
                self.native_clear_calls = getattr(self, "native_clear_calls", 0) + 1
                self._carry = None
        class GuardedEnv(guard.R6ManipulationEnvMixin, Native): pass
        for actual_z, expected_clear in ((.064, 0), (.0675, 1)):
            self.env = GuardedEnv(); self.ctrl = FakeController(self.env)
            self.registered_release_fixture(actual_z)
            self.ctrl._r2_operation_depth = 1
            self.env.r6_active_manipulation_color = "red"
            # This older fixture isolates height/opening order. The new
            # departure implementation is exercised through the real entry
            # in validate_departure_readiness_r6, not bypassed in production.
            departure_checks, applied_checks = [], []
            self.ctrl._r6_check_departure_before_release = lambda: departure_checks.append(True)
            self.ctrl._r6_record_applied_release = lambda before: applied_checks.append(
                (before is not None, self.env._carry is None))
            if expected_clear:
                self.env.carry_off()
                self.assertIsNone(self.env._carry)
                self.assertEqual(self.env.r6_release_forecast["color"], "red")
            else:
                carry = self.env._carry
                with self.assertRaises(ExecutionInterrupted): self.env.carry_off()
                self.assertIs(self.env._carry, carry)
            self.assertEqual(getattr(self.env, "native_clear_calls", 0), expected_clear)
            self.assertEqual(self.env.data.ctrl[4], .05)
            self.assertEqual(len(departure_checks), expected_clear)
            self.assertEqual(applied_checks, [(True, True)] if expected_clear else [])
    def test_failed_place_path_keeps_height_token_unconsumed_and_never_executes_low_move(self):
        request = place_request_fixture(self.ctrl)
        self.ctrl.geometry.passed = False
        with patch.object(self.ctrl, "_r6_retract_once", return_value=False):
            self.assertFalse(self.ctrl.move_tool([.5, 0., .052]))
        self.assertIs(self.ctrl._r6_place_request, request)
        self.assertEqual(self.ctrl.actual_targets, [])
    def test_place_preflight_failure_preserves_gripper_and_payload(self):
        self.env._carry = ("red", (0., 0., -.01), (1., 0., 0., 0.))
        self.env.data.ctrl[4] = .05
        carry = self.env._carry
        self.ctrl.geometry.passed = False
        result, _ = self.ctrl.place([.5, 0.], "red")
        self.assertFalse(result)
        self.assertIs(self.env._carry, carry)
        self.assertEqual(self.env.data.ctrl[4], .05)
        self.assertEqual(self.env.steps, 0)
        self.assertEqual(self.env.r6_replan_request["requested_drop_xy_m"], [.5, 0.])
        self.assertIsNone(self.env.r6_release_forecast)
        self.assertIsNone(self.env.r6_active_manipulation_color)
    def test_release_forecast_uses_registered_relative_pose_without_world_xy(self):
        from payload_geometry_state_r6 import record_existing_grasp_state
        self.env._carry = ("red", (0., 0., -.01), (1., 0., 0., 0.))
        record_existing_grasp_state(self.env, "red", {"relative_pos": [.001, .002, -.01],
            "relative_quat": [1., 0., 0., 0.], "contacts": ["finger_left_pad_g", "finger_right_pad_g"],
            "touch": {"left": .5, "right": .5}, "floor_contact": False})
        row = guard.registered_release_forecast(self.env, "red")
        np.testing.assert_allclose(row["xy_m"], [.401, .002])
        self.assertAlmostEqual(row["center_z_m"], .19)
        self.assertEqual(row["source"], "registered_release_forecast")
        self.assertTrue(row["is_prediction"])
        self.assertEqual(self.env.block_reads, 0)
    def test_release_forecast_rejects_mismatched_registration(self):
        self.env._carry = ("blue", (0., 0., -.01), (1., 0., 0., 0.))
        with self.assertRaises(ValueError): guard.registered_release_forecast(self.env, "red")
    def test_fixture_selector_skips_earlier_normal_blue_grasp(self):
        phase = [{"operation": "controller.place", "color": "red"},
            {"operation": "controller.move_tool", "hint": [[.5, 0., .052]]}]
        pair = {"event": "begin", "time_s": 762., "geom1": "block_blue_g", "geom2": "finger_right_pad_g", "phase_at_begin": phase}
        early = {**pair, "time_s": 64., "phase_at_begin": [{"operation": "controller.pick", "color": "blue"}]}
        frame = {"time_s": 762., "phase": phase, "registered_payload_color": "red", "gripper_ctrl_command_m": .05,
            "tool_xyz_world_m": [.5, 0., .09], "block_xyz_world_m": {"red": [.5, 0., .08]},
            "wheel_floor_contact_count": dict.fromkeys(("fl", "fr", "rl", "rr"), 1),
            "contacts": [{"geom1": "block_blue_g", "geom2": "finger_right_pad_g", "normal_force_N": 33.}]}
        trace = {"contact_pair_events": [early, pair], "episode_frames": [{**frame, "time_s": 64.}, frame]}
        chosen, event, checks = select_red_place_contact_fixture(trace)
        self.assertEqual(chosen["time_s"], 762.)
        self.assertEqual(event["time_s"], 762.)
        self.assertTrue(all(checks.values()))
        trace["episode_frames"][-1]["registered_payload_color"] = "blue"
        with self.assertRaises(ValueError): select_red_place_contact_fixture(trace)
    def test_bad_preflight_cannot_continue_coarse_pick_to_close(self):
        self.ctrl.geometry.passed = False
        # No geometry module is needed by this explicit low-level contract.
        self.ctrl._r6_operation = "pick"
        result = self.ctrl._r2_run_guarded("pick", lambda: FakeLeaf.pick(self.ctrl, [.4, 0.], "red", .06), (False, []))
        self.assertFalse(result[0])
        self.assertFalse(any(isinstance(x, tuple) and x[0] == "gripper" for x in self.env.commands))
        self.assertEqual(self.env.steps, 0)
    def test_bad_gripper_sweep_changes_no_gripper_command(self):
        self.ctrl.geometry.passed = False
        result = self.ctrl.set_gripper(0., wait_steps=300)
        self.assertFalse(result)
        self.assertEqual(self.env.steps, 0)
        self.assertFalse(any(isinstance(x, tuple) for x in self.env.commands))

    def token(self, request):
        self.ctrl._r6_retraction_token = {"request": request, "started_time_s": self.env.data.time,
            "gripper_command_m": float(self.env.data.ctrl[4]), "carry_registration": self.env._carry,
            "entry_contacts": deepcopy(self.env.sample["contacts"]),
            "entry_floor_gap_m": self.env.sample["minimum_floor_gap_m"], "low_load_started": None}
    def test_exact_retreat_token_only(self):
        request = self.ctrl._r6_latch("collision")
        self.token(request)
        self.assertIsNone(self.ctrl._r2_abort_reason())
        self.env.r6_manipulation_abort_request = dict(request)
        self.assertEqual(self.ctrl._r2_abort_reason()[0], "r6_retraction_abort")
    def test_retreat_cannot_hide_new_payload_abort(self):
        request = self.ctrl._r6_latch("collision")
        self.token(request)
        self.env.payload_abort_request = {"reason": "new_drop"}
        self.assertEqual(self.ctrl._r2_abort_reason()[0], "payload_loss_abort")
    def test_retreat_forbids_gripper_command_change(self):
        request = self.ctrl._r6_latch("collision")
        self.token(request)
        self.env.data.ctrl[4] += .001
        self.assertIn("gripper_command_changed", self.ctrl._r2_abort_reason()[1])
    def test_retreat_forbids_new_contact(self):
        request = self.ctrl._r6_latch("collision")
        self.token(request)
        self.env.sample["contacts"]["new"] = {"normal_force_N": 1., "minimum_distance_m": -.001}
        self.assertIn("new_forbidden_contact", self.ctrl._r2_abort_reason()[1])
    def test_retreat_forbids_growing_penetration(self):
        self.env.sample["contacts"]["old"] = {"normal_force_N": 2., "minimum_distance_m": -.0001}
        request = self.ctrl._r6_latch("collision")
        self.token(request)
        self.env.sample["contacts"]["old"]["minimum_distance_m"] = -.001
        self.assertIn("penetration_increased", self.ctrl._r2_abort_reason()[1])
    def test_retreat_has_finite_time_budget(self):
        request = self.ctrl._r6_latch("collision")
        self.token(request)
        self.env.data.time = 4.002
        self.assertIn("time_exhausted", self.ctrl._r2_abort_reason()[1])
    def test_failed_retreat_keeps_latch_and_blocks_navigation(self):
        request = self.ctrl._r6_latch("collision")
        self.ctrl.geometry.passed = False
        self.assertFalse(self.ctrl._r6_retract_once(request))
        self.assertIs(self.env.r6_manipulation_abort_request, request)
        self.assertTrue(self.env.r6_navigation_blocked)
    def test_retreat_attempt_is_not_repeated(self):
        request = self.ctrl._r6_latch("collision")
        self.ctrl.geometry.passed = False
        self.ctrl._r6_retract_once(request)
        n = len(self.ctrl.geometry.paths)
        self.ctrl._r6_retract_once(request)
        self.assertEqual(len(self.ctrl.geometry.paths), n)
    def test_successful_retreat_keeps_carry_and_demands_new_plan(self):
        self.env._carry = ("red", (0., 0., -.01), (1., 0., 0., 0.))
        carry = self.env._carry
        self.env.data.ctrl[4] = .05
        request = self.ctrl._r6_latch("collision")
        self.assertTrue(self.ctrl._r6_retract_once(request))
        self.assertIs(self.env._carry, carry)
        self.assertEqual(self.env.data.ctrl[4], .05)
        self.assertIsNone(self.env.r6_manipulation_abort_request)
        self.assertTrue(self.env.r6_replan_request["retraction_verified"])
    def test_pending_replan_blocks_legacy_release(self):
        self.env.r6_replan_request = {"target_color": "red"}
        with self.assertRaises(guard.R6ManipulationBlocked): self.ctrl.recover_for_retry("red", .06)
        self.assertEqual(self.ctrl.leaf_recovery_calls, 0)
    def test_recovery_exit_blocks_new_latch_before_old_caller_marks_empty(self):
        from unittest.mock import patch
        self.env.holding = True
        self.env._carry = ("red", (0., 0., -.01), (1., 0., 0., 0.))
        carry = self.env._carry
        def interrupted_reset(controller, color, top):
            controller._r6_latch("new_contact_during_recovery")
            return ["parent already caught the interruption"]
        with patch.object(InterruptibleControllerMixin, "recover_for_retry", interrupted_reset):
            with self.assertRaises(guard.R6ManipulationBlocked): self.ctrl.recover_for_retry("red", .06)
        self.assertTrue(self.env.holding)
        self.assertIs(self.env._carry, carry)
    def test_recovery_exit_blocks_new_replan_even_after_verified_retraction(self):
        from unittest.mock import patch
        def interrupted_reset(controller, color, top):
            controller.env.r6_replan_request = {"target_color": color, "retraction_verified": True}
            return ["normal parent failure log"]
        with patch.object(InterruptibleControllerMixin, "recover_for_retry", interrupted_reset):
            with self.assertRaises(guard.R6ManipulationBlocked): self.ctrl.recover_for_retry("red", .06)
    def test_pending_latch_blocks_new_pick(self):
        self.ctrl._r6_latch("collision")
        with self.assertRaises(guard.R6ManipulationBlocked): self.ctrl.pick([.4, 0.], "red", .06)
    def test_pending_replan_cannot_repeat_place_without_acknowledgement(self):
        self.env.r6_replan_request = {"target_color": "red"}
        with self.assertRaises(guard.R6ManipulationBlocked): self.ctrl.place([.5, 0.], "red")
        self.assertTrue(self.ctrl.r6_manipulation_summary()["terminal_abort_latched"])
    def test_acknowledgement_requires_matching_target_and_evidence(self):
        self.env.r6_replan_request = {"target_color": "red"}
        with self.assertRaises(guard.R6ManipulationBlocked): self.ctrl.r6_acknowledge_replan("blue", {"plan": "safe"})
        with self.assertRaises(guard.R6ManipulationBlocked): self.ctrl.r6_acknowledge_replan("red", {})
        self.assertTrue(self.ctrl.r6_acknowledge_replan("red", {"route": "fresh_mechanics_verified"}))
        self.assertIsNone(self.env.r6_replan_request)
    def test_summary_is_explicit_about_truth_and_terminal_status(self):
        summary = self.ctrl.r6_manipulation_summary()
        self.assertIs(summary["no_truth_xy_in_RGB_control"], True)
        self.assertIs(summary["all_state_is_sensor_estimated"], False)
        self.assertIs(summary["terminal_abort_latched"], False)
        self.assertFalse(summary["physical_safety_thresholds_changed"])
        self.assertTrue(summary["no_truth_xy_in_RGB_target_localization"])
        self.assertIn("not all feedback state", summary["truth_free_claim_scope"])


class ProvisionalResetContracts(unittest.TestCase):
    def setUp(self):
        self.env=ResetEnv();self.ctrl=FakeController(self.env)
        self.env.tool=np.asarray([.4,0.,.077])
        self.env.data.ctrl[4]=.05;self.env.data.qpos[4:6]=.012
        self.ctrl._r6_operation="pick";self.ctrl._r6_target_color="red"
        self.ctrl._r6_grasp_request={"resolved_z_m":.0435,"original_z_m":.034,
            "resolved_probe_z_m":.0785,"original_probe_z_m":.069}
        self.env.sensed_pad_pairs={("finger_left_pad_g","block_red_g"),("finger_right_pad_g","block_red_g")}
        self.env.grasp_state("red")
        self.env.r6_original_probe_evidence={"color":"red","all_original_conditions_passed":False,
            "sample_count":150,"expected_sample_count":150,"complete_original_probe":True}
        self.env._r6_original_probe_request_token=self.ctrl._r6_grasp_request
        self.env.on_step=lambda env: env.data.qpos.__setitem__(slice(4,6),0.) if env.data.ctrl[4]==0. else None
    def test_verified_lower_open_and_retreat_preserves_failed_probe(self):
        original_token=self.ctrl._r6_grasp_request
        self.ctrl.set_gripper(0.,wait_steps=2)
        self.assertIsNone(self.env._carry)
        self.assertEqual(self.env.data.ctrl[4],0.)
        self.assertLessEqual(self.env.r6_precarry_grasp_feedback["block_z_m"],.045)
        self.assertIsNotNone(self.ctrl._r6_provisional_retreat_pending)
        self.assertTrue(self.env.r6_navigation_blocked)
        self.assertTrue(self.ctrl.move_tool([.4,0.,.24]))
        success=self.env.r6_failed_probe_reset_success
        self.assertTrue(success["verified"])
        self.assertFalse(success["original_probe_passed"])
        self.assertTrue(success["original_probe_result_preserved"])
        self.assertIs(self.env._r6_failed_probe_reset_success_request,original_token)
        self.assertFalse(self.env.r6_navigation_blocked)
        self.assertIsNone(self.env.r6_failed_probe_reset_scope)
        self.assertGreater(self.env.r6_precarry_feedback_extra_count,0)
        self.assertEqual(self.env.r6_precarry_feedback_original_count,1)
    def test_no_completed_original_failed_probe_cannot_authorize_reset(self):
        self.env.r6_original_probe_evidence=None
        self.assertFalse(self.ctrl.set_gripper(0.,wait_steps=2))
        self.assertEqual(self.env.steps,0)
        self.assertEqual(self.env.data.ctrl[4],.05)
    def test_probe_success_is_never_relabelled_as_failed_reset(self):
        self.env.r6_original_probe_evidence["all_original_conditions_passed"]=True
        self.assertFalse(self.ctrl.set_gripper(0.,wait_steps=2))
        self.assertEqual(self.env.steps,0)
    def test_new_contact_loss_before_lowering_keeps_gripper_closed(self):
        self.env.lose_contact=True
        self.assertFalse(self.ctrl.set_gripper(0.,wait_steps=2))
        self.assertEqual(self.env.data.ctrl[4],.05)
        self.assertTrue(self.env.r6_navigation_blocked)
    def test_relative_geometry_drift_during_lowering_aborts_without_release(self):
        self.env.on_step=lambda env:setattr(env,"relative_d",.0185)
        self.assertFalse(self.ctrl.set_gripper(0.,wait_steps=2))
        self.assertEqual(self.env.data.ctrl[4],.05)
        self.assertTrue(self.env.r6_navigation_blocked)
        self.assertIsNone(self.env._carry)
    def test_no_ordinary_navigation_scope_can_read_provisional_descriptor(self):
        with self.assertRaises(ValueError):self.ctrl._r6_provisional_descriptor()
    def test_scope_timeout_never_opens_or_advances_more_motion(self):
        scope={"purpose":"failed_probe_vertical_low_support_reset","pick_request":self.ctrl._r6_grasp_request,
            "color":"red","started_time_s":-4.002,"phase":"lowering","gripper_command_m":.05}
        self.ctrl._r6_provisional_context=scope;self.env.r6_failed_probe_reset_scope=scope
        self.ctrl._r6_observe_provisional_reset()
        self.assertIsNotNone(self.env.r6_manipulation_abort_request)
        self.assertEqual(self.env.data.ctrl[4],.05)
        self.assertEqual(self.env.steps,0)
    def test_probe_contact_count_reuses_original_flags(self):
        self.env.r6_original_probe_evidence=None
        self.env._r6_original_probe_request_token=None
        self.ctrl._r6_feedback_stage="closed_before_probe"
        self.env.grasp_state("red")
        self.ctrl._r6_feedback_stage="probe_hold"
        for _ in range(150):
            state=self.env.grasp_state("red");self.ctrl._finger_contact_flags(state)
        self.env.grasp_state("red")
        evidence=self.env.r6_original_probe_evidence
        self.assertEqual(evidence["sample_count"],150)
        self.assertEqual(evidence["bilateral_samples"],150)
        self.assertEqual(evidence["bilateral_ratio"],1.)
        self.assertFalse(evidence["changes_probe_acceptance"])


class PostCloseSettleContracts(unittest.TestCase):
    """Actual R4/guard MRO with native leaves replaced by explicit no-physics fakes."""

    def setUp(self):
        from observation_ub4_9_r4 import R4NominalRecoveryMixin

        class Native(FakeEnv):
            def __init__(self):
                super().__init__()
                self.model.opt = SimpleNamespace(timestep=.002)
                self.native_queries = 0
                self.floor_supported = True
                self.block_z = .0295
                self.relative_d = .014
                self.partial = True
                self.reaction = .0014
                self.on_close = None
                self.on_move = None
                self.move_result = True
                self.move_exception = None
                self.query_exception = None
                self.extra_diagnostics = False
                self.last_move_kwargs = None
            def grasp_state(self, color):
                self.native_queries += 1
                if self.query_exception is not None:
                    raise self.query_exception
                z = self.block_z if self.floor_supported else self.tool[2] - self.relative_d
                contacts = ["finger_left_pad_g"] + ([] if self.partial else ["finger_right_pad_g"])
                return {"relative_pos": [0., 0., z - self.tool[2]], "relative_quat": [1., 0., 0., 0.],
                    "contacts": contacts, "touch": {"left": 1.005, "right": 0. if self.partial else .7},
                    "floor_contact": self.floor_supported, "grip_pos": self.tool.copy(),
                    "block_pos": [float("nan"), float("nan"), z]}

        class Env(guard.R6ManipulationEnvMixin, Native):
            pass

        class Leaf(FakeLeaf):
            def set_gripper(self, ratio, wait_steps=60):
                result = super().set_gripper(ratio, wait_steps=wait_steps)
                if ratio > 0. and wait_steps == 150:
                    self.env.tool[2] += self.env.reaction
                    if self.env.on_close:
                        self.env.on_close(self)
                return result  # The real native success return is None.
            def move_tool(self, target, *args, **kwargs):
                self.env.last_move_kwargs = dict(kwargs)
                if self.env.extra_diagnostics:
                    self._r4_pose_snapshot("red")
                if self.env.move_exception is not None:
                    raise self.env.move_exception
                if self.env.on_move:
                    self.env.on_move(self)
                if self.env.move_result is True:
                    result = super().move_tool(target, *args, **kwargs)
                else:
                    self.actual_targets.append(np.asarray(target).copy())
                    self.env.step(1)
                    result = self.env.move_result
                if self.env.extra_diagnostics:
                    self._r4_pose_snapshot("red")
                return result

        class Controller(guard.R6ManipulationControllerMixin, InterruptibleControllerMixin, R4NominalRecoveryMixin, Leaf):
            def _r6_sample(self):
                result = deepcopy(self.env.sample)
                result["time_s"] = self.env.data.time
                return result
            def _r6_geometry(self): return self.geometry
            def _r6_geometry_arguments(self): return {"fixture": True}

        self.env, self.ctrl = Env(), None
        self.ctrl = Controller(self.env)
        self.ctrl._r6_operation, self.ctrl._r6_target_color = "pick", "red"
        self.ctrl._r6_grasp_request = {"original_z_m": .034, "resolved_z_m": .0435,
            "original_probe_z_m": .069, "resolved_probe_z_m": .0785}
        self.ctrl._r6_feedback_stage = "open_approach"
        self.ctrl._r6_task_pick_calls = 1
        self.ctrl._r4_pick_context = {"session_id": 1, "color": "red", "target_xy_m": [.4, 0.],
            "nominal_grasp_z_m": .0435, "authorized_target_xy_m": [.4, 0.],
            "authorized_RGB_control_observation": None, "started_time_s": 0.,
            "last_attempt": None, "last_success": None}
        self.env.r6_task_context = {"target_color": "red", "trial_seq": 1,
            "mission_plan": {"color": "red", "drop_xy": [.6, .2]}, "zone_xy": (.6, .2)}
        self.assertIs(self.ctrl.move_tool([.4, 0., .0435]), True)
        self.ctrl.actual_targets.clear()
        self.env.native_queries = 0

    def close(self):
        return self.ctrl.set_gripper(1., wait_steps=150)

    def event(self):
        return [row for row in self.env.r6_manipulation_events if row["event"] == "postclose_settle_checked"][-1]

    def test_partial_pad_true_floor_one_settle_none_return_and_original_close_producer(self):
        self.assertIsNone(self.close())
        row = self.event()
        self.assertTrue(row["settle_passed"])
        self.assertEqual(row["move_attempts"], 1)
        self.assertEqual(row["control_query_attempts"], 2)
        self.assertEqual(row["control_queries_observed"], 2)
        self.assertEqual(row["existing_R4_diagnostic_queries"], 0)
        self.assertEqual(self.env.native_queries, 4)  # Original R4 close before/after plus two explicit control queries.
        self.assertEqual(self.env.last_move_kwargs["tol"], .0005)
        self.assertEqual(self.env.last_move_kwargs["n_seg"], 6)
        self.assertEqual(row["pre_settle_feedback"]["contacts"], ["finger_left_pad_g"])
        self.assertEqual(row["pre_settle_feedback"]["touch"]["right"], 0.)
        self.assertGreater(abs(row["pre_settle_feedback"]["relative_pos"][2]), .015)
        self.assertEqual(self.ctrl._r6_feedback_stage, "closed_before_probe")
        self.assertIsNone(getattr(self.env, "r6_precarry_close_snapshot", None))
        self.assertIsNone(getattr(self.env, "r6_original_probe_evidence", None))
        state = self.env.grasp_state("red")  # The unchanged native next statement owns this query.
        self.assertEqual(self.env.r6_precarry_close_snapshot["measurement_kind"], "reused_existing_grasp_state")
        self.assertEqual(self.env.r6_precarry_close_snapshot["additional_object_queries"], 0)
        self.assertEqual(state["grip_pos"][2], .0435)
        self.assertEqual(self.ctrl._r6_probe_samples, 0)
        self.assertIsNone(self.env._carry)
        self.assertIs(self.env.holding, False)

    def test_existing_diagnostics_are_counted_passively_and_not_inside_control_budget(self):
        self.env.extra_diagnostics = True
        self.close()
        row = self.event()
        self.assertEqual(row["existing_R4_diagnostic_queries"], 2)
        self.assertEqual(row["control_query_attempts"], 2)
        self.assertEqual(self.env.native_queries, 6)
        self.assertTrue(row["control_query_budget_does_not_include_existing_R4_or_other_native_diagnostics"])

    def test_original_probe_still_owns_35mm_150_samples_and_held_conditions(self):
        self.close()
        self.env.grasp_state("red")
        self.env.floor_supported, self.env.partial = False, False
        self.ctrl.move_tool([.4, 0., .0785])
        for _ in range(150):
            self.env.step()
            self.ctrl._finger_contact_flags(self.env.grasp_state("red"))
        self.env.grasp_state("red")
        evidence = self.env.r6_original_probe_evidence
        self.assertEqual(evidence["sample_count"], 150)
        self.assertEqual(evidence["bilateral_samples"], 150)
        self.assertTrue(evidence["all_original_conditions_passed"])
        self.assertFalse(evidence["changes_probe_acceptance"])

    def test_already_centered_keeps_native_path(self):
        self.env.block_z = .0305
        self.close()
        self.assertFalse(self.event()["settle_applied"])
        self.assertEqual(self.event()["control_query_attempts"], 1)
        self.assertEqual(len(self.ctrl.actual_targets), 0)

    def test_no_upward_reaction_keeps_native_path(self):
        self.env.reaction, self.env.block_z = .0001, .028
        self.close()
        self.assertFalse(self.event()["settle_applied"])

    def test_over_3mm_domain_keeps_native_path(self):
        self.env.reaction = .0031
        self.close()
        self.assertFalse(self.event()["settle_applied"])

    def test_nonfloor_known_state_keeps_native_path(self):
        self.env.floor_supported = False
        self.close()
        self.assertFalse(self.event()["settle_applied"])

    def test_no_actual_target_pad_keeps_native_path(self):
        original = self.env.grasp_state
        def query(color):
            state = original(color)
            state["contacts"] = []
            return state
        # Alter at the original native producer, keeping the real passive observer.
        native = type(self.env).__mro__[2]
        with patch.object(native, "grasp_state", lambda env, color: {
                "relative_pos": [0., 0., -.016], "relative_quat": [1.,0.,0.,0.],
                "contacts": [], "touch": {"left": 1., "right": 0.}, "floor_contact": True,
                "grip_pos": env.tool.copy(), "block_pos": [0.,0.,.0295]}):
            self.close()
        self.assertFalse(self.event()["settle_applied"])

    def test_latest_authorized_descent_xy_is_used_after_realign(self):
        self.ctrl._r4_pick_context["authorized_target_xy_m"] = [.41, .01]
        self.ctrl.move_tool([.41, .01, .0435])
        self.ctrl.actual_targets.clear()
        self.close()
        self.assertEqual(self.event()["target_xyz_m"], [.41, .01, .0435])
        self.assertEqual(self.ctrl.actual_targets[0].tolist(), [.41, .01, .0435])

    def test_only_once_per_exact_request(self):
        self.close()
        self.close()
        self.assertEqual(len([r for r in self.env.r6_manipulation_events if r["event"] == "postclose_settle_checked"]), 1)
        self.assertEqual(len(self.ctrl.actual_targets), 1)

    def test_tight_false_interrupts_nested_native_pick_before_probe_without_open_or_retract(self):
        self.env.move_result = False
        continuation = []
        def native_body():
            self.close()
            continuation.append("original_probe")
        self.assertIs(self.ctrl._r2_run_guarded("native_pick", native_body, False), False)
        self.assertEqual(continuation, [])
        self.assertEqual(self.env.data.ctrl[self.env.ctrl_grip], .05)
        self.assertIsNone(self.env._carry)
        self.assertIs(self.env.holding, False)
        self.assertEqual(len(self.ctrl.actual_targets), 1)
        self.assertFalse(self.env.r6_manipulation_abort_request["physical_safety_violation_observed"])
        self.assertFalse(self.ctrl._r6_retract_once(self.env.r6_manipulation_abort_request))
        self.assertEqual(len(self.ctrl.actual_targets), 1)
        self.assertEqual(self.ctrl._r6_feedback_stage, "closed_before_probe")
        self.assertIsNone(self.ctrl._r6_postclose_settle_scope)

    def test_postfloor_loss_stops_without_probe(self):
        self.env.on_move = lambda ctrl: setattr(ctrl.env, "floor_supported", False)
        with self.assertRaises(ExecutionInterrupted):
            self.ctrl._r2_operation_depth = 1
            self.close()
        self.assertFalse(self.event()["settle_passed"])
        self.assertEqual(self.event()["control_query_attempts"], 2)

    def test_unknown_holding_rejected_without_motion(self):
        self.env.on_close = lambda ctrl: setattr(ctrl.env, "holding", None)
        self.assertIs(self.close(), False)
        self.assertEqual(self.event()["move_attempts"], 0)

    def test_request_content_mutation_rejected(self):
        self.env.on_close = lambda ctrl: ctrl._r6_grasp_request.update(resolved_z_m=.0436)
        self.assertIs(self.close(), False)
        self.assertEqual(self.event()["control_query_attempts"], 0)

    def test_same_bytes_new_request_object_rejected(self):
        self.env.on_close = lambda ctrl: setattr(ctrl, "_r6_grasp_request", dict(ctrl._r6_grasp_request))
        self.assertIs(self.close(), False)
        self.assertEqual(self.event()["move_attempts"], 0)

    def test_mission_plan_mutation_rejected(self):
        self.env.on_close = lambda ctrl: ctrl.env.r6_task_context["mission_plan"].update(drop_xy=[.7,.2])
        self.assertIs(self.close(), False)
        self.assertEqual(self.event()["control_query_attempts"], 0)

    def test_same_bytes_new_plan_object_rejected(self):
        self.env.on_close = lambda ctrl: ctrl.env.r6_task_context.update(mission_plan=dict(ctrl.env.r6_task_context["mission_plan"]))
        self.assertIs(self.close(), False)
        self.assertEqual(self.event()["move_attempts"], 0)

    def test_wrong_mission_color_rejected_before_native_close(self):
        self.env.r6_task_context["target_color"] = "blue"
        self.assertIs(self.close(), False)
        self.assertEqual([x for x in self.env.commands if isinstance(x, tuple)], [])

    def test_nonfinite_feedback_and_bad_quaternion_fail_closed(self):
        native = type(self.env).__mro__[2]
        method = native.grasp_state
        for field, value in (("relative_pos", [0.,0.,float("nan")]), ("relative_quat", [0.,0.,0.,0.])):
            with self.subTest(field=field):
                self.setUp()
                def query(env, color):
                    state = method(env, color)
                    state[field] = value
                    return state
                with patch.object(type(self.env).__mro__[2], "grasp_state", query):
                    self.assertIs(self.close(), False)
                self.assertEqual(self.event()["move_attempts"], 0)

    def test_monotone_clock_checked_at_return(self):
        self.env.on_move = lambda ctrl: setattr(ctrl.env.data, "time", .001)
        self.assertIs(self.close(), False)
        self.assertFalse(self.event()["settle_passed"])

    def test_original_move_exception_identity_preserved_and_scope_cleaned(self):
        failure = ValueError("native leaf sentinel")
        self.env.move_exception = failure
        with self.assertRaises(ValueError) as caught:
            self.close()
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.ctrl._r6_feedback_stage, "closed_before_probe")
        self.assertIsNone(self.ctrl._r6_postclose_settle_scope)
        self.assertEqual(self.ctrl._r6_extra_grasp_query_depth, 0)

    def test_original_query_exception_identity_preserved_before_any_motion(self):
        failure = ValueError("original query sentinel")
        self.env.on_close = lambda ctrl: setattr(ctrl.env, "query_exception", failure)
        with self.assertRaises(ValueError) as caught:
            self.close()
        self.assertIs(caught.exception, failure)
        self.assertEqual(len(self.ctrl.actual_targets), 0)
        self.assertIsNone(self.ctrl._r6_postclose_settle_scope)

    def test_invalid_ratio_does_not_preempt_existing_higher_abort(self):
        request = {"reason": "state sentinel"}
        self.env.state_confidence_abort_request = request
        self.assertIs(self.ctrl.set_gripper("not numeric", wait_steps=150), False)
        self.assertIs(self.env.state_confidence_abort_request, request)
        self.assertEqual(self.env.native_queries, 0)
        self.assertEqual(len(self.env.commands), 1)  # Only the original safety stop.
        self.assertIsNone(self.env.r6_manipulation_abort_request)

    def test_original_preflight_exception_identity_preserved(self):
        failure = ValueError("original preflight sentinel")
        with patch.object(self.ctrl, "_r6_check_gripper_preflight", side_effect=failure):
            with self.assertRaises(ValueError) as caught:
                self.close()
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.env.native_queries, 0)

    def test_pick_call_or_session_change_during_move_is_rejected(self):
        for mutate in (lambda ctrl: setattr(ctrl, "_r6_task_pick_calls", 2),
                lambda ctrl: ctrl._r4_pick_context.update(session_id=2)):
            with self.subTest(mutate=mutate):
                self.setUp()
                self.env.on_move = mutate
                self.assertIs(self.close(), False)
                self.assertFalse(self.event()["settle_passed"])

    def test_higher_fault_during_motion_keeps_original_reason_and_prevents_retraction(self):
        request = {"reason": "original payload sentinel"}
        self.env.on_move = lambda ctrl: setattr(ctrl.env, "payload_abort_request", request)
        self.assertIs(self.close(), False)
        self.assertIs(self.env.payload_abort_request, request)
        self.assertIsNone(self.env.r6_manipulation_abort_request)
        self.assertEqual(len(self.ctrl.actual_targets), 1)
        self.assertIsNone(self.ctrl._r6_postclose_settle_scope)

    def test_recursive_closure_does_not_issue_second_gripper_command(self):
        self.env.on_move = lambda ctrl: ctrl.set_gripper(1., wait_steps=150)
        self.assertIs(self.close(), False)
        self.assertEqual(len([x for x in self.env.commands if isinstance(x, tuple)]), 1)

    def test_original_geometry_fault_cannot_retract_unverified_closed_object(self):
        self.env.on_close = lambda ctrl: setattr(ctrl.geometry, "passed", False)
        self.assertIs(self.close(), False)
        request = self.env.r6_manipulation_abort_request
        self.assertEqual(request["reason"], "unsafe_manipulation_segment")
        self.assertTrue(request["unverified_closed_postclose_settle"])
        self.assertEqual(len(self.ctrl.actual_targets), 0)

    def test_native_non150_closure_has_no_new_queries_or_settle(self):
        self.assertIsNone(self.ctrl.set_gripper(1., wait_steps=60))
        self.assertEqual(self.env.native_queries, 2)
        self.assertEqual(len(self.ctrl.actual_targets), 0)


def static(output):
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(GuardContracts),
        unittest.defaultTestLoader.loadTestsFromTestCase(ProvisionalResetContracts),
        unittest.defaultTestLoader.loadTestsFromTestCase(PostCloseSettleContracts)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"schema_version": 1, "role": "R6_manipulation_guard_pure_contracts_not_physics",
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("manipulation_guard_r6.py", Path(__file__).name)},
        "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "passed": result.wasSuccessful(), "robot_simulations_run": 0}
    if output:
        path = ROOT / output
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(report, ensure_ascii=True))
    return report["passed"]


def stress(trace_path, output):
    """Explicit one-contact fixture, scheduled serially by the root agent."""
    import mujoco
    import main_ub4_9_r6 as release
    from manipulation_geometry_r6 import snapshot_proprioception
    from manipulation_observation_r6 import record_observations
    from payload_geometry_state_r6 import record_existing_grasp_state
    trace_path = Path(trace_path).resolve()
    path = (ROOT / output).resolve()
    if ROOT not in path.parents or path.exists():
        raise ValueError("Use a fresh output report within the project")
    diagnosis_audit_path = trace_path.with_name("diagnostic_audit.json")
    diagnosis_audit = json.loads(diagnosis_audit_path.read_text(encoding="utf-8"))
    if (diagnosis_audit.get("observer_nonperturbation_and_coverage_accepted") is not True
            or diagnosis_audit["reference_comparison"].get("common_decision_physics_equal") is not True):
        raise ValueError("Contact fixture must come from an accepted exact-trajectory diagnosis")
    frozen_expected = diagnosis_audit["source_before"]["observed_source_sha256"]
    frozen_before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in frozen_expected}
    if frozen_before != frozen_expected:
        raise ValueError("Original frozen dependency identity changed")
    trace_bytes = trace_path.read_bytes()
    trace = json.loads(trace_bytes)
    frame, first_pair, selection_checks = select_red_place_contact_fixture(trace)
    source_names = ("validate_manipulation_guard_r6.py", "manipulation_guard_r6.py",
        "manipulation_geometry_r6.py", "manipulation_observation_r6.py", "payload_geometry_state_r6.py",
        "main_ub4_9_r6.py", "task_manipulation_r6.py")
    source_before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names}
    env = release.R6SimEnv(render=False, carry_mode="physical", operation_hold="brake")
    try:
        # Fixture initialization only. No state write/teleport is used by the
        # guard or its retreat. This is not a fresh task/grasp success claim.
        env.data.qpos[:] = frame["all_qpos"]
        env.data.qvel[:] = frame["all_qvel"]
        env.data.ctrl[:] = frame["all_ctrl"]
        env.data.time = 0.
        mujoco.mj_forward(env.model, env.data)
        env.r6_observation_fixture_authorized = True
        record_observations(env, {color: point[:2] for color, point in frame["block_xyz_world_m"].items()},
            source="recorded_fixture")
        tool = env.tool_pos()
        state = env.grasp_state("red")
        env._carry = ("red", tuple(np.asarray(state["block_pos"]) - tool),
            np.asarray(env.data.xquat[env.block_ids["red"]]).copy())
        record_existing_grasp_state(env, "red", state)
        env._active_payload_transport = {"color": "red", "carry_mode": "physical",
            "initial_relative_pos_m": list(state["relative_pos"]),
            "initial_relative_quat": list(state["relative_quat"]),
            "samples": 0, "bilateral_contact_samples": 0, "floor_contact_while_tool_high_samples": 0,
            "max_relative_translation_drift_m": 0., "max_relative_rotation_drift_deg": 0.,
            "max_grip_center_distance_m": 0., "drop_event": False}
        env.holding = True
        ctrl = release.R6Controller(env)
        ctrl._r6_target_color, ctrl._r6_operation = "red", "stress_unexpected_contact"
        original_carry, original_grip = env._carry, float(env.data.ctrl[env.ctrl_grip])
        before = snapshot_proprioception(env)
        steps_before = env._step_count
        # Deliberately exercise the feedback gate instead of preflight: an
        # unexpected obstacle is already touching at the fixture's first step.
        result = ctrl._r2_run_guarded("stress_unexpected_contact", lambda: ctrl.env.step(1), False)
        events = ctrl.r6_manipulation_summary()
        interrupts = [row for row in env.r2_execution_events if row.get("reason") == "r6_manipulation_abort"]
        known_retraction = [row for row in events["events"] if row["event"] == "verified_retraction_finished"]
        detected = [row for row in events["events"] if row["event"] == "manipulation_guard_latched"]
        safe_terminal = bool(env.r6_manipulation_abort_request is not None and env.r6_navigation_blocked)
        verified_retreat = bool(known_retraction and known_retraction[-1]["verified"] is True)
        reset_blocked = False
        try: ctrl.recover_for_retry("red", .06)
        except guard.R6ManipulationBlocked: reset_blocked = True
        checks = {"first_physical_step_detected": bool(detected and detected[0]["time_s"] <= .002 + 1e-12),
            "no_original_descent_continuation": result is False,
            "interruption_stops_at_same_detected_step": bool(interrupts and all(
                row["additional_steps_after_detection"] == 0 for row in interrupts)),
            "payload_registration_identity_preserved": env._carry is original_carry,
            "gripper_command_preserved": float(env.data.ctrl[env.ctrl_grip]) == original_grip,
            "verified_retreat_or_latched_safe_stop": verified_retreat or safe_terminal,
            "legacy_reset_release_blocked": reset_blocked}
        source_after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names}
        frozen_after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in frozen_expected}
        checks.update(fixture_selection_passed=all(selection_checks.values()),
            source_unchanged=source_before == source_after,
            frozen_dependencies_unchanged=frozen_expected == frozen_before == frozen_after,
            reference_trace_sha256_unchanged=hashlib.sha256(trace_path.read_bytes()).hexdigest() == hashlib.sha256(trace_bytes).hexdigest())
        report = {"schema_version": 2, "role": "R6_runtime_contact_stress_fixture_not_task_or_holdout",
            "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
            "source_before": source_before, "source_after": source_after,
            "original_diagnosis_audit_sha256": hashlib.sha256(diagnosis_audit_path.read_bytes()).hexdigest(),
            "original_diagnosis_common_decision_physics_sha256": diagnosis_audit["reference_comparison"]["common_actual_sha256"],
            "frozen_dependencies_before": frozen_before, "frozen_dependencies_after": frozen_after,
            "fixture_selection_checks": selection_checks,
            "fixture_selected_pair_begin": first_pair,
            "verified_retraction_observed": verified_retreat, "latched_safe_terminal_observed": safe_terminal,
            "closed_loop_recovery_demonstrated": verified_retreat,
            "fixture_source_time_s": frame["time_s"],
            "fixture_initialization_writes_state": True, "guard_or_retreat_teleports_state": False,
            "fixture_obstacle_source": "known_recorded_fixture_geometry_not_RGB_task_localization",
            "before_proprioception": guard._plain(before), "physics_steps_including_retreat": env._step_count - steps_before,
            "checks": checks, "passed": all(checks.values()), "manipulation_guard": events,
            "parent_interruption_events": env.r2_execution_events,
            "new_holdout_samples": 0, "native_task_qualification_claimed": False}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(guard._plain(report), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        print(json.dumps({"passed": report["passed"], "checks": checks, "output": str(path)}, ensure_ascii=True))
        return report["passed"]
    finally:
        env.close_visual()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pure = sub.add_parser("static"); pure.add_argument("--output")
    actual = sub.add_parser("stress")
    actual.add_argument("--trace", required=True); actual.add_argument("--output", required=True)
    args = parser.parse_args()
    return 0 if (static(args.output) if args.command == "static" else stress(args.trace, args.output)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
