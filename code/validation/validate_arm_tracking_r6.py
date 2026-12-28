"""Arm feedforward contracts and an explicit serial fixed-pose experiment.

``static`` never steps physics. ``pose`` creates two separate known fixtures,
with original and compensated servos; it is not a task/holdout experiment.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

import arm_tracking_r6 as tracking
from execution_safety_ub4_9_r2 import ExecutionInterrupted


ROOT = Path(__file__).resolve().parent


class FakeEnv:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string((ROOT / "scene.xml").read_text(encoding="utf-8"))
        self.arm_joint_ids = [self.model.joint(f"j{i}").id for i in range(4)]
        self.ctrl_arm = [self.model.actuator(f"a_j{i}").id for i in range(4)]
        self.arm_qpos_idx = [int(self.model.jnt_qposadr[j]) for j in self.arm_joint_ids]
        self.arm_dof_idx = [int(self.model.jnt_dofadr[j]) for j in self.arm_joint_ids]
        self.gripper_qpos_idx = [int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in ("gripper_l", "gripper_r")]
        self.data = SimpleNamespace(time=0., qpos=self.model.qpos0.copy(), qvel=np.zeros(self.model.nv),
            ctrl=np.zeros(self.model.nu), qfrc_bias=np.zeros(self.model.nv), warning=None)
        self.data.qpos[self.arm_qpos_idx] = 0.
        self.tool = np.array([.4, 0., .044])
        self.stops = 0
        self.parent_abort = None
        self.parent_reached = True
        self.geometry_passed = True
    def stop_wheels(self): self.stops += 1
    def qpos_arm(self): return self.data.qpos[self.arm_qpos_idx].copy()
    def tool_pos(self): return self.tool.copy()


class Parent:
    def __init__(self, env): self.env = env
    def _r2_abort_reason(self): return self.env.parent_abort
    def _r2_stop_normal_motion(self): self._set_arm_ctrl(self.env.qpos_arm())
    def _wait_reach(self, target, timeout=8., tol=.015):
        self.last_wait = {"target": list(target), "timeout": timeout, "tol": tol}
        return self.env.parent_reached
    def move_tool(self, target, *args, **kwargs):
        self.last_forwarded_target = list(target)
        return getattr(self.env, "parent_move_returned", True)
    def _r6_latch(self, reason, **details):
        self.env.r6_manipulation_abort_request = {"reason": reason, **details}
    def _r2_check_execution_event(self):
        if getattr(self.env, "r6_manipulation_abort_request", None):
            raise ExecutionInterrupted("fixture whole-action interruption")
    def _r6_geometry_arguments(self): return {}
    def _r6_geometry(self):
        return SimpleNamespace(inspect=lambda **kwargs: {"passed": self.env.geometry_passed,
            "reason": "fixture", "floor_gap_m": .014, "minimum_slack_m": .002, "closest_pair": None})


class Controller(tracking.GravityCompensatedArmMixin, Parent):
    pass


class Contracts(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.ctrl = Controller(self.env)
    def bias(self, values): self.env.data.qfrc_bias[self.env.arm_dof_idx] = values
    def test_actual_scene_metadata_is_verified_position_servo(self):
        self.assertIsNotNone(self.ctrl._arm_metadata)
        self.assertEqual(self.ctrl._arm_metadata["kp"], [220., 280., 240., 150.])
        self.assertEqual(self.ctrl._arm_metadata["force_range"], [[-12.,12.],[-28.,28.],[-20.,20.],[-7.,7.]])
    def test_zero_bias_retains_nominal_reference(self):
        self.ctrl._set_arm_ctrl(np.zeros(4))
        np.testing.assert_array_equal(self.env.data.ctrl[self.env.ctrl_arm], np.zeros(4))
    def test_positive_bias_sign_and_joint_mapping(self):
        self.bias([1., 3., 2., .5])
        self.ctrl._set_arm_ctrl(np.zeros(4))
        np.testing.assert_allclose(self.env.data.ctrl[self.env.ctrl_arm], np.array([1.,3.,2.,.5]) / [220.,280.,240.,150.])
    def test_negative_bias_uses_negative_compensation(self):
        self.bias([-1.,-3.,-2.,-.5])
        self.ctrl._set_arm_ctrl(np.zeros(4))
        self.assertTrue(np.all(self.env.data.ctrl[self.env.ctrl_arm] < 0.))
    def test_nonunit_gear_is_rejected_instead_of_wrong_formula(self):
        self.env.model.actuator_gear[self.env.ctrl_arm[0], 0] = 2.
        with self.assertRaises(ValueError): tracking.actuator_metadata(self.env)
    def test_wrong_affine_bias_is_rejected(self):
        self.env.model.actuator_biasprm[self.env.ctrl_arm[1], 1] = -1.
        with self.assertRaises(ValueError): tracking.actuator_metadata(self.env)
    def test_model_change_during_control_latches_and_does_not_write(self):
        self.env.data.ctrl[:] = .01
        before = self.env.data.ctrl.copy()
        self.env.model.actuator_gainprm[self.env.ctrl_arm[0], 0] += 1.
        with self.assertRaises(ExecutionInterrupted): self.ctrl._set_arm_ctrl(np.zeros(4))
        np.testing.assert_array_equal(self.env.data.ctrl, before)
        self.assertTrue(self.env.r6_navigation_blocked)
        self.assertEqual(self.env.r6_manipulation_abort_request["reason"], "arm_tracking_abort")
    def test_nonfinite_bias_fails_closed(self):
        self.bias([0., np.nan, 0., 0.])
        with self.assertRaises(ExecutionInterrupted): self.ctrl._set_arm_ctrl(np.zeros(4))
        self.assertIsNotNone(self.env.arm_tracking_abort_request)
    def test_numerical_state_preempts_feedforward(self):
        self.env.data.qpos[0] = np.nan
        before = self.env.data.ctrl.copy()
        with self.assertRaisesRegex(ExecutionInterrupted, "numerical_state_abort"):
            self.ctrl._set_arm_ctrl(np.zeros(4))
        np.testing.assert_array_equal(self.env.data.ctrl, before)
    def test_bias_offset_has_explicit_bound(self):
        self.bias([100., 100., 100., 100.])
        self.ctrl._set_arm_ctrl(np.zeros(4))
        self.assertTrue(np.all(np.abs(self.env.data.ctrl[self.env.ctrl_arm]) <= .05 + 1e-12))
        self.assertEqual(self.ctrl.arm_tracking_summary()["bias_offset_clip_count"], [1,1,1,1])
    def test_force_budget_includes_velocity_damping(self):
        self.env.data.qvel[self.env.arm_dof_idx] = .4
        self.bias([1., 3., 2., .5])
        self.ctrl._set_arm_ctrl(np.ones(4))
        meta = self.ctrl._arm_metadata
        force = np.asarray(meta["kp"]) * self.env.data.ctrl[self.env.ctrl_arm] - np.asarray(meta["kv"]) * .4
        self.assertTrue(np.all(force <= np.asarray(meta["force_range"])[:,1] + 1e-9))
        self.assertTrue(np.all(force >= np.asarray(meta["force_range"])[:,0] - 1e-9))
    def test_joint_and_ctrl_limits_are_preserved(self):
        self.ctrl._set_arm_ctrl(np.full(4, 100.))
        command = self.env.data.ctrl[self.env.ctrl_arm]
        self.assertTrue(np.all(command <= np.asarray(self.ctrl._arm_metadata["legal_upper"])))
        self.assertTrue(np.all(command >= np.asarray(self.ctrl._arm_metadata["legal_lower"])))
    def test_holding_measured_pose_keeps_gravity_support(self):
        self.bias([0.,3.,2.,.5])
        self.ctrl._r2_stop_normal_motion()
        self.assertGreater(self.env.data.ctrl[self.env.ctrl_arm[1]], 0.)
    def test_invalid_state_stop_never_recurses_into_compensation(self):
        self.env.data.qpos[0] = np.nan
        self.ctrl._r2_stop_normal_motion()
        self.assertEqual(self.env.stops, 1)
        self.assertEqual(self.ctrl.arm_tracking_summary()["control_calls"], 0)
    def test_old_abort_priority_is_retained(self):
        self.env.parent_abort = ("state_confidence_abort", "old")
        self.env.arm_tracking_abort_request = {"reason": "new"}
        self.assertEqual(self.ctrl._r2_abort_reason(), self.env.parent_abort)
    def test_compensation_does_not_mutate_state_or_model(self):
        before = (self.env.data.qpos.copy(), self.env.data.qvel.copy(), tracking.actuator_metadata(self.env))
        self.bias([1.,3.,2.,.5]); self.ctrl._set_arm_ctrl(np.zeros(4))
        np.testing.assert_array_equal(before[0], self.env.data.qpos)
        np.testing.assert_array_equal(before[1], self.env.data.qvel)
        self.assertEqual(before[2], tracking.actuator_metadata(self.env))
    def critical(self):
        self.ctrl._r6_grasp_request = {"resolved_z_m": .044}
        self.ctrl._r6_operation = "pick"
    def test_resolved_grasp_uses_strict_tracking_tolerance(self):
        self.critical()
        self.assertTrue(self.ctrl._wait_reach([.4,0.,.044], tol=.012))
        self.assertAlmostEqual(self.ctrl.last_wait["tol"], .0015)
        self.assertEqual(self.ctrl.arm_tracking_summary()["critical_pose_passes"], 1)
    def test_failed_critical_tracking_cannot_be_coarse_false(self):
        self.critical(); self.env.tool[2] = .0362
        with self.assertRaises(ExecutionInterrupted): self.ctrl._wait_reach([.4,0.,.044], tol=.012)
        self.assertEqual(self.env.r6_manipulation_abort_request["reason"], "critical_arm_tracking_or_geometry_failed")
    def test_failed_critical_geometry_cannot_continue_to_close(self):
        self.critical(); self.env.geometry_passed = False
        with self.assertRaises(ExecutionInterrupted): self.ctrl._wait_reach([.4,0.,.044], tol=.012)
    def test_normal_motion_tolerance_is_unchanged(self):
        self.ctrl._wait_reach([.4,0.,.24], tol=.012)
        self.assertAlmostEqual(self.ctrl.last_wait["tol"], .012)
    def placement(self):
        from validate_manipulation_guard_r6 import place_request_fixture
        request = place_request_fixture(self.ctrl, xy=(.4, 0.))
        self.env.tool = np.array([.4, 0., request["resolved_z_m"]])
        return request
    def test_resolved_placement_uses_strict_tracking_and_actual_geometry(self):
        request = self.placement()
        self.assertTrue(self.ctrl._wait_reach([.4, 0., request["resolved_z_m"]], tol=.012))
        self.assertAlmostEqual(self.ctrl.last_wait["tol"], .0015)
        row = self.ctrl.arm_tracking_summary()["critical_pose_examples"][-1]
        self.assertEqual(row["stage"], "place")
        self.assertEqual(row["nominal_target_m"], [.4, 0., request["resolved_z_m"]])
        self.assertTrue(row["geometry_passed"])
    def test_resolved_place_statistics_use_actual_reference_not_frozen52(self):
        request = self.placement()
        original = [.4, 0., .052]
        self.assertTrue(self.ctrl.move_tool(original))
        row = self.ctrl.arm_tracking_summary()["tracking_examples"][-1]
        self.assertEqual(row["requested_tool_target_m"], original)
        self.assertEqual(row["nominal_tool_target_m"], [.4, 0., request["resolved_z_m"]])
        self.assertAlmostEqual(row["tracking_error_m"], 0.)
        self.assertEqual(original, [.4, 0., .052])
    def test_resolved_place_failed_motion_is_not_reported_as_success(self):
        self.placement(); self.env.parent_move_returned = False
        self.assertFalse(self.ctrl.move_tool([.4, 0., .052]))
        row = self.ctrl.arm_tracking_summary()["tracking_examples"][-1]
        self.assertFalse(row["motion_returned_true"])
        self.assertEqual(self.ctrl.arm_tracking_summary()["successful_move_observations"], 0)
    def test_placement_geometry_failure_cannot_continue_to_release(self):
        request = self.placement(); self.env.geometry_passed = False
        with self.assertRaises(ExecutionInterrupted):
            self.ctrl._wait_reach([.4, 0., request["resolved_z_m"]], tol=.012)
        self.assertEqual(self.env.r6_manipulation_abort_request["reason"], "critical_arm_tracking_or_geometry_failed")
    def test_wait_cannot_silently_accept_unresolved52_or_another_drop(self):
        for point in ([.4, 0., .052], [.4000000001, 0., .068]):
            self.env = FakeEnv(); self.ctrl = Controller(self.env)
            self.placement()
            with self.assertRaises(ExecutionInterrupted): self.ctrl._wait_reach(point, tol=.012)
            self.assertFalse(hasattr(self.ctrl, "last_wait"))
    def test_invalid_or_missing_active_place_request_prevents_forwarding(self):
        for invalid in (None, {"color": "blue"}):
            self.env = FakeEnv(); self.ctrl = Controller(self.env)
            self.ctrl._r6_operation, self.ctrl._r6_target_color = "place", "red"
            self.ctrl._r6_place_request = invalid
            with self.assertRaises(ExecutionInterrupted): self.ctrl.move_tool([.4, 0., .052])
            self.assertFalse(hasattr(self.ctrl, "last_forwarded_target"))
    def test_high_place_wait_and_nonplace_stale_token_retain_normal_tolerance(self):
        self.placement()
        self.ctrl._wait_reach([.1, .2, .24], tol=.012)
        self.assertAlmostEqual(self.ctrl.last_wait["tol"], .012)
        self.ctrl._r6_operation = "pick"
        self.ctrl._r6_place_request = {"invalid_stale": True}
        self.ctrl._wait_reach([.4, 0., .052], tol=.012)
        self.assertAlmostEqual(self.ctrl.last_wait["tol"], .012)
    def test_summary_explicitly_labels_model_based_compensation(self):
        row = self.ctrl.arm_tracking_summary()
        self.assertFalse(row["force_caps_changed"])
        self.assertFalse(row["model_parameters_changed"])
        self.assertTrue(row["actuator_metadata_unchanged"])
        self.assertIn("MuJoCo", row["bias_source"])


def hashes(names):
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def save(path, value):
    path = (ROOT / path).resolve()
    if ROOT not in path.parents or path.exists(): raise ValueError("Use a fresh project output")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")


def static(output):
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    report = {"schema_version":1,"role":"arm_feedforward_pure_contracts_no_physics_steps",
        "source_sha256": hashes(("arm_tracking_r6.py", Path(__file__).name)),
        "tests":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
        "passed":result.wasSuccessful(),"physics_steps":0}
    if output: save(output, report)
    print(json.dumps(report)); return report["passed"]


def pose(output):
    import main_ub4_9_r6 as release
    from manipulation_geometry_r6 import ManipulatorGeometry, snapshot_proprioception, GRASP_TOOL_Z
    from manipulation_observation_r6 import record_observations
    source_names = ("arm_tracking_r6.py", Path(__file__).name, "main_ub4_9_r6.py",
        "manipulation_guard_r6.py", "manipulation_geometry_r6.py", "manipulation_observation_r6.py",
        "payload_geometry_state_r6.py")
    if (ROOT / output).exists(): raise FileExistsError(output)
    before = hashes(source_names)
    rows=[]
    for label, env_type, ctrl_type in (("original_position_servo",release.parent.R5SimEnv,release.parent.R5Controller),
            ("bounded_bias_feedforward",release.R6SimEnv,release.R6Controller)):
        env=env_type(render=False,carry_mode="physical",operation_hold="brake")
        try:
            xy=np.asarray([-.50,-.80]); cube_positions={"red":xy.tolist(),"blue":[.25,-.55],"yellow":[-.55,-.25]}
            # One known bench fixture initialization, not a task localization.
            for color, position in cube_positions.items():
                env.data.qpos[env.block_qpos[color]]=np.asarray([*position,.03,1.,0.,0.,0.])
                env.data.qvel[env.block_qvel[color]]=0.
            mujoco.mj_forward(env.model,env.data)
            env.step(200)
            env.r6_observation_fixture_authorized=True
            env.r6_observation_refresh_callback=None
            record_observations(env,cube_positions,source="recorded_fixture")
            ctrl=ctrl_type(env)
            metadata_before=actuator_metadata_local=tracking.actuator_metadata(env)
            if label=="bounded_bias_feedforward":
                ctrl._r6_target_color="red";ctrl._r6_operation="pick"
                ctrl._r6_grasp_request={"resolved_z_m":GRASP_TOOL_Z,"original_z_m":.034,
                    "original_probe_z_m":.069,"resolved_probe_z_m":GRASP_TOOL_Z+.035}
            high=ctrl.move_tool([*xy,.34],n_seg=8)
            low=ctrl.move_tool([*xy,GRASP_TOOL_Z],n_seg=6,tol=.012) if high else False
            geometry=ManipulatorGeometry(env.model)
            inspection=geometry.inspect(proprioception=snapshot_proprioception(env),observed_obstacles=cube_positions,
                allowed_target="red",clearance_m=.012,floor_clearance_m=.002)
            target_pairs=[row for row in inspection.get("pairs",[]) if row["pair"]["obstacle"]=="block_red_g"
                and row["pair"]["moving_geom"] in {"wrist_joint_g","wrist_g","palm_g"}]
            tool=np.asarray(env.tool_pos(),float)
            rows.append({"method":label,"high_motion_returned_true":high is True,"low_motion_returned_true":low is True,
                "target_xyz_m":[*xy.tolist(),GRASP_TOOL_Z],"actual_tool_xyz_m":tool.tolist(),
                "tool_error_m":float(np.linalg.norm(tool-np.asarray([*xy,GRASP_TOOL_Z]))),
                "floor_gap_m":inspection.get("floor_gap_m"),"geometry_passed":inspection.get("passed") is True,
                "wrist_palm_target_pairs":target_pairs,"model_arm_metadata_unchanged":tracking.actuator_metadata(env)==metadata_before,
                "model_arm_metadata":actuator_metadata_local,
                "tracking":ctrl.arm_tracking_summary() if hasattr(ctrl,"arm_tracking_summary") else None})
        finally:env.close_visual()
    after=hashes(source_names)
    candidate=rows[1]
    checks={"source_unchanged":before==after,"same_original_arm_model":rows[0]["model_arm_metadata"]==candidate["model_arm_metadata"],
        "both_keep_original_parameters":all(row["model_arm_metadata_unchanged"] for row in rows),
        "candidate_is_compensated":bool(candidate["tracking"] and candidate["tracking"]["control_calls"]>0),
        "candidate_reaches_low_pose":candidate["low_motion_returned_true"],
        "candidate_tool_error_within_1_5mm":candidate["tool_error_m"]<.0015,
        "candidate_full_geometry_passes":candidate["geometry_passed"],
        "candidate_wrist_palm_12mm":bool(candidate["wrist_palm_target_pairs"]) and all(row["gap_m"]>=.012 for row in candidate["wrist_palm_target_pairs"]),
        "candidate_floor_2mm":candidate["floor_gap_m"] is not None and candidate["floor_gap_m"]>=.002}
    report={"schema_version":1,"role":"known_fixed_arm_pose_comparison_not_task_or_holdout",
        "source_before":before,"source_after":after,"new_holdout_samples":0,
        "fixture_initializes_known_cube_pose":True,"model_or_force_caps_changed":False,
        "rows":rows,"checks":checks,"passed":all(checks.values())}
    save(output,report);print(json.dumps({"passed":report["passed"],"checks":checks}));return report["passed"]


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    pure=sub.add_parser("static");pure.add_argument("--output")
    actual=sub.add_parser("pose");actual.add_argument("--output",required=True)
    args=parser.parse_args()
    return 0 if (static(args.output) if args.command=="static" else pose(args.output)) else 1


if __name__=="__main__":raise SystemExit(main())
