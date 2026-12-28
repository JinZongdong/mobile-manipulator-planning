"""D native-dispatch/guard contracts: private model + fake plant, no physics."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
from dataclasses import asdict, replace
import argparse
import hashlib
import json
import math
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import nav
from sim import SimEnv
from nav_ub4_9_r5 import R5GridMap
from execution_navigation_ub4_9_r5 import R5KinematicDriver
from nav_ub4_9_r2 import RouteSpeedContract
from manipulation_observation_r6 import record_observations
from validate_nav_phase_lattice_r6 import profile
import legacy_body_axis_exit_r6 as d

ROOT = Path(__file__).resolve().parent
START = (-.6786082671358143, .1848943235103277)
YAW = .673693580111777
GOAL = (-.692521571369126, -.10815253598302585)
POSITIONS = {"red": (-.27252157136912597, -.1081525359830259),
    "blue": (-.4501975638095794, .4692919855980379),
    "yellow": (-.4504254057807169, .6592818572527486)}
START175 = (-.8279506845014559, .2292475955994233)
YAW175 = 2.4406803165881676
GOAL175 = (.8528103402232383, -.29625751802971056)
POSITIONS175 = {"red": (-.5410686302473324, .4825612173857978),
    "blue": (-.4417433353284256, .4634557259303599),
    "yellow": (.5558254921248885, .0007273300686394812)}
START173 = (-.7128091162048389, .3826834765704831)
YAW173 = 2.7681655879882396
GOAL173 = (-.8402748240018383, .41272018672946503)
POSITIONS173 = {"red": (.8870228209868057, -.5225037859249306),
    "blue": (-.8402748240018382, .832720186729465),
    "yellow": (-.4508371483730223, .6595517518993336)}


class OriginalFault(RuntimeError): pass


class Plant:
    """Explicit ideal command-integration fixture, never a MuJoCo simulation."""
    def __init__(self, *, start=START, yaw=YAW, positions=POSITIONS):
        self.model = mujoco.MjModel.from_xml_string((ROOT / "scene.xml").read_text(encoding="utf-8"))
        self.data = mujoco.MjData(self.model)
        SimEnv._resolve_ids(self)
        self.data.qpos[self.chassis_qpos] = [*start, -.01, math.cos(yaw / 2.), 0., 0., math.sin(yaw / 2.)]
        self.data.qpos[self.gripper_qpos_idx] = 0.
        self.data.qpos[self.arm_qpos_idx] = [.0035191717988761933, -1.10323989065557, 2.353024126853262, -1.2492475388981463]
        self.data.time = 238.2520000004095
        mujoco.mj_kinematics(self.model, self.data)
        self._step_count = 0
        self._carry, self.holding = None, False
        self.cmd = (0., 0.); self.requests = []; self.step_calls = []
        self.step_hook = None; self.refresh_calls = 0
        self.fixture_positions = deepcopy(positions)
        self.r6_task_context = {"target_color": "red", "trial_seq": 3, "mission_plan": {"color": "red", "fixture": True},
            "zone_xy": (-.45, .55), "args": SimpleNamespace(no_render=True)}
        self.execution_safety_controller = SimpleNamespace(env=self, _r2_abort_reason=lambda: None,
            _r2_operation_depth=0, _r2_recovery_depth=0, _r4_reveal_depth=0)
        self.refresh()
        self.r6_observation_refresh_callback = self.refresh

    chassis_pose = SimEnv.chassis_pose
    chassis_xy = SimEnv.chassis_xy
    chassis_yaw = SimEnv.chassis_yaw
    arm_base_world = SimEnv.arm_base_world
    def chassis_yaw_rate(self): return float(self.data.qvel[self.chassis_qvel.stop - 1])
    def tool_pos(self): return self.data.site_xpos[self.grip_site_id].copy()
    def ensure_chassis_released(self): return False
    def refresh(self):
        self.refresh_calls += 1
        record_observations(self, self.fixture_positions, source="ground_truth")
    def stop_wheels(self):
        self.cmd = (0., 0.); self.data.ctrl[self.ctrl_wheels] = 0.
        self.data.qvel[self.chassis_qvel] = 0.
    def set_wheel_vel(self, v_lin, v_ang):
        self.cmd = (float(v_lin), float(v_ang)); self.requests.append(self.cmd)
        self.data.ctrl[self.ctrl_wheels] = [v_lin - v_ang, v_lin + v_ang] * 2
    def step(self, n=1):
        self.step_calls.append(int(n))
        for _ in range(int(n)):
            dt = float(self.model.opt.timestep)
            x, yaw = self.chassis_pose(); v, w = self.cmd
            yaw += w * dt
            x[0] += v * math.cos(yaw) * dt; x[1] += v * math.sin(yaw) * dt
            self.data.qpos[self.chassis_qpos] = [*x, math.cos(yaw / 2.), 0., 0., math.sin(yaw / 2.)]
            self.data.qvel[self.chassis_qvel] = [v * math.cos(yaw), v * math.sin(yaw), 0., 0., 0., w]
            self.data.time += dt; self._step_count += 1
            if self.step_hook is not None: self.step_hook(self)
    def dynamics_snapshot(self): raise AssertionError("Guard must not resample feedback")
    def grasp_state(self, *args): raise AssertionError("Guard must not query a grasp")
    def block_pos(self, *args): raise AssertionError("No control object-world query")


class Environment(d.LegacyExitEnvMixin, Plant): pass
class Grid(d.BodyAxisLegacyEscapeMixin, R5GridMap): pass


class NativeParent(nav.KinematicDriver):
    def __init__(self, env, grid):
        super().__init__(env, grid, tracking_mode="stopgo", planner_mode="ustable")
        env.r6_driver = self
        self.route_speed_contract = None; self.feedback_speed_scale = 1.
        self._speed_profile_limits = (.18, .65); self.contract_index = 0
        self.parent_final_returns = []; self.recovery_calls = 0
    def _r2_motion_entry_rejected(self): return False
    def _r5_current_speed_contract_matches(self):
        return R5KinematicDriver._r5_current_speed_contract_matches(self)
    def nominal_motion_limits(self, holding=None): return .18, .65
    def _recover_from_safety_replan(self):
        self.recovery_calls += 1; self.env.step(75)
    def bind_contract(self):
        self.contract_index += 1
        scale = self.gmap.last_plan_info.get("recommended_speed_scale", 1.)
        self.planning_speed_scale = scale
        self.route_speed_contract = RouteSpeedContract(self.contract_index, False, .18, .65, scale, 1., 1., .18 * scale, .65 * scale)
        self.gmap.last_plan_info["speed_contract"] = asdict(self.route_speed_contract)
    def plan_and_drive(self, *args, **kwargs):
        original = self.gmap.plan
        def checked(*a, **kw):
            path = original(*a, **kw)
            if path is not None: self.bind_contract()
            return path
        self.gmap.plan = checked
        try:
            result = nav.KinematicDriver.plan_and_drive(self, *args, **kwargs)
            self.parent_final_returns.append(result)
            return result
        finally:
            self.gmap.plan = original


class Driver(d.LegacyExitDriverMixin, NativeParent): pass


def fixture(*, start=START, yaw=YAW, positions=POSITIONS):
    env = Environment(start=start, yaw=yaw, positions=positions); grid = Grid(mechanics=profile())
    grid.add_obstacles([(*xy, .05, c) for c, xy in positions.items()])
    driver = Driver(env, grid)
    return env, grid, driver


def prepared():
    env, grid, driver = fixture(); grid._legacy_actual_driver = driver
    path = grid.plan(START, GOAL, YAW, planner="ustable")
    if path is None: raise AssertionError(grid.last_plan_info)
    driver.bind_contract()
    waypoints = grid._resample_path(path, spacing=.18)
    return env, grid, driver, path, waypoints


def prepared173():
    env, grid, driver = fixture(start=START173, yaw=YAW173, positions=POSITIONS173)
    grid._legacy_actual_driver = driver
    path = grid.plan(START173, GOAL173, YAW173, planner="ustable")
    if path is None: raise AssertionError(grid.last_plan_info)
    driver.bind_contract()
    return env, grid, driver, path, grid._resample_path(path, spacing=.18)


class TypedStrictCheckpointContracts(unittest.TestCase):
    def test_continuous_certificate_cannot_authorize_rounded_native_argument(self):
        env, grid, driver, path, points = prepared173()
        rounded = grid._legacy_exit_token["certificate"]["continuous_checkpoint"]["original_rest_first_xy_m"]
        def wrong_dispatch(actual, points, goal_yaw=None):
            return actual.drive_to(rounded, goal_yaw=None, tol=.05, timeout=45.)
        with patch.object(NativeParent, "follow_path", wrong_dispatch):
            self.assertFalse(driver.follow_path(points))
        self.assertEqual(env._step_count, 0)
        self.assertEqual(driver.recovery_calls, 0)
        self.assertEqual(env.cmd, (0., 0.))

    def test_original_resample_that_skips_continuous_first_point_is_not_accepted(self):
        env, grid, driver = fixture(start=START173, yaw=YAW173, positions=POSITIONS173)
        grid._legacy_actual_driver = driver
        original = R5GridMap._resample_path
        def dropped(actual, path, spacing=.25):
            return original(actual, [path[0]] + path[2:], spacing=spacing)
        with patch.object(R5GridMap, "_resample_path", dropped):
            self.assertIsNone(grid.plan(START173, GOAL173, YAW173, planner="ustable"))
        self.assertIsNone(grid._legacy_exit_token)
        self.assertLessEqual(grid.legacy_exit_queries[-1]["work"]["rest_Astar_calls"], 8)
        self.assertEqual(env._step_count, 0)

    def test_continuous_to_rest_connector_needs_full40mm_not_only_physical12(self):
        env, grid, driver = fixture(start=START173, yaw=YAW173, positions=POSITIONS173)
        grid._legacy_actual_driver = driver
        producer, _ = grid._r5_snapshot(); cls = type(producer); original = cls.certificate
        def failed_connector(actual, a, b):
            result = original(actual, a, b)
            if 0. < math.dist(a, b) < .015:
                result["valid"] = False
                result["rejection_reasons"].append("component_injected_full40_connector_refusal")
            return result
        with patch.object(cls, "certificate", failed_connector):
            self.assertIsNone(grid.plan(START173, GOAL173, YAW173, planner="ustable"))
        self.assertIsNone(grid._legacy_exit_token)
        self.assertEqual(env._step_count, 0)

    def test_original161_and175_physical_certificates_and_sampling_are_exact_D2(self):
        # Pins generated by the unchanged D2 implementation before this copy;
        # exclude only policy-version metadata, never a physical/path field.
        keys = ("start_xy_m", "goal_xy_m", "source_path_sha256", "source_path_xy_m",
            "resampled_path_sha256", "native_dispatch_prediction", "resampled_path_xy_m",
            "endpoint_original67mm_arrival_ball", "original_refined40mm_bridge_certificate",
            "refined_bridge_claimed", "legacy_physical12mm_and_monotone_2mm_bound_passed")
        for start, yaw, goal, positions, expected, samples in (
            (START, YAW, GOAL, POSITIONS, "32264975bef6c1a83b07e3cf9dff86238881179646572bac8e2773038d4abc3f", 80),
            (START175, YAW175, GOAL175, POSITIONS175, "a220afe710080a5d86a017196700c85f3fa3defa9e0cc21f9e3a3f09555323ed", 147)):
            env, grid, driver = fixture(start=start, yaw=yaw, positions=positions)
            grid._legacy_actual_driver = driver
            self.assertIsNotNone(grid.plan(start, goal, yaw, planner="ustable"))
            cert = grid.last_plan_info["actual_empty_body_axis_legacy_exit"]
            self.assertEqual(d._facts_hash({key: cert[key] for key in keys}), expected)
            self.assertEqual(cert["checkpoint_primitive"], d.ORIGINAL67)
            self.assertEqual(grid.last_plan_info["legacy_exit_work"],
                {"rays": 8, "distance_samples": samples, "rest_Astar_calls": 1, "geometric_expanded_nodes": None})

    def test_actual_trapped173_strict20_uses_real_resample_endpoint_and_original_full_gate(self):
        env, grid, driver, path, points = prepared173()
        cert = grid.last_plan_info["actual_empty_body_axis_legacy_exit"]
        self.assertEqual(cert["checkpoint_primitive"], d.STRICT20)
        self.assertEqual(cert["native_dispatch_prediction"], d.native_first_dispatch(points, START173, YAW173))
        endpoint = [START173[i] + .07 * (math.cos(YAW173), math.sin(YAW173))[i] for i in (0, 1)]
        np.testing.assert_allclose(cert["native_dispatch_prediction"]["first_xy_m"], endpoint, atol=1e-15)
        self.assertEqual(cert["source_path_xy_m"][1], endpoint)
        self.assertTrue(cert["continuous_checkpoint"]["original_full40mm_rest_connector"]["valid"])
        self.assertLess(abs(cert["native_dispatch_prediction"]["initial_turn_rad"]), 1e-14)
        self.assertFalse(cert["endpoint_original67mm_arrival_ball"]["valid"])
        self.assertFalse(cert["original_refined40mm_bridge_certificate"]["valid"])
        self.assertTrue(cert["selected_endpoint_arrival_ball"]["valid"])
        self.assertEqual(cert["selected_endpoint_arrival_ball"]["radius_m"], .020)
        self.assertTrue(grid.last_plan_info["accepted"])
        self.assertTrue(grid.last_plan_info["route_mechanics"]["feasible"])
        self.assertEqual(grid.last_plan_info["legacy_exit_work"],
            {"rays": 8, "distance_samples": 122, "rest_Astar_calls": 1, "geometric_expanded_nodes": None})

    def test_real_native_call_gets5mm_then_all_braking_then_fresh_scene_and_parent_newroute(self):
        env, grid, driver = fixture(start=START173, yaw=YAW173, positions=POSITIONS173)
        native = nav.KinematicDriver.drive_to; calls = []
        def observed(actual, goal_xy, goal_yaw=None, tol=.025, timeout=20.):
            calls.append((list(goal_xy), goal_yaw, tol, timeout, env._step_count))
            return native(actual, goal_xy, goal_yaw=goal_yaw, tol=tol, timeout=timeout)
        with patch.object(nav.KinematicDriver, "drive_to", observed):
            result = driver.plan_and_drive(START173, GOAL173)
        self.assertTrue(result[0])
        self.assertEqual(calls[0][1:4], (None, .005, 45.))
        event = driver.legacy_exit_executions[-1]
        post = event["post_native_braking_checkpoint"]
        self.assertTrue(post["verified"])
        self.assertLessEqual(post["actual_distance_m"], .020)
        self.assertTrue(post["sample_is_after_all_parent_native_braking_steps"])
        self.assertTrue(post["wheel_commands_zero"])
        self.assertEqual(event["native_drive_calls"][0]["effective_tol_argument_m"], .005)
        self.assertEqual(len(event["native_drive_calls"]), 1)
        self.assertTrue(event["checkpoint_verified"])
        self.assertTrue(event["fresh_complete_scene_verified"])
        self.assertTrue(event["parent_plan_and_drive_returned_true"])
        self.assertGreater(driver.plan_records[1]["speed_contract"]["index"], event["speed_contract"]["index"])
        self.assertEqual(driver.recovery_calls, 0)
        self.assertTrue(all(d.legacy_exit_report_checks({"ub4_r6_legacy_empty_exit": d.legacy_exit_summary(driver)}).values()))

    def test_stale_native_reached_and_false_near_endpoint_are_not_checkpoint_success(self):
        for native_result, offset in ((True, .030), (False, .005)):
            with self.subTest(native_result=native_result):
                env, grid, driver, path, points = prepared173(); calls = []
                def native(actual, goal_xy, goal_yaw=None, tol=.025, timeout=20.):
                    calls.append((tol, timeout)); env.set_wheel_vel(.01, 0.); env.step(1)
                    # This explicit ideal-plant fixture represents the position
                    # AFTER all original braking, including a stale reached flag.
                    env.data.qpos[env.chassis_qpos.start:env.chassis_qpos.start + 2] = [goal_xy[0] - offset, goal_xy[1]]
                    env.stop_wheels()
                    return native_result
                with patch.object(nav.KinematicDriver, "drive_to", native):
                    self.assertFalse(driver.follow_path(points))
                event = driver.legacy_exit_executions[-1]
                self.assertEqual(calls, [(.005, 45.)])
                self.assertFalse(event["checkpoint_verified"])
                self.assertFalse(event["post_native_braking_checkpoint"]["verified"])
                self.assertEqual(event["native_drive_calls"][0]["returned_true"], native_result)
                self.assertEqual(event["scene_refresh_requests"], 0)
                self.assertEqual(driver.recovery_calls, 0)
                self.assertEqual(env._step_count, 1)

    def test_typing_mutation_unknown_primitive_and_resample_endpoint_change_cannot_move(self):
        for kind in ("unknown", "shrink_original67", "tight_tol_mutation", "endpoint"):
            with self.subTest(kind=kind):
                env, grid, driver, path, points = prepared173()
                cert = grid._legacy_exit_token["certificate"]
                if kind == "unknown": cert["checkpoint_primitive"]["kind"] = "unknown"
                elif kind == "shrink_original67": cert["endpoint_original67mm_arrival_ball"]["radius_m"] = .020
                elif kind == "tight_tol_mutation": cert["checkpoint_primitive"]["native_tol_m"] = .02
                else: points[1] = (points[1][0] - .02, points[1][1])
                with self.assertRaises(d.LegacyExitStop): driver.follow_path(points)
                self.assertEqual(env._step_count, 0)

    def test_no_scope_native_and_loaded_calls_keep_original_arguments_identity_and_result(self):
        for held in (False, True):
            env, grid, driver = fixture(); env.holding = held
            goal = [0., 0.]; result = object(); observed = []
            def parent(actual, *args, **kwargs):
                observed.append((actual, args, kwargs)); return result
            with patch.object(NativeParent, "drive_to", parent):
                self.assertIs(driver.drive_to(goal, tol=.023, timeout=7.), result)
            self.assertIs(observed[0][0], driver); self.assertIs(observed[0][1][0], goal)
            self.assertEqual(observed[0][2], {"tol": .023, "timeout": 7.})
            self.assertEqual(env._step_count, 0)

    def test_strict_report_cannot_relabel_original_balls_or_omit_actual_tight_call(self):
        env, grid, driver = fixture(start=START173, yaw=YAW173, positions=POSITIONS173)
        self.assertTrue(driver.plan_and_drive(START173, GOAL173)[0])
        report = {"ub4_r6_legacy_empty_exit": d.legacy_exit_summary(driver)}
        for kind in ("enum", "old_ball_true", "native_tol", "post_distance", "post_missing", "contract_type",
                     "missing_continuous", "borrow_rounded", "rest_start", "connector", "off_axis"):
            value = deepcopy(report); event = value["ub4_r6_legacy_empty_exit"]["executions"][0]
            if kind == "enum": event["certificate"]["checkpoint_primitive"]["kind"] = "unknown"
            elif kind == "old_ball_true": event["certificate"]["endpoint_original67mm_arrival_ball"]["valid"] = True
            elif kind == "native_tol": event["native_drive_calls"][0]["effective_tol_argument_m"] = .05
            elif kind == "post_distance": event["post_native_braking_checkpoint"]["actual_distance_m"] = .030
            elif kind == "post_missing": event["post_native_braking_checkpoint"] = None
            elif kind == "contract_type": event["checkpoint_speed_contract_binding"]["checkpoint_primitive"] = d.ORIGINAL67
            elif kind == "missing_continuous": event["certificate"].pop("continuous_checkpoint")
            elif kind == "borrow_rounded":
                event["certificate"]["continuous_checkpoint"]["continuous_endpoint_xy_m"] = deepcopy(event["certificate"]["continuous_checkpoint"]["original_rest_first_xy_m"])
            elif kind == "rest_start": event["certificate"]["continuous_checkpoint"]["original_rest_first_xy_m"][0] += .02
            elif kind == "connector": event["certificate"]["continuous_checkpoint"]["original_full40mm_rest_connector"]["valid"] = False
            else: event["certificate"]["continuous_checkpoint"]["body_ray_index"] = 2
            self.assertFalse(all(d.legacy_exit_report_checks(value).values()), kind)


class GeometryContracts(unittest.TestCase):
    def test_closed175_forward_strong_exit_has_no_artificial14cm_limit(self):
        env, grid, driver = fixture(start=START175, yaw=YAW175, positions=POSITIONS175)
        grid._legacy_actual_driver = driver
        path = grid.plan(START175, GOAL175, YAW175, planner="ustable")
        self.assertIsNotNone(path, grid.last_plan_info)
        cert = grid.last_plan_info["actual_empty_body_axis_legacy_exit"]
        prediction = cert["native_dispatch_prediction"]
        self.assertEqual(prediction["motion_sign"], 1)
        self.assertGreater(prediction["distance_m"], .14)
        self.assertLessEqual(abs(prediction["initial_turn_rad"]), .150)
        self.assertTrue(cert["endpoint_original67mm_arrival_ball"]["valid"])
        self.assertGreaterEqual(cert["original_refined40mm_bridge_certificate"]["physical_min_clearance_m"], .012)
        self.assertLessEqual(cert["original_refined40mm_bridge_certificate"]["drawdown_upper_bound_m"], .002)
        self.assertFalse(cert["original_refined40mm_bridge_certificate"]["valid"])
        self.assertTrue(grid.last_plan_info["route_mechanics"]["feasible"])
        self.assertEqual(grid.last_plan_info["legacy_exit_work"]["rays"], 8)
        self.assertLessEqual(grid.last_plan_info["legacy_exit_work"]["rest_Astar_calls"], 8)

    def test_dual_sign_admission_keeps_native_reverse_rule_and_rejects_pivot(self):
        long_forward = d.native_first_dispatch([(0., 0.), (.23, 0.)], (0., 0.), 0.)
        self.assertTrue(long_forward["passed"]); self.assertEqual(long_forward["motion_sign"], 1)
        short_reverse = d.native_first_dispatch([(0., 0.), (-.10, 0.)], (0., 0.), 0.)
        self.assertTrue(short_reverse["passed"]); self.assertEqual(short_reverse["motion_sign"], -1)
        original_forward_large_pivot = d.native_first_dispatch([(0., 0.), (-.14, 0.)], (0., 0.), 0.)
        self.assertEqual(original_forward_large_pivot["motion_sign"], 1)
        self.assertFalse(original_forward_large_pivot["passed"])
    def test_closed161_original_full_gate_native_resample_and_budget(self):
        env, grid, driver, path, waypoints = prepared()
        info = grid.last_plan_info; cert = info["actual_empty_body_axis_legacy_exit"]
        self.assertTrue(info["accepted"]); self.assertTrue(info["route_mechanics"]["feasible"])
        self.assertEqual(cert["native_dispatch_prediction"], d.native_first_dispatch(waypoints, START, YAW))
        self.assertEqual(cert["native_dispatch_prediction"]["motion_sign"], -1)
        self.assertLessEqual(abs(cert["native_dispatch_prediction"]["initial_turn_rad"]), .150)
        self.assertTrue(cert["endpoint_original67mm_arrival_ball"]["valid"])
        self.assertFalse(cert["original_refined40mm_bridge_certificate"]["valid"])
        self.assertIn("full_planning_protection_plus_40mm_not_maintained", cert["original_refined40mm_bridge_certificate"]["rejection_reasons"])
        work = info["legacy_exit_work"]
        self.assertEqual(work["rays"], 8); self.assertLessEqual(work["distance_samples"], 320)
        self.assertLessEqual(work["rest_Astar_calls"], 8); self.assertIsNone(work["geometric_expanded_nodes"])
        self.assertEqual(len(d.replacement_directions(YAW)), 8)
        self.assertAlmostEqual(d.replacement_directions(YAW)[0], nav._wrap_angle(YAW + np.pi))

    def test_no_actual_driver_and_loaded_paths_remain_exact_parent(self):
        for loaded in (False, True):
            env, grid, driver = fixture(); parent = R5GridMap(mechanics=profile())
            parent.add_obstacles([(*xy, .05, c) for c, xy in POSITIONS.items()])
            if loaded:
                env.holding = True; env._carry = ("blue", None, None); grid._legacy_actual_driver = driver
            actual = grid.plan(START, GOAL, YAW, planner="ustable")
            expected = parent.plan(START, GOAL, YAW, planner="ustable")
            self.assertEqual(actual, expected); self.assertEqual(grid.last_plan_info, parent.last_plan_info)
            self.assertIsNone(getattr(grid, "_legacy_exit_token", None))

    def test_scope_specific_path_never_leaks_into_parent_cache(self):
        env, grid, driver, path, waypoints = prepared()
        self.assertEqual(grid._plan_cache, {})
        grid._legacy_actual_driver = None
        ordinary = grid.plan(START, GOAL, YAW, planner="ustable")
        parent = R5GridMap(mechanics=profile()); parent.add_obstacles([(*xy, .05, c) for c, xy in POSITIONS.items()])
        self.assertEqual(ordinary, parent.plan(START, GOAL, YAW, planner="ustable"))
        self.assertIsNone(grid._legacy_exit_token)

    def test_unknown_stale_map_mismatch_or_noncompact_scene_admission_cannot_move(self):
        for kind in ("missing", "stale", "wrong_source", "map_mismatch", "noncompact"):
            with self.subTest(kind=kind):
                env, grid, driver = fixture()
                if kind == "missing": del env.r6_observation_records["yellow"]
                elif kind == "stale": env.r6_observation_records["yellow"]["timestamp_s"] -= 21.
                elif kind == "wrong_source": env.r6_observation_records["yellow"]["source"] = "unknown"
                elif kind == "map_mismatch": grid.dynamic_obstacles[0] = (0., 0., .05)
                else: env.tool_pos = lambda: np.array([0., 0., .05])
                try: result = driver.plan_and_drive(START, GOAL)
                except (ValueError, d.LegacyExitStop): result = (False, None)
                self.assertIs(result[0], False)
                self.assertEqual(env._step_count, 0)

    def test_changed_native_resampled_first_point_cannot_borrow_another_endpoint_ball(self):
        env, grid, driver = fixture(); grid._legacy_actual_driver = driver
        original = R5GridMap._resample_path
        def changed(self, path, spacing=.25):
            result = list(original(self, path, spacing=spacing))
            if len(result) > 1: result[1] = (float(result[1][0]) - .02, float(result[1][1]))
            return result
        with patch.object(R5GridMap, "_resample_path", changed):
            self.assertIsNone(grid.plan(START, GOAL, YAW, planner="ustable"))
        self.assertIsNone(grid._legacy_exit_token)
        self.assertLessEqual(grid.legacy_exit_queries[-1]["work"]["rest_Astar_calls"], 8)

    def test_report_query_identity_excludes_wall_timing_but_runtime_content_stays_bound(self):
        snapshots = []
        for timing in (1.2, 300.):
            env, grid, driver = fixture(); grid._legacy_actual_driver = driver
            env.r6_task_context["mission_plan"]["planning_wall_s"] = timing
            self.assertIsNotNone(grid.plan(START, GOAL, YAW, planner="ustable"))
            snapshots.append(grid.legacy_exit_queries[-1]["query_snapshot"])
        self.assertEqual(snapshots[0], snapshots[1])

    def test_original_mechanics_failure_never_creates_executable_token(self):
        env, grid, driver = fixture(); grid._legacy_actual_driver = driver
        original = type(grid.mechanics).assess_route
        def reject(self, *args, **kwargs):
            result = original(self, *args, **kwargs); result["feasible"] = False; return result
        with patch.object(type(grid.mechanics), "assess_route", reject):
            self.assertIsNone(grid.plan(START, GOAL, YAW, planner="ustable"))
        self.assertIsNone(grid._legacy_exit_token)

    def test_changed_actual_robot_scene_profile_or_mission_rejects_old_certificate(self):
        for kind in ("yaw", "wheel", "scene", "profile", "mission_copy", "mission_content", "holding", "closed"):
            with self.subTest(kind=kind):
                env, grid, driver, path, waypoints = prepared()
                if kind == "yaw": env.data.qpos[env.chassis_qpos.start + 3:env.chassis_qpos.stop] = [1., 0., 0., 0.]
                elif kind == "wheel": env.data.qpos[env.wheel_all_qpos[0]] += .001
                elif kind == "scene": env.r6_observation_records["blue"]["xy_m"][0] += .001
                elif kind == "profile": grid.mechanics = replace(grid.mechanics, nominal_speed_mps=.17)
                elif kind == "mission_copy": env.r6_task_context = deepcopy(env.r6_task_context)
                elif kind == "mission_content": env.r6_task_context["mission_plan"]["fixture"] = False
                elif kind == "holding": env.holding = True
                elif kind == "closed": env.data.ctrl[env.ctrl_grip] = .05
                with self.assertRaises((d.LegacyExitStop, d.require_empty.__globals__["HigherPrioritySafetyAbort"])):
                    driver.follow_path(waypoints)
                self.assertEqual(env._step_count, 0)


class NativeAndStepContracts(unittest.TestCase):
    def test_closed175_actual_native_forward_command_and_checkpoint_keep_all_original_gates(self):
        env, grid, driver = fixture(start=START175, yaw=YAW175, positions=POSITIONS175)
        result = driver.plan_and_drive(START175, GOAL175)
        self.assertIs(result[0], True)
        event = driver.legacy_exit_executions[-1]
        self.assertEqual(event["first_nonzero_native_translation_request"]["translation_sign"], 1)
        self.assertGreater(event["first_nonzero_native_translation_request"]["requested_linear_mps"], 0.)
        self.assertEqual(event["native_turn_requests"], [])
        self.assertTrue(event["checkpoint_verified"])
        self.assertTrue(event["fresh_complete_scene_verified"])
        self.assertTrue(event["replan_completion_verified"])
        self.assertEqual(event["scene_refresh_requests"], 1)
        self.assertEqual(driver.recovery_calls, 0)
        self.assertTrue(all(d.legacy_exit_report_checks({"ub4_r6_legacy_empty_exit": d.legacy_exit_summary(driver)}).values()))

    def test_dual_sign_actual_command_must_match_the_native_certificate(self):
        env, grid, driver, path, waypoints = prepared()
        def wrong_sign(_driver, points, goal_yaw=None):
            env.set_wheel_vel(.02, 0.)
            raise AssertionError("Wrong command must stop before parent motion")
        with patch.object(NativeParent, "follow_path", wrong_sign):
            self.assertIs(driver.follow_path(waypoints), False)
        self.assertEqual(env._step_count, 0)
        self.assertEqual(env.cmd, (0., 0.))
        self.assertEqual(driver.recovery_calls, 0)

    def test_whole_parent_loop_cannot_move_again_after_own_step_stop(self):
        env, grid, driver = fixture()
        def bad(plant): plant.data.qpos[plant.chassis_qpos.start:plant.chassis_qpos.start + 2] = [-.6667912819335433, .2084577251658197]
        env.step_hook = bad
        result = driver.plan_and_drive(START, GOAL)
        self.assertIs(result[0], False)
        self.assertEqual(env._step_count, 1)
        self.assertEqual(len([row for row in env.requests if row[0] != 0.]), 1)
        self.assertEqual(driver.recovery_calls, 0)
        self.assertLessEqual(len(driver.plan_records), 3)
        before = env._step_count
        self.assertIs(driver.plan_and_drive(tuple(env.chassis_xy()), GOAL)[0], False)
        self.assertEqual(env._step_count, before)

    def test_mutated_mission_during_first_step_cannot_reauthorize_old_goal_in_next_round(self):
        env, grid, driver = fixture()
        def bad(plant): plant.r6_task_context = {**plant.r6_task_context, "target_color": "blue"}
        env.step_hook = bad
        self.assertIs(driver.plan_and_drive(START, GOAL)[0], False)
        self.assertEqual(env._step_count, 1)
        self.assertEqual(len([row for row in env.requests if row[0] != 0.]), 1)
        self.assertEqual(driver.recovery_calls, 0)

    def test_same_original3mm_drawdown_stops_even_above12mm(self):
        env, grid, driver, path, waypoints = prepared()
        outward = np.asarray(START) - np.asarray(POSITIONS["blue"]); outward /= np.linalg.norm(outward)
        peak = np.asarray(START) + .015 * outward
        def bend(plant):
            if plant._step_count == 1: plant.data.qpos[plant.chassis_qpos.start:plant.chassis_qpos.start + 2] = peak
            elif plant._step_count == 2: plant.data.qpos[plant.chassis_qpos.start:plant.chassis_qpos.start + 2] = peak - .004 * outward
        env.step_hook = bend
        self.assertIs(driver.follow_path(waypoints), False)
        event = driver.legacy_exit_executions[-1]
        self.assertEqual(env._step_count, 2)
        self.assertGreater(event["stop"]["physical_proxy_m"], .012)
        self.assertGreater(event["stop"]["prefix_peak_proxy_m"] - event["stop"]["physical_proxy_m"], .003)

    def test_contract_replaced_during_first_native_step_latches_call_and_never_recovers(self):
        env, grid, driver = fixture()
        env.step_hook = lambda plant: setattr(driver, "route_speed_contract", replace(driver.route_speed_contract))
        self.assertIs(driver.plan_and_drive(START, GOAL)[0], False)
        self.assertEqual(env._step_count, 1)
        self.assertEqual(driver.recovery_calls, 0)
        self.assertEqual(len([row for row in env.requests if row[0] != 0.]), 1)

    def test_original_payload_abort_has_priority_over_new_geometry_after_complete_step(self):
        env, grid, driver, path, waypoints = prepared()
        request = {"reason": "existing_original_payload_gate"}
        def bad(plant):
            plant.payload_abort_request = request
            grid.free = lambda *a: (_ for _ in ()).throw(AssertionError("geometry must follow original protection"))
        env.step_hook = bad
        with self.assertRaises(d.require_empty.__globals__["HigherPrioritySafetyAbort"]): driver.follow_path(waypoints)
        self.assertIs(env.payload_abort_request, request)
        self.assertEqual(env._step_count, 1); self.assertEqual(driver.recovery_calls, 0)

    def test_parent_true_with_nonzero_wheel_commands_makes_no_scene_refresh_or_next_motion(self):
        env, grid, driver = fixture(); calls = []
        def untrusted_true(_driver, waypoints, goal_yaw=None):
            calls.append(waypoints)
            env.set_wheel_vel(-.02, 0.); env.step(1)
            env.data.qpos[env.chassis_qpos.start:env.chassis_qpos.start + 2] = waypoints[-1]
            env.data.ctrl[env.ctrl_wheels] = 1.
            return True
        with patch.object(NativeParent, "follow_path", untrusted_true):
            self.assertIs(driver.plan_and_drive(START, GOAL)[0], False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(env.refresh_calls, 1)
        self.assertEqual(env._step_count, 1)
        self.assertEqual(driver.recovery_calls, 0)
        self.assertEqual(driver.legacy_exit_executions[-1]["scene_refresh_requests"], 0)

    def test_unknown_refresh_does_not_auto_unlock_a_new_public_call_without_new_scene(self):
        env, grid, driver = fixture()
        env.r6_observation_refresh_callback = lambda: setattr(env, "r6_observation_records", {})
        self.assertIs(driver.plan_and_drive(START, GOAL)[0], False)
        count = env._step_count
        self.assertIs(driver.plan_and_drive(tuple(env.chassis_xy()), GOAL)[0], False)
        self.assertEqual(env._step_count, count)
        env.r6_observation_refresh_callback = env.refresh; env.refresh()
        self.assertTrue(driver.plan_and_drive(tuple(env.chassis_xy()), GOAL)[0])
        self.assertGreater(env._step_count, count)

    def test_missing_or_noop_callback_cannot_claim_new_complete_scene(self):
        for kind in ("missing", "noop"):
            with self.subTest(kind=kind):
                env, grid, driver = fixture()
                env.r6_observation_refresh_callback = None if kind == "missing" else lambda: None
                self.assertIs(driver.plan_and_drive(START, GOAL)[0], False)
                event = driver.legacy_exit_executions[-1]
                self.assertTrue(event["checkpoint_verified"])
                self.assertEqual(event["scene_refresh_completed"], 0)
                self.assertFalse(event["fresh_complete_scene_verified"])
                self.assertEqual(driver.recovery_calls, 0)

    def test_metadata_or_restored_pre_failure_records_are_not_new_measurements(self):
        for kind in ("metadata_only", "restored_old"):
            with self.subTest(kind=kind):
                env, grid, driver = fixture(); old = deepcopy(env.r6_observation_records)
                if kind == "metadata_only": env.r6_observation_refresh_callback = lambda: None
                else: env.r6_observation_refresh_callback = lambda: setattr(env, "r6_observation_records", {})
                self.assertIs(driver.plan_and_drive(START, GOAL)[0], False)
                if kind == "restored_old": env.r6_observation_records = deepcopy(old)
                else:
                    for row in env.r6_observation_records.values(): row["unrelated_metadata"] = "changed"
                count, calls = env._step_count, env.refresh_calls
                self.assertIs(driver.plan_and_drive(tuple(env.chassis_xy()), GOAL)[0], False)
                self.assertEqual((env._step_count, env.refresh_calls), (count, calls))

    def test_actual_native_checkpoint_observes_reverse_then_requests_fresh_parent_plan(self):
        env, grid, driver, path, waypoints = prepared(); before_refresh = env.refresh_calls
        result = driver.follow_path(waypoints)
        self.assertIs(result, False)
        event = driver.legacy_exit_executions[-1]
        self.assertTrue(event["parent_follow_returned_true"])
        self.assertTrue(event["checkpoint_verified"])
        self.assertEqual(event["first_nonzero_native_translation_request"]["translation_sign"], -1)
        self.assertEqual(event["native_turn_requests"], [])
        self.assertTrue(event["fresh_complete_scene_verified"])
        self.assertEqual(env.refresh_calls - before_refresh, 1)
        self.assertEqual(event["completed_original_single_step_calls"], event["observed_original_step_count_delta"])
        self.assertGreater(event["guard_check_count"], event["completed_original_single_step_calls"])
        self.assertTrue(grid.free(*env.chassis_xy())); self.assertIsNone(env._legacy_exit_execution)
        self.assertEqual(driver.recovery_calls, 0)

    def test_real_original_parent_three_round_loop_replans_and_owns_final_true(self):
        env, grid, driver = fixture(); result = driver.plan_and_drive(START, GOAL)
        self.assertIs(result[0], True)
        self.assertEqual(driver.parent_final_returns[-1], result)
        self.assertLessEqual(len(driver.plan_records), 3)
        self.assertGreaterEqual(len(driver.plan_records), 2)
        event = driver.legacy_exit_executions[-1]
        self.assertTrue(event["parent_plan_and_drive_returned_true"])
        self.assertTrue(event["checkpoint_component_return_is_false"])
        self.assertFalse(event["old_tail_direct_execution_permitted"])
        self.assertEqual(driver.plan_records[0]["planner"], "ustable_escape")
        self.assertTrue(driver.plan_records[1]["path_found"])
        self.assertGreater(driver.plan_records[1]["speed_contract"]["index"], event["speed_contract"]["index"])

    def test_same12mm_guard_stops_after_one_complete_native_step_without_recovery_steps(self):
        env, grid, driver, path, waypoints = prepared()
        def bad(plant):
            plant.data.qpos[plant.chassis_qpos.start:plant.chassis_qpos.start + 2] = [-.6667912819335433, .2084577251658197]
        env.step_hook = bad
        self.assertIs(driver.follow_path(waypoints), False)
        event = driver.legacy_exit_executions[-1]
        self.assertEqual(env._step_count, 1); self.assertEqual(event["completed_original_single_step_calls"], 1)
        self.assertEqual(driver.recovery_calls, 0); self.assertEqual(env.refresh_calls, 1)
        self.assertEqual(env.cmd, (0., 0.)); self.assertIsNone(env._legacy_exit_execution)
        self.assertIn("12mm", event["ordinary_stop_reason"])

    def test_original_exception_identity_and_nan_never_reenter_geometry_in_finally(self):
        env, grid, driver, path, waypoints = prepared(); original = OriginalFault("native-priority")
        def bad(plant):
            plant.data.qpos[plant.chassis_qpos.start] = np.nan
            grid.free = lambda *args: (_ for _ in ()).throw(AssertionError("no geometry after native exception"))
            raise original
        env.step_hook = bad
        with self.assertRaises(OriginalFault) as seen: driver.follow_path(waypoints)
        self.assertIs(seen.exception, original)
        self.assertIsNone(env._legacy_exit_execution)
        event = driver.legacy_exit_executions[-1]
        self.assertIsNone(event["final_follow_grid_free"])
        self.assertFalse(event["geometry_requeried_in_exception_cleanup"])

    def test_changed_contract_and_reused_token_cannot_move(self):
        for kind in ("contract", "consumed", "path", "nested"):
            with self.subTest(kind=kind):
                env, grid, driver, path, waypoints = prepared()
                if kind == "contract": driver.route_speed_contract = replace(driver.route_speed_contract)
                elif kind == "consumed": grid._legacy_exit_token["consumed"] = True
                elif kind == "path": waypoints = deepcopy(waypoints); waypoints[1] = (0., 0.)
                else: env._legacy_exit_execution = object()
                with self.assertRaises(d.LegacyExitStop): driver.follow_path(waypoints)
                self.assertEqual(env._step_count, 0)

    def test_failed_fresh_scene_stops_current_parent_call_and_does_not_reuse_old_tail(self):
        env, grid, driver = fixture()
        env.r6_observation_refresh_callback = lambda: setattr(env, "r6_observation_records", {})
        result = driver.plan_and_drive(START, GOAL)
        self.assertIs(result[0], False)
        event = driver.legacy_exit_executions[-1]
        self.assertTrue(event["checkpoint_verified"])
        self.assertFalse(event["fresh_complete_scene_verified"])
        self.assertFalse(event["parent_plan_and_drive_returned_true"])
        self.assertLessEqual(len(driver.plan_records), 3)
        self.assertEqual(driver.recovery_calls, 0)


class EntryContracts(unittest.TestCase):
    def test_actual_report_writer_requires_known_outer_and_original_immediate_strict_parent(self):
        import main_ub4_9_r6 as entry
        driver = object.__new__(entry.R6KinematicDriver)
        env = SimpleNamespace(r6_driver=driver, execution_safety_controller=None, renderer=None)
        driver.env, driver.gmap = env, None
        base = {"ub4_v9": {}, "summary": {}, "failure_taxonomy": {}, "trials": [],
            "ub4_r4_component_configuration": {}, "ub4_r5_component_configuration": {}}
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            def parent_writer(*args, **kwargs):
                target.write_text(json.dumps(base), encoding="utf-8")
                return target
            with patch.object(entry, "_parent_writer", parent_writer), \
                    patch.object(entry.R6SimEnv, "latest_instance", env), \
                    patch.object(entry.R6Perception, "latest_instance", None), \
                    patch.object(entry, "selector", SimpleNamespace(summary=lambda: {})):
                def flag():
                    actual = entry._write_r6_report()
                    self.assertIs(actual, target)
                    report = json.loads(target.read_text(encoding="utf-8"))
                    return report["ub4_r6_component_configuration"]["failed_probe_stricter_precision_inputs_active"]
                self.assertTrue(flag())
                for cls, name in ((d.LegacyExitDriverMixin, "turn_to"),
                                  (d.LegacyExitDriverMixin, "drive_to"),
                                  (d.StrictPrecisionTurnMixin, "turn_to"),
                                  (d.StrictPrecisionTurnMixin, "drive_to")):
                    with self.subTest(cls=cls.__name__, method=name), patch.object(cls, name, lambda *a, **k: True):
                        self.assertFalse(flag())
                self.assertTrue(flag())
                with patch.dict(entry.bounded_failed_probe_replan.__globals__, {"strict_failed_probe_precision": lambda *a, **k: True}):
                    self.assertFalse(flag())
    def test_actual_main_bindings_and_unknown_wrapper_are_object_exact(self):
        import main_ub4_9_r6 as entry
        bindings = d.known_legacy_exit_bindings(entry.R6GridMap, entry.R6KinematicDriver, entry.R6SimEnv)
        self.assertTrue(all(bindings.values()), bindings)
        with patch.object(d.BodyAxisLegacyEscapeMixin, "_escape_blocked_start", lambda *a: None):
            self.assertFalse(d.known_legacy_exit_bindings(entry.R6GridMap, entry.R6KinematicDriver, entry.R6SimEnv)["grid_wrapper_known"])
        with patch.object(d.LegacyExitDriverMixin, "follow_path", lambda *a: True):
            self.assertFalse(d.known_legacy_exit_bindings(entry.R6GridMap, entry.R6KinematicDriver, entry.R6SimEnv)["driver_wrapper_known"])
        with patch.object(d.BodyAxisLegacyEscapeMixin, "_resample_path", lambda *a: []):
            self.assertFalse(d.known_legacy_exit_bindings(entry.R6GridMap, entry.R6KinematicDriver, entry.R6SimEnv)["resample_wrapper_known"])

    def test_required_report_scope_budgets_and_observations_cannot_be_faked(self):
        env, grid, driver = fixture(); self.assertTrue(driver.plan_and_drive(START, GOAL)[0])
        report = {"ub4_r6_legacy_empty_exit": d.legacy_exit_summary(driver)}
        self.assertTrue(all(d.legacy_exit_report_checks(report).values()))
        for kind in ("rays", "sign", "steps", "missing"):
            value = deepcopy(report)
            if kind == "rays": value["ub4_r6_legacy_empty_exit"]["planning_queries"][0]["work"]["rays"] = 10
            elif kind == "sign": value["ub4_r6_legacy_empty_exit"]["executions"][0]["first_nonzero_native_translation_request"]["translation_sign"] = 1
            elif kind == "steps": value["ub4_r6_legacy_empty_exit"]["executions"][0]["completed_original_single_step_calls"] += 1
            else: value = {}
            self.assertFalse(all(d.legacy_exit_report_checks(value).values()), kind)

    def test_historical_execution_is_self_contained_when_last_map_queries_are_empty(self):
        env, grid, driver = fixture(); self.assertTrue(driver.plan_and_drive(START, GOAL)[0])
        report = {"ub4_r6_legacy_empty_exit": d.legacy_exit_summary(driver)}
        report["ub4_r6_legacy_empty_exit"]["planning_queries"] = []
        self.assertTrue(all(d.legacy_exit_report_checks(report).values()))
        for kind in ("missing_snapshot", "query_hash", "old_route_false", "ball_endpoint", "path", "contract", "missing_contract", "refresh", "forged_complete", "checkpoint_false", "checkpoint_none", "snapshot_raw_hash", "snapshot_sampled_hash", "path_end_goal"):
            value = deepcopy(report); event = value["ub4_r6_legacy_empty_exit"]["executions"][0]
            if kind == "missing_snapshot": event.pop("query_snapshot")
            elif kind == "query_hash": event["query_snapshot"]["query_serial"] += 1
            elif kind == "old_route_false":
                event["query_snapshot"]["original_full_route_result"]["accepted"] = False
                event["query_snapshot"]["query_id"] = d._facts_hash({k:v for k,v in event["query_snapshot"].items() if k != "query_id"})
            elif kind == "ball_endpoint": event["certificate"]["endpoint_original67mm_arrival_ball"]["center_xy_m"][0] += .02
            elif kind == "path": event["certificate"]["source_path_xy_m"][-1][0] += .02
            elif kind == "contract": event["speed_contract"]["recommendation"] = .4
            elif kind == "missing_contract": event.pop("speed_contract")
            elif kind == "refresh": event["scene_refresh_completed"] = 0
            elif kind == "checkpoint_false": event["checkpoint_verified"] = False
            elif kind == "checkpoint_none": event["checkpoint_verified"] = None
            elif kind in ("snapshot_raw_hash", "snapshot_sampled_hash"):
                key = "source_path_sha256" if kind == "snapshot_raw_hash" else "resampled_path_sha256"
                event["query_snapshot"][key] = "0" * 64
                event["query_snapshot"]["query_id"] = d._facts_hash({k:v for k,v in event["query_snapshot"].items() if k != "query_id"})
            elif kind == "path_end_goal":
                event["certificate"]["goal_xy_m"][0] += .10
                event["query_snapshot"]["goal_xy_m"] = deepcopy(event["certificate"]["goal_xy_m"])
                event["query_snapshot"]["query_id"] = d._facts_hash({k:v for k,v in event["query_snapshot"].items() if k != "query_id"})
            else: event["parent_plan_and_drive_returned_true"] = False
            self.assertFalse(all(d.legacy_exit_report_checks(value).values()), kind)

    def test_malformed_report_is_rejected_without_throwing_or_coercing_unknowns(self):
        env, grid, driver = fixture(); self.assertTrue(driver.plan_and_drive(START, GOAL)[0])
        base = {"ub4_r6_legacy_empty_exit": d.legacy_exit_summary(driver)}
        bad = [None, [], {}, {"ub4_r6_legacy_empty_exit": None}]
        for kind in ("work", "queries", "queries_int", "executions", "executions_bool", "scope", "linear", "proxy_none", "proxy_string", "contract_none"):
            value = deepcopy(base); section = value["ub4_r6_legacy_empty_exit"]
            if kind == "work": section["planning_queries"][0]["work"] = None
            elif kind == "queries": section["planning_queries"] = {"wrong": 1}
            elif kind == "queries_int": section["planning_queries"] = 123
            elif kind == "executions": section["executions"] = "wrong"
            elif kind == "executions_bool": section["executions"] = True
            elif kind == "scope": section["planning_query_scope"] = "all_history"
            elif kind == "proxy_none": section["executions"][0]["actual_checkpoint_physical_proxy_m"] = None
            elif kind == "proxy_string": section["executions"][0]["actual_checkpoint_physical_proxy_m"] = "unknown"
            elif kind == "contract_none": section["executions"][0]["speed_contract"] = None
            else: section["executions"][0]["first_nonzero_native_translation_request"]["requested_linear_mps"] = "unknown"
            bad.append(value)
        for value in bad:
            self.assertFalse(all(d.legacy_exit_report_checks(value).values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from validation_ub4_r6 import source_snapshot
    before = source_snapshot()
    frozen = json.loads((ROOT / "output/research/ub4_r5/paired_holdout/protocol.json").read_text(encoding="utf-8"))["source_sha256"]
    old_ok = all(hashlib.sha256((ROOT / n).read_bytes()).hexdigest() == h for n, h in frozen.items())
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (GeometryContracts, NativeAndStepContracts, EntryContracts, TypedStrictCheckpointContracts))
    with patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")), patch.object(mujoco, "mj_forward", side_effect=AssertionError("No forward")):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = source_snapshot()
    report = {"role": "isolated_D_geometry_native_dispatch_and_fake_plant_contracts_not_physical_tracking_or_task_qualification",
        "passed": result.wasSuccessful() and old_ok and before == after,
        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "source_before": before, "source_after": after, "source_unchanged": before == after,
        "original339_unchanged": old_ok, "source_count": len(before),
        "actual_SimEnv_instances": 0, "physics_steps": 0, "mj_forward_calls": 0,
        "private_MjModel_and_kinematics_fixture": True,
        "fixture_plant_is_ideal_command_integration_not_physical_force_or_tracking_evidence": True,
        "actual_native_nav_dispatch_and_parent_loop_called": True,
        "continuous_strict_endpoint_and_quantized_original_rest_seam_recomputed": True,
        "D3_actual_typed_checkpoint_failure_relabelled": False,
        "new_layouts_generated": False, "safety_thresholds_or_budgets_relaxed": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle: json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: report[k] for k in ("passed", "tests_run", "failures", "errors", "source_count")}, ensure_ascii=True))
    if not report["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
