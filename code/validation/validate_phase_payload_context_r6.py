"""Known-payload context and real frozen-mechanics pure contracts, no Env/FK."""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from mechanics_v6 import MechanicsProfileV6
from nav_ub4_9_r5 import R5GridMap
import nav_phase_lattice_r6 as phase
import phase_payload_context_r6 as context
from payload_geometry_state_r6 import record_existing_grasp_state
from manipulation_observation_r6 import record_observations
from pick_navigation_recovery_r6 import require_empty,require_higher_clear
from validate_pick_navigation_recovery_r6 import scenario

ROOT=Path(__file__).resolve().parent
POSITIONS={"red":[-.540531177081576,.4806842152016805],"blue":[.1316858856517326,.2021276308440958],"yellow":[-.45043277640686097,-.41059709186775806]}
START=(-.15115682682288648,-.08071508163052321)
GOAL=(-.9676152493240371,.6176651293112296)
YAW=1.178097245096172


def profile(actual=False):
    return MechanicsProfileV6(total_mass_kg=11.34,com_xyz_m=(.004980500444436257,-.0000247560957876,.18458406254412613),
        wheel_xy_m=((.16,.18),(.16,-.18),(-.16,.18),(-.16,-.18)),stiffness_npm=(3000.,)*4,
        unsprung_mass_kg=(.3,)*4,suspension_range_m=((-0.015,.015),)*4,friction_coefficient=.55,
        uncertainty_enabled=True,nominal_speed_mps=(.10 if actual else .16)*.646,
        nominal_turn_rate_rps=.65*.646,v6_arm_extension_ratio=0.,v6_payload_mass_kg=.05)


def parent_failure(self,*args,**kwargs):
    self.last_plan_info={"planner":"ustable","expanded":192,"cost":None,"mechanics_rejections":0,
        "heuristic_weight":1.08,"coarse_resolution_m":.04,"coarse_start_alias_triggered":False}
    return None


class Fixture:
    def __init__(self,actual=False):
        self.actual=actual;self.item=scenario();self.env=self.item.env;self.ctrl=self.item.ctrl
        self.value=profile(actual);self.calls=[];self.geom_calls=[]
        self.env.execution_safety_controller=self.ctrl
        self.env.model=SimpleNamespace(body_mass=np.array([.05,.05,.05]))
        self.env.block_ids={"red":0,"blue":1,"yellow":2}
        self.env.r6_payload_geometry_counters=None;self.env._r6_payload_geometry_generation=0
        self.env._r6_payload_geometry_registration=None;self.env.r6_payload_geometry_observation=None
        self.env.mechanics_profile=self.model_profile
        self.env.tool_pos=lambda:np.array([.20,0.,.26])
        self.env.arm_base_world=lambda:np.array([0.,0.,.29])
        self.geom_result={"passed":True}
        def inspect(**kwargs):self.geom_calls.append(deepcopy(kwargs));return self.geom_result
        self.ctrl._r6_geometry=lambda:SimpleNamespace(inspect=inspect)
        self.mission={"color":"blue","transport":deepcopy(context.SPEC)}
        self.grid=phase.PhaseLatticeGridMap(mechanics=self.value,phase_empty_context=self.callback)
        self.grid.add_obstacles([(*point,.05,color) for color,point in POSITIONS.items() if color!="blue"])
        owner=self
        class Session:
            def __init__(self):
                self.env=owner.env;self.r3_maps=[owner.grid]
                self.record={"observed_positions_xy_m":deepcopy(POSITIONS)}
                self.snapshot_signature=("explicit_component_snapshot",1.)
            def ensure_control_ready(self,where):owner.calls.append(("ensure",where))
            def assert_snapshot(self,where):owner.calls.append(("snapshot",where))
        self.Session=Session;self.session=Session()
        self.scope=SimpleNamespace(r6_geometric_session=self.session,assert_immutable=lambda:self.calls.append(("immutable",)))
        self.env.r6_driver=self.item.driver;self.item.driver.gmap=self.grid
        self.item.driver.transport_speed_scale=.646;self.item.driver._speed_profile_limits=(self.value.nominal_speed_mps,self.value.nominal_turn_rate_rps)
        record_observations(self.env,deepcopy(POSITIONS),source="fixed_rgb")
        if actual:
            self.env.holding=True;self.env._carry=("blue",(.0,.0,-.014),[1.,0.,0.,0.])
            self.env.data.qpos[:]=.01;self.env.data.ctrl[:]=.05
            self.record_relative()

    def record_relative(self,**updates):
        value={"relative_pos":[0.,0.,-.014],"relative_quat":[1.,0.,0.,0.],
            "contacts":["finger_left_pad_g","finger_right_pad_g"],"touch":{"left":1.,"right":1.},"floor_contact":False}
        value.update(updates)
        if not record_existing_grasp_state(self.env,"blue",value):raise AssertionError("invalid explicit native feedback fixture")

    def model_profile(self,**kwargs):self.calls.append(("model_profile",deepcopy(kwargs)));return self.value

    def callback(self,value=None,*,grid=None):
        if value is None:return {"holding":False,"carry_registration":None,"payload_mass_kg":0.,"higher_priority_clear":True}
        return context.known_payload_phase_context(self.env,self.ctrl,value,grid,
            profiles={"compact":deepcopy(context.SPEC)},session=self.session,scope=self.scope,session_type=self.Session,
            active_mission=self.mission,empty_check=require_empty,higher_check=require_higher_clear,numerical=lambda _:None)

    def prepare(self):
        # Only the geometry/FK computation is a fake; cached observations,
        # original current-payload source/registration/freshness and real
        # phase/mechanics search are used. No model is instantiated.
        return patch.object(context,"snapshot_proprioception",return_value={"source":"explicit_robot_fixture"})

    def run(self):
        with self.prepare(),patch.object(R5GridMap,"plan",parent_failure):
            return self.grid.plan(START,GOAL,YAW,planner="ustable")


class Contracts(unittest.TestCase):
    def test_nominal_task_payload_binds_session_map_color_and_exact_model(self):
        fixture=Fixture();value=fixture.callback(fixture.value,grid=fixture.grid)
        self.assertEqual(value["regime"],"nominal_task_payload");self.assertEqual(value["payload_color"],"blue")
        self.assertFalse(value["holding"]);self.assertIsNone(value["carry_registration"])
        self.assertEqual(value["profile_exact_sha256"],context.profile_digest(fixture.value))
        self.assertTrue(value["nominal_profile_not_measured_actual_payload_pose"])
        self.assertTrue(any(call[0]=="model_profile" and call[1]["payload_color"]=="blue" for call in fixture.calls))

    def test_nominal_real_U4_4_phase_route_and_budget_are_preserved(self):
        fixture=Fixture();path=fixture.run();info=fixture.grid.last_plan_info
        self.assertIsNotNone(path);self.assertEqual(info["payload_context_regime"],"nominal_task_payload")
        self.assertEqual(info["selected_phase_xy_m"],[0.,.02]);self.assertTrue(info["route_mechanics"]["feasible"])
        self.assertLessEqual(info["combined_conservative_expanded_bound"],80000)
        self.assertTrue(info["phase_attempts"][-1]["actual_returned_bridges_clear"])
        self.assertTrue(info["phase_attempts"][-1]["full_route_revalidation_passed"])

    def test_registered_actual_does_not_use_empty_check_or_nominal_payload_producer(self):
        fixture=Fixture(True)
        with fixture.prepare():value=fixture.callback(fixture.value,grid=fixture.grid)
        self.assertEqual(value["regime"],"registered_actual_payload");self.assertTrue(value["holding"])
        self.assertEqual(value["carry_registration"],"blue");self.assertTrue(value["registered_current6D_verified"])
        self.assertFalse(value["nominal_profile_not_measured_actual_payload_pose"])
        self.assertNotIn("payload_color",[call for call in fixture.calls if call[0]=="model_profile"][-1][1])
        self.assertEqual(fixture.geom_calls[-1]["clearance_m"],.012)
        self.assertEqual(fixture.geom_calls[-1]["floor_clearance_m"],.002)
        self.assertFalse(fixture.geom_calls[-1]["commanded_target_pad_contact"])

    def test_registered_actual_U4_4_phase_is_available_without_closing_empty_guard(self):
        fixture=Fixture(True);path=fixture.run()
        self.assertIsNotNone(path);self.assertEqual(fixture.grid.last_plan_info["payload_context_regime"],"registered_actual_payload")
        self.assertTrue(fixture.grid.last_plan_info["route_mechanics"]["feasible"])
        self.assertFalse(fixture.grid.last_plan_info["current_empty_readiness_not_cached"])

    def test_nominal_requires_current_session_scope_map_and_observed_identity(self):
        for change in (lambda f:setattr(f,"session",None),lambda f:setattr(f.scope,"r6_geometric_session",None),
                lambda f:f.session.r3_maps.clear(),lambda f:f.grid.dynamic_obstacles.append((.1,.2,.05)),
                lambda f:f.session.record["observed_positions_xy_m"].pop("red")):
            fixture=Fixture();change(fixture)
            with self.subTest(change=change),self.assertRaises((ValueError,TypeError,AttributeError)):fixture.callback(fixture.value,grid=fixture.grid)

    def test_nominal_does_not_relabel_closed_unregistered_grasp_as_empty(self):
        fixture=Fixture();fixture.env.data.ctrl[:]=.05
        with self.assertRaises(Exception):fixture.callback(fixture.value,grid=fixture.grid)

    def test_nominal_profile_exact_COM_mass_limits_not_rounded_signature(self):
        fixture=Fixture();other=replace(fixture.value,com_xyz_m=(fixture.value.com_xyz_m[0]+1e-8,*fixture.value.com_xyz_m[1:]))
        fixture.env.mechanics_profile=lambda **kwargs:other
        with self.assertRaisesRegex(ValueError,"snapshot differs"):fixture.callback(fixture.value,grid=fixture.grid)

    def test_nominal_unknown_or_uncalibrated_payload_posture_friction_and_slope_refused(self):
        for values in ({"v6_payload_mass_kg":.051},{"v6_arm_extension_ratio":.1},{"friction_coefficient":.85},
                {"terrain_slope_xy_rad":(.01,0.)},{"uncertainty_enabled":False},{"nominal_speed_mps":float("nan")},
                {"nominal_turn_rate_rps":.5}):
            fixture=Fixture();fixture.value=replace(fixture.value,**values);fixture.grid.mechanics=fixture.value
            with self.subTest(values=values),self.assertRaises(ValueError):fixture.callback(fixture.value,grid=fixture.grid)
        fixture=Fixture();fixture.env.model.body_mass[1]=.051
        with self.assertRaisesRegex(ValueError,"mass"):fixture.callback(fixture.value,grid=fixture.grid)

    def test_registered_unknown_or_equal_copy_registration_not_trusted(self):
        for mutate in (lambda f:setattr(f.env,"holding",False),lambda f:setattr(f.env,"_carry",None),
                lambda f:setattr(f.env,"_carry",tuple(list(f.env._carry))),lambda f:setattr(f.env,"_carry",("red",))):
            fixture=Fixture(True);mutate(fixture)
            with fixture.prepare(),self.subTest(mutate=mutate),self.assertRaises(ValueError):fixture.callback(fixture.value,grid=fixture.grid)

    def test_registered_current_relative_freshness_and_bilateral_support_remain_required(self):
        for mutate in (lambda f:setattr(f.env.data,"time",1.021),lambda f:f.record_relative(floor_contact=True),
                lambda f:f.record_relative(contacts=["finger_left_pad_g"]),lambda f:f.record_relative(touch={"left":1.,"right":0.})):
            fixture=Fixture(True);mutate(fixture)
            with fixture.prepare(),self.subTest(mutate=mutate),self.assertRaises(ValueError):fixture.callback(fixture.value,grid=fixture.grid)

    def test_registered_original_MOVE_TOL_fixed_pose_gate_without_new_loose_pose(self):
        fixture=Fixture(True);fixture.env.tool_pos=lambda:np.array([.216,0.,.26])
        with fixture.prepare(),self.assertRaisesRegex(ValueError,"movement tolerance"):fixture.callback(fixture.value,grid=fixture.grid)

    def test_registered_current_6D_geometry_never_waives12mm_or2mm(self):
        fixture=Fixture(True);fixture.geom_result={"passed":False,"reason":"payload_chassis_clearance"}
        with fixture.prepare(),self.assertRaisesRegex(ValueError,"current6D"):fixture.callback(fixture.value,grid=fixture.grid)

    def test_registered_driver_profile_mission_and_speed_bound_fail_closed(self):
        for change in (lambda f:setattr(f.item.driver,"gmap",None),lambda f:setattr(f.item.driver,"planner_mode","astar"),
                lambda f:f.mission.update(color="red"),lambda f:f.mission["transport"].update(tool_z_m=.24),
                lambda f:setattr(f.item.driver,"transport_speed_scale",.5),
                lambda f:setattr(f.item.driver,"_speed_profile_limits",(.1,.4))):
            fixture=Fixture(True);change(fixture)
            with fixture.prepare(),self.subTest(change=change),self.assertRaises(ValueError):fixture.callback(fixture.value,grid=fixture.grid)

    def test_registered_actual_COM_profile_cannot_reuse_nominal_model(self):
        fixture=Fixture(True);fixture.env.mechanics_profile=lambda **kwargs:replace(fixture.value,com_xyz_m=(.01,0.,.2))
        with fixture.prepare(),self.assertRaisesRegex(ValueError,"current COM"):fixture.callback(fixture.value,grid=fixture.grid)

    def test_registered_route_grid_must_match_all_current_neighbor_observations(self):
        for change in (lambda f:f.grid.dynamic_obstacles.pop(),
                lambda f:f.grid.dynamic_obstacles.__setitem__(0,(.8,.8,.05)),
                lambda f:f.grid.dynamic_obstacles.append((*POSITIONS["blue"],.05)),
                lambda f:f.env.r6_observation_records["red"]["xy_m"].__setitem__(0,-.53)):
            fixture=Fixture(True);change(fixture)
            with fixture.prepare(),self.subTest(change=change),self.assertRaisesRegex(ValueError,"grid differs"):
                fixture.callback(fixture.value,grid=fixture.grid)
            self.assertEqual(fixture.geom_calls,[])

    def test_registered_cache_never_hides_a_moved_or_missing_neighbor(self):
        fixture=Fixture(True);self.assertIsNotNone(fixture.run())
        fixture.env.r6_observation_records["red"]["xy_m"][0]+=.001
        with fixture.prepare(),patch.object(R5GridMap,"plan",parent_failure),patch.object(phase,"shifted_native_search",side_effect=AssertionError("stale map")):
            self.assertIsNone(fixture.grid.plan(START,GOAL,YAW,planner="ustable"))

    def test_provisional_retraction_unknown_holding_and_higher_abort_refuse(self):
        for actual in (False,True):
            for change in (lambda f:setattr(f.ctrl,"_r6_provisional_context",{}),lambda f:setattr(f.ctrl,"_r6_retraction_token",object()),
                    lambda f:setattr(f.env,"payload_abort_request",{}),lambda f:setattr(f.env,"r6_navigation_blocked",True)):
                fixture=Fixture(actual);change(fixture)
                with fixture.prepare(),self.subTest(actual=actual),self.assertRaises(Exception):fixture.callback(fixture.value,grid=fixture.grid)

    def test_empty_lie_is_not_a_loaded_payload_context(self):
        fixture=Fixture();fixture.grid.phase_empty_context=lambda *args,**kwargs:{"holding":False,"carry_registration":None,"payload_mass_kg":0.,"higher_priority_clear":True}
        with patch.object(R5GridMap,"plan",parent_failure),patch.object(phase,"shifted_native_search",side_effect=AssertionError("not authorized")):
            self.assertIsNone(fixture.grid.plan(START,GOAL,YAW,planner="ustable"))

    def test_profile_model_source_forgery_and_role_mixing_refuse(self):
        for mutate in (lambda v:v.update(profile_exact_sha256="wrong"),lambda v:v.update(model_sha256="wrong"),
                lambda v:v.update(regime="registered_actual_payload"),lambda v:v.update(fixed_transport={**context.SPEC,"tool_z_m":.24}),
                lambda v:v.update(planning_session_bound=False)):
            fixture=Fixture();value=fixture.callback(fixture.value,grid=fixture.grid);mutate(value)
            fixture.grid.phase_empty_context=lambda *a,**k:deepcopy(value)
            self.assertIsNone(fixture.grid._current_context())

    def test_actual_cache_hit_rechecks_carry_source_and20ms_not_once(self):
        fixture=Fixture(True)
        self.assertIsNotNone(fixture.run());fixture.env.data.time=1.021
        with fixture.prepare(),patch.object(R5GridMap,"plan",parent_failure),patch.object(phase,"shifted_native_search",side_effect=AssertionError("stale cache")):
            self.assertIsNone(fixture.grid.plan(START,GOAL,YAW,planner="ustable"))

    def test_loaded_cache_last_gate_after_bridge_can_invalidate_return(self):
        fixture=Fixture(True);self.assertIsNotNone(fixture.run())
        original=phase.returned_bridges_clear
        def invalidate(*args):
            result=original(*args);fixture.env.data.time=1.021;return result
        with fixture.prepare(),patch.object(R5GridMap,"plan",parent_failure),patch.object(phase,"returned_bridges_clear",side_effect=invalidate):
            self.assertIsNone(fixture.grid.plan(START,GOAL,YAW,planner="ustable"))
        self.assertFalse(fixture.grid.last_plan_info["accepted"])

    def test_original_parent_wins_for_loaded_without_consuming_context(self):
        fixture=Fixture(True);native=[START,GOAL]
        def original(self,*a,**k):self.last_plan_info={"original":True};return native
        with patch.object(R5GridMap,"plan",original),patch.object(fixture,"callback",side_effect=AssertionError("parent wins")):
            self.assertIs(fixture.grid.plan(START,GOAL,YAW,planner="ustable"),native)

    def test_new_context_cannot_turn_an_unsafe_original_full_model_safe(self):
        fixture=Fixture();fixture.value=replace(fixture.value,com_xyz_m=(.8,0.,.18));fixture.grid.mechanics=fixture.value
        self.assertIsNone(fixture.run());self.assertFalse(fixture.grid.last_plan_info["accepted"])

    def test_actual_entry_registered_callback_binds_payload_without_require_empty(self):
        import main_ub4_9_r6 as entry
        fixture=Fixture(True)
        with fixture.prepare(),patch.object(entry.R6SimEnv,"latest_instance",fixture.env,create=True),patch.object(entry.main_v2,"_active_mission_plan",fixture.mission):
            actual=entry._phase_empty_context_r6(fixture.value,grid=fixture.grid)
        self.assertEqual(actual["regime"],"registered_actual_payload")

    def test_actual_context_rejection_has_specific_safe_reason_and_bounded_events(self):
        fixture=Fixture(True);fixture.grid.dynamic_obstacles.pop()
        with fixture.prepare():
            for _ in range(25):self.assertIsNone(fixture.grid._current_context())
        rows=[row for row in fixture.grid.r6_phase_events if row["event"]=="payload_context_role_rejected"]
        self.assertEqual(len(rows),16)
        self.assertEqual(rows[0]["reason"],"actual loaded route grid differs from its current observed neighboring objects")
        self.assertEqual(rows[0]["exception_class"],"ValueError")
        self.assertEqual(rows[0]["payload_context_role_hint"],"registered_actual_payload")
        self.assertTrue(all(not row["phase_search_authorized"] for row in rows))
        self.assertEqual(fixture.grid.phase_lattice_summary()["payload_role_rejection_count"],25)

    def test_unknown_producer_exception_or_missing_role_is_logged_without_private_message(self):
        fixture=Fixture()
        def bad(*args,**kwargs):raise ValueError("private_target_position=(-.345,.765)")
        fixture.grid.phase_empty_context=bad
        self.assertIsNone(fixture.grid._current_context())
        row=fixture.grid.r6_phase_events[-1]
        self.assertEqual(row["reason"],"loaded context producer exception")
        self.assertNotIn("private_target_position",json.dumps(row))
        fixture.grid.phase_empty_context=lambda *args,**kwargs:None
        self.assertIsNone(fixture.grid._current_context())
        self.assertEqual(fixture.grid.r6_phase_events[-1]["reason"],"loaded context producer did not return a record")
        self.assertFalse(fixture.grid.r6_phase_events[-1]["new_motion_or_tracking_success_authorized"])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True);args=parser.parse_args()
    out=(ROOT/args.output).resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError("fresh isolated output required")
    names=("nav_phase_lattice_r6.py","phase_payload_context_r6.py","validate_phase_payload_context_r6.py","main_ub4_9_r6.py")
    pins=lambda:{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    before=pins()
    with patch.object(mujoco.MjModel,"from_xml_string",side_effect=AssertionError("No model or Env permitted")):
        result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    after=pins();proof={"passed":result.wasSuccessful() and before==after,"tests_run":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"source_before":before,"source_after":after,
        "physics_steps":0,"Env_or_model_created":False,"real_frozen_U4_4_profile_fixture_and_search_used":True,
        "original165_profile_reconstructed_by_this_test":False,"registered_geometry_inspection_stubbed":True,
        "mechanics_or_geometry_safety_thresholds_changed":False,"whole_task_or_tracking_qualified":False}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as stream:json.dump(proof,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    print({"passed":proof["passed"],"tests_run":result.testsRun});return 0 if proof["passed"] else 1


if __name__=="__main__":raise SystemExit(main())
