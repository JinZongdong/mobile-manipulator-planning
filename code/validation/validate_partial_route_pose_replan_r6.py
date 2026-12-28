"""Pure full-action replanning at an actual stop after a failed route.

No Env/model/physics. The production bounded recovery and native adapter run;
route motion and full mechanical computations are explicit deterministic fakes.
"""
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
import pick_navigation_recovery_r6 as recovery
import grasp_parking_recovery_r6 as parking
from manipulation_observation_r6 import record_observations, validated_observed_positions
from grasp_parking_recovery_r6 import planning_positions
from validate_pick_navigation_recovery_r6 import scenario,fixture_route_contract

ROOT=Path(__file__).resolve().parent


class Fixture:
    def __init__(self,*,mode="pass",count=1,parent_success=True):
        self.item=item=scenario(parent_success=parent_success)
        self.mode=mode;self.count=count;self.routes=self.precision=self.observations=0
        self.full_calls=[];self.parent_calls=[];self.numeric=False;self.events=[]
        self.receipt=recovery.ResetReceipt.capture(item.ctrl,"blue",item.context)
        item.driver.gmap=SimpleNamespace(clear_dynamic=lambda:None,add_obstacles=lambda _:None)
        self.main=SimpleNamespace(LIFT_Z=.24,CARRY_FRONT=.22,ARM_OFFSET=[0.,0.,.29])
        self.v2=SimpleNamespace(_frozen_parking_candidates=lambda *args,**kwargs:
            [(index,[.1+index*.02,.01]) for index in range(self.count)],_best_parking_yaw=lambda *a,**k:.2)
        item.driver.plan_and_drive=self.route;item.driver.precision_callback=self.fine
        self.observe()

    def observe(self,*args):
        item=self.item;self.observations+=1
        self.events.append(("observe",item.env.data.time))
        if self.routes and self.mode=="missing":return [],["red"]
        if self.routes and self.mode=="fresh_fault":item.env.payload_abort_request={"fault":True}
        target=np.asarray(item.target,float)+([.081,0.] if self.routes and self.mode=="moved" else [0.,0.])
        scene={"blue":target.tolist(),"red":[-.5,.6],"yellow":[-.6,-.4]}
        record_observations(item.env,scene,source="fixed_rgb")
        item.env.qualified["blue"]={"color":"blue","xy_m":target.tolist(),"source":"fixed_rgb",
            "timestamp_s":float(item.env.data.time),"measurement_id":"native_"+str(self.observations),
            "area_px":246.,"is_new_measurement":True}
        if self.routes and self.mode=="contract_during_fresh":item.driver.route_speed_contract=fixture_route_contract(999)
        return [],[]

    def route(self,start,spot,*,goal_yaw):
        self.routes+=1;item=self.item;item.env.data.time+=21.4
        item.env.position[:2]=np.asarray(spot)+[.04,.035];item.env.yaw=goal_yaw+.07
        self.events.append(("route_returned_false",item.env.data.time))
        if self.mode!="no_new_contract":item.driver.route_speed_contract=fixture_route_contract(self.routes+1)
        if self.mode=="missing_contract":item.driver.route_speed_contract=None
        if self.mode=="protected":item.env.r6_navigation_blocked=True
        if self.mode=="numeric":self.numeric=True
        if self.mode=="noncompact":item.env.tool_pos=lambda:np.array([item.env.position[0]+.5,item.env.position[1],.24])
        if self.mode=="repeated_approach":
            item.ctrl._r6_failed_probe_approaches["blue"].append({"reset_serial":1,
                "approach_bearing_rad":parking.bearing_from_base(item.env.arm_base_world(),item.target)})
        return False,None

    def fine(self,*args,**kwargs):
        self.precision+=1
        raise AssertionError("partial failed route cannot authorize another precision motion")

    def full(self,spot,yaw,target):
        item=self.item
        actual=self.routes>0 and np.array_equal(np.asarray(spot),item.env.position[:2])
        self.full_calls.append({"actual":actual,"spot":list(spot),"yaw":float(yaw),"target":list(target),"time":float(item.env.data.time)})
        self.events.append(("full_actual" if actual else "full_proposal",item.env.data.time))
        positions=planning_positions(validated_observed_positions(item.env,refresh=False))
        if not np.array_equal(positions["blue"],target):raise AssertionError("not the same refreshed target")
        if actual and self.mode in ("reject","mechanics"):
            return None,"pick_goal_yaw_turn_rejected_by_mechanics" if self.mode=="mechanics" else "pick_parking_not_robust_to_tracking_tolerance"
        if actual and self.mode=="exception":raise RuntimeError("original whole validator exception")
        action=deepcopy(item.action);action["pick_spot"]=list(spot)
        action["execution_route_check"]["pick_goal_yaw_rad"]=float(yaw)
        if actual and self.mode=="remaining_changed":action["drop_xy"][0]+=.01
        if actual and self.mode=="bad_full_route":action["execution_route_check"]["passed"]=False
        if actual and self.mode=="wrong_full_pose":action["pick_spot"][0]+=.01
        if actual and self.mode=="wrong_full_yaw":action["execution_route_check"]["pick_goal_yaw_rad"]+=.01
        if actual and self.mode=="contract_during_full":item.driver.route_speed_contract=fixture_route_contract(999)
        if actual and self.mode=="pose_during_full":item.env.position[0]+=.001
        if actual and self.mode=="time_during_full":item.env.data.time+=.002
        return action,"explicit fake complete action passed"

    def run(self):
        with patch.object(parking,"diverse_approaches",side_effect=lambda rows:rows):
            return recovery.bounded_failed_probe_replan(self.item.ctrl,"blue",self.item.target,self.receipt,
                main=self.main,v2=self.v2,observe=self.observe,numerical=lambda _:"fault" if self.numeric else None,
                validate_action=self.full,current_positions=lambda env:planning_positions(validated_observed_positions(env,refresh=False)))

    def adapter(self,parent_success):
        item=self.item
        def parent(env,driver,target,*args,**kwargs):
            self.parent_calls.append({"active":deepcopy(item.active["value"]),"args":args,"kwargs":kwargs})
            return tuple(env.chassis_xy()),parent_success
        return recovery.NativePickNavigationAdapter(item.ctrl,get_active=lambda:item.active["value"],
            set_active=lambda action:item.active.__setitem__("value",action),parent_navigation=parent,
            replan=lambda *args:self.run(),numerical=lambda _:"fault" if self.numeric else None,
            qualified_reader=lambda env,color,refresh:deepcopy(env.qualified.get(color)),snapshot=item.snapshot)


class PrecisionFixture(Fixture):
    """The original routeTrue then robustFalse authorizes its ONE precision."""
    def route(self,start,spot,*,goal_yaw):
        saved=self.mode;self.mode="pass"
        try:super().route(start,spot,goal_yaw=goal_yaw)
        finally:self.mode=saved
        self.events[-1]=("route_returned_true",self.item.env.data.time)
        return True,None

    def observe(self,*args):
        saved=self.mode
        if self.precision==0:self.mode="pass"
        try:return super().observe(*args)
        finally:self.mode=saved

    def full(self,spot,yaw,target):
        actual=self.routes>0 and np.array_equal(np.asarray(spot),self.item.env.position[:2])
        if actual and self.precision==0:
            saved=self.mode;self.mode="pass"
            try:super().full(spot,yaw,target)
            finally:self.mode=saved
            return None,"pick_goal_yaw_turn_rejected_by_mechanics" if saved=="mechanics" else "pick_parking_not_robust_to_tracking_tolerance"
        return super().full(spot,yaw,target)

    def fine(self,spot,*,goal_yaw,tol,timeout):
        self.precision+=1;self.fine_arguments=(list(spot),goal_yaw,tol,timeout)
        self.item.env.data.time+=20.4
        self.item.env.position[1]+=.005;self.item.env.yaw+=.02
        if self.mode=="protected":self.item.env.r6_navigation_blocked=True
        if self.mode=="numeric":self.numeric=True
        if self.mode=="contract_during_fine":self.item.driver.route_speed_contract=fixture_route_contract(999)
        if self.mode=="noncompact":
            self.item.env.tool_pos=lambda:np.array([self.item.env.position[0]+.5,self.item.env.position[1],.24])
        self.events.append(("precision_returned_false",self.item.env.data.time))
        return None if self.mode=="none_result" else False


class Contracts(unittest.TestCase):
    def test_false_route_replans_actual_pose_without_reclassifying_original(self):
        fixture=Fixture();result=fixture.run()
        self.assertTrue(result["passed"])
        self.assertEqual((fixture.routes,fixture.precision),(1,0))
        self.assertEqual([row["actual"] for row in fixture.full_calls],[False,True])
        self.assertEqual(result["checked_action"]["pick_spot"],fixture.item.env.chassis_xy().tolist())
        self.assertEqual(result["checked_action"]["execution_route_check"]["pick_goal_yaw_rad"],fixture.item.env.yaw)
        event=result["events"][0]
        self.assertFalse(event["route_executed"]);self.assertFalse(event["original_route_returned_true"])
        self.assertFalse(event["original_route_false_reclassified_as_true"])
        self.assertTrue(event["partial_route_actual_pose_revalidation_passed"])
        self.assertFalse(result["evidence"]["original_route_returned_true"])
        self.assertTrue(result["evidence"]["whole_original_parent_navigation_still_required"])
        self.assertFalse(fixture.item.env.r6_failed_probe_reset_success["original_probe_passed"])
        self.assertEqual(fixture.item.ctrl._r6_task_pick_calls,1)

    def test_actual_revalidation_happens_after_fresh_scene_on_21_second_route(self):
        fixture=Fixture();fixture.run()
        index=next(index for index,row in enumerate(fixture.events) if row[0]=="route_returned_false")
        self.assertEqual([row[0] for row in fixture.events[index+1:]],["observe","full_actual"])
        self.assertGreater(fixture.full_calls[-1]["time"],20.)

    def test_original_remaining_drop_transport_and_delivery_yaw_unchanged(self):
        fixture=Fixture();before=deepcopy(fixture.item.action);result=fixture.run()
        self.assertTrue(recovery.remaining_matches(before,result["checked_action"]))
        self.assertEqual(fixture.item.action,before)
        self.assertEqual(fixture.item.active["value"]["pick_spot"],[0.,0.])

    def test_actual_robust_or_mechanics_rejection_never_authorizes_precision(self):
        for mode in ("reject","mechanics"):
            with self.subTest(mode=mode):
                fixture=Fixture(mode=mode,count=20);result=fixture.run()
                self.assertFalse(result["passed"])
                self.assertEqual((fixture.routes,fixture.precision),(2,0))
                self.assertEqual(sum(row["actual"] for row in fixture.full_calls),2)
                self.assertTrue(all(event.get("route_executed") is False for event in result["events"] if "route_executed" in event))

    def test_actual_full_route_remaining_pose_or_yaw_mismatch_still_rejected(self):
        for mode in ("remaining_changed","bad_full_route","wrong_full_pose","wrong_full_yaw"):
            with self.subTest(mode=mode):
                fixture=Fixture(mode=mode);result=fixture.run()
                self.assertFalse(result["passed"]);self.assertEqual(fixture.precision,0)

    def test_contract_required_and_must_remain_identical_during_fresh_and_full(self):
        for mode in ("no_new_contract","missing_contract","contract_during_fresh","contract_during_full"):
            with self.subTest(mode=mode):
                fixture=Fixture(mode=mode);result=fixture.run()
                self.assertFalse(result["passed"])
                if mode!="contract_during_full":self.assertFalse(any(row["actual"] for row in fixture.full_calls))

    def test_other_planner_without_mechanical_contract_is_not_admitted(self):
        fixture=Fixture();fixture.item.driver.planner_mode="astar";result=fixture.run()
        self.assertFalse(result["passed"]);self.assertFalse(any(row["actual"] for row in fixture.full_calls))

    def test_missing_or_moved_scene_does_not_reuse_old_target(self):
        for mode in ("missing","moved"):
            with self.subTest(mode=mode):
                fixture=Fixture(mode=mode);result=fixture.run()
                self.assertFalse(result["passed"]);self.assertFalse(any(row["actual"] for row in fixture.full_calls))
                self.assertEqual(result["reason"],"post_partial_route_observation_unavailable_or_moved")

    def test_new_numeric_and_physical_abort_keep_higher_priority(self):
        for mode in ("numeric","protected","fresh_fault"):
            with self.subTest(mode=mode):
                fixture=Fixture(mode=mode)
                with self.assertRaises(recovery.HigherPrioritySafetyAbort):fixture.run()
                self.assertFalse(any(row["actual"] for row in fixture.full_calls))

    def test_lost_compact_posture_or_repeated_failed_approach_not_accepted(self):
        for mode in ("noncompact","repeated_approach"):
            with self.subTest(mode=mode):
                fixture=Fixture(mode=mode);result=fixture.run()
                self.assertFalse(result["passed"]);self.assertEqual(fixture.precision,0)

    def test_full_must_not_advance_time_or_change_actual_pose(self):
        for mode in ("pose_during_full","time_during_full"):
            with self.subTest(mode=mode):
                fixture=Fixture(mode=mode);result=fixture.run();self.assertFalse(result["passed"])
                self.assertEqual(result["events"][0]["partial_route_actual_pose_revalidation_reason"],
                    "actual_stop_or_route_contract_changed_during_full_validation")

    def test_original_internal_full_exception_not_swallowed(self):
        fixture=Fixture(mode="exception")
        with self.assertRaisesRegex(RuntimeError,"original whole validator"):fixture.run()

    def test_two_routes_maximum_and_one_static_actual_full_per_false_route(self):
        fixture=Fixture(mode="reject",count=100);result=fixture.run()
        self.assertFalse(result["passed"]);self.assertEqual((fixture.routes,fixture.precision),(2,0))
        self.assertEqual(sum(row["actual"] for row in fixture.full_calls),2)
        self.assertEqual((recovery.MAXIMUM_CANDIDATES,recovery.MAXIMUM_ROUTES,recovery.MAXIMUM_PRECISION_PER_ROUTE),(8,2,1))

    def test_original_parent_false_remains_false_after_good_actual_replan(self):
        fixture=Fixture();adapter=fixture.adapter(False)
        self.assertTrue(adapter.remember_verified_reset("blue",original_remember_accepted=True))
        result=adapter.navigate(fixture.item.env,fixture.item.driver,fixture.item.target,full_collision_check=True)
        self.assertFalse(result[1]);self.assertEqual(len(fixture.parent_calls),1)
        self.assertEqual(fixture.parent_calls[0]["kwargs"],{"full_collision_check":True,"move_away":False})
        self.assertFalse(adapter.pick_target.ready)

    def test_original_parent_success_still_required_for_ready_pick_handoff(self):
        fixture=Fixture();adapter=fixture.adapter(True)
        self.assertTrue(adapter.remember_verified_reset("blue",original_remember_accepted=True))
        result=adapter.navigate(fixture.item.env,fixture.item.driver,fixture.item.target)
        self.assertTrue(result[1]);self.assertEqual(len(fixture.parent_calls),1)
        self.assertTrue(adapter.pick_target.ready)
        self.assertEqual(fixture.parent_calls[0]["active"]["pick_spot"],fixture.item.env.chassis_xy().tolist())
        self.assertEqual(fixture.item.ctrl._r6_task_pick_calls,1)

    def test_precision_false_can_replan_actual_stop_without_success_of_old_precision(self):
        fixture=PrecisionFixture();result=fixture.run()
        self.assertTrue(result["passed"]);self.assertEqual((fixture.routes,fixture.precision),(1,1))
        self.assertEqual([row["actual"] for row in fixture.full_calls],[False,True,True])
        event=result["events"][0]
        self.assertTrue(event["route_executed"])
        self.assertFalse(event["original_public_precision_returned_true"])
        self.assertFalse(event["original_precision_false_reclassified_as_true"])
        self.assertTrue(event["precision_false_actual_pose_revalidation_passed"])
        self.assertTrue(result["evidence"]["actual_pose_replan_after_precision_false"])
        self.assertFalse(result["evidence"]["actual_pose_replan_after_partial_route"])
        self.assertTrue(result["evidence"]["original_route_returned_true"])
        self.assertFalse(result["evidence"]["original_public_precision_returned_true"])
        self.assertEqual(result["checked_action"]["pick_spot"],fixture.item.env.chassis_xy().tolist())
        self.assertEqual(fixture.fine_arguments[2:],(.005,20.))

    def test_precision_false_reobserves_after_original20second_motion(self):
        fixture=PrecisionFixture();fixture.run()
        index=next(i for i,row in enumerate(fixture.events) if row[0]=="precision_returned_false")
        self.assertEqual([row[0] for row in fixture.events[index+1:]],["observe","full_actual"])
        self.assertGreater(fixture.full_calls[-1]["time"]-fixture.full_calls[-2]["time"],20.)

    def test_precision_false_full_rejection_keeps_original_two_route_two_precision_cap(self):
        fixture=PrecisionFixture(mode="reject",count=20);result=fixture.run()
        self.assertFalse(result["passed"]);self.assertEqual((fixture.routes,fixture.precision),(2,2))
        self.assertEqual(sum(row["actual"] for row in fixture.full_calls),4)
        self.assertTrue(all(event.get("original_public_precision_returned_true") is False
            for event in result["events"] if event["precision_attempted"]))

    def test_precision_false_fresh_missing_or_shift_over80mm_refuses_actual_action(self):
        for mode in ("missing","moved"):
            with self.subTest(mode=mode):
                fixture=PrecisionFixture(mode=mode);result=fixture.run()
                self.assertFalse(result["passed"]);self.assertEqual(len(fixture.full_calls),2)
                self.assertEqual(result["reason"],"post_precision_false_observation_unavailable_or_moved")

    def test_precision_false_cannot_swallow_numeric_physical_or_payload_abort(self):
        for mode in ("numeric","protected","fresh_fault"):
            with self.subTest(mode=mode):
                fixture=PrecisionFixture(mode=mode)
                with self.assertRaises(recovery.HigherPrioritySafetyAbort):fixture.run()
                self.assertEqual(len(fixture.full_calls),2)

    def test_precision_false_requires_same_contract_actual_snapshot_and_remaining_action(self):
        for mode in ("contract_during_fine","contract_during_fresh","contract_during_full",
                     "pose_during_full","time_during_full","remaining_changed","bad_full_route","wrong_full_pose","wrong_full_yaw","noncompact"):
            with self.subTest(mode=mode):
                fixture=PrecisionFixture(mode=mode);result=fixture.run()
                self.assertFalse(result["passed"]);self.assertEqual(fixture.precision,1)

    def test_nonarrival_mechanical_rejection_never_authorizes_precision_false_recovery(self):
        fixture=PrecisionFixture(mode="mechanics");result=fixture.run()
        self.assertFalse(result["passed"]);self.assertEqual(fixture.precision,0)
        self.assertNotIn("precision_false_actual_pose_revalidation_attempted",result["events"][0])

    def test_unknown_precision_return_is_not_false_motion_admission(self):
        fixture=PrecisionFixture(mode="none_result");result=fixture.run()
        self.assertFalse(result["passed"]);self.assertEqual(len(fixture.full_calls),2)
        self.assertNotIn("precision_false_actual_pose_revalidation_attempted",result["events"][0])

    def test_original_parent_false_is_not_overridden_after_precision_false_actual_replan(self):
        fixture=PrecisionFixture();adapter=fixture.adapter(False)
        self.assertTrue(adapter.remember_verified_reset("blue",original_remember_accepted=True))
        result=adapter.navigate(fixture.item.env,fixture.item.driver,fixture.item.target)
        self.assertFalse(result[1]);self.assertEqual(len(fixture.parent_calls),1)
        self.assertFalse(adapter.pick_target.ready);self.assertEqual((fixture.routes,fixture.precision),(1,1))


def hashes():
    names=("pick_navigation_recovery_r6.py","main_ub4_9_r6.py","validate_partial_route_pose_replan_r6.py",
        "pick_arrival_precision_r6.py","validate_pick_navigation_recovery_r6.py","validate_rgb_feedback_binding_r6.py")
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True);args=parser.parse_args()
    output=(ROOT/args.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():raise ValueError("fresh isolated candidate output required")
    before=hashes();result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts));after=hashes()
    proof={"schema_version":1,"passed":result.wasSuccessful() and before==after,"tests_run":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"source_sha256_before":before,"source_sha256_after":after,
        "physics_steps":0,"robot_trials":0,"Env_or_model_created":False,"whole_action_computations_stubbed":True,
        "original_driver_route_false_reclassified":False,"arrival_tolerances_or_mechanics_limits_relaxed":False,
        "extra_route_precision_or_grasp_attempt_budget":0,"source_root":str(ROOT)}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as stream:json.dump(proof,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    print({"passed":proof["passed"],"tests_run":result.testsRun})
    return 0 if proof["passed"] else 1


if __name__=="__main__":raise SystemExit(main())
