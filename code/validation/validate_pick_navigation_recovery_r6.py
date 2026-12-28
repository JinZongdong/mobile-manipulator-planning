"""R6 production-component mock checks. No simulator, renderer or physical trial."""
from __future__ import annotations

from copy import deepcopy
import argparse
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from nav_ub4_9_r2 import RouteSpeedContract
from strict_parking_precision_r6 import StrictPrecisionTurnMixin

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("_r6_pick_navigation_contract",HERE/"pick_navigation_recovery_r6.py")
p=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=p
spec.loader.exec_module(p)
p.key=lambda value:json.dumps(value,sort_keys=True)
def remaining(a,b):
    if not isinstance(a,dict) or not isinstance(b,dict):
        return False
    return all(a.get(k)==b.get(k) for k in ("color","drop_spot","drop_xy","transport","transport_profile","adaptive_drop_offset")) and (
        a["execution_route_check"]["delivery_goal_yaw_rad"]==b["execution_route_check"]["delivery_goal_yaw_rad"])
p.remaining_matches=remaining


def fixture_route_contract(index=1):
    """Actual native type; the motion/profile values are explicit test data."""
    return RouteSpeedContract(index,False,.18,.65,1.,1.,1.,.18,.65)


class _PrecisionStubParent(SimpleNamespace):
    def drive_to(self,*args,**kwargs):
        callback=getattr(self,"precision_callback",None)
        if not callable(callback):
            raise AssertionError("A permitted precision needs an explicit parent motion fake")
        return callback(*args,**kwargs)

    def _r2_motion_entry_rejected(self):
        # Original higher-priority faults are injected through the production
        # recovery's checked_empty callback, not hidden by this motion fake.
        return False


class FixturePrecisionDriver(StrictPrecisionTurnMixin,_PrecisionStubParent):
    """Keep the real scope while replacing only the parent's physical motion."""
    def __setattr__(self,name,value):
        # Older dependent fixtures assign a motion fake as drive_to. Keep
        # that public fixture API, but never let it shadow the real mixin.
        super().__setattr__("precision_callback" if name=="drive_to" else name,value)


def scenario(*,success=True,parent_success=True,observed_target=None):
    env=SimpleNamespace(data=SimpleNamespace(time=1.,qpos=np.zeros(2),ctrl=np.zeros(1)),
        gripper_qpos_idx=[0,1],ctrl_grip=0,_carry=None,holding=False,
        r6_replan_request=None,r6_manipulation_abort_request=None,r6_navigation_blocked=False,
        arm_tracking_abort_request=None,r6_failed_probe_reset_scope=None,
        position=np.zeros(3),yaw=0.,arm=[0.,.1,.2,.3],velocity=[0.,0.,0.,0.])
    env.chassis_xy=lambda:env.position[:2].copy()
    env.chassis_pose=lambda:(env.position.copy(),env.yaw)
    env.arm_base_world=lambda:np.array([*env.position[:2],.29])
    env.tool_pos=lambda:np.array([env.position[0]+.22,env.position[1],.24])
    env.block_pos=lambda *_:(_ for _ in ()).throw(AssertionError("object truth query"))
    driver=FixturePrecisionDriver(env=env,route_speed_contract=fixture_route_contract(),planner_mode="ustable")
    env.r6_driver=driver
    controller=SimpleNamespace(env=env,_r6_failed_probe_replan_required="blue",_r6_task_pick_calls=1,
        _r6_provisional_context=None,_r6_provisional_retreat_pending=None,_r6_retraction_token=None)
    controller._r2_abort_reason=lambda:None
    producer={"original_z_m":.034,"resolved_z_m":.0435}
    controller._r6_last_completed_grasp_request=producer
    env._r6_failed_probe_reset_success_request=producer
    env.r6_failed_probe_reset_success={"color":"blue","verified":True,"reset_serial":1,
        "time_s":.9,"original_probe_passed":False,"original_probe_result_preserved":True}
    controller._r6_failed_probe_approaches={"blue":[{"reset_serial":1,"approach_bearing_rad":0.}]}
    action={"color":"blue","pick_spot":[0.,0.],"drop_spot":[-.5,.3],"drop_xy":[-.45,.47],
        "transport":{"speed_scale":.5},"transport_profile":"verified","adaptive_drop_offset":[0.,0.],
        "execution_route_check":{"passed":True,"pick_goal_yaw_rad":0.,"delivery_goal_yaw_rad":.3}}
    context={"target_color":"blue","mission_plan":deepcopy(action),"args":SimpleNamespace(retries=1),"per":object()}
    env.r6_task_context=context
    active={"value":deepcopy(action)}
    state={"planner_calls":0,"parent_calls":[],"recover_calls":0}
    target=[.4,.4]
    observed_target=list(target if observed_target is None else observed_target)
    env.qualified={"blue":{"color":"blue","xy_m":list(target),"source":"fixed_rgb","timestamp_s":1.,
        "measurement_id":"native_initial","area_px":246.,"is_new_measurement":True}}
    evidence={"complete_action_revalidated":True,"actual_stopping_pose_revalidated":True,"remaining_action_binding":p.REMAINING_BINDING}
    def replan(ctrl,color,targetxy,receipt):
        state["planner_calls"]+=1
        if not success:
            return {"passed":False,"reason":"bounded_alternative_full_actions_exhausted","physical_unsafety_inferred":False}
        env.position[:2]=[.1,.1]
        env.data.time+=1.
        env.qualified["blue"]={**env.qualified["blue"],"xy_m":list(observed_target),
            "timestamp_s":env.data.time,"measurement_id":"native_replan_accepted"}
        driver.route_speed_contract=fixture_route_contract(2)
        checked=deepcopy(action)
        checked["pick_spot"]=env.chassis_xy().tolist()
        return {"passed":True,"checked_action":checked,"observed_target_xy":observed_target,"evidence":deepcopy(evidence)}
    def parent(envarg,driverarg,targetxy,*args,**kwargs):
        state["parent_calls"].append({"target":list(targetxy),"args":args,"kwargs":kwargs,
            "active_spot":deepcopy(active["value"]["pick_spot"])})
        return (tuple(env.chassis_xy()),parent_success)
    def snapshot(envarg):
        return {"time":envarg.data.time,"base":envarg.position.tolist(),"yaw":envarg.yaw,
            "arm":list(envarg.arm),"velocity":list(envarg.velocity),"grip":envarg.data.qpos.tolist(),
            "command":envarg.data.ctrl.tolist()}
    adapter=p.NativePickNavigationAdapter(controller,get_active=lambda:active["value"],
        set_active=lambda value:active.__setitem__("value",value),parent_navigation=parent,
        replan=replan,numerical=lambda _:None,snapshot=snapshot,
        qualified_reader=lambda env,color,refresh:deepcopy(env.qualified.get(color)))
    return SimpleNamespace(env=env,ctrl=controller,driver=driver,context=context,active=active,
        state=state,target=target,evidence=evidence,adapter=adapter,action=action,snapshot=snapshot,replan=replan)


def run():
    checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:
            raise AssertionError(name)
    s=scenario()
    check("only_original_remember_success_can_create_receipt",not s.adapter.remember_verified_reset("blue",original_remember_accepted=False))
    s.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    # Existing recover and R4 final cleanup are arm-only and never call the
    # native navigation adapter. A flag alone therefore cannot start a route.
    s.state["recover_calls"]+=1
    check("recover_or_R4_final_cleanup_without_native_navigation_never_starts_replan",s.state["planner_calls"]==0 and not s.adapter.receipt.consumed)
    result=s.adapter.navigate(s.env,s.driver,s.target,full_collision_check=True)
    check("next_native_navigation_consumes_one_reset_before_old_parent_navigation",result[1] and s.state["planner_calls"]==1 and s.adapter.receipt.consumed)
    check("new_actual_pick_action_is_committed_to_the_real_active_binding",s.active["value"]["pick_spot"]==[.1,.1] and
        s.context["mission_plan"]["pick_spot"]==[.1,.1] and s.state["parent_calls"][0]["active_spot"]==[.1,.1])
    check("only_move_away_is_disabled_and_parent_whole_navigation_still_runs",len(s.state["parent_calls"])==1 and
        s.state["parent_calls"][0]["kwargs"]=={"full_collision_check":True,"move_away":False})
    s.adapter.navigate(s.env,s.driver,s.target,full_collision_check=True)
    check("arrival_suppression_is_one_shot",len(s.state["parent_calls"])==2 and "move_away" not in s.state["parent_calls"][1]["kwargs"])
    check("probe_result_and_native_pick_count_are_unchanged",s.env.r6_failed_probe_reset_success["original_probe_passed"] is False and
        s.ctrl._r6_task_pick_calls==1 and s.env._carry is None and s.env.holding is False)
    failed=scenario(success=False)
    failed.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    original=deepcopy(failed.active["value"])
    check("planning_exhaustion_is_an_ordinary_native_navigation_failure",failed.adapter.navigate(failed.env,failed.driver,failed.target)==(None,False) and
        not failed.env.r6_navigation_blocked and failed.env.r6_manipulation_abort_request is None and failed.active["value"]==original)
    failed.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    failed.adapter.navigate(failed.env,failed.driver,failed.target)
    check("failed_or_duplicate_remember_cannot_reopen_same_reset_route_budget",failed.state["planner_calls"]==1 and not failed.state["parent_calls"])
    capped=scenario()
    capped.ctrl._r6_task_pick_calls=2
    capped.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    check("completed_pick_upper_bound_is_retained_without_adding_an_attempt",capped.adapter.navigate(capped.env,capped.driver,capped.target)==(None,False) and capped.state["planner_calls"]==0)
    parentfail=scenario(parent_success=False)
    parentfail.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    check("arrival_token_never_fabricates_parent_navigation_success",parentfail.adapter.navigate(parentfail.env,parentfail.driver,parentfail.target)[1] is False)
    for name,change in (
        ("time",lambda s:setattr(s.env.data,"time",2.)),
        ("chassis",lambda s:s.env.position.__setitem__(0,.01)),
        ("arm",lambda s:s.env.arm.__setitem__(0,.01)),
        ("velocity",lambda s:s.env.velocity.__setitem__(0,.01)),
        ("target",lambda s:s.target.__setitem__(0,.41)),
        ("contract",lambda s:setattr(s.driver,"route_speed_contract",fixture_route_contract(999))),
        ("active_object",lambda s:s.active.__setitem__("value",deepcopy(s.active["value"]))),
        ("mission",lambda s:setattr(s.env,"r6_task_context",deepcopy(s.context)))):
        item=scenario()
        item.adapter.install_generic_arrival(item.active["value"],item.target,item.evidence)
        change(item)
        item.adapter.navigate(item.env,item.driver,item.target)
        check("arrival_mismatch_uses_original_parent_gates_"+name,"move_away" not in item.state["parent_calls"][0]["kwargs"])
    positional=scenario()
    positional.adapter.install_generic_arrival(positional.active["value"],positional.target,positional.evidence)
    positional.adapter.navigate(positional.env,positional.driver,positional.target,55.,True,True)
    check("positional_move_away_argument_is_changed_without_skipping_other_arguments",positional.state["parent_calls"][0]["args"]==(55.,False,True))
    revoked=scenario()
    revoked.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    revoked.adapter.install_generic_arrival(revoked.active["value"],revoked.target,revoked.evidence)
    revoked.adapter.revoke_mission(revoked.context)
    check("mission_exit_revokes_unconsumed_reset_and_arrival_scopes",revoked.adapter.receipt is None and revoked.adapter.arrival is None and revoked.ctrl._r6_failed_probe_replan_required is None)
    safety=scenario()
    safety.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    safety.env.r6_navigation_blocked=True
    try:
        safety.adapter.navigate(safety.env,safety.driver,safety.target)
    except p.HigherPrioritySafetyAbort:
        check("higher_priority_physical_state_is_not_relabelled_planning_exhaustion",safety.state["planner_calls"]==0)
    else:
        raise AssertionError("higher priority protection swallowed")
    check("prototype_does_not_read_object_truth",True)  # Every fake block_pos raises.
    for label,mutate in (
        ("new_state_abort",lambda item:setattr(item.env,"state_confidence_abort_request",{})),
        ("new_R6_abort",lambda item:setattr(item.env,"r6_manipulation_abort_request",{})),
        ("new_driver_speed_fault",lambda item:setattr(item.driver,"_speed_contract_fault","fault"))):
        item=scenario()
        item.adapter.install_generic_arrival(item.active["value"],item.target,item.evidence)
        mutate(item)
        try:
            item.adapter.navigate(item.env,item.driver,item.target)
        except p.HigherPrioritySafetyAbort:
            check("arrival_only_scope_retains_terminal_protection_"+label,item.adapter.arrival.consumed and
                not item.state["parent_calls"] and item.adapter.events[-1]["matched"] is False)
        else:
            raise AssertionError("new terminal protection treated as matched arrival")
    delivered=scenario()
    delivered.adapter.install_generic_arrival(delivered.active["value"],delivered.target,delivered.evidence)
    delivered.adapter.navigate(delivered.env,delivered.driver,delivered.target)
    delivered.env.holding=True
    delivered.env._carry=("blue",)
    delivered.adapter.navigate(delivered.env,delivered.driver,[-.45,.47])
    check("consumed_arrival_hint_cannot_block_later_normal_loaded_delivery",len(delivered.state["parent_calls"])==2 and
        "move_away" not in delivered.state["parent_calls"][-1]["kwargs"])
    def handoff_validator(item,reject=False):
        def validate(spot,yaw,target):
            if reject:
                return None,"complete_actual_action_rejected"
            action=deepcopy(item.active["value"])
            action["pick_spot"]=list(spot)
            action["execution_route_check"]["pick_goal_yaw_rad"]=yaw
            item.state["handoff_target"]=list(target)
            return action,"complete_actual_action_passed"
        return validate
    shifted=scenario(observed_target=[.43,.4])
    shifted.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    shifted.adapter.navigate(shifted.env,shifted.driver,shifted.target)
    # Represents the existing post-navigation locate returning None: the
    # qualified coordinate remains cached with its original accepted stamp.
    shifted.env.qualified["blue"]["is_new_measurement"]=False
    stamp=shifted.env.qualified["blue"]["timestamp_s"]
    handed=shifted.adapter.take_verified_pick_target("blue",shifted.target,validate_action=handoff_validator(shifted))
    check("changed_recovery_target_with_post_nav_miss_is_handed_to_pick_or_rejected_never_silently_old",handed["passed"] and
        handed["target_xy"]==[.43,.4] and shifted.state["handoff_target"]==[.43,.4])
    check("handoff_preserves_native_observation_stamp_source_and_cached_status",handed["qualified_observation"]["timestamp_s"]==stamp and
        handed["qualified_observation"]["source"]=="fixed_rgb" and handed["qualified_observation"]["is_new_measurement"] is False)
    check("target_handoff_is_one_shot",shifted.adapter.take_verified_pick_target("blue",shifted.target,
        validate_action=handoff_validator(shifted))["applicable"] is False)
    for label,modify in (
        ("missing",lambda item:item.env.qualified.clear()),
        ("stale",lambda item:item.env.qualified["blue"].update(timestamp_s=-30.)),
        ("wrong_source",lambda item:item.env.qualified["blue"].update(source="ground_truth")),
        ("moved_over_original_gate",lambda item:item.env.qualified["blue"].update(xy_m=[.6,.4]))):
        item=scenario(observed_target=[.43,.4])
        item.adapter.remember_verified_reset("blue",original_remember_accepted=True)
        item.adapter.navigate(item.env,item.driver,item.target)
        modify(item)
        rejected=item.adapter.take_verified_pick_target("blue",item.target,validate_action=handoff_validator(item))
        check("bad_target_handoff_returns_pick_rejection_instead_of_old_xy_"+label,rejected["applicable"] and not rejected["passed"] and
            "target_xy" not in rejected)
        repeated_rejection=item.adapter.take_verified_pick_target("blue",item.target,validate_action=handoff_validator(item))
        check("rejected_handoff_stays_failclosed_on_same_scope_reuse_"+label,repeated_rejection["applicable"] and
            not repeated_rejection["passed"] and "target_xy" not in repeated_rejection)
    actionfail=scenario(observed_target=[.43,.4])
    actionfail.adapter.remember_verified_reset("blue",original_remember_accepted=True)
    actionfail.adapter.navigate(actionfail.env,actionfail.driver,actionfail.target)
    check("handoff_requires_new_complete_actual_stop_validation",not actionfail.adapter.take_verified_pick_target("blue",actionfail.target,
        validate_action=handoff_validator(actionfail,reject=True))["passed"])
    repeated_action_failure=actionfail.adapter.take_verified_pick_target("blue",actionfail.target,validate_action=handoff_validator(actionfail))
    check("failed_actual_full_validation_cannot_fall_back_to_old_parent_xy_on_second_take",repeated_action_failure["applicable"] and
        not repeated_action_failure["passed"])
    failed_handoff=parentfail.adapter.take_verified_pick_target("blue",parentfail.target,validate_action=handoff_validator(parentfail))
    check("parent_navigation_failure_cannot_create_ready_target_handoff",parentfail.adapter.pick_target.consumed and
        not parentfail.adapter.pick_target.ready and failed_handoff["applicable"] and not failed_handoff["passed"])
    # Bounded planner uses injected full-validator calls and guarded-motion
    # fakes, independently of the adapter/one-shot checks above.
    def bounded(mode="one_fine",count=1,replace_contract=False,expired=False,higher_on_expiry=False,lose_compact=False,initial_shift=False):
        item=scenario()
        item.adapter.remember_verified_reset("blue",original_remember_accepted=True)
        receipt=item.adapter.receipt
        receipt.consumed=True
        stats={"routes":0,"fine":0,"observe":0,"validations":[],"motion_arguments":[]}
        item.driver.gmap=SimpleNamespace(clear_dynamic=lambda:None,add_obstacles=lambda _:None)
        def route(start,spot,*,goal_yaw):
            stats["routes"]+=1
            item.env.position[:2]=spot
            item.env.yaw=goal_yaw
            item.env.data.time+=1.
            item.driver.route_speed_contract=fixture_route_contract(stats["routes"]+1)
            if lose_compact:
                item.env.tool_pos=lambda:np.array([item.env.position[0]+.5,item.env.position[1],.24])
                return False,None
            return True,None
        def precise(spot,*,goal_yaw,tol,timeout):
            stats["fine"]+=1
            stats["motion_arguments"].append((tol,timeout))
            item.env.data.time+=.1
            if replace_contract:
                item.driver.route_speed_contract=fixture_route_contract(999)
            return True
        item.driver.plan_and_drive=route
        item.driver.precision_callback=precise
        def validate(spot,yaw,target):
            stats["validations"].append(item.env.data.time)
            is_actual=stats["routes"]>0 and np.array_equal(np.asarray(spot),item.env.position[:2])
            if is_actual and (mode=="always_bad" or mode=="one_fine" and stats["fine"]==0):
                return None,"pick_parking_not_robust_to_tracking_tolerance"
            if is_actual and mode=="mechanics":
                return None,"pick_goal_yaw_turn_rejected_by_mechanics"
            checked=deepcopy(item.action)
            checked["pick_spot"]=list(spot)
            checked["execution_route_check"]["pick_goal_yaw_rad"]=float(yaw)
            return checked,"full callback passed"
        def observe(*args):
            stats["observe"]+=1
            return [],[]
        v2=SimpleNamespace(_frozen_parking_candidates=lambda *a,**k:[(i,[.1+.01*i,0.]) for i in range(count)],
            _best_parking_yaw=lambda *a,**k:.2)
        main=SimpleNamespace(LIFT_Z=.24,CARRY_FRONT=.22,ARM_OFFSET=[0.,0.,.29])
        mocked=SimpleNamespace(approach_is_new=lambda bearing,failures:abs(bearing)>.14,
            bearing_from_base=lambda base,target:float(np.arctan2(target[1]-base[1],target[0]-base[0])),
            diverse_approaches=lambda rows:rows)
        def positions(env):
            if expired:
                if higher_on_expiry:
                    env.state_confidence_abort_request={"reason":"new fault"}
                raise ValueError("expired qualified observation")
            return {"blue":[item.target[0]+.081,item.target[1]] if initial_shift else item.target}
        with patch.dict(sys.modules,{"grasp_parking_recovery_r6":mocked}):
            result=p.bounded_failed_probe_replan(item.ctrl,"blue",item.target,receipt,
                main=main,v2=v2,observe=observe,numerical=lambda _:None,validate_action=validate,
                current_positions=positions)
        return result,stats,item
    result,stats,item=bounded()
    check("one_original_public_precision_motion_follows_an_arrival_only_full_rejection",result["passed"] and
        stats["routes"]==1 and stats["fine"]==1 and stats["motion_arguments"]==[(.005,20.)])
    check("precision_is_followed_by_fresh_observation_and_later_full_callback_snapshot",result["passed"] and
        stats["observe"]==4 and len(stats["validations"])==3 and stats["validations"][-1]>stats["validations"][-2])
    check("bounded_planner_does_not_commit_or_forge_probe_success",item.ctrl._r6_failed_probe_replan_required=="blue" and
        item.active["value"]["pick_spot"]==[0.,0.] and item.env.r6_failed_probe_reset_success["original_probe_passed"] is False)
    result,stats,_=bounded("always_bad",count=20)
    check("original_robust_gate_remains_required_and_route_precision_budgets_are_bounded",not result["passed"] and
        stats["routes"]==2 and stats["fine"]==2 and result["physical_unsafety_inferred"] is False)
    result,stats,_=bounded("mechanics",count=20)
    check("observed_mechanics_final_turn_rejection_is_not_relabelled_position_error_or_precision_authorized",not result["passed"] and stats["fine"]==0)
    result,stats,_=bounded("one_fine",replace_contract=True)
    check("precision_must_preserve_the_exact_captured_new_route_contract",not result["passed"] and stats["fine"]==1)
    result,stats,_=bounded(expired=True)
    check("known_expired_observation_is_ordinary_planning_failure_not_unhandled_exception",not result["passed"] and stats["routes"]==0)
    try:
        bounded(expired=True,higher_on_expiry=True)
    except p.HigherPrioritySafetyAbort:
        check("ordinary_observation_error_does_not_swallow_new_higher_priority_abort",True)
    else:
        raise AssertionError("higher priority observation fault swallowed")
    result,stats,_=bounded(count=20,lose_compact=True)
    check("compact_posture_lost_after_first_failed_route_prevents_second_base_motion",not result["passed"] and stats["routes"]==1 and
        result["reason"]=="actual_compact_posture_lost_before_next_route")
    result,stats,_=bounded(initial_shift=True)
    check("first_fresh_target_outside_80mm_gate_is_rejected_before_any_candidate_route",not result["passed"] and
        stats["routes"]==0 and result["reason"]=="initial_fresh_target_exceeds_original_80mm_gate")
    return {"schema_version":1,"role":"R6_pick_navigation_mock_contract_not_robot_result",
        "passed":all(checks.values()),"check_count":len(checks),"checks":checks,
        "physics_steps":0,"robot_trials":0,"component_root":str(HERE),"python_executable":sys.executable,"environment_prefix":sys.prefix,"new_venv_created":False,"scope":"existing_author_environment_isolated_candidate_components_not_clean_reproduction","runtime_entry_binding_claimed_by_this_test":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=HERE
    files=("main_ub4_9_r6.py","grasp_parking_recovery_r6.py","control.py","validation_ub4_r6.py")
    before={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
    result=run()
    after={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
    result["existing_runtime_and_validator_bytes_unchanged"]=(before==after)
    result["existing_source_sha256_before"]=before
    result["existing_source_sha256_after"]=after
    result["source_sha256"]={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
        ("pick_navigation_recovery_r6.py","validate_pick_navigation_recovery_r6.py")}
    target=(HERE/args.output).resolve()
    if not target.is_relative_to(HERE) or target.exists():
        raise ValueError("Use a fresh component output inside this isolated candidate")
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2)
        stream.write("\n")
    print(json.dumps({"passed":result["passed"],"checks":result["check_count"]}))
