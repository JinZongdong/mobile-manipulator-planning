"""Pure recovery orchestration tests using fake gates; no robot simulation.

The real recovery-session parent gates have their own independent contracts.
These tests verify that orchestration calls them in the right order, maintains
the pending event, and does not authorize a route or commit an action early.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import pick_feedback_recovery_r6 as recovery


ROOT = Path(__file__).resolve().parent


def scenario(*, current_rejected=False, validation=None, route_ok=True, route_hook=None,
             missing=False, wide_target_shift=False, stale_contract=False, candidate_count=3, compact=True,
             precision_ok=True, precision_hook=None):
    env = SimpleNamespace(data=SimpleNamespace(time=1., qpos=np.zeros(2), ctrl=np.zeros(1)),
        gripper_qpos_idx=[0,1], ctrl_grip=0, _carry=None, holding=False,
        r6_manipulation_abort_request=None, r6_navigation_blocked=False,
        arm_tracking_abort_request=None, r6_failed_probe_reset_scope=None,
        xyz=np.zeros(3), yaw=0., tool=np.array([.22 if compact else .45, 0., .24]),
        positions={"red": [.4, 0.], "blue": [.8, .3], "yellow": [.7, -.3]})
    env.r6_replan_request = {"target_color": "red", "interrupted_operation": "pick", "retraction_verified": True,
        "interrupted_request": {"reason": "unsafe_manipulation_segment", "provisional_unregistered_payload": False}}
    original_request = env.r6_replan_request
    env.chassis_pose = lambda: (env.xyz.copy(), env.yaw)
    env.chassis_xy = lambda: env.xyz[:2].copy()
    env.tool_pos = lambda: env.tool.copy()
    env.arm_base_world = lambda: np.array([*env.xyz[:2], .29])
    env.block_pos = lambda *_: (_ for _ in ()).throw(AssertionError("truth object query"))
    ctrl = SimpleNamespace(env=env, _r6_target_color=None, _r6_operation=None,
        _r6_provisional_context=None, _r6_provisional_retreat_pending=None, parent_abort=None,
        moves=0, move_ok=True, dishonest_compact=False)
    ctrl._r2_abort_reason = lambda: ctrl.parent_abort
    def move_tool(target):
        ctrl.moves += 1
        if ctrl.move_ok and not ctrl.dishonest_compact:
            env.tool = np.asarray(target, float)
        return ctrl.move_ok
    def move_xy(x0, y0, x1, y1, z):
        return move_tool([x1,y1,z])
    ctrl.move_tool, ctrl.move_xy = move_tool, move_xy
    env.execution_safety_controller = ctrl
    driver = SimpleNamespace(_r6_recovery_request_authorized=None, planner_mode="ustable",
        route_speed_contract=None, calls=0, authorized_calls=0, precision_calls=0, precision_arguments=[])
    driver.gmap = SimpleNamespace(clear_dynamic=lambda: None, add_obstacles=lambda _: None)
    def route(start, spot, *, goal_yaw):
        driver.calls += 1
        if driver._r6_recovery_request_authorized is not original_request:
            raise AssertionError("Route executed without exact temporary request")
        driver.authorized_calls += 1
        if route_hook:
            route_hook(env, ctrl, driver)
        if route_ok:
            env.xyz[:2], env.yaw = spot, goal_yaw
            env.tool = env.arm_base_world() + np.array([.22*np.cos(goal_yaw), .22*np.sin(goal_yaw), -.05])
            env.data.time += 1.
            if not stale_contract:
                driver.route_speed_contract = SimpleNamespace(index=driver.calls)
        return route_ok, None
    driver.plan_and_drive, env.r6_driver = route, driver
    def precise(spot, *, goal_yaw, tol, timeout):
        driver.precision_calls += 1
        driver.precision_arguments.append({"tol":tol,"timeout":timeout})
        if driver._r6_recovery_request_authorized is not original_request:
            raise AssertionError("Precision executed without exact temporary request")
        if precision_hook:
            precision_hook(env,ctrl,driver)
        if precision_ok:
            env.xyz[:2],env.yaw=spot,goal_yaw
            env.tool=env.arm_base_world()+np.array([.22*np.cos(goal_yaw),.22*np.sin(goal_yaw),-.05])
            env.data.time+=.1
        return precision_ok
    driver.drive_to=precise
    template = {"color": "red", "pick_spot": [0.,0.], "drop_spot": [-.5,.3], "drop_xy": [-.45,.49],
        "transport": {"front_m": .22, "speed_scale": .5}, "transport_profile": "verified",
        "adaptive_drop_offset": [0.,0.], "execution_route_check": {"delivery_goal_yaw_rad": .3}}
    context = {"mission_plan": template, "per": object(), "args": object(), "zone_xy": [-.45,.55]}
    sessions, calls = [], {"validate": 0, "observe": 0}
    class Session:
        def __init__(self):
            self.time, self.request, self.signature = env.data.time, original_request, deepcopy(original_request)
            sessions.append(self)
        def ensure_control_ready(self, stage):
            if env.r6_replan_request is not self.request or env.r6_replan_request != self.signature:
                raise ValueError("authorization changed")
        def validate(self, positions, zone, start, yaw, action, overrides):
            calls["validate"] += 1
            if current_rejected and calls["validate"] == 1:
                return None, "current full gate rejected"
            result = deepcopy(action)
            result["execution_route_check"] = {"passed": True, "pick_goal_yaw_rad": overrides["pick"],
                "delivery_goal_yaw_rad": overrides["delivery"]}
            if validation:
                return validation(calls["validate"], result, env)
            return result, "full checked"
        def assert_snapshot(self, stage):
            if env.data.time != self.time:
                raise ValueError("planning snapshot changed")
    def factory(*_):
        return Session()
    @contextmanager
    def scope():
        yield SimpleNamespace(assert_immutable=lambda: None)
    def observe(*_):
        calls["observe"] += 1
        if wide_target_shift and calls["observe"] > 1:
            env.positions["red"] = [.6,0.]
        return [(*xy,.05,color) for color,xy in env.positions.items()], ["red"] if missing else []
    main = SimpleNamespace(LIFT_Z=.24, CARRY_FRONT=.22, ARM_OFFSET=np.array([0.,0.,.29]))
    v2 = SimpleNamespace(_parking_pose_robust=lambda *_, **__: True,
        _frozen_parking_candidates=lambda *_, **__: [(i,[.1+i*.01,.1]) for i in range(candidate_count)],
        _best_parking_yaw=lambda *_, **__: .2)
    def same_remaining(before, after):
        return all(before.get(key) == after.get(key) for key in
            ("color","drop_spot","drop_xy","transport","transport_profile","adaptive_drop_offset")) and (
                before["execution_route_check"]["delivery_goal_yaw_rad"] == after["execution_route_check"]["delivery_goal_yaw_rad"])
    def execute():
        with patch.multiple(recovery, _new_session=factory, _leaf_scope=scope,
            _positions=lambda _: deepcopy(env.positions), _rank_diverse=lambda rows: rows,
            _exact=lambda value: json.dumps(value, sort_keys=True), _same_remaining=same_remaining):
            return recovery.consume_verified_empty_pick_recovery(ctrl,"red",context=context,engine=object(),
                main=main,v2=v2,observe=observe,numerical=lambda _: None)
    return SimpleNamespace(env=env,ctrl=ctrl,driver=driver,context=context,execute=execute,
        sessions=sessions,calls=calls,request=original_request,original_template=deepcopy(template))


def run_checks():
    checks = {}
    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise AssertionError(name)
    current = scenario()
    result = current.execute()
    check("fresh_current_stop_can_pass_without_invented_motion_or_new_speed_contract", result["passed"] and
        current.driver.calls == 0 and result["evidence"]["base_motion_not_required"] and
        not result["evidence"]["new_speed_contract_created_or_claimed"])
    check("successful_proposal_keeps_same_pending_request_and_original_mission", current.env.r6_replan_request is current.request and
        current.context["mission_plan"] == current.original_template and current.env.holding is False and current.env._carry is None)
    check("helper_does_not_forge_probe_or_reset_success", not result["probe_success_or_reset_serial_created"] and
        not hasattr(current.env,"r6_failed_probe_reset_success") and not hasattr(current.ctrl,"_r6_failed_probe_replan_required"))
    moved = scenario(current_rejected=True)
    result = moved.execute()
    check("candidate_full_gate_precedes_only_exact_authorized_guarded_route", result["passed"] and moved.driver.calls == moved.driver.authorized_calls == 1)
    check("post_route_uses_fresh_observation_and_new_snapshot_session", result["passed"] and moved.calls["observe"] == 2 and
        len(moved.sessions) == 4 and moved.sessions[-1].time > moved.sessions[-2].time)
    check("actual_new_route_requires_its_own_new_speed_contract", result["passed"] and result["evidence"]["new_speed_contract_required"] and
        result["evidence"]["new_speed_contract_index"] == 1)
    check("temporary_route_and_controller_context_are_revoked_on_success", moved.driver._r6_recovery_request_authorized is None and
        moved.ctrl._r6_operation is None and moved.ctrl._r6_target_color is None)
    compact = scenario(compact=False)
    check("empty_hand_compact_motion_is_physically_requested_then_verified", compact.execute()["passed"] and compact.ctrl.moves == 2)
    bad_compact = scenario(compact=False)
    bad_compact.ctrl.dishonest_compact = True
    check("reported_motion_success_without_actual_compact_pose_is_rejected", not bad_compact.execute()["passed"] and bad_compact.driver.calls == 0)
    for label, mutate in (
        ("wrong_color", lambda item: item.request.update(target_color="blue")),
        ("wrong_operation", lambda item: item.request.update(interrupted_operation="place")),
        ("unverified_retreat", lambda item: item.request.update(retraction_verified=False)),
        ("holding", lambda item: setattr(item.env,"holding",True)),
        ("carry", lambda item: setattr(item.env,"_carry",("red",))),
        ("closed_command", lambda item: item.env.data.ctrl.__setitem__(0,.01)),
        ("closed_actual_jaw", lambda item: item.env.data.qpos.__setitem__(0,.01)),
        ("navigation_abort", lambda item: setattr(item.env,"r6_navigation_blocked",True)),
        ("parent_abort", lambda item: setattr(item.ctrl,"parent_abort",("payload_loss",{}))),
        ("provisional_scope", lambda item: setattr(item.ctrl,"_r6_provisional_context",{})),
        ("nested_physical_guard", lambda item: setattr(item.ctrl,"_r2_operation_depth",1)),
        ("nested_legacy_recovery", lambda item: setattr(item.ctrl,"_r2_recovery_depth",1)),
        ("nested_RGB_reveal", lambda item: setattr(item.ctrl,"_r4_reveal_depth",1)),
        ("active_retraction", lambda item: setattr(item.ctrl,"_r6_retraction_token",{})),
        ("existing_route_authority", lambda item: setattr(item.driver,"_r6_recovery_request_authorized",{}))):
        item = scenario()
        mutate(item)
        check("ineligible_recovery_does_not_drive_"+label, not item.execute()["passed"] and item.driver.calls == 0)
    missing = scenario(missing=True)
    check("missing_fresh_RGB_keeps_pending_and_does_not_drive", not missing.execute()["passed"] and missing.env.r6_replan_request is missing.request and missing.driver.calls == 0)
    stale = scenario(current_rejected=True,stale_contract=True)
    check("stale_or_missing_speed_contract_cannot_qualify_new_route", not stale.execute()["passed"])
    shift = scenario(current_rejected=True,wide_target_shift=True)
    check("original_post_route_target_motion_limit_is_retained", not shift.execute()["passed"] and shift.driver.calls == 1)
    bounded = scenario(current_rejected=True,route_ok=False,candidate_count=20)
    check("at_most_two_actual_new_routes_are_attempted", not bounded.execute()["passed"] and bounded.driver.calls == 2 and
        bounded.driver._r6_recovery_request_authorized is None)
    rejected = scenario(validation=lambda index, result, env: (None,"full gate rejects"),candidate_count=20)
    check("at_most_eight_alternatives_are_fully_validated_and_rejection_never_authorizes_driving", not rejected.execute()["passed"] and
        rejected.calls["validate"] == 9 and rejected.driver.calls == 0)
    def alter_remaining(index,result,env):
        result["transport"]["speed_scale"] = 1.
        return result,"changed speed"
    changed = scenario(validation=alter_remaining)
    check("changed_remaining_transport_speed_is_refused", not changed.execute()["passed"] and changed.driver.calls == 0 and
        changed.context["mission_plan"] == changed.original_template)
    def mutate_pending(env,ctrl,driver):
        env.r6_replan_request["new_fault"] = True
    mutated = scenario(current_rejected=True,route_hook=mutate_pending)
    check("pending_content_change_interrupts_recovery_and_revokes_route_scope", not mutated.execute()["passed"] and
        mutated.driver._r6_recovery_request_authorized is None and mutated.env.r6_replan_request["new_fault"] is True)
    def replace_pending(env,ctrl,driver):
        env.r6_replan_request = {"new_event":True}
    replaced = scenario(current_rejected=True,route_hook=replace_pending)
    check("new_pending_event_is_never_cleared_or_acknowledged", not replaced.execute()["passed"] and replaced.env.r6_replan_request == {"new_event":True})
    def raise_route(env,ctrl,driver):
        raise RuntimeError("guarded route interrupted")
    interrupted = scenario(current_rejected=True,route_hook=raise_route)
    check("route_exception_always_revokes_temporary_authority", not interrupted.execute()["passed"] and interrupted.driver._r6_recovery_request_authorized is None)
    def one_tracking_rejection(index,result,env):
        return (None,"pick_parking_not_robust_to_tracking_tolerance") if index==3 else (result,"full checked")
    precision=scenario(current_rejected=True,validation=one_tracking_rejection)
    result=precision.execute()
    check("observed_tracking_rejection_allows_one_stricter_public_precision_motion", result["passed"] and
        precision.driver.calls==1 and precision.driver.precision_calls==1 and
        precision.driver.precision_arguments==[{"tol":.02,"timeout":20.}])
    check("precision_motion_requires_fresh_RGB_and_new_complete_validation_afterward", result["passed"] and
        precision.calls["observe"]==3 and precision.calls["validate"]==4 and
        precision.sessions[-1].time>precision.sessions[-2].time and
        result["attempted_precision_adjustment_count"]==1)
    def always_bad_arrival(index,result,env):
        if env.r6_driver.calls and result["pick_spot"]==env.xyz[:2].tolist():
            return None,"pick_parking_not_robust_to_tracking_tolerance"
        return result,"candidate checked"
    still_bad=scenario(current_rejected=True,validation=always_bad_arrival,candidate_count=20)
    result=still_bad.execute()
    check("precision_does_not_relax_robustness_or_add_unbounded_attempts", not result["passed"] and
        still_bad.driver.calls==2 and still_bad.driver.precision_calls==2 and
        result["attempted_new_route_count"]==result["attempted_precision_adjustment_count"]==2 and
        still_bad.env.r6_replan_request is still_bad.request)
    def unsafe_geometry(index,result,env):
        if env.r6_driver.calls and result["pick_spot"]==env.xyz[:2].tolist():
            return None,"R6_end_effector_geometry_rejected"
        return result,"candidate checked"
    geometry=scenario(current_rejected=True,validation=unsafe_geometry,candidate_count=20)
    check("geometry_or_other_full_gate_rejection_never_authorizes_precision_motion", not geometry.execute()["passed"] and
        geometry.driver.precision_calls==0)
    fine_exception=scenario(current_rejected=True,validation=one_tracking_rejection,precision_hook=raise_route)
    check("precision_exception_revokes_exact_route_authority", not fine_exception.execute()["passed"] and
        fine_exception.driver._r6_recovery_request_authorized is None)
    def replace_contract(env,ctrl,driver):
        driver.route_speed_contract=SimpleNamespace(index=999)
    replaced_contract=scenario(current_rejected=True,validation=one_tracking_rejection,
        precision_hook=replace_contract,candidate_count=1)
    check("another_new_contract_cannot_replace_the_exact_captured_route_contract", not replaced_contract.execute()["passed"] and
        replaced_contract.driver.precision_calls==1 and replaced_contract.driver._r6_recovery_request_authorized is None)
    labelled=scenario()
    labelled.ctrl._r6_operation="pick_replan"
    check("idle_pick_replan_label_is_allowed_and_restored", labelled.execute()["passed"] and labelled.ctrl._r6_operation=="pick_replan")
    return {"schema_version":1,"role":"pure_mock_orchestration_contract_not_physical_or_parent_gate_validation",
        "passed":all(checks.values()),"check_count":len(checks),"checks":checks,
        "robot_trials":0,"physics_steps":0,"truth_object_queries":0,
        "source_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ("pick_feedback_recovery_r6.py","validate_pick_feedback_recovery_r6.py")}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=ROOT/args.output
    if out.exists():
        raise FileExistsError("Use a new recovery contract output")
    result=run_checks()
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed":result["passed"],"checks":result["check_count"]}))


if __name__=="__main__":
    main()
