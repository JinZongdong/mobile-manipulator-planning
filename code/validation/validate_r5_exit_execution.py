"""Synthetic R5 checkpoint execution contracts, not physical safety evidence.

The real R5/R4/R2 navigation methods run against the earlier deterministic
Env fixture and an explicitly synthetic planner/drive endpoint. No MuJoCo
simulation, test layout, sensor truth, hardware, or new random seed is used.
The bridge-abort policy is conservative termination of this driver/task;
clearing a request is intentionally not an acknowledgement or auto-recovery.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

import execution_navigation_ub4_9_r5 as implementation
from nav_ub4_9_r2 import RouteSpeedContract
from nav_v6 import SafetyReplan
from validate_ub4_r2_speed import Env


@dataclass(frozen=True)
class SyntheticProfile:
    nominal_speed_mps: float
    nominal_turn_rate_rps: float
    uncertainty_enabled: bool


class ExecutionEnv(Env):
    def __init__(self, holding=False):
        super().__init__(holding)
        self.profile_calls = []

    def mechanics_profile(self, **kwargs):
        profile = SyntheticProfile(**kwargs)
        self.profile_calls.append({"xy_m": self.chassis_xy().tolist(), **asdict(profile)})
        return profile


def synthetic_token(start=(0., 0.), goal=(.2, 0.)):
    return {
        "binding_valid": True, "full_mechanics_accepted": True,
        "constraint_mode": "full", "start_xy_m": list(start),
        "rest_first_xy_m": list(goal), "source_path_sha256": "synthetic-only",
        "certificate": {"valid": True, "arrival_ball_radius_m": .067,
            "arrival_ball_all_grid_cells_free": True,
            "arrival_ball_full_planning_protection_maintained": True},
    }


class FakeMap:
    """Trust boundary stub, not a substitute for real geometry/token tests."""
    def __init__(self):
        self.mechanics = None
        self.last_plan_info = {}
        self.token = None
        self.snapshot_ok = self.free_ok = True
        self.clearance_m = 1.
        self.take_error = None
        self.calls = []

    def set_mechanics(self, profile): self.mechanics = profile
    def free(self, *xy): return self.free_ok
    def physical_clearance(self, *xy): return self.clearance_m
    def r5_bridge_snapshot_matches(self, token): return self.snapshot_ok
    def _resample_path(self, path, spacing): return path

    def take_r5_execution_bridge(self, path):
        if self.take_error is not None:
            raise self.take_error
        token, self.token = self.token, None
        return token

    def plan(self, start, goal, *args, **kwargs):
        self.calls.append({"start": list(start), "goal": list(goal),
                           "profile": asdict(self.mechanics)})
        self.last_plan_info = {"recommended_speed_scale": 1.}
        return [tuple(start), tuple(goal)]


def fixture(holding=False, tracker="stopgo"):
    env, grid = ExecutionEnv(holding), FakeMap()
    driver = implementation.R5KinematicDriver(
        env, grid, tracking_mode=tracker, planner_mode="ustable")
    driver._refresh_mechanics_for_current_limit()
    linear, angular = driver._speed_profile_limits
    scale = .7
    driver.planning_speed_scale = scale
    driver.route_speed_contract = RouteSpeedContract(
        1, holding, linear, angular, scale, driver.feedback_speed_scale,
        driver.transport_speed_scale, linear * scale, angular * scale)
    grid.last_plan_info = {"recommended_speed_scale": scale,
                          "speed_contract": asdict(driver.route_speed_contract)}
    grid.token = synthetic_token()
    return env, grid, driver, [(0., 0.), (.2, 0.), (.5, 0.)]


def attach_drive(env, grid, driver, *, offset=(0., 0.), returned=True, after=None, error=None):
    calls = []

    def drive(goal, *, tol, timeout):
        calls.append({"goal_m": list(goal), "requested_tolerance_m": tol,
            "effective_inherited_arrival_tolerance_m": max(tol, .067) if env.holding else tol,
            "timeout_s": timeout, "limits": list(driver.nominal_motion_limits(env.holding)),
            "contract": asdict(driver.route_speed_contract)})
        if error is not None:
            raise error
        env.xy[:2] = np.asarray(goal) + np.asarray(offset)
        env.data.time += .1
        if after is not None:
            after(env, grid, driver)
        return returned

    driver.drive_to = drive
    return calls


def caught_follow(driver, path):
    try:
        return {"returned": driver.follow_path(path), "raised": None}
    except SafetyReplan as exc:
        return {"returned": None, "raised": "SafetyReplan", "reason": str(exc)}


def ordinary_exact_delegation():
    env, grid, driver, path = fixture()
    grid.token = None
    received, sentinel = [], object()

    def inherited(this, actual_path, goal_yaw=None):
        received.append((this is driver, actual_path is path, goal_yaw))
        return sentinel

    before = (env.stops, env.step_calls, len(env.commands))
    with patch.object(implementation.parent.R4KinematicDriver, "follow_path", inherited):
        result = driver.follow_path(path, goal_yaw=.123)
    return {"passed": result is sentinel and received == [(True, True, .123)] and
            before == (env.stops, env.step_calls, len(env.commands)) and
            driver.refined_exit_execution_events == [],
            "same_path_object_and_return_object": result is sentinel,
            "inherited_calls": received, "no_added_stop_or_motion":
            before == (env.stops, env.step_calls, len(env.commands))}


def valid_checkpoint(tracker, holding=False):
    env, grid, driver, path = fixture(holding, tracker if tracker != "synthetic_dispatch_sentinel" else "stopgo")
    if tracker == "synthetic_dispatch_sentinel":
        # Constructor rejects this as a supported tracker. This one fixture only
        # checks interception precedes any downstream tracking-mode dispatch.
        driver.tracking_mode = tracker
    calls = attach_drive(env, grid, driver)
    inherited = []
    with patch.object(implementation.parent.R4KinematicDriver, "follow_path",
                      lambda *a, **k: inherited.append(True)):
        result = caught_follow(driver, path)
    event = driver.refined_exit_execution_events[-1]
    contract = calls[0]["contract"]
    return {"passed": result["returned"] is False and result["raised"] is None and
            len(calls) == 1 and not inherited and event["actual_exit_verified"] is True and
            event["fresh_plan_required"] is True and event["direct_tail_execution_permitted"] is False and
            env.stops > 0 and calls[0]["requested_tolerance_m"] == .05 and
            calls[0]["effective_inherited_arrival_tolerance_m"] == (.067 if holding else .05) and
            all(a <= b for a, b in zip(calls[0]["limits"], (
                contract["evaluated_linear_limit_mps"], contract["evaluated_angular_limit_rps"]))),
            "tracker": tracker, "supported_tracker": tracker != "synthetic_dispatch_sentinel",
            "holding": holding, "outcome": result, "calls": calls, "event": event}


def negative_case(name, mutate, *, expected_motion=False, post=None, offset=(0., 0.), returned=True):
    env, grid, driver, path = fixture()
    mutate(env, grid, driver)
    calls = attach_drive(env, grid, driver, offset=offset, returned=returned, after=post)
    result = caught_follow(driver, path)
    events = driver.refined_exit_execution_events
    event = events[-1] if events else None
    return {"name": name, "passed": result["returned"] is False and result["raised"] is None and
            bool(calls) is expected_motion and event is not None and
            event["actual_exit_verified"] is False and env.stops > 0 and
            event["direct_tail_execution_permitted"] is False,
            "outcome": result, "drive_calls": len(calls), "event": event}


REQUESTS = ("payload_abort_request", "state_confidence_abort_request",
            "state_estimation_abort_request", "r2_numerical_abort_request")


def terminal_case(name, timing, driver_flag=False):
    env, grid, driver, path = fixture()
    def inject(e, g, d):
        if driver_flag:
            setattr(d, name, True)
        else:
            setattr(e, name, {"reason": "synthetic_contract_injection", "time_s": e.data.time})
    if timing == "entry":
        inject(env, grid, driver)
    calls = attach_drive(env, grid, driver, after=inject if timing == "last_brake" else None)
    result = caught_follow(driver, path)
    event = driver.refined_exit_execution_events[-1]
    # Clear only fixture requests; the driver must remain terminated. No reset
    # or request clearance should accidentally acknowledge a new bridge abort.
    for request in REQUESTS:
        if hasattr(env, request): delattr(env, request)
    env.data.qpos[:] = env.data.qvel[:] = env.data.ctrl[:] = 0.
    del driver.drive_to
    grid.token = None
    before = (env.step_calls, len(env.commands))
    # Do not mock the parent here: numerical-entry rejection legitimately
    # delegates ordinary follow to the parent's real guarded motion entry.
    next_path = driver.follow_path([(0., 0.), (.5, 0.)])
    next_plan = driver.plan_and_drive(env.chassis_xy(), (.5, 0.))[0]
    turn = driver.turn_to(.2)
    reverse = driver.back_up(.1)
    direct = driver.drive_to((.6, 0.))
    driver._recover_from_safety_replan()
    summary = driver.refined_exit_execution_summary()
    permanently_stopped = not any((next_path, next_plan, turn, reverse, direct)) and (
        env.step_calls, len(env.commands)) == before
    native_numeric = name in ("r2_numerical_abort_request", "_terminal_numerical_abort")
    latched = bool(summary["terminal_bridge_abort_latched"] or (native_numeric and driver._terminal_numerical_abort))
    return {"name": name, "timing": timing, "driver_flag": driver_flag,
            "passed": len(calls) == (1 if timing == "last_brake" else 0) and
                event["actual_exit_verified"] is False and permanently_stopped and latched,
            "outcome": result, "drive_calls": len(calls), "event": event,
            "future_ordinary_route_turn_reverse_direct_blocked": permanently_stopped,
            "native_or_R5_terminal_latch": latched,
            "policy": "conservative_task_termination_not_successful_recovery_or_auto_ack"}


def exception_stops(source):
    env, grid, driver, path = fixture()
    expected_type = SafetyReplan if source == "inherited_drive_safetyreplan" else RuntimeError
    if source == "inherited_drive_safetyreplan":
        calls = attach_drive(env,grid,driver,error=SafetyReplan("synthetic_inherited_stop"))
    else:
        calls = attach_drive(env,grid,driver)
        grid.take_error = RuntimeError("synthetic_unexpected_token_error")
    raised = None
    try:
        driver.follow_path(path)
    except expected_type as exc:
        raised = type(exc).__name__
    return {"passed": raised == expected_type.__name__ and env.stops > 0 and
            len(calls) == (1 if source == "inherited_drive_safetyreplan" else 0) and
            not any(event["actual_exit_verified"] for event in driver.refined_exit_execution_events),
            "raised": raised, "drive_calls":len(calls), "stops":env.stops}


def clearance_boundary_preserved():
    env, grid, driver, path = fixture()
    grid.clearance_m = .012
    calls = attach_drive(env,grid,driver)
    result = caught_follow(driver,path)
    event = driver.refined_exit_execution_events[-1]
    return {"passed":result["returned"] is False and event["actual_exit_verified"] and len(calls)==1,
            "event":event, "meaning":"existing exact 12mm threshold, not a relaxed tolerance"}


class LoopMap(FakeMap):
    def __init__(self, repeated_bridge=False):
        super().__init__()
        self.repeated_bridge = repeated_bridge

    def plan(self, start, goal, *args, **kwargs):
        bridge = self.repeated_bridge or not self.calls
        scale = .7 if bridge else 1.
        self.calls.append({"start": list(start), "actual_profile": asdict(self.mechanics),
                           "recommendation": scale, "bridge": bridge})
        self.last_plan_info = {"accepted": True, "recommended_speed_scale": scale}
        if bridge:
            checkpoint = (float(start[0]) + .2, float(start[1]))
            self.token = synthetic_token(start, checkpoint)
            return [tuple(start), checkpoint, tuple(goal)]
        self.token = None
        return [tuple(start), tuple(goal)]


def fresh_parent_loop(repeated_bridge=False, abort_request=None):
    env, grid = ExecutionEnv(True), LoopMap(repeated_bridge)
    driver = implementation.R5KinematicDriver(env, grid, planner_mode="ustable")
    def post(e, g, d):
        if abort_request:
            setattr(e, abort_request, {"reason": "synthetic_last_brake_abort", "time_s": e.data.time})
    drives = attach_drive(env, grid, driver, after=post)
    ordinary = []
    def inherited(this, waypoints, goal_yaw=None):
        ordinary.append({"path": deepcopy(waypoints), "contract": asdict(this.route_speed_contract)})
        env.xy[:2] = waypoints[-1]
        return True
    with patch.object(implementation.parent.R4KinematicDriver, "follow_path", inherited):
        ok, _ = driver.plan_and_drive((0., 0.), (1., 0.))
    profiles = env.profile_calls
    contracts = driver.speed_contract_records
    if abort_request:
        passed = not ok and len(grid.calls) == 1 and len(profiles) == 1 and len(drives) == 1 and not ordinary and (
            driver.refined_exit_execution_summary()["terminal_bridge_abort_latched"])
    elif repeated_bridge:
        passed = not ok and len(grid.calls) == len(profiles) == len(drives) == 3 and not ordinary and all(
            event["actual_exit_verified"] for event in driver.refined_exit_execution_events)
    else:
        passed = ok and len(grid.calls) == len(profiles) == len(contracts) == 2 and len(drives) == 1 and len(ordinary) == 1 and (
            grid.calls[1]["start"] == [.2, 0.] == profiles[1]["xy_m"]) and (
            grid.calls[0]["actual_profile"] == grid.calls[1]["actual_profile"]) and (
            [record["recommendation"] for record in contracts] == [.7, 1.])
    return {"passed": bool(passed), "repeated_bridge": repeated_bridge,
            "abort_request": abort_request, "ok": bool(ok), "plans": grid.calls,
            "profile_calls": profiles, "contracts": contracts, "bridge_drive_calls": drives,
            "ordinary_calls": ordinary, "fake_plant_step_calls": env.step_calls,
            "summary": driver.refined_exit_execution_summary()}


def validate():
    source_names = ("execution_navigation_ub4_9_r5.py", "nav_ub4_9_r5.py", Path(__file__).name)
    initial_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                      for name in source_names}
    rows = []
    def add(name, function):
        try:
            result = function()
            result["name"] = name
            rows.append(result)
        except BaseException as exc:
            rows.append({"name": name, "passed": False, "exception": type(exc).__name__,
                         "error": str(exc), "traceback": traceback.format_exc()})
    add("ordinary_none_exact_parent_delegation", ordinary_exact_delegation)
    for tracker in ("stopgo", "lookahead", "legacy", "synthetic_dispatch_sentinel"):
        for holding in (False, True):
            add(f"bridge_{tracker}_holding_{holding}", lambda t=tracker, h=holding: valid_checkpoint(t, h))
    mutations = {
        "binding_invalid": lambda e,g,d: g.token.update(binding_valid=False),
        "full_gate_not_accepted": lambda e,g,d: g.token.update(full_mechanics_accepted=False),
        "not_full_constraint_mode": lambda e,g,d: g.token.update(constraint_mode="geometry"),
        "invalid_token_type": lambda e,g,d: setattr(g, "token", []),
        "start_10um_mismatch": lambda e,g,d: e.xy.__setitem__(0, .00001),
        "snapshot_mismatch_at_entry": lambda e,g,d: setattr(g, "snapshot_ok", False),
        "start_nonfinite": lambda e,g,d: g.token.update(start_xy_m=[float("nan"),0.]),
        "goal_wrong_dimension": lambda e,g,d: g.token.update(rest_first_xy_m=[.2]),
        "missing_ball_certificate": lambda e,g,d: g.token.update(certificate={}),
        "wrong_arrival_radius": lambda e,g,d: g.token["certificate"].update(arrival_ball_radius_m=.066),
        "occupied_arrival_ball": lambda e,g,d: g.token["certificate"].update(arrival_ball_all_grid_cells_free=False),
        "incomplete_planning_protection": lambda e,g,d: g.token["certificate"].update(arrival_ball_full_planning_protection_maintained=False),
        "take_valueerror": lambda e,g,d: setattr(g, "take_error", ValueError("synthetic_malformed_token")),
        "missing_contract": lambda e,g,d: setattr(d,"route_speed_contract",None),
        "contract_record_mismatch": lambda e,g,d: g.last_plan_info["speed_contract"].update(index=99),
        "recommendation_mismatch": lambda e,g,d: g.last_plan_info.update(recommended_speed_scale=.85),
        "planning_scale_mismatch": lambda e,g,d: setattr(d,"planning_speed_scale",.85),
        "holding_mismatch": lambda e,g,d: setattr(e,"holding",True),
        "feedback_scale_mismatch": lambda e,g,d: setattr(d,"feedback_speed_scale",.85),
        "transport_scale_mismatch": lambda e,g,d: setattr(d,"transport_speed_scale",.85),
        "profile_limits_mismatch": lambda e,g,d: setattr(d,"_speed_profile_limits",(.1,.2)),
        "profile_snapshot_mismatch": lambda e,g,d: setattr(g,"mechanics",replace(g.mechanics,nominal_speed_mps=.1)),
    }
    for name, mutate in mutations.items():
        add(name, lambda n=name, m=mutate: negative_case(n,m))
    noop = lambda e,g,d: None
    postconditions = {
        "stop_outside_67mm": {"offset": (.067001,0.)},
        "stop_grid_occupied": {"post": lambda e,g,d: setattr(g,"free_ok",False)},
        "stop_clearance_just_below_12mm": {"post": lambda e,g,d: setattr(g,"clearance_m",.011999)},
        "stop_clearance_nonfinite": {"post": lambda e,g,d: setattr(g,"clearance_m",float("nan"))},
        "map_changes_during_motion": {"post": lambda e,g,d: setattr(g,"snapshot_ok",False)},
        "inherited_drive_failed": {"returned": False},
        "stop_nonfinite_xy": {"post": lambda e,g,d: e.xy.__setitem__(0,float("inf"))},
    }
    for name, kwargs in postconditions.items():
        add(name, lambda n=name,k=kwargs: negative_case(n,noop,expected_motion=True,**k))
    for timing in ("entry", "last_brake"):
        for name in REQUESTS:
            add(f"{timing}_{name}_terminal", lambda n=name,t=timing: terminal_case(n,t))
        for name in ("_payload_abort_active", "_state_confidence_abort_active", "_terminal_numerical_abort"):
            add(f"{timing}_{name}_terminal", lambda n=name,t=timing: terminal_case(n,t,True))
    add("parent_loop_fresh_checkpoint_then_ordinary", fresh_parent_loop)
    add("parent_loop_original_three_round_budget", lambda: fresh_parent_loop(True))
    for name in REQUESTS:
        add(f"parent_loop_last_brake_{name}_no_second_route", lambda n=name: fresh_parent_loop(abort_request=n))
    for source in ("inherited_drive_safetyreplan", "unexpected_take_exception"):
        add(source, lambda s=source: exception_stops(s))
    add("exact_12mm_postcondition_boundary_preserved",clearance_boundary_preserved)
    hashes = {}
    for name in source_names:
        hashes[name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    rows.append({"name":"sources_stable_during_synthetic_validation","passed":hashes==initial_hashes})
    return {"release": "U-B4.9-R5-development", "fixture": "synthetic_fake_plant_and_map",
            "scope": "actual inherited navigation control-flow and execution-contract interfaces",
            "not_physics_or_holdout_or_hardware_evidence": True,
            "supported_tracker_count": 3,
            "fourth_mode_is_synthetic_pre_dispatch_sentinel_not_supported_tracker": True,
            "bridge_abort_policy": "conservative_task_termination_per_driver_no_automatic_ack",
            "safety_thresholds_changed": False, "frozen_sources_modified": False,
            "source_sha256": hashes, "checks": rows, "passed": all(row["passed"] for row in rows),
            "passed_count": sum(row["passed"] for row in rows), "check_count": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(
        "output/research/ub4_r5/development/components/exit_execution_v1.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing evidence: {args.output}")
    result = validate()
    def json_safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return {"synthetic_nonfinite_repr": repr(value)}
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [json_safe(item) for item in value]
        return value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves failures as well as successes.
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(json_safe(result), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed":result["passed"], "passed_count":result["passed_count"],
        "check_count":result["check_count"], "failed":[r["name"] for r in result["checks"] if not r["passed"]],
        "output":str(args.output)}, ensure_ascii=False))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
