"""Fast work-budget/cache/selection contracts; not a physical holdout."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

import task_search_ub4_9_r2 as implementation
from task_search_ub4_9_r2 import (
    TaskSearchEngine, TaskSearchPolicy, WorkBudgetExhausted, _TaskSession,
    PlanningSafetyAbort, SnapshotChanged, budget_paths, exact_key)


class FakeEnv:
    def __init__(self):
        self.data = SimpleNamespace(time=.8, qpos=np.zeros(8),
                                    qvel=np.zeros(7), ctrl=np.zeros(4))
        self.model = SimpleNamespace(pair_friction=np.full((4, 5), .55),
            body_mass=np.ones(3), opt=SimpleNamespace(timestep=.002, gravity=np.array([0., 0., -9.81])))
        self.holding = False
    def payload_mass(self): return 0.
    def tool_pos(self): return np.array([.2, 0., .3])
    def arm_base_world(self): return np.zeros(3)
    def chassis_pose(self): return np.array([-.9, -.8, .1]), 0.
    def block_pos(self, color):
        return np.array({"red": [.3, -.4, .03], "blue": [.1, .5, .03],
                         "yellow": [.4, -.7, .03]}[color])
    def place_pos(self): return np.array([-.6, .6, 0.])


def engine(policy=None):
    base = SimpleNamespace(choose_target=lambda *a: (None, {}),
        TRANSPORT_PROFILES={"compact": {"speed_scale": .85}},
        AUTO_DROP_OFFSETS={c: (0., 0.) for c in ("red", "blue", "yellow")})
    return TaskSearchEngine(base, None, None, SimpleNamespace(_terminal_task_events=[]), policy)


def session(engine_arg=None):
    return _TaskSession(engine_arg or engine(), FakeEnv(), None,
                        SimpleNamespace(task_planner="full", no_render=True, planner="ustable"), set(), set())


def run_validation():
    checks, details = {}, {}
    try:
        TaskSearchPolicy(total_transitions=0)
        checks["invalid_budget_rejected"] = False
    except ValueError:
        checks["invalid_budget_rejected"] = True
    probes = session()
    calls = []
    first = probes.cached("parking", (1.,), lambda: calls.append(1) or [[1., [2., 3.]]])
    first[0][1][0] = 99.
    second = probes.cached("parking", (1.,), lambda: calls.append(2))
    checks["cache_results_are_deep_copies"] = second == [[1., [2., 3.]]] and calls == [1]
    checks["exact_coordinate_keys_not_rounded"] = exact_key((.1,)) != exact_key((.10000000001,))
    checks["exact_profile_parameters_not_rounded"] = exact_key({"mu": .55}) != exact_key({"mu": .55000000001})
    changed = session()
    changed.cached("yaw", (1.,), lambda: 0.)
    changed.env.data.qpos[0] += 1e-10
    try:
        changed.cached("yaw", (1.,), lambda: 1.)
        checks["changed_snapshot_cannot_reuse_cache"] = False
    except SnapshotChanged:
        checks["changed_snapshot_cannot_reuse_cache"] = True
    for label, mutation in (
        ("qpos", lambda s: s.env.data.qpos.__setitem__(0, 1e-10)),
        ("model_friction", lambda s: s.env.model.pair_friction.__setitem__((0, 0), .55000000001)),
        ("model_mass", lambda s: s.env.model.body_mass.__setitem__(0, 1.00000000001)),
    ):
        probe = session()
        def mutate_computation():
            mutation(probe)
            return {"unsafe_stale_result": True}
        try:
            probe.cached("yaw", ("last",), mutate_computation)
            checks[f"last_compute_{label}_change_is_rejected"] = False
        except SnapshotChanged:
            checks[f"last_compute_{label}_change_is_rejected"] = not probe.cache["yaw"]
    for field in ("payload_abort_request", "state_confidence_abort_request",
                  "state_estimation_abort_request", "r2_numerical_abort_request"):
        probe = session()
        def inject_event():
            setattr(probe.env, field, {"reason": "synthetic_event"})
            return 123.
        try:
            probe.cached("yaw", ("event",), inject_event)
            checks[f"mid_compute_{field}_is_rejected"] = False
        except PlanningSafetyAbort:
            checks[f"mid_compute_{field}_is_rejected"] = not probe.cache["yaw"]
    import mujoco
    for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"):
        probe = session()
        probe.env.data.warning = [SimpleNamespace(number=0) for _ in range(int(mujoco.mjtWarning.mjNWARNING))]
        # Re-baseline only to add an all-zero warning interface to this fake.
        probe.snapshot_signature = probe.live_snapshot_signature()
        def inject_warning():
            probe.env.data.warning[int(getattr(mujoco.mjtWarning, name))].number = 1
            return 123.
        try:
            probe.cached("yaw", ("warning",), inject_warning)
            checks[f"mid_compute_{name}_is_rejected"] = False
        except PlanningSafetyAbort:
            checks[f"mid_compute_{name}_is_rejected"] = not probe.cache["yaw"]

    @dataclass(frozen=True)
    class UnsafeProfile:
        nominal_speed_mps: float = .18
        nominal_turn_rate_rps: float = .65
        def assess_route(self, route, yaw):
            return {"feasible": False, "max_safety_utilization": 2., "active_constraint": "applicability"}
        def assess_primitive(self, distance, angle, pivot=False):
            return SimpleNamespace(feasible=False, safety_utilization=2.,
                active_constraint="applicability", utilization_components={"wheel_load": 2.},
                uncertainty_margins={"v6_supported": 0.})
    unsafe = session()
    scale, assessment = unsafe.fastest_route(UnsafeProfile(), [(0., 0.), (.1, 0.)], 0.)
    checks["all_five_speed_scales_remain_rejected"] = (
        scale == .4 and not assessment["feasible"] and
        len([r for r in unsafe.trace if r.get("stage") == "transition.route_mechanics"]) == 5)
    checks["rejected_applicability_keeps_primitive_evidence"] = all(
        row["assessment"]["r2_primitive_rejections"][0]["uncertainty_margins"]["v6_supported"] == 0.
        for row in unsafe.trace)
    nested = {"expanded": {"colors": {"yellow": {"rejections": {
        "expanded_recovery_budget_exhausted": 1}}}}, "adaptive": {
        "candidates": [{"detail": {"work_budget_exhausted": True}}]}}
    paths = budget_paths(nested)
    checks["nested_budget_exit_detected"] = len(paths) == 2
    for _ in range(2):
        probes.consume("test", 2)
    try:
        probes.consume("test", 2)
        checks["work_budget_is_bounded"] = False
    except WorkBudgetExhausted:
        checks["work_budget_is_bounded"] = probes.work["test"] == 2

    # Exercise the real finite expanded loop under fast and artificially slow
    # leaf calls. No fake acceptance is used in full-task physics evidence.
    expanded_results = []
    for delay in (0., .001):
        probe = session()
        seen = []
        def transition(positions, zone, start, yaw, color, pick_page=0, drop_page=0, **kwargs):
            time.sleep(delay)
            seen.append((pick_page, drop_page, bool(kwargs.get("expanded"))))
            return {"color": color, "cost": float(16 - pick_page*4 - drop_page)}
        probe.transition = transition
        probe.validate_yaws = lambda *a: (deepcopy(a[-1]), None, 0)
        result, diagnostic = probe.expanded({}, (0., 0.), (0., 0.), 0., "yellow", 16)
        expanded_results.append({"selected": result, "diagnostic": diagnostic, "seen": seen})
    checks["all_16_pages_are_finite_and_visited"] = all(
        len(row["seen"]) == 16 and len(set(row["seen"])) == 16 and
        all(item[2] for item in row["seen"]) for row in expanded_results)
    checks["expanded_selection_invariant_to_leaf_delay"] = expanded_results[0] == expanded_results[1]

    # Real choose() and engine-reporting control flow, mocked expensive leaves.
    class ChoiceProbe(_TaskSession):
        delay = 0.
        def full_search(self, *args):
            return None, {"complete": False, "timed_out": False, "work_budget_exhausted": False}
        def geometric_search(self, *args):
            return {"actions": [{"color": "yellow"}]}, {"complete": True,
                "predicted_sequence": ["yellow", "red", "blue"], "timed_out": False}
        def transition(self, positions, zone, start, yaw, color, *args, **kwargs):
            time.sleep(self.delay)
            return {"color": color, "cost": {"red": 1., "blue": .5, "yellow": 2.}[color]}
        def validate(self, positions, zone, start, yaw, action, *args):
            return (None, "pick_route_rejected_by_execution_planner") if action["color"] == "yellow" else (action, None)
        def expanded(self, positions, zone, start, yaw, color, variants):
            time.sleep(self.delay)
            return {"color": color, "cost": 2., "execution_route_check": {"passed": True}}, {
                "attempted_variants": variants, "accepted_variants": 5, "work_budget_exhausted": False}
    original = implementation._TaskSession
    selections = []
    try:
        implementation._TaskSession = ChoiceProbe
        for delay in (0., .002):
            ChoiceProbe.delay = delay
            selector = engine()
            target, info = selector.choose_target(FakeEnv(), None,
                SimpleNamespace(task_planner="full", no_render=True, planner="ustable"), set(), set())
            selections.append({"target": target, "plan": info["_selected_plan"],
                "selection_reason": selector.sessions[0]["selection_reason"],
                "work": selector.sessions[0]["work"]})
            snapshot = selector.sessions[0]["initial_state"]
            checks["initial_full_state_saved"] = all(k in snapshot for k in ("qpos", "qvel", "ctrl", "time_s"))
    finally:
        implementation._TaskSession = original
    checks["preferred_verified_sequence_not_replaced_by_cheap_rolling_action"] = all(
        row["target"] == "yellow" for row in selections)
    checks["choose_selection_invariant_to_leaf_delay"] = selections[0] == selections[1]
    checks["trace_and_budget_policy_exposed"] = "sessions" in selector.summary() and "budget_basis" in selector.summary()
    for field in ("payload_abort_request", "state_confidence_abort_request",
                  "state_estimation_abort_request", "r2_numerical_abort_request"):
        env = FakeEnv()
        setattr(env, field, {"reason": "before_selection"})
        selector = engine()
        target, info = selector.choose_target(env, None,
            SimpleNamespace(task_planner="full", no_render=True, planner="ustable"), set(), set())
        checks[f"entry_{field}_cannot_select_action"] = (
            target is None and "_selected_plan" not in info and
            selector.sessions[0].get("planning_safety_abort_reason") is not None)
    for field in ("qpos", "qvel", "ctrl", "time"):
        env = FakeEnv()
        if field == "time":
            env.data.time = float("nan")
        else:
            getattr(env.data, field)[0] = float("nan")
        selector = engine()
        target, info = selector.choose_target(env, None,
            SimpleNamespace(task_planner="full", no_render=True, planner="ustable"), set(), set())
        checks[f"entry_nonfinite_{field}_cannot_select_action"] = (
            target is None and "_selected_plan" not in info and
            selector.sessions[0].get("planning_safety_abort_reason") == f"nonfinite_{field}")
    class FinalEventProbe(ChoiceProbe):
        event_field = "payload_abort_request"
        def choose(self):
            target, info = super().choose()
            setattr(self.env, self.event_field, {"reason": "after_last_candidate"})
            return target, info
    try:
        implementation._TaskSession = FinalEventProbe
        for field in ("payload_abort_request", "state_confidence_abort_request", "r2_numerical_abort_request"):
            FinalEventProbe.event_field = field
            selector = engine()
            target, info = selector.choose_target(FakeEnv(), None,
                SimpleNamespace(task_planner="full", no_render=True, planner="ustable"), set(), set())
            checks[f"final_return_{field}_cannot_select_action"] = target is None and "_selected_plan" not in info
    finally:
        implementation._TaskSession = original
    details["mocked_leaf_selections"] = selections
    details["nested_budget_exit_paths"] = paths
    return {"scope": "synthetic work-budget/cache/selection contracts; not physics or new holdout",
            "policy": selector.summary()["policy"], "checks": checks,
            "details": details, "passed": bool(checks) and all(checks.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("output/research/ub4_r2_development/task_search_contracts.json"))
    args = parser.parse_args()
    payload = run_validation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["passed"] else 1)


if __name__ == "__main__":
    main()
