"""R3 exact-cache equivalence/mutation checks and bounded small benchmarks.

These are component/development checks, not full tasks or held-out evidence.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import json
import inspect
from pathlib import Path
import time
import textwrap

import numpy as np

import control
import main_ub4_9_r2 as parent
import mechanics_v6
import nav
from nav_ub4_9_release import ReleaseAliasSafeGridMap
from nav_ub4_9_r3 import R3GridMap
import task_search_ub4_9_r3 as candidate


def run_validation():
    checks, details = {}, {}
    env = parent.R2SimEnv(render=False)
    profile = env.mechanics_profile(nominal_speed_mps=.18,
        nominal_turn_rate_rps=.65, uncertainty_enabled=True)
    candidate.install_leaf_caches()
    scope = candidate.LeafCacheScope()
    feature_rows = []
    for name, model in mechanics_v6.MODEL_ARTIFACT["models"].items():
        regime, primitive = name.split("_", 1)
        model_profile = replace(profile, v6_payload_mass_kg=0. if regime == "unladen" else .05)
        names = model["feature_names"]
        samples = [model["training_features"][index] for index in
                   (0, len(model["training_features"])//2, -1)]
        samples += [model["feature_min"], model["feature_max"],
                    (np.asarray(model["feature_max"])+10.).tolist()]
        for sample in samples:
            features = dict(zip(names, sample))
            baseline = model_profile._local_envelope(primitive, features)
            token = candidate._ACTIVE_SCOPE.set(scope)
            try:
                optimized = model_profile._local_envelope(primitive, features)
            finally:
                candidate._ACTIVE_SCOPE.reset(token)
            feature_rows.append({"model": name, "equal": baseline == optimized,
                                 "supported": baseline[2]})
    checks["all_36_compiled_envelope_queries_equal_frozen_numpy_results"] = (
        len(feature_rows) == 36 and all(row["equal"] for row in feature_rows))
    checks["unsupported_domain_remains_unsupported"] = any(not row["supported"] for row in feature_rows)

    cases = [(p, d, a, pivot) for p in (profile,
        replace(profile, nominal_speed_mps=.1, nominal_turn_rate_rps=.4),
        replace(profile, v6_payload_mass_kg=.05, v6_arm_extension_ratio=.8))
        for d, a, pivot in ((.04, 0., False), (.18, .2, False),
                            (0., np.pi/4., True), (0., -np.pi/2., True))]
    baseline_rows = [asdict(p.assess_primitive(d, a, pivot=pivot)) for p,d,a,pivot in cases]
    token = candidate._ACTIVE_SCOPE.set(scope)
    try:
        optimized_rows = [asdict(p.assess_primitive(d, a, pivot=pivot)) for p,d,a,pivot in cases]
        repeated_rows = [asdict(p.assess_primitive(d, a, pivot=pivot)) for p,d,a,pivot in cases]
        first = profile.assess_primitive(.04, 0.)
        first.utilization_components["wheel_load"] = 999.
        fresh = profile.assess_primitive(.04, 0.)
    finally:
        candidate._ACTIVE_SCOPE.reset(token)
    checks["all_12_actual_primitive_results_equal_including_rejections"] = baseline_rows == optimized_rows
    checks["primitive_cache_repeated_results_equal"] = repeated_rows == baseline_rows
    checks["returned_mutable_primitive_fields_do_not_modify_cache"] = fresh.utilization_components["wheel_load"] != 999.

    calls = []
    value = scope.memo("ik", ([.1, 0., .2],), lambda: calls.append(1) or np.array([1.,2.,3.,4.]))
    value[0] = 99.
    next_value = scope.memo("ik", ([.1, 0., .2],), lambda: calls.append(2))
    scope.memo("ik", ([.10000000001, 0., .2],), lambda: calls.append(3) or None)
    checks["ik_exact_coordinate_difference_is_not_rounded"] = calls == [1, 3]
    checks["ik_results_are_deep_copied"] = next_value.tolist() == [1.,2.,3.,4.]
    target, arm_base, rotation = [.30, .0, .20], np.array([0., 0., .29]), np.eye(3)
    baseline_ik = control.Controller.ik_for_base(target, arm_base, rotation)
    token = candidate._ACTIVE_SCOPE.set(scope)
    try:
        actual_ik = control.Controller.ik_for_base(target, arm_base, rotation)
        if actual_ik is not None:
            actual_ik[0] = 99.
        repeated_ik = control.Controller.ik_for_base(target, arm_base, rotation)
    finally:
        candidate._ACTIVE_SCOPE.reset(token)
    checks["installed_actual_ik_wrapper_matches_original_and_copies_return"] = (
        baseline_ik is not None and repeated_ik is not None and
        np.array_equal(baseline_ik, repeated_ik) and scope.metrics["ik_hits"] >= 2)
    scope.assert_immutable()
    model = mechanics_v6.MODEL_ARTIFACT["models"]["unladen_straight"]
    original = model["load_padding_fraction"]
    try:
        model["load_padding_fraction"] = original+1e-10
        try:
            scope.assert_immutable()
            checks["changed_calibration_cannot_release_cached_action"] = False
        except candidate.r2.SnapshotChanged:
            checks["changed_calibration_cannot_release_cached_action"] = True
    finally:
        model["load_padding_fraction"] = original
    for owner, name, changed in (
        (control, "TOOL_OFFSET", control.TOOL_OFFSET+1e-10),
        (control, "ARM_LIMITS", [(lo-1e-10, hi) for lo,hi in control.ARM_LIMITS]),
        (mechanics_v6, "SPEED_SCALES", (.99, *mechanics_v6.SPEED_SCALES[1:])),
        (mechanics_v6, "MIN_EXECUTABLE_ACHIEVED_TURN_RPS",
         mechanics_v6.MIN_EXECUTABLE_ACHIEVED_TURN_RPS+1e-10),
    ):
        saved = getattr(owner,name)
        try:
            setattr(owner,name,changed)
            try:
                scope.assert_immutable()
                checks[f"changed_{name}_cannot_release_cached_action"] = False
            except candidate.r2.SnapshotChanged:
                checks[f"changed_{name}_cannot_release_cached_action"] = True
        finally:
            setattr(owner,name,saved)
    checks["task_budget_policy_not_changed"] = asdict(candidate.r2.TaskSearchPolicy()) == {
        "full_transitions":18,"full_states":18,"full_bucket":3,"geometric_transitions":144,
        "geometric_states":24,"geometric_branch":4,"parking_pages":4,"preferred_variants":16,
        "other_variants":4,"adaptive_variants":4,"alternative_slots_per_color":11,
        "yaw_retries":7,"total_transitions":128,"total_route_queries":8192}

    g = R3GridMap()
    with g._geometry_query():
        free_before = g.free(-1.1, -1.1)
        free_repeat = g.free(-1.1, -1.1)
        g.free(-1.10000000001, -1.1)
    checks["occupancy_samples_are_exact_and_cached"] = (free_before == free_repeat and
        g.r3_geometry_metrics["free_hits"] == 1 and g.r3_geometry_metrics["free_misses"] == 2)
    g.add_obstacles([(-1.1, -1.1, .05)])
    checks["geometry_cache_does_not_survive_query_or_obstacle_update"] = not g.free(-1.1, -1.1)
    try:
        with g._geometry_query():
            g.free(-1.2, -1.2)
            g.grid[0, 0] = not g.grid[0, 0]
        checks["midquery_occupancy_mutation_fails_closed"] = False
    except candidate.r2.SnapshotChanged:
        checks["midquery_occupancy_mutation_fails_closed"] = True
    checks["geometry_scope_cleared_after_failure"] = g._r3_free_cache is None and g._r3_geometry_depth == 0

    original_ast = ast.parse(textwrap.dedent(inspect.getsource(nav.GridMap.astar)))
    cached_ast = ast.parse(textwrap.dedent(inspect.getsource(R3GridMap._astar_clearance_cached)))
    cached_ast.body[0].name = original_ast.body[0].name
    removed = []
    for node in ast.walk(cached_ast):
        if isinstance(node, ast.FunctionDef) and node.name == "clearance_cost":
            removed.extend(ast.dump(decorator) for decorator in node.decorator_list)
            node.decorator_list = []
    checks["geometry_astar_AST_equals_frozen_except_one_clearance_cache_decorator"] = (
        removed == ["Attribute(value=Name(id='self', ctx=Load()), attr='_cache_clearance_cost', ctx=Load())"] and
        ast.dump(original_ast, include_attributes=False) == ast.dump(cached_ast, include_attributes=False))
    geometric_rows = []
    for label, start, goal, obstacles in (
        ("ordinary", (-1.1,-1.1),(-.5,-.8),[]),
        ("boundary", (-1.4,-1.4),(-1.2,-1.4),[]),
        ("outside", (-1.40001,-1.4),(-1.2,-1.4),[]),
        ("occupied_goal", (-1.1,-1.1),(.35,-.30),[]),
        ("dynamic_detour", (-1.1,-1.1),(-.5,-.8),[(-.78,-.90,.04)]),
    ):
        original_grid, optimized_grid = ReleaseAliasSafeGridMap(), R3GridMap()
        original_grid.add_obstacles(obstacles)
        optimized_grid.add_obstacles(obstacles)
        original_path, optimized_path = original_grid.astar(start,goal), optimized_grid.astar(start,goal)
        geometric_rows.append({"case":label,"equal":original_path==optimized_path,
            "path_found":original_path is not None,"cache":dict(optimized_grid.r3_geometry_metrics)})
    checks["geometry_astar_boundary_dynamic_and_blocked_paths_equal"] = all(row["equal"] for row in geometric_rows)
    checks["geometry_astar_exact_clearance_cache_exercised"] = any(
        row["cache"]["clearance_hits"]>0 for row in geometric_rows)
    original_grid, optimized_grid = ReleaseAliasSafeGridMap(), R3GridMap()
    original_grid.astar((-1.1,-1.1),(-.5,-.8))
    optimized_grid.astar((-1.1,-1.1),(-.5,-.8))
    for grid in (original_grid,optimized_grid):
        grid.add_obstacles([(-.78,-.90,.04)])
    changed_paths = (original_grid.astar((-1.1,-1.1),(-.5,-.8)),
                     optimized_grid.astar((-1.1,-1.1),(-.5,-.8)))
    checks["clearance_cache_invalid_after_dynamic_obstacle_update"] = changed_paths[0]==changed_paths[1]
    for grid in (original_grid,optimized_grid):
        grid.clear_dynamic()
    cleared_paths = (original_grid.astar((-1.1,-1.1),(-.5,-.8)),
                     optimized_grid.astar((-1.1,-1.1),(-.5,-.8)))
    checks["clearance_cache_invalid_after_dynamic_obstacle_clear"] = cleared_paths[0]==cleared_paths[1]

    # Limited work: short genuine SE(2) plans, inherited 80,000 default ceiling.
    planning_rows = []
    for start, goal, yaw in (((-1.10,-1.10),(-.86,-.94),0.),
                              ((-1.10,-1.10),(-.90,-1.10),np.pi/2.),
                              ((-1.10,-1.10),(.35,-.30),0.)):
        base = ReleaseAliasSafeGridMap(mechanics=profile)
        fast = R3GridMap(mechanics=profile)
        started=time.perf_counter()
        baseline=base.plan(start,goal,yaw,planner="ustable")
        base_s=time.perf_counter()-started
        scope2=candidate.LeafCacheScope()
        token=candidate._ACTIVE_SCOPE.set(scope2)
        try:
            started=time.perf_counter()
            optimized=fast.plan(start,goal,yaw,planner="ustable")
            fast_s=time.perf_counter()-started
        finally:
            candidate._ACTIVE_SCOPE.reset(token)
        scope2.assert_immutable()
        planning_rows.append({"start":start,"goal":goal,"yaw":yaw,
            "path_equal":baseline==optimized,"plan_info_equal":base.last_plan_info==fast.last_plan_info,
            "baseline_wall_s":base_s,"optimized_wall_s":fast_s,
            "path_found":baseline is not None,"geometry":dict(fast.r3_geometry_metrics),
            "leaf":dict(scope2.metrics)})
    checks["all_three_real_plans_keep_exact_path_and_complete_last_plan_info"] = all(
        row["path_equal"] and row["plan_info_equal"] for row in planning_rows)
    checks["real_plans_cover_success_and_rejection"] = any(row["path_found"] for row in planning_rows) and any(
        not row["path_found"] for row in planning_rows)
    # Warm identical mechanics calls: work saved is counted, wall time is not an acceptance threshold.
    repeat=100
    started=time.perf_counter()
    original_primitive=[profile.assess_primitive(.04,0.) for _ in range(repeat)]
    original_s=time.perf_counter()-started
    bench_scope=candidate.LeafCacheScope()
    token=candidate._ACTIVE_SCOPE.set(bench_scope)
    try:
        started=time.perf_counter()
        optimized_primitive=[profile.assess_primitive(.04,0.) for _ in range(repeat)]
        optimized_s=time.perf_counter()-started
    finally:
        candidate._ACTIVE_SCOPE.reset(token)
    checks["100_repeated_primitive_values_equal"] = all(
        asdict(a)==asdict(b) for a,b in zip(original_primitive,optimized_primitive))
    checks["repeat_primitive_benchmark_has_cache_hits"] = bench_scope.metrics["primitive_hits"] >= repeat-1
    details.update({"envelope_queries":feature_rows,"real_plans":planning_rows,
                    "geometric_plans":geometric_rows,
                    "primitive_repeat_benchmark":{"repeat":repeat,"baseline_wall_s":original_s,
                    "optimized_wall_s":optimized_s,"scope_metrics":dict(bench_scope.metrics)},
                    "leaf_metrics":dict(scope.metrics)})
    return {"scope":"development component and bounded real-planner microbenchmark; not task/holdout",
            "mechanics_model_and_thresholds_changed":False,"checks":checks,
            "passed":all(checks.values()),"details":details}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,
        default=Path("output/research/ub4_r3_development/components/search.json"))
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output path; preserve previous outcomes")
    result=run_validation()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"passed":result["passed"],"checks":result["checks"],
                      "real_plans":result["details"]["real_plans"],
                      "repeat_benchmark":result["details"]["primitive_repeat_benchmark"]},ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
