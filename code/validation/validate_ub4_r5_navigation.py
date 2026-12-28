"""R5 pure geometry/planner components; no simulator, rollout or unseen seed."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import nav
import nav_ub4_9_r5 as candidate
from nav_ub4_9_r3 import R3GridMap


ROOT = Path(__file__).resolve().parent
PROFILE_CALLS = []


@dataclass(frozen=True)
class SyntheticProfile:
    nominal_speed_mps: float = .18
    nominal_turn_rate_rps: float = .65
    safe_below_scale: float = -1.
    load_utilization: float = .5

    @property
    def signature(self):
        return (self.nominal_speed_mps, self.nominal_turn_rate_rps,
                self.safe_below_scale, self.load_utilization)

    def assess_route(self, path, start_yaw):
        PROFILE_CALLS.append(self.nominal_speed_mps / .18)
        feasible = self.nominal_speed_mps <= .18 * self.safe_below_scale
        return {"feasible": feasible, "active_constraint": "synthetic_test_gate",
                "risk_cost": 0.,
                "max_utilization_components": {"wheel_load": self.load_utilization},
                "max_safety_utilization": .5 if feasible else 1.5}


class RoundedSyntheticProfile(SyntheticProfile):
    @property
    def signature(self):
        return tuple(round(value,5) for value in super().signature)


class CountParent(R3GridMap):
    def astar(self, *args, **kwargs):
        self.astar_calls = getattr(self, "astar_calls", 0) + 1
        return super().astar(*args, **kwargs)


class CountCandidate(candidate.RefinedEscapeMixin, CountParent):
    pass


class ParentReturnsNone(R3GridMap):
    def _escape_blocked_start(self, *args):
        self.parent_calls = getattr(self, "parent_calls", 0) + 1
        return None


class ForcedFallback(candidate.RefinedEscapeMixin, ParentReturnsNone):
    pass


class UnsupportedOracle(ForcedFallback):
    def physical_clearance(self, *args):
        return .2


class ChangedDuringRest(ForcedFallback):
    def astar(self, *args, **kwargs):
        path = super().astar(*args, **kwargs)
        self.dynamic_obstacles.append((1.2, 1.2, .05))
        return path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def run_validation():
    checks, details = {}, {}
    parent_protocol = read(ROOT / "output/research/ub4_r4/paired_holdout/protocol.json")
    frozen = {name: sha(ROOT / name) for name in parent_protocol["source_sha256"]}
    fixture_path = ROOT / "output/research/ub4_r4/paired_holdout/cases/truth_assisted_04_r4.json"
    raw = read(fixture_path)
    session = next(item for item in raw["ub4_r2_task_search"]["sessions"] if item["selected_color"] == "red")
    trial = next(item for item in raw["trials"] if item["target_color"] == "red")
    goal = tuple(trial["mission_plan"]["pick_spot"])
    start = tuple(next(row for row in raw["planning"]["records"] if tuple(row["goal_xy"]) == goal and not row["path_found"])["start_xy"])
    obstacles = [(*xy, .05, color) for color, xy in session["observed_positions_xy_m"].items()]
    candidate._EVENTS.clear(); candidate._INPUT_REJECTIONS.clear()

    def fixture(cls=candidate.R5GridMap, mechanics=None):
        grid = cls(mechanics=mechanics)
        grid.add_obstacles(obstacles)
        return grid

    old = fixture(R3GridMap)
    old_path = old._escape_blocked_start(start, goal)
    new = fixture()
    path = new._escape_blocked_start(start, goal)
    event = deepcopy(candidate._EVENTS[-1])
    checks["observed_development_fixture_parent_eight_rays_fail"] = old_path is None
    checks["observed_fixture_refined_geometry_path_exists_without_physics"] = path is not None
    checks["returned_path_is_direct_start_to_certified_grid_not_generating_ray"] = (
        tuple(path[0]) == start and list(path[1]) == event["certificate"]["rest_first_xy_m"] and
        new._r5_rest_matches_native_rules(path[1:], tuple(path[1]), goal))
    checks["selected_bridge_has_full_radius_plus40mm_and_2mm_certificate"] = (
        event["certificate"]["valid"] and event["certificate"]["minimum_planning_clearance_m"] >= .04 and
        event["certificate"]["physical_min_clearance_m"] >= .012 and
        event["certificate"]["drawdown_upper_bound_m"] <= .002 and
        event["certificate"]["max_sample_spacing_m"] <= .0005)
    all_attempts = [row for ray in event["rays"] for row in ray["bridge_attempts"]]
    angle_ray = next(ray for ray in event["rays"] if ray["angle_deg"] == 157.5)
    checks["2cm_quantized_bridge_rejected_then_same_ray_keeps_testing_arrival_ball"] = (
        any(row["distance_m"] == .02 and not row["certificate"]["valid"] for row in angle_ray["bridge_attempts"]) and
        any(row["distance_m"] == .05 and not row["certificate"]["arrival_ball_certificate"]["valid"]
            for row in angle_ray["bridge_attempts"]))
    checks["fixed_work_and_no_duplicate_old_eight_directions"] = (
        event["work"]["rays_considered"] <= 56 and event["work"]["distance_samples"] <= 2240 and
        event["work"]["rest_astar_queries"] <= 56 and
        all(ray["angle_deg"] % 45 != 0. for ray in event["rays"]))
    checks["geometry_return_is_not_claimed_full_mechanics_acceptance"] = (
        event["parent_route_validation"]["full_mechanics_accepted"] is None and
        event["parent_route_validation"]["status"] == "not_evaluated_by_geometry_helper")
    details["observed_geometry_fixture"] = {"fixture_sha256": sha(fixture_path), "original_task_successes": 2,
        "start_xy_m": start, "goal_xy_m": goal, "path": path, "event": event,
        "evidence_role": "post-opening geometry component, not a new holdout or physical success"}

    geometry = candidate.BridgeGeometry(nav.OBS, new.dynamic_obstacles, nav.ROBOT_RADIUS, nav.OBS_INFLATE)
    e2 = tuple(start[k] + .02 * (math.cos(math.radians(157.5)), math.sin(math.radians(157.5)))[k] for k in (0, 1))
    e5 = tuple(start[k] + .05 * (math.cos(math.radians(157.5)), math.sin(math.radians(157.5)))[k] for k in (0, 1))
    q2, q5 = tuple(new.to_xy(*new.to_idx(*e2))), tuple(new.to_xy(*new.to_idx(*e5)))
    c2, c5 = geometry.certificate(start, q2), geometry.certificate(start, q5)
    checks["direct_certificate_2cm_rejected_5cm_accepted"] = not c2["valid"] and c5["valid"]
    checks["every_static_and_dynamic_body_has_analytic_minimum"] = (
        len(c5["per_obstacle_analytic_planning_min_m"]) == len(nav.OBS) + len(obstacles) and
        len(c5["per_obstacle_analytic_physical_min_m"]) == len(nav.OBS) + len(obstacles))
    fine_values = [geometry.physical_clearance(tuple(start[k] + (q5[k]-start[k])*i/10000 for k in (0, 1)))
                   for i in range(10001)]
    peak, sampled = fine_values[0], 0.
    for value in fine_values:
        peak=max(peak,value); sampled=max(sampled,peak-value)
    checks["conservative_Lipschitz_upper_covers_dense_independent_samples"] = sampled <= c5["drawdown_upper_bound_m"]
    checks["bound_uses_actual_spacing_not_nominal_or_reset_segments"] = (
        c5["drawdown_upper_bound_m"] >= c5["sampled_drawdown_m"] + 2*c5["max_sample_spacing_m"] and
        c5["max_sample_spacing_m"] == c5["length_m"]/(c5["sample_count"]-1))
    details["bridge_certificates"] = {"first_free_2cm_quantized": c2, "later_5cm_quantized": c5,
                                      "independent_dense_sample_drawdown_m": sampled}
    q5_ball = new._r5_arrival_ball_certificate(q5, geometry)
    robust_ball = event["certificate"]["arrival_ball_certificate"]
    checks["formerly_short_bridge_cannot_skip_the_entire_67mm_arrival_ball"] = not q5_ball["valid"]
    checks["selected_exit_covers_closed_grid_cells_and_full_planning_protection_for67mm_ball"] = (
        robust_ball["valid"] and robust_ball["radius_m"] == .067 and
        robust_ball["minimum_occupied_cell_distance_m"] > .067 and
        robust_ball["minimum_planning_clearance_m"] >= .04 and
        robust_ball["grid_voronoi_cells_closed_for_conservative_rounding_ties"] and
        math.dist(start, path[1]) > .067)
    q64 = tuple(new.to_xy(*new.to_idx(start[0]+.11*math.cos(math.radians(163.125)),
                                      start[1]+.11*math.sin(math.radians(163.125)))))
    cert64, ball64 = geometry.certificate(start,q64), new._r5_arrival_ball_certificate(q64,geometry)
    checks["fixed64_direction_can_cover_shorter_safe_ball_without_seed_specialcase"] = (
        163.125 in candidate.POLICY["extra_direction_tiers_deg"][2] and cert64["valid"] and ball64["valid"])
    details["arrival_ball_geometry"] = {"rejected_50mm_bridge":q5_ball,
        "selected_ball":robust_ball,"additional_fixed64_direction_bridge":cert64,"additional_fixed64_direction_ball":ball64}
    isolated=candidate.R5GridMap();isolated.grid[:]=False
    isolated.grid[isolated.to_idx(.08,0.)]=True
    far_geometry=candidate.BridgeGeometry([],[(0.,-2.,.05)],.30,.04)
    isolated_pass=isolated._r5_arrival_ball_certificate((0.,0.),far_geometry)
    isolated_touch=isolated._r5_arrival_ball_certificate((.003,0.),far_geometry)
    checks["arrival_ball_uses_cell_square_not_only_occupied_center_and_rejects_touch"] = (
        isolated_pass["valid"] and not isolated_touch["valid"] and
        isolated_touch["minimum_occupied_cell_distance_m"] < .067)
    checks["arrival_ball_map_boundary_touch_is_conservatively_rejected"] = not (
        isolated._r5_arrival_ball_certificate((isolated.xmin+.067,-.8),far_geometry)["valid"])
    full_radius_ball=isolated._r5_arrival_ball_certificate((.50,0.),
        candidate.BridgeGeometry([],[(0.,0.,.10)],.30,.04))
    checks["arrival_ball_never_clips_dynamic_planning_radius_to_physical_proxy"] = (
        not full_radius_ball["valid"] and full_radius_ball["minimum_planning_clearance_m"] < .04)

    protected = candidate.BridgeGeometry([], [(0.,0.,.10)], .30, .04).certificate((.42,0.),(.42,0.))
    checks["full_dynamic_protection_not_clipped_to_physical05"] = (
        protected["physical_min_clearance_m"] > .04 and protected["minimum_planning_clearance_m"] < .04 and
        not protected["valid"] and "full_planning_protection_plus_40mm_not_maintained" in protected["rejection_reasons"])
    boundary = candidate.BridgeGeometry([(0.,0.,.1,.1)], [], .30, .04).certificate((.44,0.),(.44,0.))
    checks["planning_margin_boundary_not_relaxed_by_positive_tolerance"] = not boundary["valid"]
    checks["piecewise_rectangle_minimum_includes_interior_crossing"] = (
        candidate._rectangle_segment_distance((-.2,0.),(.2,0.),(0.,0.,.1,.1)) == 0.)
    checks["circle_projection_minimum_includes_interior_not_only_endpoints"] = (
        candidate._point_segment_distance((-1.,.1),(1.,.1),(0.,0.)) == .1)
    too_long = candidate.BridgeGeometry([], [(0.,-2.,.05)], .30, .04).certificate((0.,0.),(.401,0.))
    checks["actual_quantized_bridge_also_cannot_exceed_40cm"] = (
        not too_long["valid"] and "actual_quantized_bridge_exceeds_original_40cm_bound" in too_long["rejection_reasons"])
    malformed_geometry_rejected=True
    for bad_geometry in (((True,0.,.05),), (("0",0.,.05),)):
        try:
            candidate.BridgeGeometry([], bad_geometry, .30, .04)
        except ValueError:
            pass
        else:
            malformed_geometry_rejected=False
    checks["unknown_boolean_or_string_geometry_is_not_coerced_into_safe_numbers"] = malformed_geometry_rejected

    # Legacy success returns the exact same object without invoking refinement.
    legacy_object = [(-.9,-.8),(-.9,-.7)]
    class IdentityParent:
        xmin=ymin=-1.4; xmax=ymax=1.4
        def _escape_blocked_start(self,*args):
            self.calls=getattr(self,'calls',0)+1
            return legacy_object
    class IdentityCandidate(candidate.RefinedEscapeMixin, IdentityParent):
        pass
    before = len(candidate._EVENTS)
    ident = IdentityCandidate()
    checks["legacy_success_returns_same_object_no_extra_fallback"] = (
        ident._escape_blocked_start((-.9,-.8),(-.9,-.7)) is legacy_object and
        ident.calls == 1 and len(candidate._EVENTS) == before)
    parent, revised = CountParent(), CountCandidate()
    parent_path = parent._escape_blocked_start((-.54,.02),(-.9,-.2))
    revised_path = revised._escape_blocked_start((-.54,.02),(-.9,-.2))
    checks["real_legacy_eight_ray_success_keeps_exact_path_and_Astar_work"] = (
        parent_path is not None and parent_path == revised_path and
        parent.astar_calls == revised.astar_calls and len(candidate._EVENTS) == before)
    parent, revised = R3GridMap(), candidate.R5GridMap()
    pp=parent.astar((-1.1,-1.),(-.9,-.9)); rp=revised.astar((-1.1,-1.),(-.9,-.9))
    checks["ordinary_free_start_geometry_path_and_metrics_unchanged"] = (
        pp == rp and parent.r3_geometry_metrics == revised.r3_geometry_metrics and len(candidate._EVENTS) == before)

    for name, bad in (("NaN",(math.nan,0.)),("infinity",(math.inf,0.)),("string","12"),
                      ("bool",(True,0.)),("dimension",(0.,)),("out_of_bounds",(2.,0.))):
        grid=ForcedFallback()
        checks["invalid_helper_"+name+"_fails_closed_without_parent_or_fallback"] = (
            grid._escape_blocked_start(bad,goal) is None and not hasattr(grid,"parent_calls"))
    for name, configure in (("nonfinite_dynamic",lambda g:g.dynamic_obstacles.append((math.nan,0.,.05))),
                             ("negative_dynamic_radius",lambda g:g.dynamic_obstacles.append((0.,0.,-.1))),
                             ("unknown_grid_dtype",lambda g:setattr(g,"grid",g.grid.astype(float)))):
        grid=ForcedFallback();configure(grid)
        checks[name+"_cannot_enable_refinement"] = grid._escape_blocked_start(start,goal) is None and (
            candidate._EVENTS[-1]["rejection_reason"] == "unsupported_or_nonfinite_geometry")
    grid=UnsupportedOracle()
    checks["overridden_unknown_clearance_oracle_rejected"] = grid._escape_blocked_start(start,goal) is None
    grid=fixture(ForcedFallback)
    blocked_goal=tuple(grid.to_xy(*grid.to_idx(-.15,.45)))
    checks["occupied_goal_not_bypassed"] = grid._escape_blocked_start(start,blocked_goal) is None
    grid=ForcedFallback()
    checks["valid_but_truly_overlapping_start_has_bounded_failure_no_rest_queries"] = (
        grid._escape_blocked_start((-.15,.45),(-.9,-.8)) is None and
        not candidate._EVENTS[-1]["geometry_candidate_returned"] and
        candidate._EVENTS[-1]["work"]["rays_considered"] == 56 and
        candidate._EVENTS[-1]["work"]["distance_samples"] == 56 and
        candidate._EVENTS[-1]["work"]["rest_astar_queries"] == 0)

    grid=fixture()
    first=tuple(grid.to_xy(*grid.to_idx(-.56,-.04))); diagonal=tuple(grid.to_xy(*grid.to_idx(-.54,-.06)))
    orthogonal=tuple(grid.to_xy(*grid.to_idx(-.54,-.04)))
    checks["rest_diagonal_corner_cut_is_rejected"] = not grid._r5_rest_matches_native_rules([first,diagonal],first,diagonal)
    checks["rest_orthogonal_connection_keeps_original_rules"] = grid._r5_rest_matches_native_rules([first,orthogonal,diagonal],first,diagonal)
    checks["rest_wrong_first_point_not_substituted_for_certificate"] = not grid._r5_rest_matches_native_rules([orthogonal,diagonal],first,diagonal)
    checks["rest_unknown_nonfinite_points_fail_closed"] = not grid._r5_rest_matches_native_rules([None],first,diagonal)
    grid=fixture(ChangedDuringRest)
    checks["geometry_changed_after_certificate_before_return_is_rejected"] = (
        grid._escape_blocked_start(start,goal) is None and
        candidate._EVENTS[-1]["rejection_reason"] == "geometry_changed_during_refinement")

    PROFILE_CALLS.clear()
    grid=fixture(mechanics=SyntheticProfile())
    grid.last_plan_info={"accepted":True,"route_mechanics":{"feasible":True},"stale_sentinel":True}
    returned=grid.astar_uncertainty(start,goal,0.)
    last=candidate._EVENTS[-1]
    rejected_calls=list(PROFILE_CALLS)
    checks["full_mechanics_all_registered_speed_rejections_cannot_be_bypassed"] = (
        returned is None and PROFILE_CALLS == [.18*scale/.18 for scale in (1.,.85,.7,.55,.4)] and
        not grid.last_plan_info["accepted"] and
        last["parent_route_validation"]["status"] == "rejected_by_parent_full_gate" and
        last["parent_route_validation"]["full_mechanics_accepted"] is False)
    checks["new_fallback_failure_diagnostics_do_not_reuse_old_success"] = (
        "stale_sentinel" not in grid.last_plan_info and grid.last_plan_info["path_found"] is False and
        grid.last_plan_info["r5_current_query_diagnostics"] is True)
    PROFILE_CALLS.clear()
    grid=fixture(mechanics=SyntheticProfile(safe_below_scale=.55))
    returned=grid.astar_uncertainty(start,goal,0.)
    checks["parent_registered_speed_search_and_full_gate_acceptance_preserved"] = (
        returned is not None and PROFILE_CALLS == [.18*scale/.18 for scale in (1.,.85,.7,.55)] and
        grid.last_plan_info["recommended_speed_scale"] == .55 and
        candidate._EVENTS[-1]["parent_route_validation"]["full_mechanics_accepted"] is True)
    waypoints=grid._resample_path(returned,spacing=.38)
    token=grid.take_r5_execution_bridge(waypoints)
    checks["resampling_keeps_actual_Q_and_token_binds_exact_execution_waypoints"] = (
        waypoints[:2] == returned[:2] and token is not None and token["binding_valid"] and
        token["exact_query_path_matches"] and token["full_mechanics_accepted"] and
        token["source_path_sha256"] == candidate._path_sha256(returned) and
        token["execution_path_sha256"] == candidate._path_sha256(waypoints))
    checks["execution_token_consumed_once_not_implicitly_reused"] = grid.take_r5_execution_bridge(waypoints) is None
    grid=fixture(mechanics=SyntheticProfile(safe_below_scale=.55))
    returned=grid.astar_uncertainty(start,goal,0.); waypoints=grid._resample_path(returned,spacing=.18)
    altered=list(waypoints);altered[1]=(altered[1][0]+.00001,altered[1][1])
    checks["mismatched_execution_waypoints_return_invalid_token_not_None"] = (
        grid.take_r5_execution_bridge(altered)["binding_valid"] is False)
    grid=fixture(mechanics=SyntheticProfile(safe_below_scale=.55))
    returned=grid.astar_uncertainty(start,goal,0.);waypoints=grid._resample_path(returned)
    grid.dynamic_obstacles.append((1.1,1.1,.06))
    checks["map_changed_after_full_gate_invalidates_execution_token"] = (
        grid.take_r5_execution_bridge(waypoints)["binding_valid"] is False)
    grid=fixture(mechanics=RoundedSyntheticProfile(safe_below_scale=.55))
    returned=grid.astar_uncertainty(start,goal,0.);waypoints=grid._resample_path(returned)
    original_signature=grid.mechanics.signature
    grid.mechanics=replace(grid.mechanics,nominal_turn_rate_rps=grid.mechanics.nominal_turn_rate_rps+1e-8)
    checks["sub_public_signature_rounding_mechanics_change_still_invalidates_token"] = (
        original_signature==grid.mechanics.signature and grid.take_r5_execution_bridge(waypoints)["binding_valid"] is False)
    grid=fixture(mechanics=SyntheticProfile(safe_below_scale=.55))
    returned=grid.plan(start,goal,0.,planner="ustable")
    checks["only_new_refined_path_removed_from_rounded_parent_cache"] = (
        returned is not None and not grid._plan_cache)
    nearby_start=(start[0]+.000001,start[1])
    repeat=grid.plan(nearby_start,goal,0.,planner="ustable")
    nearby_token=grid.take_r5_execution_bridge(grid._resample_path(repeat))
    checks["sub50micrometre_new_query_recertifies_actual_start_not_parent_rounded_cache"] = (
        repeat is not None and tuple(repeat[0])==nearby_start and
        nearby_token["binding_valid"] and tuple(nearby_token["start_xy_m"])==nearby_start)
    grid=fixture(mechanics=SyntheticProfile(safe_below_scale=.55))
    returned=grid.astar_uncertainty(start,goal,0.)
    grid.plan((-.9,-.8),(-.15,.45),0.,planner="ustable")
    checks["new_failed_query_clears_prior_accepted_bridge_token"] = grid.take_r5_execution_bridge(returned) is None
    grid=fixture()
    helper_path=grid._escape_blocked_start(start,goal)
    rejected_helper_token=grid.take_r5_execution_bridge(grid._resample_path(helper_path))
    checks["public_geometry_helper_never_becomes_an_ordinary_untokened_bridge"] = (
        rejected_helper_token is not None and rejected_helper_token["binding_valid"] is False and
        rejected_helper_token["full_mechanics_accepted"] is False)
    grid=fixture()
    geometry_path=grid.astar(start,goal)
    checks["public_Astar_new_escape_requires_execution_rejection_not_ordinary_None_token"] = (
        geometry_path is not None and grid.take_r5_execution_bridge(geometry_path)["binding_valid"] is False)
    grid=fixture(mechanics=SyntheticProfile(safe_below_scale=1.))
    load_only=grid.astar_uncertainty(start,goal,0.,constraint_mode="load_only")
    rejected_load_token=grid.take_r5_execution_bridge(load_only)
    checks["public_load_only_new_bridge_does_not_receive_full_gate_token"] = (
        load_only is not None and rejected_load_token is not None and not rejected_load_token["binding_valid"])
    for planner in ("astar","stable","zmp"):
        grid=fixture(mechanics=SyntheticProfile(safe_below_scale=1.))
        unapproved=grid.plan(start,goal,0.,planner=planner)
        checks["plan_"+planner+"_cannot_return_new_bridge_without_full_uncertainty_gate"] = (
            unapproved is None and grid.last_plan_info["r5_refined_requires_full_uncertainty_gate"] is True and
            not grid._plan_cache)
    class GeometryReferenceParent(R3GridMap):
        def astar_uncertainty(self,begin,end,yaw,constraint_mode="full",max_expansions=80000):
            reference=self._escape_blocked_start(begin,end)
            assert reference is not None
            self.last_plan_info={"accepted":True,"route_mechanics":{"feasible":True},
                                 "recommended_speed_scale":1.}
            self.synthetic_returned_path=[tuple(begin),(begin[0],begin[1]-.02),tuple(end)]
            return self.synthetic_returned_path
    class GeometryReferenceCandidate(candidate.RefinedEscapeMixin,GeometryReferenceParent):
        pass
    grid=fixture(GeometryReferenceCandidate,mechanics=SyntheticProfile(safe_below_scale=1.))
    different_parent_path=grid.astar_uncertainty(start,goal,0.)
    checks["unused_refined_geometric_reference_does_not_change_different_parent_route"] = (
        different_parent_path is grid.synthetic_returned_path and
        grid.take_r5_execution_bridge(different_parent_path) is None and
        candidate._EVENTS[-1]["parent_route_validation"]["status"] == "geometry_reference_not_selected_as_returned_bridge")
    parent,revised=R3GridMap(),candidate.R5GridMap()
    pp=parent.plan((-1.1,-1.),(-.9,-.9));rp=revised.plan((-1.1,-1.),(-.9,-.9))
    ps=parent._resample_path(pp);rs=revised._resample_path(rp)
    checks["ordinary_plan_cache_and_resampling_and_no_token_are_exact_parent"] = (
        pp==rp and ps==rs and parent._plan_cache==revised._plan_cache and revised.take_r5_execution_bridge(rs) is None)
    parent,revised=R3GridMap(mechanics=SyntheticProfile()),candidate.R5GridMap(mechanics=SyntheticProfile())
    before=len(candidate._EVENTS)
    pa=parent.astar_uncertainty((-.9,-.8),(-.15,.45),0.)
    ra=revised.astar_uncertainty((-.9,-.8),(-.15,.45),0.)
    checks["failure_without_new_fallback_keeps_parent_complete_diagnostics"] = (
        pa is ra is None and parent.last_plan_info == revised.last_plan_info and len(candidate._EVENTS) == before)
    summary=candidate.navigation_recovery_summary()
    checks["summary_strict_JSON_and_candidate_count_consistent"] = bool(json.dumps(summary,allow_nan=False)) and (
        summary["fallback_invoked_count"] == len(summary["events"]) and
        summary["geometry_candidate_returned_count"] == sum(e["geometry_candidate_returned"] for e in summary["events"]))
    checks["all_new_events_obey_fixed_work_bounds"] = all(
        e["work"]["rays_considered"] <= 56 and e["work"]["distance_samples"] <= 2240 and
        e["work"]["rest_astar_queries"] <= 56 for e in summary["events"])
    checks["all_parent_R4_frozen_sources_and_input_artifacts_unchanged"] = all(
        sha(ROOT/name)==digest==parent_protocol["source_sha256"][name] for name,digest in frozen.items())
    details["synthetic_route_gate_calls"] = {"all_five_rejected":rejected_calls,"accepted_at_registered055":list(PROFILE_CALLS),
        "comparison_contract":"Exact parent floating-point multiplication/division, not ideal decimal rounding"}
    details["event_summary"] = summary
    return {"scope":"observed-layout geometry and synthetic route gates; no physics, task rerun, new seed or new holdout",
        "passed":all(checks.values()),"checks":checks,"details":details,
        "preserved_R4_protocol_sha256":sha(ROOT/"output/research/ub4_r4/paired_holdout/protocol.json"),
        "frozen_sources_unchanged_count":len(frozen)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,
        default=ROOT/"output/research/ub4_r5/development/components/navigation_v1.json")
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve earlier component evidence; choose a new output path")
    result=run_validation()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({"passed":result["passed"],"checks":result["checks"]},ensure_ascii=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
