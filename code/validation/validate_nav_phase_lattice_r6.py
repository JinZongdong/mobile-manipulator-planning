"""Pure same-resolution phase-planner contract, not a physical task result.

Observed RGB11 map/endpoints and native failure record are reused verbatim.
Its full mechanics profile was not recorded: the real frozen U-B4.4 profile
here is an explicit component fixture, not reconstruction of that task.
"""
from copy import deepcopy
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import mujoco
import numpy as np
from mechanics_v6 import MechanicsProfileV6
from nav_ub4_9_r5 import R5GridMap
import nav_phase_lattice_r6 as p

START=(-.8607972731113603,.16876641589909855)
GOALS=((- .15115682682288648,-.08071508163052321),(-.16529896244661743,-.09485721725425411))
YAW=.6669319845848014
POSITIONS={"red":(-.540531177081576,.4806842152016805),"blue":(.1316858856517326,.2021276308440958),
    "yellow":(-.45043277640686097,-.41059709186775806)}
EMPTY={"holding":False,"carry_registration":None,"payload_mass_kg":0.,"higher_priority_clear":True,
       "source":"explicit_component_fixture_current_empty_verifier"}
NATIVE_FAILURE={"planner":"ustable","expanded":25132,"cost":None,"mechanics_rejections":0,
    "heuristic_weight":1.08,"coarse_resolution_m":.04,"coarse_start_alias_triggered":False}


def profile():
    return MechanicsProfileV6(total_mass_kg=10.,com_xyz_m=(0.,0.,.15),
        wheel_xy_m=((.21,.18),(.21,-.18),(-.21,.18),(-.21,-.18)),stiffness_npm=(3000.,)*4,
        unsprung_mass_kg=(.2,)*4,suspension_range_m=((-0.015,.015),)*4,
        friction_coefficient=.55,uncertainty_enabled=True)


def grid(*,verifier=None,value=None,budget=80000):
    result=p.PhaseLatticeGridMap(mechanics=profile() if value is None else value,
        phase_empty_context=(lambda:deepcopy(EMPTY)) if verifier is None else verifier,
        phase_expansion_ceiling=budget)
    result.add_obstacles([(*point,.05,color) for color,point in POSITIONS.items()])
    return result


def parent_failure(self,*args,**kwargs):
    self.last_plan_info=deepcopy(NATIVE_FAILURE)
    return None


def query(value,goal=GOALS[0]):
    return value.plan(START,goal,YAW,planner="ustable")


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positive=[]
        for goal in GOALS:
            value=grid()
            with patch.object(R5GridMap,"plan",parent_failure):
                path=query(value,goal)
            cls.positive.append((path,deepcopy(value.last_plan_info)))

    def test_origin_only_AST_no_model_budget_or_primitive_changes(self):
        for phase in p.PHASE_LATTICE_POLICY["phase_order_xy_m"]:
            _,proof=p.shifted_native_search(phase)
            self.assertEqual(proof["origin_reference_replacements"],6)
            self.assertTrue(proof["all_other_AST_nodes_identical"])
            self.assertEqual(proof["coarse_resolution_m"],.04)

    def test_both_closed_geometry_goals_reached_with_same_40mm_model_fixture(self):
        for (path,info),goal in zip(self.positive,GOALS):
            self.assertIsInstance(path,list)
            self.assertEqual(tuple(path[0]),START);self.assertEqual(tuple(path[-1]),goal)
            self.assertEqual(info["selected_phase_xy_m"],[0.,.02])
            self.assertTrue(info["route_mechanics"]["feasible"])
            self.assertTrue(info["phase_attempts"][-1]["actual_returned_bridges_clear"])
            self.assertTrue(info["phase_attempts"][-1]["full_route_revalidation_passed"])

    def test_same_resolution_no_20mm_intermediate_lattice(self):
        for path,info in self.positive:
            for point in path[1:-1]:
                for value,origin in zip(point,(-1.4,-1.38)):
                    self.assertAlmostEqual((value-origin)/.04,round((value-origin)/.04),places=10)

    def test_source_occupancy_coordinates_radius_and_margin_unchanged(self):
        value=grid();before=(value.res,value.xmin,value.ymin,value.xmax,value.ymax,value.grid.copy(),deepcopy(value.dynamic_obstacles))
        with patch.object(R5GridMap,"plan",parent_failure):query(value)
        after=(value.res,value.xmin,value.ymin,value.xmax,value.ymax)
        self.assertEqual(before[:5],after);self.assertTrue(np.array_equal(before[5],value.grid))
        self.assertEqual(before[6],value.dynamic_obstacles)
        self.assertEqual(p.nav.ROBOT_RADIUS,.30);self.assertEqual(p.nav.OBS_INFLATE,.04)

    def test_combined_native_expansion_upper_bound_and_strict_per_round_cap(self):
        for path,info in self.positive:
            self.assertLessEqual(info["combined_conservative_expanded_bound"],80000)
            self.assertEqual(info["combined_conservative_expanded_bound"],25132+info["phase_additional_actual_expanded"])
            for row in info["phase_attempts"]:
                self.assertLessEqual(row["expanded"],2*row["per_native_round_cap"])
            self.assertTrue(info["combined_expansion_bound_proved"])

    def test_parent_normal_success_preserves_result_identity_and_info(self):
        value=grid();result=[START,GOALS[0]];info={"planner":"original","accepted":True}
        def native(self,*args,**kwargs):self.last_plan_info=info;return result
        with patch.object(R5GridMap,"plan",native),patch.object(p,"shifted_native_search",side_effect=AssertionError("Parent wins")):
            self.assertIs(query(value),result)
        self.assertIs(value.last_plan_info,info)

    def test_real_original_parent_normal_path_keeps_all_original_behavior(self):
        original=R5GridMap(mechanics=profile());updated=grid()
        original.add_obstacles([(*point,.05,color) for color,point in POSITIONS.items()])
        expected=original.plan((-.9,-.8),(-.8,-.8),0.,planner="ustable")
        actual=updated.plan((-.9,-.8),(-.8,-.8),0.,planner="ustable")
        self.assertIsNotNone(expected);self.assertEqual(actual,expected)
        self.assertEqual(original.last_plan_info,updated.last_plan_info)

    def test_parent_alias_refined_and_non_ustable_modes_do_not_get_phases(self):
        for tag in ("coarse_start_alias_triggered","r5_fallback_invoked"):
            value=grid()
            def native(self,*args,**kwargs):self.last_plan_info={**NATIVE_FAILURE,tag:True};return None
            with patch.object(R5GridMap,"plan",native),patch.object(p,"shifted_native_search",side_effect=AssertionError("Parent special branch unchanged")):
                self.assertIsNone(query(value))
        value=grid()
        with patch.object(R5GridMap,"plan",parent_failure),patch.object(p,"shifted_native_search",side_effect=AssertionError("USTABLE only")):
            self.assertIsNone(value.plan(START,GOALS[0],YAW,planner="zmp"))

    def test_current_empty_verifier_is_mandatory_not_fixed_true(self):
        for verifier in (True,False,lambda:True,lambda:None,
                         lambda:{**EMPTY,"holding":True},lambda:{**EMPTY,"carry_registration":"red"},
                         lambda:{**EMPTY,"payload_mass_kg":.05},lambda:{**EMPTY,"higher_priority_clear":False}):
            value=grid(verifier=verifier)
            with patch.object(R5GridMap,"plan",parent_failure),patch.object(p,"shifted_native_search",side_effect=AssertionError("No empty proof")):
                self.assertIsNone(query(value))

    def test_verifier_exception_refuses_without_changing_original_parent_result(self):
        def unavailable():raise ValueError("stale current state")
        value=grid(verifier=unavailable)
        with patch.object(R5GridMap,"plan",parent_failure):self.assertIsNone(query(value))
        self.assertEqual(value.last_plan_info,NATIVE_FAILURE)

    def test_loaded_profile_refuses_even_when_empty_verifier_lies(self):
        value=grid(value=replace(profile(),v6_payload_mass_kg=.05))
        with patch.object(R5GridMap,"plan",parent_failure),patch.object(p,"shifted_native_search",side_effect=AssertionError("No loaded phase")):
            self.assertIsNone(query(value))

    def test_unknown_exhausted_or_invalid_parent_expanded_cannot_gain_new_budget(self):
        for expanded in (None,float("nan"),True,-1,80000,80001):
            value=grid()
            def native(self,*args,**kwargs):self.last_plan_info={**NATIVE_FAILURE,"expanded":expanded};return None
            with patch.object(R5GridMap,"plan",native),patch.object(p,"shifted_native_search",side_effect=AssertionError("No remaining proved budget")):
                self.assertIsNone(query(value))

    def test_two_native_rounds_consume_remaining_budget_without_third_phase(self):
        value=grid();calls=[]
        def compiler(phase):
            def search(target,*args,max_expansions,**kwargs):
                calls.append(max_expansions);target.last_plan_info={"expanded":2*max_expansions,"accepted":False};return None
            return search,{"component_budget_fixture":True}
        with patch.object(R5GridMap,"plan",parent_failure),patch.object(p,"shifted_native_search",compiler):
            self.assertIsNone(query(value))
        self.assertEqual(calls,[27434]);self.assertEqual(value.last_plan_info["combined_conservative_expanded_bound"],80000)

    def test_unknown_phase_expansion_accounting_fails_closed(self):
        value=grid()
        def compiler(phase):
            def search(target,*args,**kwargs):target.last_plan_info={"expanded":None,"accepted":False};return None
            return search,{}
        with patch.object(R5GridMap,"plan",parent_failure),patch.object(p,"shifted_native_search",compiler):
            self.assertIsNone(query(value))
        self.assertEqual(value.last_plan_info["failure_reason"],"phase_expansion_accounting_unknown_or_exceeded")

    def test_current_readiness_change_during_phase_or_cache_read_is_not_cached(self):
        ready={"value":True,"calls":0}
        def check():ready["calls"]+=1;return deepcopy(EMPTY) if ready["value"] else None
        value=grid(verifier=check)
        with patch.object(R5GridMap,"plan",parent_failure):
            first=query(value);self.assertIsNotNone(first);count=ready["calls"]
            ready["value"]=False;self.assertIsNone(query(value));self.assertGreater(ready["calls"],count)
        state={"calls":0}
        def transient():
            state["calls"]+=1
            return deepcopy(EMPTY) if state["calls"]<=2 else None
        value=grid(verifier=transient)
        with patch.object(R5GridMap,"plan",parent_failure):self.assertIsNone(query(value))

    def test_last_fresh_callback_change_or_exception_refuses_returned_success(self):
        for raises in (False,True):
            state={"calls":0}
            def last_changed():
                state["calls"]+=1
                if state["calls"]==5:
                    if raises:raise ValueError("new higher protection at return")
                    return {**EMPTY,"higher_priority_clear":False}
                return deepcopy(EMPTY)
            value=grid(verifier=last_changed)
            with patch.object(R5GridMap,"plan",parent_failure):self.assertIsNone(query(value))
            self.assertFalse(value.last_plan_info["accepted"])
            self.assertEqual(value.last_plan_info["failure_reason"],"phase_final_return_current_context_changed")
            self.assertEqual(len(value._r6_phase_cache),0)

    def test_cached_proposal_last_fresh_gate_is_after_actual_bridge_sampling(self):
        value=grid()
        with patch.object(R5GridMap,"plan",parent_failure):self.assertIsNotNone(query(value))
        state={"calls":0}
        def last_changed():
            state["calls"]+=1
            return deepcopy(EMPTY) if state["calls"]<3 else None
        value.phase_empty_context=last_changed
        with patch.object(R5GridMap,"plan",parent_failure):self.assertIsNone(query(value))
        self.assertFalse(value.last_plan_info["accepted"])
        self.assertEqual(value.last_plan_info["failure_reason"],"phase_cached_return_current_context_changed")

    def test_separate_exact_cache_keeps_parent_none_cache_and_deep_copies(self):
        value=grid()
        with patch.object(R5GridMap,"plan",parent_failure):
            result=query(value);original=deepcopy(result);result[0]=(9.,9.)
            with patch.object(p,"shifted_native_search",side_effect=AssertionError("Exact phase cache")):
                cached=query(value)
        self.assertEqual(cached,original)
        self.assertEqual(value.r6_phase_events[-1]["event"],"phase_exact_cache_hit")
        self.assertEqual(value.r6_phase_events[-1]["new_search_expansions"],0)

    def test_real_R5_parent_none_cache_stays_separate_from_phase_success(self):
        value=grid()
        first=query(value)
        self.assertIsNotNone(first)
        self.assertTrue(value._plan_cache)
        self.assertTrue(all(path is None and not info.get("r6_phase_fallback_invoked")
            for path,info in value._plan_cache.values()))
        with patch.object(p,"shifted_native_search",side_effect=AssertionError("Exact phase cache must serve")):
            self.assertEqual(query(value),first)
        self.assertEqual(value.r6_phase_events[-1]["event"],"phase_exact_cache_hit")

    def test_actual_returned_start_must_not_be_replaced_by_rounded_start(self):
        path=deepcopy(self.positive[0][0]);value=grid()
        self.assertTrue(p.returned_bridges_clear(value,path,START,GOALS[0]))
        path[0]=(-.88,.18)
        self.assertFalse(p.returned_bridges_clear(value,path,START,GOALS[0]))

    def test_unsafe_original_frozen_mechanics_still_refuses_every_phase(self):
        value=grid(value=replace(profile(),nominal_speed_mps=0.,nominal_turn_rate_rps=0.))
        with patch.object(R5GridMap,"plan",parent_failure):self.assertIsNone(query(value))
        self.assertFalse(value.last_plan_info["accepted"])
        self.assertTrue(all(row["native_result"]["mechanics_rejections"]>0 for row in value.last_plan_info["phase_attempts"] if "native_result" in row))

    def test_no_new_controller_corridor_or_arrival_certificate_is_claimed(self):
        for path,info in self.positive:
            self.assertFalse(info["controller_or_tracker_thresholds_changed"])
            self.assertFalse(info["new_corridor_or_arrival_ball_certificate_issued"])
            self.assertTrue(info["requires_real_task_tracking_verification"])
            self.assertTrue(info["phase_policy"]["endpoint_geometry_check_is_sampled_only"])
            self.assertEqual(info["phase_policy"]["endpoint_sampling_spacing_max_m"],.01)
            self.assertNotIn("speed_contract",info)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",required=True,type=Path);args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Do not overwrite component evidence")
    sources=[ROOT/"nav_phase_lattice_r6.py",Path(__file__),ROOT/"nav.py",ROOT/"nav_ub4_9_r5.py",ROOT/"mechanics_v6.py"]
    sha=lambda value:hashlib.sha256(value.read_bytes()).hexdigest()
    before={str(path.relative_to(ROOT)):sha(path) for path in sources}
    with patch.object(mujoco.MjModel,"from_xml_string",side_effect=AssertionError("No model/Env permitted")):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    after={str(path.relative_to(ROOT)):sha(path) for path in sources}
    report={"role":"unbound_empty_40mm_phase_component_not_task_or_tracking_qualification",
        "passed":result.wasSuccessful() and before==after,"tests":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
        "component_root":str(ROOT),"source_before":before,"source_after":after,"source_unchanged":before==after,
        "observed_geometry_seed":1652524521,"original_mechanics_profile_reconstructed":False,
        "mechanics_scope":"real_frozen_U_B4_4_explicit_component_fixture_not_original_case_profile",
        "physics_steps":0,"simulation_environment_created":False,"new_venv_created":False,
        "runtime_or_tracker_installed":False,"old_results_reclassified":False,
        "positive_proposals":[{"path_xy_m":path,"info":info} for path,info in getattr(Contracts,"positive",[])]}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    raise SystemExit(0 if report["passed"] else 1)


if __name__=="__main__":main()
