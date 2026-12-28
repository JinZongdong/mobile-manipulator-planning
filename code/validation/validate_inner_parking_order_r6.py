"""Original-pool recovery order contracts; fake motions, no Env or physics.

This tests a development ordering hypothesis, not an inner-stop stability
claim. Original full validators, direction diversity, source row objects and
all motion/attempt budgets remain necessary after sorting.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import pick_navigation_recovery_r6 as recovery
import grasp_parking_recovery_r6 as parking
from manipulation_observation_r6 import validated_observed_positions
from grasp_parking_recovery_r6 import planning_positions
from validate_partial_route_pose_replan_r6 import Fixture


ROOT=Path(__file__).resolve().parent


def row(score, radius, angle=0., target=(0.,0.)):
    spot=np.asarray(target)-radius*np.array([math.cos(angle),math.sin(angle)])
    return (score,spot.tolist(),float(angle),float(angle))


class OrderContracts(unittest.TestCase):
    def test_original_inner_ring_precedes_better_outer_score(self):
        outer,inner=row(.1,.42),row(3.,.40)
        result=recovery.inner_first_candidate_rows([outer,inner],[0.,0.])
        self.assertIs(result[0],inner);self.assertIs(result[1],outer)

    def test_original_scores_rank_equal_rings_despite_norm_roundoff(self):
        worse,better=row(3.,.4,.37),row(1.,.4,1.1)
        result=recovery.inner_first_candidate_rows([worse,better],[0.,0.])
        self.assertIs(result[0],better);self.assertIs(result[1],worse)
        self.assertEqual(recovery.candidate_standoff(worse,[0.,0.])[1],.4)
        self.assertEqual(recovery.candidate_standoff(better,[0.,0.])[1],.4)

    def test_all_original_objects_and_duplicate_rows_are_preserved_without_mutation(self):
        a,b=row(1.,.42),row(2.,.38,.5)
        rows=[a,b,a];before=deepcopy(rows)
        result=recovery.inner_first_candidate_rows(rows,[0.,0.])
        self.assertEqual(Counter(map(id,result)),Counter(map(id,rows)))
        self.assertEqual(rows,before)
        self.assertIsNot(result,rows)

    def test_equal_keys_keep_original_order(self):
        a,b=row(1.,.4),row(1.,.4,.2)
        result=recovery.inner_first_candidate_rows([a,b],[0.,0.])
        self.assertIs(result[0],a);self.assertIs(result[1],b)

    def test_noncanonical_rings_keep_their_actual_radius(self):
        a,b=row(1.,.391),row(2.,.389)
        result=recovery.inner_first_candidate_rows([a,b],[0.,0.])
        self.assertIs(result[0],b)
        self.assertAlmostEqual(recovery.candidate_standoff(b,[0.,0.])[1],.389,places=14)

    def test_original_direction_diversity_still_precedes_second_same_direction(self):
        outer_a,inner_a,inner_b=row(.1,.42),row(3.,.4),row(4.,.4,math.pi/2)
        result=parking.diverse_approaches(recovery.inner_first_candidate_rows([outer_a,inner_a,inner_b],[0.,0.]))
        self.assertIs(result[0],inner_a);self.assertIs(result[1],inner_b);self.assertIs(result[2],outer_a)

    def test_original_eight_degree_direction_gate_is_not_relaxed(self):
        self.assertFalse(parking.approach_is_new(math.radians(7.),[{"approach_bearing_rad":0.}]))
        self.assertTrue(parking.approach_is_new(math.radians(9.),[{"approach_bearing_rad":0.}]))

    def test_empty_pool_is_still_empty(self):
        self.assertEqual(recovery.inner_first_candidate_rows([],[0.,0.]),[])

    def test_nonfinite_input_cannot_get_an_executable_rank(self):
        for invalid in ((float("nan"),[0.,0.],0.,0.),(1.,[float("nan"),0.],0.,0.)):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                recovery.inner_first_candidate_rows([invalid],[0.,0.])


class ActualRecoveryLoopContracts(unittest.TestCase):
    def fixture(self,mode="pass"):
        fixture=Fixture(mode=mode)
        target=np.asarray(fixture.item.target)
        self.outer=row(.1,.42,math.pi/2,target)
        self.inner=row(5.,.40,math.pi/2,target)
        self.other=row(6.,.40,math.pi/4,target)
        self.pool=[self.outer,self.inner,self.other]
        fixture.v2._frozen_parking_candidates=lambda *a,**k:[(item[0],item[1]) for item in self.pool]
        return fixture

    def run_fixture(self,fixture):
        return recovery.bounded_failed_probe_replan(fixture.item.ctrl,"blue",fixture.item.target,fixture.receipt,
            main=fixture.main,v2=fixture.v2,observe=fixture.observe,numerical=lambda _:"fault" if fixture.numeric else None,
            validate_action=fixture.full,current_positions=lambda env:planning_positions(validated_observed_positions(env,refresh=False)))

    def test_production_loop_full_validates_inner_original_row_first_and_reports_original_score_radius(self):
        fixture=self.fixture();before=deepcopy(self.pool)
        result=self.run_fixture(fixture)
        self.assertTrue(result["passed"])
        self.assertEqual(fixture.full_calls[0]["spot"],self.inner[1])
        event=result["events"][0]
        self.assertEqual(event["original_candidate_score"],5.)
        self.assertEqual(event["original_candidate_pool_index"],1)
        self.assertAlmostEqual(event["original_candidate_radius_m"],.4)
        self.assertEqual(event["original_ring_sort_label_m"],.4)
        self.assertEqual(self.pool,before)
        self.assertIs(result["evidence"]["original_route_returned_true"],False)
        self.assertTrue(result["evidence"]["whole_original_parent_navigation_still_required"])

    def test_inner_priority_does_not_override_actual_full_mechanics_rejection_or_increase_routes(self):
        fixture=self.fixture("mechanics")
        result=self.run_fixture(fixture)
        self.assertFalse(result["passed"])
        self.assertEqual((fixture.routes,fixture.precision),(2,0))
        self.assertEqual(result["route_count"],2)
        self.assertEqual(recovery.MAXIMUM_CANDIDATES,8)
        self.assertEqual(recovery.MAXIMUM_PRECISION_PER_ROUTE,1)

    def test_inner_priority_does_not_allow_remaining_action_to_change(self):
        fixture=self.fixture("remaining_changed")
        original=deepcopy(fixture.item.context["mission_plan"])
        result=self.run_fixture(fixture)
        self.assertFalse(result["passed"])
        self.assertEqual(fixture.item.context["mission_plan"],original)

    def test_new_higher_protection_still_wins_after_inner_route(self):
        fixture=self.fixture("protected")
        with self.assertRaises(recovery.HigherPrioritySafetyAbort):self.run_fixture(fixture)
        self.assertEqual(fixture.routes,1)

    def test_report_labels_order_as_development_hypothesis_not_stability_guarantee(self):
        result=self.run_fixture(self.fixture())
        policy=result["candidate_order_policy"]
        self.assertIn("not_a_general_inner_stability_guarantee",policy["development_hypothesis"])
        self.assertFalse(policy["candidate_pool_coordinates_scores_and_objects_changed"])
        self.assertFalse(policy["candidate_route_precision_or_pick_budgets_increased"])


def hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ("pick_navigation_recovery_r6.py","grasp_parking_recovery_r6.py","config.py",Path(__file__).name)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();output=(ROOT/args.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():raise ValueError("Use a fresh candidate component output")
    before=hashes();suite=unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result=unittest.TextTestRunner(verbosity=1).run(suite);after=hashes()
    report={"schema_version":1,"role":"candidate_inner_parking_order_pure_contract_not_robot_result",
        "passed":result.wasSuccessful() and before==after,"tests_run":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"source_sha256_before":before,
        "source_sha256_after":after,"source_unchanged_during_tests":before==after,
        "physics_steps":0,"robot_Env_instances":0,"candidate_only":True,
        "actual_improvement_or_stability_claimed":False}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({"passed":report["passed"],"tests_run":result.testsRun}))
    raise SystemExit(0 if report["passed"] else 1)
