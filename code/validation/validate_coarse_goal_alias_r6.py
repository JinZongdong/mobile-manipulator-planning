"""Runtime phase-goal-alias contracts against the byte-pinned406 reference.

Only component testing: no simulator model, motion, installed environment or
holdout qualification is created by this validator. The original22 phase
contracts remain unchanged on disk and run against the current runtime module.
"""
from copy import deepcopy
from dataclasses import replace
import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "output/research/ub4_r6/fixtures/nav_phase_lattice_406_reference.py"
REFERENCE_SHA256 = "284e8d5a6e3f65f390b25e8952f7a982d19e1b682cee00ec64e83c80381bb525"
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


import mujoco
import nav_phase_lattice_r6 as candidate
from nav_ub4_9_r5 import R5GridMap
if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA256:
    raise ValueError("The original406 reference fixture bytes changed")
frozen = load("_byte_pinned_406_phase_reference", REFERENCE)
legacy = load("_current_runtime_original_phase_contracts", ROOT / "validate_nav_phase_lattice_r6.py")
# Only this separately loaded test module uses the existing runtime class.
# No runtime binding, original source file or original22-contract test is modified.
legacy.p = candidate

START = (-0.5036841352174247, -0.18359098934625276)
GOAL = (-0.32602783013975, -0.49385724581480794)
YAW = -0.6470593797935024
POSITIONS = {"red": (-0.04318511766513097, -0.21101453334018894),
    "blue": (-0.45084850540024907, 0.4697418957610801),
    "yellow": (-0.45080316669290266, 0.6595748514706588)}
PARENT_FAILURE = {"planner": "ustable", "expanded": 27094, "cost": None,
    "mechanics_rejections": 0, "heuristic_weight": 1.08,
    "coarse_resolution_m": .04, "coarse_start_alias_triggered": False}


def grid(module=candidate, *, verifier=None, value=None):
    result = module.PhaseLatticeGridMap(mechanics=legacy.profile() if value is None else value,
        phase_empty_context=(lambda: deepcopy(legacy.EMPTY)) if verifier is None else verifier)
    result.add_obstacles([(*xy, .05, color) for color, xy in POSITIONS.items()])
    return result


def parent_failure(self, *args, **kwargs):
    self.last_plan_info = deepcopy(PARENT_FAILURE)
    return None


def query(value, *, start=START, goal=GOAL):
    return value.plan(start, goal, YAW, planner="ustable")


def rounded(value, point, phase=(0., 0.)):
    return (value.xmin + phase[0] + round((point[0] - value.xmin - phase[0]) / .04) * .04,
            value.ymin + phase[1] + round((point[1] - value.ymin - phase[1]) / .04) * .04)


class GoalAliasContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positive_grid = grid()
        with patch.object(R5GridMap, "plan", parent_failure):
            cls.path = query(cls.positive_grid)
        cls.info = deepcopy(cls.positive_grid.last_plan_info)

    def test_only_original_failed_phase_rounded_goal_precondition_removed(self):
        original = REFERENCE.read_text(encoding="utf-8-sig")
        actual = (ROOT / "nav_phase_lattice_r6.py").read_text(encoding="utf-8-sig")
        self.assertEqual(hashlib.sha256(REFERENCE.read_bytes()).hexdigest(), REFERENCE_SHA256)
        self.assertNotEqual(Path(frozen.__file__).resolve(), Path(candidate.__file__).resolve())
        old = "(start,goal,rounded(start,(0.,0.)),rounded(goal,(0.,0.)))"
        new = "(start,goal,rounded(start,(0.,0.)))"
        self.assertEqual(original.count(old), 1)
        # AST comparison permits comments, but no additional executable changes.
        self.assertEqual(ast.dump(ast.parse(actual), include_attributes=False),
            ast.dump(ast.parse(original.replace(old, new, 1)), include_attributes=False))

    def test_recorded_goal_is_free_but_failed_zero_phase_rounded_goal_is_occupied(self):
        value = grid()
        self.assertTrue(value.free(*GOAL))
        self.assertFalse(value.free(*rounded(value, GOAL)))
        self.assertLess(math.dist(rounded(value, GOAL), POSITIONS["red"]), .39)
        self.assertTrue(value.free(*rounded(value, GOAL, (0., .02))))

    def test_frozen_wrapper_rejects_before_trying_any_shifted_phase(self):
        value = grid(frozen)
        with patch.object(R5GridMap, "plan", parent_failure), patch.object(frozen,
                "shifted_native_search", side_effect=AssertionError("Original domain excludes goal alias")):
            self.assertIsNone(query(value))

    def test_new_domain_uses_original_native_shifted_search_and_full_model_fixture(self):
        self.assertIsInstance(self.path, list)
        self.assertEqual(tuple(self.path[0]), START)
        self.assertEqual(tuple(self.path[-1]), GOAL)
        self.assertEqual(self.info["selected_phase_xy_m"], [0., .02])
        self.assertTrue(self.info["route_mechanics"]["feasible"])
        self.assertTrue(self.info["phase_attempts"][-1]["actual_returned_bridges_clear"])
        self.assertTrue(self.info["phase_attempts"][-1]["full_route_revalidation_passed"])

    def test_current_actual_goal_occupied_still_refuses_every_phase(self):
        value = grid(); value.add_obstacles([(*GOAL, .05, "explicit_blocking_fixture")])
        with patch.object(R5GridMap, "plan", parent_failure), patch.object(candidate,
                "shifted_native_search", side_effect=AssertionError("Blocked actual goal must stay blocked")):
            self.assertIsNone(query(value))

    def test_current_actual_start_occupied_still_refuses_every_phase(self):
        value = grid(); value.add_obstacles([(*START, .05, "explicit_blocking_fixture")])
        with patch.object(R5GridMap, "plan", parent_failure), patch.object(candidate,
                "shifted_native_search", side_effect=AssertionError("Blocked actual start must stay blocked")):
            self.assertIsNone(query(value))

    def test_original_rounded_start_alias_still_outside_this_new_domain(self):
        value = grid()
        self.assertTrue(value.free(*GOAL)); self.assertFalse(value.free(*rounded(value, GOAL)))
        with patch.object(R5GridMap, "plan", parent_failure), patch.object(candidate,
                "shifted_native_search", side_effect=AssertionError("Only goal-alias domain changes")):
            self.assertIsNone(query(value, start=GOAL, goal=(-.8, -.8)))

    def test_each_shifted_rounded_goal_must_still_be_free(self):
        value = grid(); native_free = value.free
        blocked = {rounded(value, GOAL, phase) for phase in candidate.PHASE_LATTICE_POLICY["phase_order_xy_m"]}
        value.free = lambda x, y: False if (x, y) in blocked else native_free(x, y)
        with patch.object(R5GridMap, "plan", parent_failure), patch.object(candidate,
                "shifted_native_search", side_effect=AssertionError("No shifted goal is free")):
            self.assertIsNone(query(value))
        self.assertTrue(all(row["skipped"] == "shifted_rounded_endpoint_not_free"
            for row in value.last_plan_info["phase_attempts"]))

    def test_actual_endpoint_bridge_rejection_is_never_waived(self):
        value = grid()
        with patch.object(R5GridMap, "plan", parent_failure), patch.object(candidate,
                "returned_bridges_clear", return_value=False):
            self.assertIsNone(query(value))
        self.assertFalse(value.last_plan_info["accepted"])

    def test_parent_budget_exhaustion_never_opens_a_phase(self):
        def exhausted(self, *args, **kwargs):
            self.last_plan_info = {**PARENT_FAILURE, "expanded": 80000}
            return None
        with patch.object(R5GridMap, "plan", exhausted), patch.object(candidate,
                "shifted_native_search", side_effect=AssertionError("Original shared budget exhausted")):
            self.assertIsNone(query(grid()))

    def test_cache_hit_requires_current_authorized_context_and_is_deepcopied(self):
        state = {"ready": True}
        value = grid(verifier=lambda: deepcopy(legacy.EMPTY) if state["ready"] else {**legacy.EMPTY, "holding": True})
        with patch.object(R5GridMap, "plan", parent_failure):
            first = query(value); original = deepcopy(first)
            first[0] = (99., 99.)
            with patch.object(candidate, "shifted_native_search", side_effect=AssertionError("Exact phase cache")):
                self.assertEqual(query(value), original)
                state["ready"] = False
                self.assertIsNone(query(value))

    def test_combined_budget_and_all_old_geometry_policies_stay_identical(self):
        self.assertEqual(candidate.PHASE_LATTICE_POLICY, frozen.PHASE_LATTICE_POLICY)
        self.assertEqual(self.info["combined_conservative_expanded_bound"],
            27094 + self.info["phase_additional_actual_expanded"])
        self.assertLessEqual(self.info["combined_conservative_expanded_bound"], 80000)
        self.assertEqual(candidate.nav.ROBOT_RADIUS, .30)
        self.assertEqual(candidate.nav.OBS_INFLATE, .04)
        self.assertFalse(self.info["new_corridor_or_arrival_ball_certificate_issued"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); output = args.output.resolve()
    if not output.is_relative_to(ROOT / "output/research/ub4_r6") or output.exists():
        raise ValueError("Use a fresh R6 component-evidence output")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    import validation_ub4_r6 as validation
    sources = validation.source_snapshot()
    protected = validation.old_source_pins()
    if len(protected) != 339 or any(sources.get(name) != digest for name, digest in protected.items()):
        raise ValueError("An original339 frozen dependency changed")
    if sha(REFERENCE) != REFERENCE_SHA256:
        raise ValueError("The byte-pinned406 reference fixture changed")
    own_paths = (Path(__file__), ROOT / "nav_phase_lattice_r6.py",
                 ROOT / "validate_nav_phase_lattice_r6.py", REFERENCE)
    own = {path.relative_to(ROOT).as_posix(): sha(path) for path in own_paths}
    suite = unittest.TestSuite((unittest.defaultTestLoader.loadTestsFromTestCase(legacy.Contracts),
        unittest.defaultTestLoader.loadTestsFromTestCase(GoalAliasContracts)))
    with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model or Env")), \
            patch.object(mujoco.MjModel, "from_xml_path", side_effect=AssertionError("No model or Env")), \
            patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = validation.source_snapshot()
    own_after = {path.relative_to(ROOT).as_posix(): sha(path) for path in own_paths}
    protected_after = {name: sha(ROOT / name) for name in protected}
    report = {"role": "runtime_coarse_goal_alias_component_not_task_or_holdout_qualification",
        "passed": result.wasSuccessful() and after == sources and own_after == own and protected_after == protected,
        "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "all_current_original_phase_contracts_reused_without_source_edits": True,
        "current_source_snapshot_file_count": len(sources),
        "current_source_snapshot_before_and_after_equal": after == sources,
        "original339_source_before_and_after_equal": protected_after == protected,
        "tested_source_sha256_before": own, "tested_source_sha256_after": own_after,
        "reference_fixture_sha256": REFERENCE_SHA256,
        "runtime_phase_source_sha256": sources["nav_phase_lattice_r6.py"],
        "new_functional_delta": "Only zero-phase rounded-goal free precondition removed; actual endpoints and zero-phase rounded start remain required, each shifted endpoint and all original bridge/context/mechanics/budget checks remain.",
        "positive_observed_geometry_seed": 1456770024,
        "parent_failure_from_recorded_trace_but_stubbed_for_domain_test": True,
        "full_original_case_mechanics_profile_reconstructed": False,
        "mechanics_scope": "unchanged real U-B4.4 model with an explicit lightweight component fixture, not the recorded full-case profile",
        "positive_path": GoalAliasContracts.path, "positive_info": GoalAliasContracts.info,
        "physics_steps": 0, "simulation_model_or_environment_created": False,
        "validator_installs_or_rebinds_runtime": False,
        "runtime_module_under_test": str(Path(candidate.__file__).resolve()),
        "reference_fixture_module": str(REFERENCE),
        "new_holdout_or_external_reproduction": False, "original_failed_case_reclassified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write("\n")
    print(json.dumps({"passed": report["passed"], "tests": report["tests"],
        "failures": report["failures"], "errors": report["errors"], "output_sha256": sha(output)}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()


