"""Runtime precision-scope and actual bounded-recovery entry contracts.

The real installed driver MRO and recovery function are inspected/exercised;
motion and complete-action outcomes remain explicit fakes. No model, Env,
physics, actual arrival accuracy or new formal qualification is established.
"""
from copy import copy, deepcopy
from dataclasses import replace
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import strict_parking_precision_r6 as p
NATIVE_ARRIVAL_SHA256 = "4694b7a23da9a9581fe2b79783b30010d63e8ff4bba55538cea77215a91a6a80"
GENERIC_FEEDBACK_SHA256 = "7f2bcc153a8aaa3a9468c5650925fb4b8f7a0aa0ded745b9f7f6f1ae886828dc"

from nav_ub4_9_r2 import RouteSpeedContract, R2KinematicDriver
import pick_navigation_recovery_r6 as recovery
from validate_partial_route_pose_replan_r6 import PrecisionFixture
from manipulation_observation_r6 import validated_observed_positions
from grasp_parking_recovery_r6 import planning_positions


def contract(index=1):
    return RouteSpeedContract(index, False, .18, .65, 1., 1., 1., .18, .65)


def env():
    return SimpleNamespace(data=SimpleNamespace(time=0.), holding=False, _carry=None,
        r6_task_context={"target_color": "red", "mission_plan": {"color": "red",
            "pick_spot": [.1, .2], "drop_xy": [-.45, .47], "drop_spot": [-.8, .47],
            "transport": {"front_m": .2, "tool_z_m": .26, "speed_scale": .646}}})


class ParentKernel:
    def __init__(self, state=None):
        self.env = env() if state is None else state
        self.route_speed_contract = contract()
        self.drives, self.turns = [], []
        self.before_drive = self.after_drive = None
        self.drive_exception = self.turn_exception = self.guard_exception = None
        self.guard_rejected = False
        self.guard_calls = self.higher_calls = self.stop_count = 0
        self.higher_exception = None
        self.drive_result = self.turn_result = True
        self.internal_turns = True
        self.external_fine = None
        self.env.stop_wheels = lambda: setattr(self, "stop_count", self.stop_count + 1)

    def _r2_motion_entry_rejected(self):
        self.guard_calls += 1
        if self.guard_exception is not None:
            raise self.guard_exception
        return self.guard_rejected

    def higher(self):
        self.higher_calls += 1
        if self.higher_exception is not None:
            raise self.higher_exception

    def turn_to(self, target_yaw, tol=.06, timeout=25.):
        self.turns.append({"target_yaw": target_yaw, "tol": tol, "timeout": timeout})
        if self.turn_exception is not None:
            raise self.turn_exception
        return self.turn_result

    def drive_to(self, goal_xy, goal_yaw=None, tol=.02, timeout=60.):
        self.drives.append({"goal_object": goal_xy, "goal_yaw": goal_yaw, "tol": tol, "timeout": timeout})
        if self.before_drive is not None:
            self.before_drive(self)
        if self.drive_exception is not None:
            raise self.drive_exception
        if self.internal_turns:
            if self.turn_to(.7, tol=.080, timeout=12.) is not True:
                return False
            if self.turn_to(goal_yaw) is not True:
                return False
        if self.external_fine is not None:
            return self.external_fine(goal_xy, goal_yaw=goal_yaw, tol=tol, timeout=timeout)
        if self.after_drive is not None:
            self.after_drive(self)
        return self.drive_result


class Driver(p.StrictPrecisionTurnMixin, ParentKernel):
    pass


def strict(driver, goal=None, yaw=.4):
    return p.strict_failed_probe_precision(driver, [.1, .2] if goal is None else goal,
        goal_yaw=yaw, higher_priority_check=driver.higher)


class Contracts(unittest.TestCase):
    def test_ordinary_turn_keeps_all_arguments_defaults_and_return_identity(self):
        driver = Driver(); sentinel = object(); driver.turn_result = sentinel
        self.assertIs(driver.turn_to(.3, .08, 17.), sentinel)
        self.assertEqual(driver.turns[-1], {"target_yaw": .3, "tol": .08, "timeout": 17.})
        driver.turn_to(.2)
        self.assertEqual(driver.turns[-1]["tol"], .06)
        self.assertEqual(driver.turns[-1]["timeout"], 25.)
        self.assertEqual(driver.higher_calls, 0)

    def test_ordinary_drive_keeps_original_values_and_result_identity(self):
        driver = Driver(); driver.internal_turns = False; sentinel = object(); driver.drive_result = sentinel
        goal = [.2, .3]
        self.assertIs(driver.drive_to(goal, goal_yaw=.8, tol=.023, timeout=7.), sentinel)
        self.assertIs(driver.drives[0]["goal_object"], goal)
        self.assertEqual(driver.drives[0]["tol"], .023)
        self.assertEqual(driver.drives[0]["timeout"], 7.)
        self.assertEqual(driver.higher_calls, 0)

    def test_scope_changes_only_one_existing_drive_and_internal_turn_tolerances(self):
        driver = Driver(); goal = [.1, .2]
        self.assertIs(strict(driver, goal), True)
        self.assertEqual(len(driver.drives), 1); self.assertEqual(len(driver.turns), 2)
        self.assertIs(driver.drives[0]["goal_object"], goal)
        self.assertEqual(driver.drives[0]["tol"], .005); self.assertEqual(driver.drives[0]["timeout"], 20.)
        self.assertEqual([row["tol"] for row in driver.turns], [.005, .005])
        self.assertEqual([row["timeout"] for row in driver.turns], [12., 25.])
        self.assertIsNone(getattr(driver, p.TOKEN_ATTRIBUTE)); self.assertIsNone(p._ACTIVE.get())

    def test_stricter_original_turn_input_is_not_loosened(self):
        driver = Driver()
        driver.before_drive = lambda obj: obj.turn_to(.3, tol=.001, timeout=8.)
        self.assertTrue(strict(driver))
        self.assertEqual(driver.turns[0]["tol"], .001)
        self.assertEqual(driver.turns[0]["timeout"], 8.)

    def test_scope_does_not_leak_to_the_next_normal_turn_or_drive(self):
        driver = Driver(); self.assertTrue(strict(driver))
        driver.turn_to(.5); self.assertEqual(driver.turns[-1]["tol"], .06)
        driver.drive_to([.2, .3], goal_yaw=.6, tol=.02, timeout=20.)
        self.assertEqual(driver.drives[-1]["tol"], .02)
        self.assertEqual([row["tol"] for row in driver.turns[-2:]], [.08, .06])

    def test_original_parent_false_stays_false(self):
        for field in ("drive_result", "turn_result"):
            with self.subTest(field=field):
                driver = Driver(); setattr(driver, field, False)
                self.assertIs(strict(driver), False)

    def test_original_parent_exception_object_and_cleanup_preserved(self):
        for field in ("drive_exception", "turn_exception"):
            driver = Driver(); marker = RuntimeError(field); setattr(driver, field, marker)
            with self.subTest(field=field), self.assertRaises(RuntimeError) as caught:
                strict(driver)
            self.assertIs(caught.exception, marker)
            self.assertIsNone(getattr(driver, p.TOKEN_ATTRIBUTE)); self.assertIsNone(p._ACTIVE.get())

    def test_existing_higher_priority_exception_not_translated(self):
        driver = Driver(); marker = RuntimeError("original numerical/state/payload abort")
        driver.before_drive = lambda obj: setattr(obj, "higher_exception", marker)
        with self.assertRaises(RuntimeError) as caught:
            strict(driver)
        self.assertIs(caught.exception, marker)
        self.assertEqual(driver.turns, [])
        self.assertIsNone(getattr(driver, p.TOKEN_ATTRIBUTE)); self.assertIsNone(p._ACTIVE.get())

    def test_existing_higher_priority_exception_before_admission_keeps_identity(self):
        driver = Driver(); marker = RuntimeError("native abort before precision")
        driver.higher_exception = marker
        with self.assertRaises(RuntimeError) as caught:
            strict(driver)
        self.assertIs(caught.exception, marker); self.assertEqual(driver.drives, [])

    def test_nested_precision_cannot_add_another_drive_or_leave_outer_success(self):
        driver = Driver(); nested = []
        driver.before_drive = lambda obj: nested.append(strict(obj))
        self.assertFalse(strict(driver)); self.assertEqual(nested, [False])
        self.assertEqual(len(driver.drives), 1)
        self.assertIsNone(getattr(driver, p.TOKEN_ATTRIBUTE)); self.assertIsNone(p._ACTIVE.get())

    def test_unknown_attached_token_refuses_before_parent_motion(self):
        driver = Driver(); setattr(driver, p.TOKEN_ATTRIBUTE, object())
        self.assertFalse(driver.turn_to(.3)); self.assertEqual(driver.turns, [])
        self.assertGreater(driver.guard_calls, 0)

    def test_expired_or_copied_token_is_not_reusable(self):
        driver = Driver(); captured = []
        driver.before_drive = lambda obj: captured.append(getattr(obj, p.TOKEN_ATTRIBUTE))
        self.assertTrue(strict(driver)); parent_turns = len(driver.turns)
        for token in (captured[0], copy(captured[0])):
            setattr(driver, p.TOKEN_ATTRIBUTE, token)
            self.assertFalse(driver.turn_to(.3)); self.assertEqual(len(driver.turns), parent_turns)
        setattr(driver, p.TOKEN_ATTRIBUTE, None)

    def test_copied_token_during_call_invalidates_the_owning_scope(self):
        driver = Driver()
        driver.before_drive = lambda obj: setattr(obj, p.TOKEN_ATTRIBUTE, copy(getattr(obj, p.TOKEN_ATTRIBUTE)))
        self.assertFalse(strict(driver)); self.assertEqual(driver.turns, [])

    def test_foreign_driver_native_numerical_guard_has_priority_over_owner_callback(self):
        owner, foreign = Driver(), Driver(); marker = RuntimeError("foreign native numerical guard")
        foreign.guard_exception = marker
        def hijack(obj):
            setattr(foreign, p.TOKEN_ATTRIBUTE, getattr(obj, p.TOKEN_ATTRIBUTE))
            obj.higher_exception = RuntimeError("owner must not mask foreign guard")
            foreign.turn_to(.3)
        owner.before_drive = hijack
        with self.assertRaises(RuntimeError) as caught:
            strict(owner)
        self.assertIs(caught.exception, marker); self.assertEqual(foreign.turns, [])
        self.assertIsNone(p._ACTIVE.get()); self.assertIsNone(getattr(owner, p.TOKEN_ATTRIBUTE))

    def test_route_contract_identity_or_contents_change_refuses_scope(self):
        for mutate in (lambda obj: setattr(obj, "route_speed_contract", contract(2)),
                       lambda obj: object.__setattr__(obj.route_speed_contract, "recommendation", .5)):
            driver = Driver(); driver.before_drive = mutate
            with self.subTest(mutate=mutate):
                self.assertFalse(strict(driver)); self.assertEqual(driver.turns, [])

    def test_contract_change_after_native_result_true_does_not_escape_postcheck(self):
        driver = Driver(); driver.after_drive = lambda obj: setattr(obj, "route_speed_contract", contract(3))
        self.assertFalse(strict(driver))

    def test_invalid_loaded_unknown_contracts_and_scales_do_not_launch(self):
        variants = [None, object(), replace(contract(), holding=True), replace(contract(), index=True),
            replace(contract(), index=0), replace(contract(), profile_linear_limit_mps=0.),
            replace(contract(), evaluated_angular_limit_rps=-1.), replace(contract(), recommendation=1.1),
            replace(contract(), transport_scale=0.), replace(contract(), feedback_scale=float("nan"))]
        for value in variants:
            driver = Driver(); driver.route_speed_contract = value
            with self.subTest(value=value):
                self.assertFalse(strict(driver)); self.assertEqual(driver.drives, [])

    def test_mission_context_plan_target_and_remaining_mutations_refuse(self):
        mutations = [lambda obj: setattr(obj.env, "r6_task_context", deepcopy(obj.env.r6_task_context)),
            lambda obj: obj.env.r6_task_context.__setitem__("target_color", "blue"),
            lambda obj: obj.env.r6_task_context.__setitem__("mission_plan", deepcopy(obj.env.r6_task_context["mission_plan"])),
            lambda obj: obj.env.r6_task_context["mission_plan"]["transport"].__setitem__("tool_z_m", .24)]
        for mutate in mutations:
            driver = Driver(); driver.before_drive = mutate
            with self.subTest(mutate=mutate):
                self.assertFalse(strict(driver)); self.assertEqual(driver.turns, [])

    def test_environment_holding_registration_goal_and_clock_identity_refuse(self):
        goal = [.1, .2]
        mutations = [lambda obj: setattr(obj, "env", env()), lambda obj: setattr(obj.env, "holding", True),
            lambda obj: setattr(obj.env, "_carry", ("red", 1)), lambda obj: goal.__setitem__(0, .2),
            lambda obj: setattr(obj.env.data, "time", -.01)]
        for mutate in mutations:
            goal[:] = [.1, .2]; driver = Driver(); driver.before_drive = mutate
            with self.subTest(mutate=mutate):
                self.assertFalse(strict(driver, goal)); self.assertEqual(driver.turns, [])

    def test_no_mixin_or_missing_priority_callback_cannot_claim_strict_turns(self):
        ordinary = ParentKernel()
        self.assertFalse(p.strict_failed_probe_precision(ordinary, [.1, .2], goal_yaw=.4, higher_priority_check=ordinary.higher))
        self.assertEqual(ordinary.drives, [])
        driver = Driver()
        self.assertFalse(p.strict_failed_probe_precision(driver, [.1, .2], goal_yaw=.4, higher_priority_check=None))
        self.assertEqual(driver.drives, [])

    def test_actual_R2_guard_still_runs_and_its_original_false_is_retained(self):
        class NativeGuardHarness(p.StrictPrecisionTurnMixin, R2KinematicDriver):
            pass
        driver = object.__new__(NativeGuardHarness); driver.env = env(); driver.env.stop_wheels = lambda: None
        driver.route_speed_contract = contract()
        with patch.object(R2KinematicDriver, "_r2_motion_entry_rejected", return_value=True) as guard:
            self.assertFalse(p.strict_failed_probe_precision(driver, [.1, .2], goal_yaw=.4, higher_priority_check=lambda: None))
        self.assertEqual(guard.call_count, 1)
        self.assertIsNone(getattr(driver, p.TOKEN_ATTRIBUTE))

    def test_policy_does_not_misreport_deadzone_or_total_operation_deadline(self):
        self.assertFalse(p.POLICY["actual_yaw5mrad_guaranteed"])
        self.assertAlmostEqual(.005 + .025 + .010, p.POLICY["original_final_yaw_acceptance_upper_bound_rad"])
        self.assertIsNone(p.POLICY["whole_operation_deadline_s"])
        self.assertEqual(p.POLICY["original_final_turn_timeout_s"], 25.)
        self.assertTrue(p.POLICY["internal_native_turn_count_can_change_with_stricter_input"])



class RealRecoveryLoopContracts(unittest.TestCase):
    def run_fixture(self, mode):
        fixture = PrecisionFixture(mode=mode)
        item = fixture.item; old = item.driver; driver = Driver(item.env)
        driver.__dict__.update({k: v for k, v in vars(old).items() if k not in ("drive_to", "plan_and_drive", "route_speed_contract")})
        driver.route_speed_contract = contract(); driver.external_fine = fixture.fine
        item.driver = item.env.r6_driver = driver
        def route(*args, **kwargs):
            result = fixture.route(*args, **kwargs)
            driver.route_speed_contract = contract(fixture.routes + 1)
            return result
        driver.plan_and_drive = route
        fixture.receipt = recovery.ResetReceipt.capture(item.ctrl, "blue", item.context)
        function = recovery.bounded_failed_probe_replan
        result = function(item.ctrl, "blue", item.target, fixture.receipt,
            main=fixture.main, v2=fixture.v2, observe=fixture.observe,
            numerical=lambda _: "fault" if fixture.numeric else None,
            validate_action=fixture.full,
            current_positions=lambda state: planning_positions(validated_observed_positions(state, refresh=False)))
        return fixture, driver, result

    def test_only_original_failed_probe_fine_call_is_replaced_and_false_stays_false(self):
        fixture, driver, result = self.run_fixture("pass")
        self.assertTrue(result["passed"])
        self.assertEqual(fixture.routes, 1); self.assertEqual(fixture.precision, 1)
        self.assertEqual(fixture.fine_arguments[-2:], (.005, 20.))
        self.assertEqual([row["tol"] for row in driver.turns], [.005, .005])
        self.assertFalse(result["events"][0]["original_public_precision_returned_true"])
        self.assertTrue(result["events"][0]["precision_false_actual_pose_revalidation_passed"])
        self.assertEqual(result["evidence"]["original_probe_stays_failed"], True)
        self.assertIsNone(getattr(driver, p.TOKEN_ATTRIBUTE))

    def test_stricter_control_cannot_waive_original_full_actual_action_rejection(self):
        fixture, driver, result = self.run_fixture("reject")
        self.assertFalse(result["passed"])
        self.assertEqual(fixture.routes, 1); self.assertEqual(fixture.precision, 1)
        self.assertFalse(result["events"][0]["precision_false_actual_pose_revalidation_passed"])
        self.assertEqual(result["events"][0]["precision_false_actual_pose_revalidation_reason"],
            "pick_parking_not_robust_to_tracking_tolerance")

    def test_nonarrival_mechanics_rejection_cannot_gain_a_precision_operation(self):
        fixture, driver, result = self.run_fixture("mechanics")
        self.assertFalse(result["passed"]); self.assertEqual(fixture.precision, 0)
        self.assertEqual(driver.drives, [])



class ActualEntryBindingContracts(unittest.TestCase):
    def test_runtime_main_driver_preserves_strict_mixin_after_known_transparent_legacy_scope(self):
        import main_ub4_9_r6 as entry
        from legacy_body_axis_exit_r6 import LegacyExitDriverMixin
        self.assertIs(entry.R6KinematicDriver.__bases__[0], LegacyExitDriverMixin)
        self.assertIs(entry.R6KinematicDriver.__bases__[1], p.StrictPrecisionTurnMixin)
        self.assertTrue(issubclass(entry.R6KinematicDriver, entry.parent.R5KinematicDriver))
        # The new outer layer must pass an ordinary call to the strict layer
        # exactly once, retaining the original objects and result identity.
        instance = object.__new__(entry.R6KinematicDriver)
        instance.env = SimpleNamespace(_legacy_exit_execution=None)
        target, returned = object(), object()
        with patch.object(p.StrictPrecisionTurnMixin, "turn_to", return_value=returned) as observed:
            self.assertIs(instance.turn_to(target, tol=.005, timeout=20.), returned)
        observed.assert_called_once_with(target, tol=.005, timeout=20.)

    def test_only_failed_probe_existing_fine_calls_the_strict_helper(self):
        tree = ast.parse((ROOT / "pick_navigation_recovery_r6.py").read_text(encoding="utf-8-sig"))
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        name = child.func.id if isinstance(child.func, ast.Name) else getattr(child.func, "attr", None)
                        if name == "strict_failed_probe_precision":
                            calls.append((node.name, child))
        # Only top-level functions contain the call in this module. A nested
        # function would otherwise be counted twice and correctly fail.
        self.assertEqual(len(calls), 1)
        function_name, call = calls[0]
        self.assertEqual(function_name, "bounded_failed_probe_replan")
        self.assertEqual(ast.dump(call.args[0]), "Name(id='driver', ctx=Load())")
        self.assertEqual(ast.dump(call.args[1]), "Name(id='spot', ctx=Load())")
        keywords = {item.arg: item.value for item in call.keywords}
        self.assertEqual(set(keywords), {"goal_yaw", "higher_priority_check"})
        self.assertEqual(ast.dump(keywords["goal_yaw"]), "Name(id='goal', ctx=Load())")
        self.assertEqual(ast.dump(keywords["higher_priority_check"]), "Name(id='checked_empty', ctx=Load())")

    def test_native_and_generic_precision_sources_remain_exactly_unmodified(self):
        for name, expected in (("pick_arrival_precision_r6.py", NATIVE_ARRIVAL_SHA256),
                               ("pick_feedback_recovery_r6.py", GENERIC_FEEDBACK_SHA256)):
            content = (ROOT / name).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), expected)
            tree = ast.parse(content.decode("utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    callee = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
                    self.assertNotEqual(callee, "strict_failed_probe_precision")

    def test_native_arrival_keeps_its_original_two_cm_twenty_second_call(self):
        import pick_arrival_precision_r6 as native
        tree = ast.parse(inspect.getsource(native.NativePickArrivalPrecisionScope._refine).lstrip())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "drive_to"]
        self.assertEqual(len(calls), 1)
        keywords = {item.arg: item.value for item in calls[0].keywords}
        self.assertEqual(native.PRECISION_POLICY["position_tolerance_m"], .02)
        self.assertEqual(native.PRECISION_POLICY["timeout_s"], 20.)
        self.assertIn("tol", keywords); self.assertIn("timeout", keywords)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); output = args.output.resolve()
    if not output.is_relative_to(ROOT / "output/research/ub4_r6") or output.exists():
        raise ValueError("Use a new R6 component-evidence output")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    protected_protocol = ROOT / "output/research/ub4_r5/paired_holdout/protocol.json"
    if sha(protected_protocol) != "3937449561f62a46c6fd6e50011e3fc83b1b86713006bd6bbf05046447a4a17d":
        raise ValueError("Original R5 protocol identity changed")
    protected = json.loads(protected_protocol.read_text(encoding="utf-8-sig"))["source_sha256"]
    before = {name: sha(ROOT / name) for name in protected}
    if before != protected or len(protected) != 339:
        raise ValueError("Original339 protected sources changed")
    own_paths = (Path(__file__), ROOT / "strict_parking_precision_r6.py",
        ROOT / "main_ub4_9_r6.py", ROOT / "pick_navigation_recovery_r6.py",
        ROOT / "pick_arrival_precision_r6.py", ROOT / "pick_feedback_recovery_r6.py")
    own = {path.name: sha(path) for path in own_paths}
    import validation_ub4_r6 as validation
    snapshot_before = validation.source_snapshot()
    recovery_identity = recovery.bounded_failed_probe_replan
    import mujoco
    suite = unittest.TestSuite((unittest.defaultTestLoader.loadTestsFromTestCase(Contracts),
        unittest.defaultTestLoader.loadTestsFromTestCase(RealRecoveryLoopContracts),
        unittest.defaultTestLoader.loadTestsFromTestCase(ActualEntryBindingContracts)))
    with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model/Env")), \
            patch.object(mujoco.MjModel, "from_xml_path", side_effect=AssertionError("No model/Env")), \
            patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = {name: sha(ROOT / name) for name in protected}
    own_after = {path.name: sha(path) for path in own_paths}
    snapshot_after = validation.source_snapshot()
    report = {"role": "runtime_stricter_failed_probe_precision_entry_component_not_task_qualification",
        "passed": result.wasSuccessful() and before == after and own == own_after
            and snapshot_before == snapshot_after and recovery_identity is recovery.bounded_failed_probe_replan,
        "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "policy": p.POLICY, "source_before": own, "source_after": own_after,
        "original339_sources_unchanged": before == after,
        "current_source_snapshot_file_count": len(snapshot_before),
        "current_source_snapshot_before_and_after_equal": snapshot_before == snapshot_after,
        "real_original_recovery_function_binding_unchanged": recovery_identity is recovery.bounded_failed_probe_replan,
        "integration_scope_test": "actual installed bounded recovery and actual main driver MRO; original full/remaining/false-motion gates exercised with fake motion and complete-action results",
        "validator_installs_or_rebinds_runtime": False,
        "runtime_module_under_test": str(Path(p.__file__).resolve()),
        "native_and_generic_arrival_precision_sources_expected_unchanged": True,
        "original_deadzone_kernel_reused_not_changed": True,
        "original_complete_actual_action_gate_required": True,
        "physics_steps": 0, "MuJoCo_model_or_environment_created": False,
        "actual5mm_or5mrad_arrival_proved": False,
        "original_145_failure_reclassified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write("\n")
    print(json.dumps({"passed": report["passed"], "tests": report["tests"], "failures": report["failures"],
        "errors": report["errors"], "output_sha256": sha(output)}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()


