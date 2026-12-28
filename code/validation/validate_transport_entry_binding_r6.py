"""Actual candidate fixed-posture wrapper contracts with a fake native body.

The full inherited R6/R4/R2/UB4.7/V2 wrapper chain is exercised. No Env,
navigation, robot motion, FK or physical qualification is executed.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import main_ub4_9_r6 as entry


ROOT = Path(__file__).resolve().parent


class EntryTransportContracts(unittest.TestCase):
    def setUp(self):
        self.outer_context = {"outside_mission": True}
        self.env = SimpleNamespace(data=SimpleNamespace(time=0., qpos=np.zeros(2),
            qvel=np.zeros(2), ctrl=np.zeros(2)), chassis_distance_m=0., chassis_abs_turn_rad=0.,
            r6_task_context=self.outer_context, holding=False, _carry=None)
        self.env.stop_wheels = Mock()
        for name in ("step", "render", "block_pos"):
            setattr(self.env, name, Mock(side_effect=AssertionError("No task/vision/physics execution")))
        self.ctrl = SimpleNamespace(env=self.env, _r2_abort_reason=lambda: None)
        self.driver = SimpleNamespace()
        self.per = SimpleNamespace(fixed_zone_xy=[-.45, .55])
        self.options = SimpleNamespace(no_render=False)
        self.base_args = (self.env, self.per, self.ctrl, self.driver, self.options, "red", "green", 1)
        self.old_active = entry.main_v2._active_mission_plan
        self.previous_active = {"outside_active": True}
        entry.main_v2._active_mission_plan = self.previous_active
        self.addCleanup(setattr, entry.main_v2, "_active_mission_plan", self.old_active)
        self.calls = []

    def full_plan(self):
        return {"color": "red", "pick_spot": [.2, .1], "drop_spot": [-.3, .4],
            "drop_xy": [-.45, .49], "adaptive_drop_offset": [0., -.06],
            "transport_profile": "compact", "transport": deepcopy(entry.FIXED_TRANSPORT_POLICY["profiles"]["compact"]),
            "execution_route_check": {"passed": True, "pick_goal_yaw_rad": .2, "delivery_goal_yaw_rad": .3}}

    def invoke(self, *, positional_plan=False, plan=None, omit=False, failure=None):
        def native(*args, **kwargs):
            self.assertEqual(len(args), 8)
            forwarded = kwargs["mission_plan"]
            self.assertIs(entry.main_v2._active_mission_plan, forwarded)
            self.assertEqual(self.env.r6_task_context["mission_plan"], forwarded)
            self.assertIsNot(self.env.r6_task_context["mission_plan"], forwarded)
            self.calls.append({"forwarded": forwarded, "context": self.env.r6_task_context,
                "active": entry.main_v2._active_mission_plan, "args": args})
            if failure is not None: raise failure
            return True, {"success": True, "mission_plan": forwarded}
        with patch.object(entry.main_v2, "_frozen_run_single", side_effect=native) as native_mock:
            if positional_plan:
                result = entry.frozen_main._run_single(*self.base_args, plan)
            elif omit:
                result = entry.frozen_main._run_single(*self.base_args)
            else:
                result = entry.frozen_main._run_single(*self.base_args, mission_plan=plan)
        native_mock.assert_called_once()
        return result

    def assert_restored(self):
        self.assertIs(entry.main_v2._active_mission_plan, self.previous_active)
        self.assertIs(self.env.r6_task_context, self.outer_context)

    def assert_fixed_transport_only(self, plan):
        self.assertEqual(plan["color"], "red")
        self.assertEqual(plan["transport_profile"], "compact")
        self.assertEqual(plan["transport"], {"front_m": .20, "tool_z_m": .26,
            "payload_z_m": .26, "speed_scale": .646})
        for name in ("execution_route_check", "pick_spot", "drop_spot", "drop_xy"):
            self.assertNotIn(name, plan)

    def test_config_is_one_canonical_26cm_profile_for_both_planner_and_executor(self):
        self.assertEqual(entry.FIXED_TRANSPORT_POLICY["explicit_height_m"], .26)
        self.assertEqual(entry.frozen_main.TRANSPORT_PROFILES,
            {"compact": {"front_m": .20, "tool_z_m": .26, "payload_z_m": .26, "speed_scale": .646}})
        self.assertEqual(entry.selector.base.TRANSPORT_PROFILES, entry.frozen_main.TRANSPORT_PROFILES)
        self.assertEqual(entry.FIXED_TRANSPORT_POLICY["aliases"],
            {"compact": "compact", "balanced": "compact", "high_clearance": "compact"})
        self.assertEqual(entry.FIXED_TRANSPORT_POLICY["source_profiles"]["compact"]["tool_z_m"], .24)

    def test_ninth_positional_full_plan_reaches_actual_V2_active_binding_by_keyword(self):
        plan = self.full_plan(); before = deepcopy(plan)
        result = self.invoke(positional_plan=True, plan=plan)
        self.assertTrue(result[0]); self.assertIs(self.calls[0]["forwarded"], plan)
        self.assertIs(result[1]["mission_plan"], plan)
        self.assertEqual(plan, before); self.assert_restored()

    def test_existing_keyword_full_plan_keeps_original_object_content_and_validated_route(self):
        plan = self.full_plan(); before = deepcopy(plan)
        offsets = deepcopy(entry.frozen_main.AUTO_DROP_OFFSETS)
        self.invoke(plan=plan)
        self.assertIs(self.calls[0]["forwarded"], plan)
        self.assertEqual(self.calls[0]["forwarded"]["execution_route_check"], before["execution_route_check"])
        self.assertEqual(plan, before)
        self.assertEqual(entry.frozen_main.AUTO_DROP_OFFSETS, offsets)
        self.assert_restored()

    def test_omitted_manual_plan_gets_explicit_fixed_posture_without_route_claim(self):
        self.invoke(omit=True)
        self.assert_fixed_transport_only(self.calls[0]["forwarded"])
        self.assertFalse(self.calls[0]["forwarded"]["complete_action_validation_claimed"])
        self.assert_restored()

    def test_explicit_none_keyword_gets_same_fixed_manual_policy(self):
        self.invoke(plan=None)
        self.assert_fixed_transport_only(self.calls[0]["forwarded"])
        self.assert_restored()

    def test_explicit_none_ninth_positional_is_normalized_before_building_fallback(self):
        self.invoke(positional_plan=True, plan=None)
        self.assert_fixed_transport_only(self.calls[0]["forwarded"])
        self.assert_restored()

    def test_missing_transport_manual_metadata_is_preserved_but_input_never_mutated(self):
        plan = {"color": "red", "user_note": "manual no route", "fallback": "manual"}
        before = deepcopy(plan); self.invoke(plan=plan)
        forwarded = self.calls[0]["forwarded"]
        self.assert_fixed_transport_only(forwarded)
        self.assertEqual(forwarded["user_note"], "manual no route")
        self.assertIs(forwarded.get("complete_action_validation_claimed"), False)
        self.assertIsNot(forwarded, plan); self.assertEqual(plan, before)
        self.assert_restored()

    def test_positional_missing_transport_manual_plan_is_not_lost_by_V2_wrapper(self):
        plan = {"color": "red", "user_note": "positional manual"}
        self.invoke(positional_plan=True, plan=plan)
        self.assert_fixed_transport_only(self.calls[0]["forwarded"])
        self.assertEqual(self.calls[0]["forwarded"]["user_note"], "positional manual")
        self.assertIs(self.calls[0]["forwarded"].get("complete_action_validation_claimed"), False)
        self.assertEqual(plan, {"color": "red", "user_note": "positional manual"})
        self.assert_restored()

    def test_native_exception_identity_propagates_and_restores_context_active_and_offsets(self):
        failure = ValueError("original native error")
        offsets = deepcopy(entry.frozen_main.AUTO_DROP_OFFSETS)
        plan = self.full_plan(); before = deepcopy(plan)
        try: self.invoke(positional_plan=True, plan=plan, failure=failure)
        except ValueError as exc: self.assertIs(exc, failure)
        else: self.fail("Original exception was swallowed")
        self.assertEqual(plan, before)
        self.assertEqual(entry.frozen_main.AUTO_DROP_OFFSETS, offsets)
        self.assert_restored()

    def test_manual_fallback_exception_also_restores_original_context_and_active(self):
        with self.assertRaisesRegex(RuntimeError, "native manual failure"):
            self.invoke(omit=True, failure=RuntimeError("native manual failure"))
        self.assert_fixed_transport_only(self.calls[0]["forwarded"])
        self.assert_restored()

    def test_duplicate_positional_and_keyword_plan_keeps_TypeError_before_native_or_context_change(self):
        plan = self.full_plan()
        with patch.object(entry.main_v2, "_frozen_run_single") as native:
            with self.assertRaises(TypeError):
                entry.frozen_main._run_single(*self.base_args, plan, mission_plan=plan)
        native.assert_not_called(); self.assert_restored()

    def test_explicit_stale_24cm_full_plan_is_refused_without_native_entry_or_rewriting(self):
        plan = self.full_plan()
        plan["transport"].update(tool_z_m=.24, payload_z_m=.24)
        before = deepcopy(plan)
        # This lookup is the original failure REPORT evaluation, never a
        # target localization, planner input or physical action.
        self.env.block_pos = Mock(return_value=np.array([.4, .1, .03]))
        with patch.object(entry.main_v2, "_frozen_run_single") as native:
            result = entry.frozen_main._run_single(*self.base_args, plan)
        self.assertFalse(result[0]); native.assert_not_called()
        self.assertIn("explicit_mission_transport_does_not_match_fixed_candidate_profile", result[1]["failure_reason"])
        self.assertTrue(self.env.r6_navigation_blocked)
        self.assertEqual(plan, before)
        self.assertFalse(self.env.holding); self.assertIsNone(self.env._carry)
        self.assert_restored()

    def test_missing_or_none_transport_cannot_enrich_a_previous_full_action(self):
        for keep_none in (False, True):
            with self.subTest(explicit_none=keep_none):
                self.env.r6_navigation_blocked = False
                self.env.r6_manipulation_abort_request = None
                plan = self.full_plan()
                if keep_none: plan["transport"] = None
                else: plan.pop("transport")
                before = deepcopy(plan)
                self.env.block_pos = Mock(return_value=np.array([.4, .1, .03]))
                with patch.object(entry.main_v2, "_frozen_run_single") as native:
                    result = entry.frozen_main._run_single(*self.base_args, mission_plan=plan)
                self.assertFalse(result[0]); native.assert_not_called()
                self.assertIn("explicit_mission_transport_does_not_match_fixed_candidate_profile", result[1]["failure_reason"])
                self.assertEqual(plan, before)
                self.assertEqual(result[1]["mission_plan"], before)
                self.assertNotIn("fixed_transport_only_fallback", result[1]["mission_plan"])
                self.assert_restored()

    def test_single_authorizing_field_without_transport_is_not_a_manual_fallback(self):
        for key, value in (("execution_route_check", {"passed": True}),
                           ("pick_spot", [.2, .1]), ("drop_spot", [-.3, .4])):
            with self.subTest(field=key):
                self.env.r6_navigation_blocked = False
                self.env.r6_manipulation_abort_request = None
                plan = {"color": "red", key: deepcopy(value), "user_note": "incomplete old action"}
                before = deepcopy(plan)
                self.env.block_pos = Mock(return_value=np.array([.4, .1, .03]))
                with patch.object(entry.main_v2, "_frozen_run_single") as native:
                    result = entry.frozen_main._run_single(*self.base_args, mission_plan=plan)
                self.assertFalse(result[0]); native.assert_not_called()
                self.assertIn("explicit_mission_transport_does_not_match_fixed_candidate_profile", result[1]["failure_reason"])
                self.assertEqual(plan, before)
                self.assertNotIn("transport", result[1]["mission_plan"])
                self.assert_restored()

    def test_missing_transport_old_action_keeps_preexisting_numerical_abort_priority(self):
        plan = self.full_plan(); plan.pop("transport")
        before = deepcopy(plan)
        self.env.r2_numerical_abort_request = {"reason": "existing_numeric", "source": "fixture"}
        self.env.block_pos = Mock(return_value=np.array([.4, .1, .03]))
        with patch.object(entry.main_v2, "_frozen_run_single") as native:
            result = entry.frozen_main._run_single(*self.base_args, mission_plan=plan)
        self.assertFalse(result[0]); native.assert_not_called()
        self.assertEqual(result[1]["failure_code"], "execution.numerical_abort")
        self.assertNotIn("explicit_mission_transport_does_not_match_fixed_candidate_profile", result[1]["failure_reason"])
        self.assertEqual(plan, before)
        self.assertIsNone(getattr(self.env, "r6_manipulation_abort_request", None))
        self.assert_restored()

    def test_legacy_alias_name_with_matching_four_parameters_keeps_its_original_identity(self):
        plan = self.full_plan(); plan["transport_profile"] = "balanced"
        self.invoke(plan=plan)
        self.assertIs(self.calls[0]["forwarded"], plan)
        self.assertEqual(plan["transport_profile"], "balanced")
        self.assert_restored()

    def test_invalid_transport_type_nonfinite_and_extra_field_never_enter_native(self):
        mutations = (lambda p: p["transport"].update(tool_z_m=True),
            lambda p: p["transport"].update(tool_z_m=float("nan")),
            lambda p: p["transport"].update(extra_key="unreviewed"))
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.env.r6_navigation_blocked = False
                self.env.r6_manipulation_abort_request = None
                self.env.block_pos = Mock(return_value=np.array([.4, .1, .03]))
                plan = self.full_plan(); mutate(plan)
                with patch.object(entry.main_v2, "_frozen_run_single") as native:
                    result = entry.frozen_main._run_single(*self.base_args, mission_plan=plan)
                self.assertFalse(result[0]); native.assert_not_called(); self.assert_restored()

    def test_preexisting_numerical_abort_retains_original_boundary_category_over_stale_configuration(self):
        plan = self.full_plan(); plan["transport"]["tool_z_m"] = .24
        self.env.r2_numerical_abort_request = {"reason": "original_numeric_event", "source": "fixture"}
        self.env.block_pos = Mock(return_value=np.array([.4, .1, .03]))
        with patch.object(entry.main_v2, "_frozen_run_single") as native:
            result = entry.frozen_main._run_single(*self.base_args, mission_plan=plan)
        self.assertFalse(result[0]); native.assert_not_called()
        self.assertEqual(result[1]["failure_code"], "execution.numerical_abort")
        self.assertIn("r2_terminal_execution", result[1])
        self.assertNotIn("explicit_mission_transport_does_not_match_fixed_candidate_profile", result[1]["failure_reason"])
        self.assertIsNone(getattr(self.env, "r6_manipulation_abort_request", None))
        self.assert_restored()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); output = (ROOT / args.output).resolve()
    if ROOT not in output.parents or output.exists(): raise ValueError("Use a fresh candidate proof")
    names = (Path(__file__).name, "main_ub4_9_r6.py", "transport_policy_r6.py", "main_v2.py",
        "main.py", "main_ub4_7.py", "recovery_ub4_9_r4.py", "execution_boundary_ub4_r2.py")
    hashes = lambda: {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    before = hashes()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EntryTransportContracts))
    after = hashes()
    proof = {"role": "candidate_fixed_transport_actual_inherited_entry_argument_binding_pure_contracts",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "errors": len(result.errors), "failures": len(result.failures), "source_before": before,
        "source_after": after, "source_unchanged": before == after,
        "actual_inherited_wrapper_chain_and_V2_active_plan_exercised": True,
        "bottom_native_mission_body_stubbed": True, "configured_candidate_tool_z_m": .26,
        "height_physically_qualified_by_this_test": False, "Env_instances": 0,
        "physics_steps": 0, "routes_executed": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.write("\n")
    print(json.dumps({"passed": proof["passed"], "tests": result.testsRun, "source_sha256": after}))
    return 0 if proof["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
