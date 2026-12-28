"""Pure fixed-height policy and inherited wrapper data-flow checks.

No height is selected or physically qualified. No Env, FK, robot step or
navigation is run; the native mission body is an explicit mock boundary.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import transport_policy_r6 as policy
import main_ub4_9_r6 as entry


ROOT = Path(__file__).resolve().parent


class PolicyContracts(unittest.TestCase):
    def setUp(self):
        self.profiles = deepcopy(entry.FIXED_TRANSPORT_POLICY["source_profiles"])

    def build(self, height=.27123):
        # Arbitrary noncandidate value: this is a configuration contract, not
        # a claim that .27123 m is selected, reachable or experimentally safe.
        return policy.build_fixed_transport_policy(self.profiles, tool_z_m=height)

    def test_height_is_required_and_there_is_no_selected_default(self):
        with self.assertRaises(TypeError): policy.build_fixed_transport_policy(self.profiles)
        for value in (None, True, "0.28", 0., -.1, math.nan, math.inf):
            with self.assertRaises(ValueError, msg=value): self.build(value)

    def test_actual_historical_profiles_are_exact_aliases_of_first_compact(self):
        result = self.build()
        self.assertEqual(list(result["profiles"]), ["compact"])
        self.assertEqual(result["aliases"], {name: "compact" for name in policy.PROFILE_NAMES})
        self.assertFalse(result["height_qualified_by_this_module"])
        self.assertFalse(result["policy_installed_by_this_module"])

    def test_configuration_changes_only_both_height_fields_preserving_reach_and_speed(self):
        before = deepcopy(self.profiles); result = self.build()
        self.assertEqual(result["profiles"]["compact"], {"front_m": .20, "tool_z_m": .27123,
            "payload_z_m": .27123, "speed_scale": .646})
        self.assertEqual(self.profiles, before)
        self.assertFalse(result["safety_thresholds_changed"])
        self.assertFalse(result["logical_work_budgets_changed"])

    def test_alias_difference_of_one_float_step_is_rejected(self):
        self.profiles["balanced"]["tool_z_m"] = math.nextafter(.24, math.inf)
        with self.assertRaisesRegex(ValueError, "not exact aliases"): self.build()

    def test_type_difference_extra_fields_missing_names_and_changed_speed_are_rejected(self):
        baseline = deepcopy(self.profiles)
        for mutate in (lambda p: p.pop("high_clearance"),
                lambda p: p["compact"].update(extra_cost=1.),
                lambda p: [row.update(speed_scale=.7) for row in p.values()],
                lambda p: p["balanced"].update(front_m=True)):
            self.profiles = deepcopy(baseline); mutate(self.profiles)
            with self.assertRaises(ValueError): self.build()

    def test_result_and_fallback_data_do_not_alias_original_or_each_other(self):
        result = self.build(); mission = policy.transport_only_mission(result, target_color="red")
        mission["transport"]["tool_z_m"] = 9.
        result["profiles"]["compact"]["front_m"] = 9.
        self.assertEqual(self.profiles["compact"]["tool_z_m"], .24)
        self.assertEqual(result["source_profiles"], self.profiles)
        self.assertEqual(mission["transport"]["front_m"], .20)

    def test_transport_only_fallback_never_fabricates_complete_route_or_parking_authorization(self):
        result = policy.transport_only_mission(self.build(), target_color="yellow")
        self.assertEqual(result["color"], "yellow")
        self.assertEqual(result["transport_profile"], "compact")
        self.assertFalse(result["complete_action_validation_claimed"])
        for field in ("execution_route_check", "pick_spot", "drop_spot", "drop_xy", "adaptive_drop_offset"):
            self.assertNotIn(field, result)

    def test_tampered_policy_cannot_make_manual_fallback_silently_use_other_height(self):
        result = self.build(); result["profiles"]["compact"]["tool_z_m"] = .24
        with self.assertRaises(ValueError): policy.transport_only_mission(result, target_color="red")
        with self.assertRaises(ValueError): policy.transport_only_mission(self.build(), target_color="other")

    def test_real_inherited_wrapper_chain_accepts_keyword_transport_only_and_restores_active_binding(self):
        plan = policy.transport_only_mission(self.build(entry.FIXED_TRANSPORT_POLICY["explicit_height_m"]), target_color="red")
        env = SimpleNamespace(data=SimpleNamespace(time=0., qpos=np.zeros(2), qvel=np.zeros(2), ctrl=np.zeros(2)),
            chassis_distance_m=0., chassis_abs_turn_rad=0., r6_task_context=None,
            holding=False, _carry=None)
        env.stop_wheels = Mock()
        ctrl = SimpleNamespace()
        driver = SimpleNamespace()
        per, args = SimpleNamespace(fixed_zone_xy=[-.45, .55]), SimpleNamespace(no_render=False)
        seen = []
        def native(*positional, **kwargs):
            self.assertEqual(kwargs["mission_plan"], plan)
            self.assertIs(entry.main_v2._active_mission_plan, plan)
            self.assertEqual(env.r6_task_context["mission_plan"], plan)
            self.assertNotIn("execution_route_check", entry.main_v2._active_mission_plan)
            seen.append(kwargs["mission_plan"])
            return True, {"success": True}
        previous = entry.main_v2._active_mission_plan
        offsets = deepcopy(entry.frozen_main.AUTO_DROP_OFFSETS)
        with patch.object(entry.main_v2, "_frozen_run_single", side_effect=native):
            result = entry.frozen_main._run_single(env, per, ctrl, driver, args,
                "red", "green", 1, mission_plan=plan)
        self.assertTrue(result[0]); self.assertEqual(len(seen), 1)
        self.assertIs(entry.main_v2._active_mission_plan, previous)
        self.assertIsNone(env.r6_task_context)
        self.assertEqual(entry.frozen_main.AUTO_DROP_OFFSETS, offsets)

    def test_unchanged_V2_positional_limitation_is_explicit_not_assumed_fixed(self):
        plan = policy.transport_only_mission(self.build(), target_color="red")
        observed = []
        previous = entry.main_v2._active_mission_plan
        def native(*args, **kwargs):
            observed.append(entry.main_v2._active_mission_plan)
            self.assertIs(args[8], plan)
            return True, {}
        with patch.object(entry.main_v2, "_frozen_run_single", side_effect=native):
            entry.main_v2._run_single_v2(None, None, None, None, None, "red", None, 1, plan)
        self.assertEqual(observed, [None])
        self.assertIs(entry.main_v2._active_mission_plan, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if ROOT not in output.parents or output.exists(): raise ValueError("Use a fresh candidate output")
    names = (Path(__file__).name, "transport_policy_r6.py", "main.py", "main_v2.py", "main_ub4_7.py",
        "main_ub4_9_r6.py", "recovery_ub4_9_r4.py", "execution_boundary_ub4_r2.py", "task_search_ub4_9_r2.py")
    hashes = lambda: {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    before = hashes()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PolicyContracts))
    after = hashes()
    payload = {"role": "uninstalled_fixed_transport_configuration_and_wrapper_contracts",
        "passed": result.wasSuccessful() and before == after, "tests": result.testsRun,
        "errors": len(result.errors), "failures": len(result.failures), "source_before": before,
        "source_after": after, "source_unchanged": before == after,
        "height_selected_or_qualified": False, "policy_installed": False,
        "native_mission_body_stubbed": True, "actual_inherited_wrapper_chain_exercised": True,
        "environment_instances": 0, "physics_steps": 0, "routes_executed": 0,
        "scope": "candidate-only pure configuration; chosen height requires later physical validation"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.write("\n")
    print(json.dumps({"passed": payload["passed"], "tests": result.testsRun, "source_sha256": after}))
    return 0 if payload["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
