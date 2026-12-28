"""Actual R6 entry binding checks; native motion is stubbed, no physics."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import main_ub4_9_r6 as entry
from validate_probe_motion_r6 import context as fixture_context, TARGET

ROOT = Path(__file__).resolve().parent


def controller():
    fixture = fixture_context()
    env = SimpleNamespace(_carry=None, holding=False,
        data=SimpleNamespace(time=fixture["current_time_s"], ctrl=np.array([.05])),
        ctrl_grip=0, tool_pos=lambda: np.array(fixture["current_tool_xyz_m"]),
        r6_precarry_close_snapshot=fixture["close_snapshot"],
        _r6_precarry_request_token=fixture["grasp_request"])
    ctrl = object.__new__(entry.R6Controller)
    ctrl.env = env
    ctrl._r6_target_color, ctrl._r6_operation = "red", "pick"
    ctrl._r6_feedback_stage = "closed_before_probe"
    ctrl._r6_grasp_request = fixture["grasp_request"]
    return ctrl


class Binding(unittest.TestCase):
    def test_actual_entry_passes_changed_timing_to_guard_chain_once(self):
        ctrl, result, log = controller(), object(), object()
        target = list(TARGET)
        original = deepcopy(target)
        with patch.object(entry, "numerical_abort_reason", return_value=None), patch.object(
                entry.GravityCompensatedArmMixin, "move_tool", return_value=result) as native:
            actual = ctrl.move_tool(target, n_seg=6, tol=.012, log=log)
        self.assertIs(actual, result)
        native.assert_called_once_with(target, n_seg=100, tol=.012, log=log)
        self.assertIs(native.call_args.args[0], target)
        self.assertEqual(target, original)
        event = ctrl._r6_probe_motion_events[0]
        self.assertEqual(event["target_color"], "red")
        self.assertFalse(event["original_acceptance_and_safety_thresholds_changed"])
        self.assertTrue(event["original_native_post_motion_probe_owns_hold_and_verdict"])

    def test_copied_native_request_does_not_authorize_slowdown(self):
        ctrl = controller()
        ctrl.env._r6_precarry_request_token = deepcopy(ctrl._r6_grasp_request)
        with patch.object(entry, "numerical_abort_reason", return_value=None), patch.object(
                entry.GravityCompensatedArmMixin, "move_tool", return_value=False) as native:
            self.assertIs(ctrl.move_tool(TARGET, n_seg=6), False)
        native.assert_called_once_with(TARGET, n_seg=6)
        self.assertFalse(hasattr(ctrl, "_r6_probe_motion_events"))

    def test_existing_higher_priority_event_retains_original_motion_binding(self):
        ctrl = controller()
        ctrl.env.r6_replan_request = {"reason": "original_pending_event"}
        with patch.object(entry, "numerical_abort_reason", return_value=None), patch.object(
                entry.GravityCompensatedArmMixin, "move_tool", return_value=False) as native:
            self.assertIs(ctrl.move_tool(TARGET, n_seg=6), False)
        native.assert_called_once_with(TARGET, n_seg=6)

    def test_partial_lift_and_hold_phase_use_original_binding(self):
        for phase, target in (("closed_before_probe", [*TARGET[:2], .060]),
                              ("probe_hold", TARGET)):
            with self.subTest(phase=phase):
                ctrl = controller()
                ctrl._r6_feedback_stage = phase
                with patch.object(entry, "numerical_abort_reason", return_value=None), patch.object(
                        entry.GravityCompensatedArmMixin, "move_tool", return_value=True) as native:
                    self.assertIs(ctrl.move_tool(target, n_seg=6), True)
                native.assert_called_once_with(target, n_seg=6)

    def test_positional_binding_and_original_exception_survive(self):
        ctrl, log, original = controller(), object(), LookupError("native failure")
        with patch.object(entry, "numerical_abort_reason", return_value=None), patch.object(
                entry.GravityCompensatedArmMixin, "move_tool", side_effect=original) as native:
            with self.assertRaises(LookupError) as caught:
                ctrl.move_tool(TARGET, 6, log, .012)
        self.assertIs(caught.exception, original)
        native.assert_called_once_with(TARGET, 100, log, .012)
        self.assertEqual((ctrl._r6_target_color, ctrl._r6_operation), ("red", "pick"))

    def test_registered_transport_receives_color_and_restores_outer_context(self):
        ctrl, original = controller(), LookupError("transport native failure")
        ctrl.env._carry, ctrl.env.holding = ("yellow",), True
        ctrl._r6_target_color = ctrl._r6_operation = None
        def native(target, *args, **kwargs):
            self.assertEqual((ctrl._r6_target_color, ctrl._r6_operation),
                             ("yellow", "registered_payload_motion"))
            self.assertEqual(kwargs, {"n_seg": 6})
            raise original
        with patch.object(entry.GravityCompensatedArmMixin, "move_tool", side_effect=native):
            with self.assertRaises(LookupError) as caught:
                ctrl.move_tool(TARGET, n_seg=6)
        self.assertIs(caught.exception, original)
        self.assertEqual((ctrl._r6_target_color, ctrl._r6_operation), (None, None))
        self.assertFalse(hasattr(ctrl, "_r6_probe_motion_events"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    output = (ROOT / options.output).resolve()
    if ROOT not in output.parents or output.exists():
        raise ValueError("Use a fresh output inside the candidate workspace")
    files = ("main_ub4_9_r6.py", "probe_motion_r6.py", "validate_probe_entry_binding_r6.py")
    source = lambda: {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    before = source()
    tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Binding))
    after = source()
    report = {"passed": tests.wasSuccessful() and before == after, "tests": tests.testsRun,
        "failures": len(tests.failures), "errors": len(tests.errors),
        "source_before": before, "source_after": after, "source_unchanged": before == after,
        "physics_steps": 0, "robot_created": False, "native_motion_stubbed": True,
        "task_qualification_claimed": False,
        "role": "actual_R6_probe_and_registered_transport_entry_pure_binding"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
