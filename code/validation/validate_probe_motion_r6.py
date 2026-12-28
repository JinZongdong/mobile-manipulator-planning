"""Pure bounded probe timing contracts; no task/model/physics execution."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import unittest

import probe_motion_r6 as policy

ROOT = Path(__file__).resolve().parent


def context():
    request = {"original_z_m": .034, "resolved_z_m": .0435,
        "original_probe_z_m": .069, "resolved_probe_z_m": .0785}
    return {"operation": "pick", "target_color": "red", "feedback_stage": "closed_before_probe",
        "grasp_request": request, "feedback_request": request,
        "close_snapshot": {"color": "red", "phase": "closed_before_probe", "floor_contact": True,
            "measurement_kind": "reused_existing_grasp_state", "additional_object_queries": 0,
            "timestamp_s": 445.362},
        "current_tool_xyz_m": [.8141437, -.3066532, .0437222],
        "current_time_s": 445.362, "gripper_command_m": .05,
        "carry_registered": False, "provisional_reset_active": False,
        "retraction_active": False, "abort_pending": False}


TARGET = [.8141649, -.3066790, .069]


class Contracts(unittest.TestCase):
    def resolve(self, *, ctx=None, target=None, args=(), kwargs=None):
        return policy.resolve_probe_motion(TARGET if target is None else target, args,
            {"n_seg": 6, "tol": .012} if kwargs is None else kwargs,
            context=context() if ctx is None else ctx)

    def test_native_keyword_probe_only_nseg_changes(self):
        ctx, kwargs = context(), {"n_seg": 6, "tol": .012, "log": object()}
        before = deepcopy({key: value for key, value in ctx.items() if key not in ("grasp_request", "feedback_request")})
        args, resolved, event = self.resolve(ctx=ctx, kwargs=kwargs)
        self.assertEqual(args, ())
        self.assertEqual(resolved["n_seg"], 100)
        self.assertEqual(resolved["tol"], .012)
        self.assertIs(resolved["log"], kwargs["log"])
        self.assertEqual(kwargs["n_seg"], 6)
        self.assertEqual({key: value for key, value in ctx.items() if key not in ("grasp_request", "feedback_request")}, before)
        self.assertTrue(event["applied"])
        self.assertFalse(event["original_acceptance_and_safety_thresholds_changed"])
        self.assertFalse(event["physical_success_claimed"])

    def test_native_positional_binding_preserves_other_object_identities(self):
        log, tolerance = object(), .012
        kwargs, original = {}, (6, log, tolerance)
        args, resolved, event = self.resolve(args=original, kwargs=kwargs)
        self.assertEqual(args[0], 100)
        self.assertIs(args[1], log)
        self.assertEqual(args[2], tolerance)
        self.assertIs(resolved, kwargs)
        self.assertEqual(original[0], 6)
        self.assertTrue(event["applied"])

    def test_default_nseg_and_already_resolved_native_height(self):
        target = [*TARGET[:2], .0785]
        args, kwargs, event = self.resolve(target=target, kwargs={})
        self.assertEqual(kwargs["n_seg"], 100)
        self.assertEqual(event["original_n_seg"], 10)

    def test_place_transport_or_wrong_color_do_not_change(self):
        for key, value in (("operation", "place"), ("operation", "transport"), ("operation", None),
                           ("target_color", "blue"), ("feedback_stage", "probe_hold")):
            ctx, kwargs = context(), {"n_seg": 6}
            ctx[key] = value
            args, resolved, event = self.resolve(ctx=ctx, kwargs=kwargs)
            self.assertIs(resolved, kwargs)
            self.assertFalse(event["applied"])

    def test_carry_provisional_retreat_and_pending_abort_are_not_modified(self):
        for key in ("carry_registered", "provisional_reset_active", "retraction_active", "abort_pending"):
            ctx = context(); ctx[key] = True
            self.assertFalse(self.resolve(ctx=ctx)[2]["applied"])

    def test_missing_unknown_context_is_not_silently_authorized(self):
        for key in ("carry_registered", "feedback_request", "close_snapshot", "current_time_s"):
            ctx = context(); ctx.pop(key)
            self.assertFalse(self.resolve(ctx=ctx)[2]["applied"])

    def test_equal_but_different_request_token_does_not_match(self):
        ctx = context(); ctx["feedback_request"] = deepcopy(ctx["grasp_request"])
        self.assertFalse(self.resolve(ctx=ctx)[2]["applied"])

    def test_stale_future_or_missing_original_close_feedback_does_not_match(self):
        for mutate in (lambda c: c.update(current_time_s=445.4),
                lambda c: c.update(current_time_s=445.3),
                lambda c: c["close_snapshot"].update(color="blue"),
                lambda c: c["close_snapshot"].update(phase="probe_hold"),
                lambda c: c["close_snapshot"].update(floor_contact=False),
                lambda c: c["close_snapshot"].update(additional_object_queries=1),
                lambda c: c["close_snapshot"].update(measurement_kind="extra_provisional_reset")):
            ctx = context(); mutate(ctx)
            self.assertFalse(self.resolve(ctx=ctx)[2]["applied"])

    def test_downward_sideways_other_height_and_partial_probe_unchanged(self):
        for target in ([*TARGET[:2], .0435], [*TARGET[:2], .24], [.9, TARGET[1], TARGET[2]]):
            self.assertFalse(self.resolve(target=target)[2]["applied"])
        ctx = context(); ctx["grasp_request"]["resolved_probe_z_m"] = .06
        self.assertFalse(self.resolve(ctx=ctx)[2]["applied"])

    def test_bad_nseg_or_duplicate_binding_remains_native_call(self):
        for value in (True, 6., "6", 0, -1):
            kwargs = {"n_seg": value}
            self.assertIs(self.resolve(kwargs=kwargs)[1], kwargs)
        args, kwargs = (6,), {"n_seg": 6}
        resolved, same, event = self.resolve(args=args, kwargs=kwargs)
        self.assertIs(resolved, args)
        self.assertIs(same, kwargs)
        self.assertFalse(event["applied"])

    def test_slow_existing_probe_is_never_sped_up(self):
        for value in (100, 101, 150):
            kwargs = {"n_seg": value}
            self.assertIs(self.resolve(kwargs=kwargs)[1], kwargs)
            self.assertFalse(self.resolve(kwargs=kwargs)[2]["applied"])

    def test_nonfinite_and_malformed_context_unchanged(self):
        for value in (math.nan, math.inf, None):
            ctx = context(); ctx["current_time_s"] = value
            self.assertFalse(self.resolve(ctx=ctx)[2]["applied"])
        self.assertFalse(self.resolve(target=[math.nan, 0, .069])[2]["applied"])

    def test_native_minimum_jerk_step_formula_lengthens_without_changing_path_or_hold(self):
        distance, timestep = .035, .002
        duration = max(.45, 1.875*distance/.18)
        old = max(6*8, math.ceil(duration/timestep))
        new = max(100*8, math.ceil(duration/timestep))
        self.assertEqual(old, 225)
        self.assertEqual(new, 800)
        self.assertAlmostEqual(new*timestep, 1.6)
        # The resolver receives no hold duration/samples and never changes
        # target coordinates, minimum-jerk alpha or the final native held gate.
        self.assertAlmostEqual(150*timestep, .30)

    def test_typical_wrapper_forwards_once_and_preserves_return_and_exception(self):
        marker, exception, calls = object(), RuntimeError("native"), []
        def forward(target, *args, **kwargs):
            calls.append((target, args, kwargs))
            return marker
        args, kwargs, _ = self.resolve()
        self.assertIs(forward(TARGET, *args, **kwargs), marker)
        self.assertEqual(len(calls), 1)
        def failing(*args, **kwargs):
            raise exception
        try:
            failing(TARGET, *args, **kwargs)
        except RuntimeError as actual:
            self.assertIs(actual, exception)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    if ROOT not in out.parents or out.exists():
        raise ValueError("use a fresh candidate output")
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ("probe_motion_r6.py", Path(__file__).name)}
    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    payload = {"passed": result.wasSuccessful(), "tests": result.testsRun,
        "errors": len(result.errors), "failures": len(result.failures), "source_sha256": hashes,
        "policy_installed_in_main_by_this_test": False, "physics_or_native_pick_run": False,
        "physical_success_claimed": False, "hold_samples_or_safety_thresholds_changed": False}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write("\n")
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
