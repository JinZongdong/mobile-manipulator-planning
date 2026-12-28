"""Opt-in, candidate-only timing resolution for one native unregistered probe.

Pure parameter resolver: it does not perform a motion, query state, validate a
grasp or change any safety criterion. The native 35mm target and following
150-sample hold remain owned by the unchanged caller. Success is unproven.
"""
from __future__ import annotations

import math

POLICY_VERSION = "precisely_bound_unregistered_pick_probe_nseg100_v1"
MINIMUM_PROBE_N_SEG = 100
ORIGINAL_DEFAULT_N_SEG = 10
ORIGINAL_PROBE_LIFT_M = .035
CLOSE_FEEDBACK_MAX_AGE_S = .020
HORIZONTAL_SCOPE_TOLERANCE_M = .0015


def _number(value):
    if isinstance(value, bool):
        raise ValueError("boolean is not a motion coordinate")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite probe context")
    return result


def _point(value):
    if len(value) != 3:
        raise ValueError("three coordinates required")
    return tuple(_number(item) for item in value)


def _scope_matches(target, context):
    if not isinstance(context, dict):
        return False
    color = context.get("target_color")
    request = context.get("grasp_request")
    close = context.get("close_snapshot")
    if (context.get("operation") != "pick" or color not in ("red", "blue", "yellow")
            or context.get("feedback_stage") != "closed_before_probe"
            or not isinstance(request, dict) or context.get("feedback_request") is not request
            or not isinstance(close, dict) or close.get("color") != color
            or close.get("phase") != "closed_before_probe"
            or close.get("floor_contact") is not True
            or close.get("measurement_kind") != "reused_existing_grasp_state"
            or close.get("additional_object_queries") != 0):
        return False
    for name in ("carry_registered", "provisional_reset_active", "retraction_active", "abort_pending"):
        if context.get(name) is not False:
            return False
    try:
        point, current = _point(target), _point(context["current_tool_xyz_m"])
        original_z = _number(request["original_z_m"])
        resolved_z = _number(request["resolved_z_m"])
        original_probe = _number(request["original_probe_z_m"])
        resolved_probe = _number(request["resolved_probe_z_m"])
        age = _number(context["current_time_s"]) - _number(close["timestamp_s"])
        gripper = _number(context["gripper_command_m"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    # This tolerance checks arithmetic metadata, never a clearance or grasp
    # acceptance gate. Partial/min(lift_z, ...) probes use the native path.
    if (abs(original_probe-original_z-ORIGINAL_PROBE_LIFT_M) > 1e-12
            or abs(resolved_probe-resolved_z-ORIGINAL_PROBE_LIFT_M) > 1e-12
            or point[2] not in (original_probe, resolved_probe)
            or resolved_probe <= current[2]
            or math.hypot(point[0]-current[0], point[1]-current[1]) > HORIZONTAL_SCOPE_TOLERANCE_M
            or not 0. <= age <= CLOSE_FEEDBACK_MAX_AGE_S or gripper <= 0.):
        return False
    return True


def resolve_probe_motion(target, positional_args, keyword_args, *, context):
    """Return (args, kwargs, decision), changing only a matched native n_seg.

    Arguments are those AFTER target in move_tool(target, *args, **kwargs).
    ``feedback_request`` must be the actual cached native pick token, identical
    to ``grasp_request``; serializing/copying a token cannot authorize a match.
    Context is read-only and must be built from already available native state.
    Missing/ambiguous scopes and invalid/duplicate Python argument bindings
    retain the ORIGINAL call, so this helper cannot repair/waive its exception.
    """
    decision = {"policy": POLICY_VERSION, "applied": False,
        "reason": "outside_precisely_bound_native_probe", "changes_only_n_seg": True,
        "original_target_and_path_unchanged": True, "original_gripper_command_unchanged": True,
        "post_motion_native_hold_unchanged_by_resolver": True,
        "original_acceptance_and_safety_thresholds_changed": False,
        "payload_registration_changed": False, "physical_success_claimed": False}
    if not isinstance(positional_args, tuple) or not isinstance(keyword_args, dict):
        return positional_args, keyword_args, decision
    if not _scope_matches(target, context):
        return positional_args, keyword_args, decision
    if positional_args and "n_seg" in keyword_args:
        decision["reason"] = "duplicate_n_seg_binding_preserved"
        return positional_args, keyword_args, decision
    value = positional_args[0] if positional_args else keyword_args.get("n_seg", ORIGINAL_DEFAULT_N_SEG)
    if type(value) is not int or value <= 0:
        decision["reason"] = "non_native_n_seg_binding_preserved"
        return positional_args, keyword_args, decision
    if value >= MINIMUM_PROBE_N_SEG:
        decision.update(reason="existing_probe_n_seg_already_at_least100", original_n_seg=value,
            effective_n_seg=value)
        return positional_args, keyword_args, decision
    if positional_args:
        resolved_args, resolved_kwargs = (MINIMUM_PROBE_N_SEG, *positional_args[1:]), keyword_args
    else:
        resolved_args, resolved_kwargs = positional_args, {**keyword_args, "n_seg": MINIMUM_PROBE_N_SEG}
    decision.update(applied=True, reason="slower_original_unregistered_pick_probe",
        original_n_seg=value, effective_n_seg=MINIMUM_PROBE_N_SEG,
        qualification="unverified_candidate_timing_change_requires_physical_regression")
    return resolved_args, resolved_kwargs, decision
