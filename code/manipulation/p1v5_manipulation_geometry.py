"""Isolated P1-v5 pairwise motion bound. Frozen R6 geometry source is not edited.

This module replaces only ManipulatorGeometry.check_path in the current
process after install_p1v5_interval_bound() is called. Arrival, M and B2 are
identical to the current formulas. The 4 mm escape quantum always uses B2.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

import manipulation_geometry_r6 as frozen_geom
from manipulation_geometry_r6 import (
    ManipulatorGeometry, _EPS, _PathCollision, _pair_key, _vector,
)


P1V5_BOUND_POLICY = {
    "version": "p1v5_pairwise_motion_bound_v1",
    "parent_certificate": "manipulation_geometry_r6.ManipulatorGeometry.check_path",
    "arrival_unchanged": True,
    "escape_quantum_uses_B2_only": True,
    "max_escape_motion_m": 0.004,
    "half_min_slack_certificate_unchanged": True,
    "does_not_replace_2min_slack_with_sum": True,
    "role": "isolated_p1v5_candidate_not_promoted",
}

WORLD_OR_CHASSIS_FIXED_OBSTACLES = frozenset({
    "floor", "obs1", "obs2", "obs3", "chassis_g", "pedestal_g",
})
OBSERVED_CUBE_CATEGORIES = frozenset({
    "observed_non_target", "explicit_target_pad_contact", "payload_non_target",
})

_FROZEN_CHECK_PATH = ManipulatorGeometry.check_path
_INSTALLED = False

SHADOW = {
    "certified_calls": 0,
    "r6_also_passed": 0,
    "mismatch_count": 0,
    "mismatches": [],
    "stopped": False,
}


class P1v5ShadowCheckFailed(RuntimeError):
    """Raised when p1v5 certifies a path that frozen R6 check_path does not pass."""


def payload_is_tool_frame_rigid(held_payload):
    payload = held_payload or {}
    return ("offset_tool_m" in payload and "rotation_tool" in payload
            and "offset_world_m" not in payload
            and "rotation_world" not in payload)


def existing_rigid_same_site_body(left, right):
    """Exact predicate already used by frozen check_path."""
    return (left["category"] == right["category"] == "payload_palm_wrist" and
            left["predicted_motion_bound_kind"] == right["predicted_motion_bound_kind"]
            == "fixed_tool_pose_same_site_body" and
            left["rigid_site_body_id"] is not None and
            left["rigid_site_body_id"] == right["rigid_site_body_id"])


def pair_multiplier(item, held_payload):
    """Return 0, 1, or 2: pair_bound = multiplier * M.

    0: existing rigid same-site-body (caller should also use the two-end predicate).
    1: world/chassis-fixed obstacle, or turret_g against a hand/arm geom
       or a tool-frame-rigid payload.
    2: otherwise, including non-rigid payload_palm_wrist and world-frame
       payload vs turret_g.
    """
    obstacle = item["pair"]["obstacle"]
    moving = item["pair"]["moving_geom"]
    if obstacle in WORLD_OR_CHASSIS_FIXED_OBSTACLES:
        return 1
    if item.get("category") in OBSERVED_CUBE_CATEGORIES or (
            isinstance(obstacle, str) and obstacle.startswith("block_")):
        return 1
    if obstacle == "turret_g":
        if isinstance(moving, str) and moving.startswith("payload_"):
            return 1 if payload_is_tool_frame_rigid(held_payload) else 2
        return 1
    return 2


def arrival_and_bounds(geometry, qpath, grips, segment, a, b, held_payload):
    """Identical arrival / M / B2 formulas as frozen motion_bound / 2."""
    end = min(segment + 1, len(qpath) - 1)
    angular = float(np.sum(np.abs(qpath[end] - qpath[segment])))
    sliding = float(np.max(np.abs(grips[end] - grips[segment])))
    payload = held_payload or {}
    offset = payload.get("offset_tool_m", payload.get("offset_world_m", [0., 0., 0.]))
    reach = geometry.reach_bound_m + float(np.linalg.norm(offset)) + .052
    arrival = reach * angular + sliding
    scale = abs(b - a)
    m_bound = scale * arrival
    b2 = scale * 2. * arrival
    return {"angular": angular, "sliding": sliding, "reach": reach,
            "arrival": arrival, "M": m_bound, "B2": b2}


def classify_r6_failure(result):
    reason = result.get("reason")
    detail = str(result.get("detail") or "")
    if reason == "path_geometry_collision":
        kind = "path_geometry_collision"
    elif reason == "uncertified_geometry_path":
        if "budget exhausted" in detail or "subdivision budget" in detail:
            kind = "uncertified_budget_exhausted"
        else:
            kind = "uncertified_geometry_path"
    else:
        kind = "other"
    return {"kind": kind, "reason": reason, "detail": detail or None,
            "passed": bool(result.get("passed"))}


def _shadow_check(geometry, args, kwargs, p1v5_result):
    if p1v5_result.get("passed") is not True:
        return
    SHADOW["certified_calls"] += 1
    fk_before = getattr(geometry, "r6_fk_calls", None)
    try:
        r6_result = _FROZEN_CHECK_PATH(geometry, *args, **kwargs)
    finally:
        if fk_before is not None:
            geometry.r6_fk_calls = fk_before
    if r6_result.get("passed") is True:
        SHADOW["r6_also_passed"] += 1
        return
    classification = classify_r6_failure(r6_result)
    record = {
        "p1v5_passed": True,
        "p1v5_reason": p1v5_result.get("reason"),
        "p1v5_sample_count": p1v5_result.get("sample_count"),
        "r6": classification,
        "r6_full_reason": r6_result.get("reason"),
        "r6_sample_count": r6_result.get("sample_count"),
        "r6_closest_pair": deepcopy(r6_result.get("closest_pair")),
        "r6_violations": deepcopy(r6_result.get("violations") or []),
    }
    SHADOW["mismatch_count"] += 1
    SHADOW["mismatches"].append(record)
    SHADOW["stopped"] = True
    raise P1v5ShadowCheckFailed(
        "p1v5 certified a path that frozen R6 check_path did not pass: "
        f"kind={classification['kind']} r6_reason={classification['reason']} "
        f"detail={classification['detail']!r}"
    )


def p1v5_check_path(self, q_path, gripper_path=None, *, escape_pairs=(), max_samples=1025,
                    max_escape_motion_m=.004, **kwargs):
    """Same certificate as frozen check_path, with the proved pairwise bound.

    Escape sampling still requires B2 <= max_escape_motion_m (default 4 mm).
    Unique inspect/FK samples are not skipped. After a successful certificate,
    frozen R6 check_path is run on the same waypoints (shadow check).
    """
    call_args = (q_path,)
    call_kwargs = dict(kwargs)
    call_kwargs.update(gripper_path=gripper_path, escape_pairs=escape_pairs,
                       max_samples=max_samples,
                       max_escape_motion_m=max_escape_motion_m)
    try:
        qpath = [_vector(q, 4, "path arm qpos") for q in q_path]
        if not qpath:
            raise ValueError("empty joint path")
        if gripper_path is None:
            grips = [_vector(kwargs["proprioception"]["gripper_qpos"], 2, "gripper qpos")] * len(qpath)
        else:
            grips = [_vector(g, 2, "path gripper qpos") for g in gripper_path]
        if len(grips) != len(qpath):
            raise ValueError("arm and gripper path lengths differ")
        actual = np.r_[_vector(kwargs["proprioception"]["arm_qpos"], 4, "measured arm"),
                       _vector(kwargs["proprioception"]["gripper_qpos"], 2, "measured fingers")]
        for q, grip in zip(qpath, grips):
            for adr, proposed, measured in zip(self.arm_adr + self.grip_adr, np.r_[q, grip], actual):
                joint = int(np.flatnonzero(self.model.jnt_qposadr == adr)[0])
                lo, hi = self.model.jnt_range[joint]
                if self.model.jnt_limited[joint] and not lo - _EPS <= proposed <= hi + _EPS and abs(float(proposed-measured)) > 1e-12:
                    raise ValueError("new planned path vertex exceeds MJCF limits")
        escape = {_pair_key(pair) for pair in escape_pairs}
        records, evaluated = [], {}
        zero_motion_pairs = {}
        budget = int(max_samples)
        if budget < 2:
            raise ValueError("path sample budget is too small")
        held_payload = kwargs.get("held_payload")

        def evaluate(segment, t):
            key = (segment, float(t))
            if key not in evaluated:
                if len(evaluated) >= budget:
                    raise ValueError("bounded geometry subdivision budget exhausted")
                end = min(segment + 1, len(qpath) - 1)
                q, g = (qpath[segment] + t * (qpath[end] - qpath[segment]),
                        grips[segment] + t * (grips[end] - grips[segment]))
                result = self.inspect(q, g, _measured_departure=True, **kwargs)
                if result["reason"] == "invalid_geometry_input":
                    raise ValueError(result["detail"])
                unallowed = [item for item in result["violations"] if _pair_key(item["pair"]) not in escape]
                if unallowed:
                    raise _PathCollision(result)
                evaluated[key] = result
            return evaluated[key]

        initial = evaluate(0, 0.)
        initial_pairs = {_pair_key(item["pair"]): item for item in initial["pairs"]}
        if not escape <= set(initial_pairs):
            raise ValueError("escape pair was not present in initial inspection")
        if any(initial_pairs[key]["slack_m"] >= 0. for key in escape):
            raise ValueError("escape exemption must identify an actual initial clearance deficiency")

        def interval_bounds(segment, a, b):
            return arrival_and_bounds(self, qpath, grips, segment, a, b, held_payload)

        def certify(segment, a, b, depth=0):
            ra, rb = evaluate(segment, a), evaluate(segment, b)
            terms = interval_bounds(segment, a, b)
            # Escape quantum MUST keep using B2, never M or a pairwise bound.
            b2 = terms["B2"]
            m_bound = terms["M"]
            first = {_pair_key(item["pair"]): item for item in ra["pairs"]}
            second = {_pair_key(item["pair"]): item for item in rb["pairs"]}
            if set(first) != set(second):
                raise ValueError("geometry pair membership changed within a certified interval")
            interval_clear = True
            for key in first:
                left, right = first[key], second[key]
                if key in escape or (left["explicit_target_pad_contact_authorized"] and right["explicit_target_pad_contact_authorized"]):
                    continue
                rigid = existing_rigid_same_site_body(left, right)
                if rigid:
                    pair_bound = 0.
                    zero_motion_pairs[key] = {"pair": left["pair"], "body_id": left["rigid_site_body_id"],
                        "scope": "fixed_relative_pose_prediction_only_not_a_claim_of_zero_physical_slip"}
                else:
                    multiplier = pair_multiplier(left, held_payload)
                    pair_bound = (0. if multiplier == 0 else
                                  m_bound if multiplier == 1 else b2)
                if min(left["slack_m"], right["slack_m"]) + _EPS < .5 * pair_bound:
                    interval_clear = False
            if interval_clear and (not escape or b2 <= max_escape_motion_m):
                return
            if depth >= 30:
                raise ValueError("interval could not be certified at finite subdivision")
            midpoint = .5 * (a + b)
            certify(segment, a, midpoint, depth + 1)
            certify(segment, midpoint, b, depth + 1)

        if len(qpath) > 1:
            for segment in range(len(qpath) - 1):
                certify(segment, 0., 1.)
        for (segment, t), result in sorted(evaluated.items()):
            records.append({"segment": segment, "fraction": t, "min_gap_m": result["min_gap_m"],
                "floor_gap_m": result["floor_gap_m"], "escape_gaps": [
                    {"pair": item["pair"], "gap_m": item["gap_m"], "required_clearance_m": item["required_clearance_m"]}
                    for item in result["pairs"] if _pair_key(item["pair"]) in escape]})
        for key in escape:
            values = [item for record in records for item in record["escape_gaps"] if _pair_key(item["pair"]) == key]
            if any(b["gap_m"] < a["gap_m"] - 1e-8 for a, b in zip(values, values[1:])):
                raise ValueError("escape separation is not sampled monotone")
            if values[-1]["gap_m"] + _EPS < values[-1]["required_clearance_m"]:
                raise ValueError("escape does not finish at ordinary required clearance")
        closest_result = min(evaluated.values(), key=lambda item: item["minimum_slack_m"])
        result = {"passed": True, "reason": "sampled_monotone_contact_escape" if escape else "joint_polyline_certified",
            "sample_count": len(evaluated), "max_samples": budget,
            "min_gap_m": min(row["min_gap_m"] for row in records),
            "minimum_gap_m": min(row["min_gap_m"] for row in records),
            "floor_gap_m": min(row["floor_gap_m"] for row in records),
            "closest_pair": closest_result["closest_pair"], "violations": [], "sample_minima": records,
            "continuous_free_space_certified": not escape,
            "pair_specific_zero_motion_groups": [zero_motion_pairs[key] for key in sorted(zero_motion_pairs)],
            "pair_specific_bound_does_not_skip_endpoint_clearance_checks": True,
            "escape_certificate": {"sampled_only": bool(escape), "initial_pairs": list(escape_pairs),
                "separation_nondecreasing_at_samples": bool(escape), "new_deficient_pairs_allowed": False,
                "runtime_force_and_penetration_guard_still_required": bool(escape)}}
    except _PathCollision as exc:
        result = dict(exc.result)
        result.update({"reason": "path_geometry_collision", "continuous_free_space_certified": False})
        return result
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return {"passed": False, "reason": "uncertified_geometry_path", "detail": str(exc),
                "violations": [], "closest_pair": None, "continuous_free_space_certified": False}
    _shadow_check(self, call_args, call_kwargs, result)
    return result


def shadow_snapshot():
    return deepcopy(SHADOW)


def install_p1v5_interval_bound():
    """Process-local install. Does not edit frozen source files."""
    global _INSTALLED
    if _INSTALLED:
        return P1V5_BOUND_POLICY
    if ManipulatorGeometry.check_path is not _FROZEN_CHECK_PATH:
        raise RuntimeError("ManipulatorGeometry.check_path is not the frozen method")
    ManipulatorGeometry.check_path = p1v5_check_path
    frozen_geom.ManipulatorGeometry.check_path = p1v5_check_path
    _INSTALLED = True
    return P1V5_BOUND_POLICY
