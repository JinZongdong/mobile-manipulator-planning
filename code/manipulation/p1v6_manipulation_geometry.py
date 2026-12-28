"""Isolated P1-v6 jointwise arrival bound. Frozen R6 geometry source is not edited.

This module replaces only ManipulatorGeometry.check_path in the current
process after install_p1v6_jointwise_arrival() is called. The 4 mm escape
quantum always uses the frozen arrival formula's original B2. Shadow checks
are queued here and must be flushed outside official planning / end_effector
timers via flush_shadow_checks().
"""
from __future__ import annotations

from copy import deepcopy
import time

import numpy as np

import manipulation_geometry_r6 as frozen_geom
from manipulation_geometry_r6 import (
    ARM_GEOMS, HAND_GEOMS, PAD_GEOMS, ManipulatorGeometry, _EPS,
    _PathCollision, _pair_key, _vector,
)


P1V6_BOUND_POLICY = {
    "version": "p1v6_jointwise_arrival_v1",
    "parent_certificate": "manipulation_geometry_r6.ManipulatorGeometry.check_path",
    "parent_pairwise_classification": "p1v5_pairwise_motion_bound_v1",
    "arrival_jointwise": True,
    "escape_quantum_uses_frozen_B2_only": True,
    "max_escape_motion_m": 0.004,
    "half_min_slack_certificate_unchanged": True,
    "does_not_replace_2min_slack_with_sum": True,
    "shadow_not_inside_official_planning_or_ee_timers": True,
    "role": "isolated_p1v6_candidate_not_promoted",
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
    "shadow_wall_s": 0.0,
    "flush_calls": 0,
}

_PENDING_SHADOWS = []


class P1v6ShadowCheckFailed(RuntimeError):
    """Raised when p1v6 certifies a path that frozen R6 check_path does not pass."""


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
    """Return 0, 1, or 2: pair_bound = multiplier * M' (or 0).

    Same classification as accepted p1v5. 1 means one-sided M', 2 means B2'.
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


def _norm(vec):
    return float(np.linalg.norm(np.asarray(vec, dtype=float)))


def _joint_bodies(model):
    return tuple(int(model.jnt_bodyid[model.joint(f"j{i}").id]) for i in range(4))


def _walk_chain_radius(model, start_body, local_plus_rbound, stop_body, extra):
    radius = float(local_plus_rbound)
    body = int(start_body)
    while body != int(stop_body):
        if body == 0:
            return None
        radius += _norm(model.body_pos[body])
        body = int(model.body_parentid[body])
    return radius + float(extra)


def geom_extra_finger_travel(name):
    """Proved extras: +0.05 for pads / gripper-range unions, else 0."""
    return 0.05 if name in PAD_GEOMS else 0.0


def distal_radii_for_geom(model, name, geom_id):
    """Return a 4-tuple of r_i, with 0 if the geom is not in joint i's subtree."""
    extra = geom_extra_finger_travel(name)
    start = int(model.geom_bodyid[geom_id])
    local = _norm(model.geom_pos[geom_id]) + float(model.geom_rbound[geom_id])
    out = []
    for stop in _joint_bodies(model):
        value = _walk_chain_radius(model, start, local, stop, extra)
        out.append(0.0 if value is None else float(value))
    return tuple(out)


def distal_radii_for_site(model, site_id, extra=0.0):
    start = int(model.site_bodyid[site_id])
    local = _norm(model.site_pos[site_id])
    out = []
    for stop in _joint_bodies(model):
        value = _walk_chain_radius(model, start, local, stop, extra)
        out.append(0.0 if value is None else float(value))
    return tuple(out)


def ensure_geometry_radii(geometry):
    cached = getattr(geometry, "_p1v6_geom_radii", None)
    if cached is not None:
        return cached
    model = geometry.model
    radii = {}
    for name, gid in {**geometry.hand, **geometry.arm}.items():
        radii[name] = distal_radii_for_geom(model, name, gid)
    site_radii = distal_radii_for_site(model, geometry.site, extra=0.0)
    geometry._p1v6_geom_radii = radii
    geometry._p1v6_site_radii = site_radii
    geometry._p1v6_frozen_reach = (
        float(geometry.reach_bound_m)
    )
    return radii


def payload_offset_vector(held_payload):
    payload = held_payload or {}
    return payload.get("offset_tool_m", payload.get("offset_world_m", [0., 0., 0.]))


def radii_for_moving(geometry, moving_name, held_payload):
    ensure_geometry_radii(geometry)
    if isinstance(moving_name, str) and moving_name.startswith("payload_"):
        base = geometry._p1v6_site_radii
        extra = _norm(payload_offset_vector(held_payload)) + 0.052
        return tuple(float(r) + extra for r in base)
    known = geometry._p1v6_geom_radii.get(moving_name)
    if known is not None:
        return known
    # Obstacles such as turret_g / floor / obs* / observed cubes are not a
    # moving-side geom. Two-sided B2' is 2*arrival'(moving side); do not
    # inflate arrival' back to the frozen full-chain reach.
    if (moving_name in WORLD_OR_CHASSIS_FIXED_OBSTACLES or moving_name == "turret_g"
            or (isinstance(moving_name, str) and moving_name.startswith("block_"))):
        return (0.0, 0.0, 0.0, 0.0)
    reach = float(geometry.reach_bound_m) + _norm(payload_offset_vector(held_payload)) + 0.052
    return (reach, reach, reach, reach)


def frozen_arrival_and_B2(geometry, qpath, grips, segment, a, b, held_payload):
    """Frozen arrival / original B2. Escape must use this B2 only."""
    end = min(segment + 1, len(qpath) - 1)
    angular = float(np.sum(np.abs(qpath[end] - qpath[segment])))
    sliding = float(np.max(np.abs(grips[end] - grips[segment])))
    offset = payload_offset_vector(held_payload)
    reach = float(geometry.reach_bound_m) + _norm(offset) + 0.052
    arrival = reach * angular + sliding
    scale = abs(b - a)
    return {
        "angular": angular,
        "sliding": sliding,
        "reach": reach,
        "arrival": arrival,
        "M": scale * arrival,
        "B2": scale * 2. * arrival,
        "dq": np.abs(qpath[end] - qpath[segment]).astype(float),
        "scale": scale,
    }


def jointwise_arrival(radii, dq, sliding, r0_zero=False):
    r0, r1, r2, r3 = (float(x) for x in radii)
    if r0_zero:
        r0 = 0.0
    return (r0 * float(dq[0]) + r1 * float(dq[1]) + r2 * float(dq[2])
            + r3 * float(dq[3]) + float(sliding))


def lemma3a_uses_r0_zero(item, held_payload):
    """r0=0 only for lemma-3a pairs: turret_g vs hand/arm or tool-frame-rigid payload."""
    if item["pair"]["obstacle"] != "turret_g":
        return False
    if pair_multiplier(item, held_payload) != 1:
        return False
    return True


def pair_arrival_terms(geometry, qpath, grips, segment, a, b, item, held_payload):
    """Build arrival', M', B2' for one pair, plus the frozen B2 for escape."""
    frozen = frozen_arrival_and_B2(geometry, qpath, grips, segment, a, b, held_payload)
    moving = item["pair"]["moving_geom"]
    obstacle = item["pair"]["obstacle"]
    r0_zero = lemma3a_uses_r0_zero(item, held_payload)
    radii_a = radii_for_moving(geometry, moving, held_payload)
    arrival_a = jointwise_arrival(radii_a, frozen["dq"], frozen["sliding"], r0_zero=r0_zero)
    multiplier = pair_multiplier(item, held_payload)
    if multiplier == 2:
        # Two-sided: max of both sides, r0 never forced to 0.
        radii_b = radii_for_moving(geometry, obstacle, held_payload)
        arrival_b = jointwise_arrival(radii_b, frozen["dq"], frozen["sliding"], r0_zero=False)
        arrival_prime = max(arrival_a, arrival_b)
    else:
        arrival_prime = arrival_a
    scale = frozen["scale"]
    m_prime = scale * arrival_prime
    b2_prime = scale * 2. * arrival_prime
    return {
        **frozen,
        "radii": radii_a,
        "r0_zero": r0_zero,
        "multiplier": multiplier,
        "arrival_prime": arrival_prime,
        "M_prime": m_prime,
        "B2_prime": b2_prime,
        "arrival_prime_le_arrival": arrival_prime <= frozen["arrival"] + 1e-15,
    }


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


def queue_shadow_check(geometry, args, kwargs, p1v6_result):
    """Record a certified path for later shadow. Must not run frozen check_path here."""
    if p1v6_result.get("passed") is not True:
        return
    SHADOW["certified_calls"] += 1
    _PENDING_SHADOWS.append({
        "geometry": geometry,
        "args": deepcopy(args),
        "kwargs": deepcopy(kwargs),
        "p1v6_result": {
            "passed": True,
            "reason": p1v6_result.get("reason"),
            "sample_count": p1v6_result.get("sample_count"),
        },
    })


def flush_shadow_checks():
    """Run queued frozen R6 check_path calls. Call outside official timers."""
    SHADOW["flush_calls"] += 1
    started = time.perf_counter()
    try:
        while _PENDING_SHADOWS:
            job = _PENDING_SHADOWS.pop(0)
            geometry = job["geometry"]
            args = job["args"]
            kwargs = job["kwargs"]
            p1v6_result = job["p1v6_result"]
            fk_before = getattr(geometry, "r6_fk_calls", None)
            try:
                r6_result = _FROZEN_CHECK_PATH(geometry, *args, **kwargs)
            finally:
                if fk_before is not None:
                    geometry.r6_fk_calls = fk_before
            if r6_result.get("passed") is True:
                SHADOW["r6_also_passed"] += 1
                continue
            classification = classify_r6_failure(r6_result)
            record = {
                "p1v6_passed": True,
                "p1v6_reason": p1v6_result.get("reason"),
                "p1v6_sample_count": p1v6_result.get("sample_count"),
                "r6": classification,
                "r6_full_reason": r6_result.get("reason"),
                "r6_sample_count": r6_result.get("sample_count"),
                "r6_closest_pair": deepcopy(r6_result.get("closest_pair")),
                "r6_violations": deepcopy(r6_result.get("violations") or []),
            }
            SHADOW["mismatch_count"] += 1
            SHADOW["mismatches"].append(record)
            SHADOW["stopped"] = True
            raise P1v6ShadowCheckFailed(
                "p1v6 certified a path that frozen R6 check_path did not pass: "
                f"kind={classification['kind']} r6_reason={classification['reason']} "
                f"detail={classification['detail']!r}"
            )
    finally:
        SHADOW["shadow_wall_s"] += time.perf_counter() - started


def p1v6_check_path(self, q_path, gripper_path=None, *, escape_pairs=(), max_samples=1025,
                    max_escape_motion_m=.004, **kwargs):
    """Same pair classification and half-certificate, with jointwise arrival'.

    Escape sampling still requires frozen B2 <= max_escape_motion_m (default 4 mm).
    Unique inspect/FK samples are not skipped. Certified paths are queued for
    a later shadow flush; this method does not run frozen check_path.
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
        ensure_geometry_radii(self)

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

        def certify(segment, a, b, depth=0):
            ra, rb = evaluate(segment, a), evaluate(segment, b)
            frozen = frozen_arrival_and_B2(self, qpath, grips, segment, a, b, held_payload)
            # Escape quantum MUST keep using frozen B2, never M', B2', or pair_bound.
            b2 = frozen["B2"]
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
                    terms = pair_arrival_terms(self, qpath, grips, segment, a, b, left, held_payload)
                    multiplier = terms["multiplier"]
                    pair_bound = (0. if multiplier == 0 else
                                  terms["M_prime"] if multiplier == 1 else terms["B2_prime"])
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
    queue_shadow_check(self, call_args, call_kwargs, result)
    return result


def shadow_snapshot():
    return deepcopy(SHADOW)


def install_p1v6_jointwise_arrival():
    """Process-local install. Does not edit frozen source files."""
    global _INSTALLED
    if _INSTALLED:
        return P1V6_BOUND_POLICY
    if ManipulatorGeometry.check_path is not _FROZEN_CHECK_PATH:
        raise RuntimeError("ManipulatorGeometry.check_path is not the frozen method")
    ManipulatorGeometry.check_path = p1v6_check_path
    frozen_geom.ManipulatorGeometry.check_path = p1v6_check_path
    _INSTALLED = True
    return P1V6_BOUND_POLICY
