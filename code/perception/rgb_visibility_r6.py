"""Isolated, UNBOUND prototype for fixed-camera RGB area-quality screening.

No controller or simulator imports; no image acquisition, segmentation, object
truth, or core binding. The caller supplies an existing native locate result's
XY/area/time and a software task context. An explicit area-ratio parameter is
required: this module provides no tuned default before the passive images are
examined. Area is a visibility heuristic, never statistical coverage.

A ground reference is established only by an explicit qualified clear-view
ground-task context. Larger observations during grasp/carry/place never raise
that reference. Keeping an older coordinate preserves its original timestamp;
the result never authorizes motion or bypasses the existing geometry gates.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from collections.abc import Mapping

COLORS = ("red", "blue", "yellow")
MAXIMUM_CACHED_AGE_S = 20.0
POLICY = "unbound_ground_reference_area_fraction_heuristic_prototype_v1"


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + " must be finite and numeric")
    return float(value)


@dataclass(frozen=True)
class AreaQualityPolicy:
    # Deliberately mandatory: parameters must wait for the actual diagnostic
    # area/frame evidence. Synthetic test values are not production choices.
    minimum_visible_area_fraction: float

    def __post_init__(self):
        value = _number(self.minimum_visible_area_fraction, "area fraction")
        if not 0. < value <= 1.:
            raise ValueError("Area fraction must lie in (0,1]")


def native_measurement(color, xy_m, area_px, timestamp_s, *, camera_id, plane_z_m, scope_id):
    """Package an EXISTING locate return; this function does not obtain one."""
    if color not in COLORS or not isinstance(camera_id, str) or not camera_id or not isinstance(scope_id, str) or not scope_id:
        raise ValueError("Explicit color/camera/task-scope identity is required")
    if not isinstance(xy_m, (tuple, list)) or len(xy_m) != 2:
        raise ValueError("Native XY requires two finite coordinates")
    xy = [_number(value, "native XY") for value in xy_m]
    area, stamp = _number(area_px, "segmented area"), _number(timestamp_s, "measurement time")
    if area <= 0. or stamp < 0.:
        raise ValueError("Native area/time is invalid")
    return {"color": color, "xy_m": xy, "area_px": area, "timestamp_s": stamp,
        "source": "fixed_rgb", "camera_id": camera_id, "plane_z_m": _number(plane_z_m, "projection plane"),
        "scope_id": scope_id, "measurement_producer": "same_original_locate_return_not_an_extra_query"}


def _measurement(row, color, now):
    if not isinstance(row, Mapping) or row.get("source") != "fixed_rgb" or row.get("color") != color:
        raise ValueError("Native measurement identity/source is invalid")
    result = native_measurement(color, row.get("xy_m"), row.get("area_px"), row.get("timestamp_s"),
        camera_id=row.get("camera_id"), plane_z_m=row.get("plane_z_m"), scope_id=row.get("scope_id"))
    if result["timestamp_s"] > now:
        raise ValueError("A native measurement cannot come from the future")
    return result


def _context(context):
    if not isinstance(context, Mapping):
        raise ValueError("Explicit software task context is required")
    allowed = {"initial_ground_scene", "clear_view_ground_target", "open_pick", "closed_pick", "transport", "place", "unknown"}
    if context.get("phase") not in allowed:
        raise ValueError("Unknown observation task phase")
    for key in ("known_ground_task_object", "gripper_open", "active_place"):
        if type(context.get(key)) is not bool:
            raise ValueError("Explicit boolean task-context flags are required")
    for key in ("registered_held_color", "active_target_color"):
        if context.get(key) not in (*COLORS, None):
            raise ValueError("Unknown held/target object identity")
    if (context["active_place"] and context.get("active_target_color") not in COLORS
            or context["phase"] in {"closed_pick", "transport", "place"}
            and context.get("active_target_color") not in COLORS and context.get("registered_held_color") not in COLORS):
        raise ValueError("A closed/carry/place scope must identify its active object")
    return context


def _moving_target(color, context):
    return (context.get("registered_held_color") == color
        or (context.get("active_target_color") == color and
            (not context["gripper_open"] or context.get("active_place")
             or context.get("phase") in {"closed_pick", "transport", "place"})))


def establish_ground_reference(measurement, *, now, context):
    """Explicit qualified ground-view reference, not an inferred full mask.

    Qualification is supplied from known task/setup context, never object Z,
    truth XY, or yaw. It remains a heuristic reference to a native image.
    """
    now = _number(now, "current time")
    context = _context(context)
    color = measurement.get("color") if isinstance(measurement, Mapping) else None
    row = _measurement(measurement, color, now)
    if (context["phase"] not in {"initial_ground_scene", "clear_view_ground_target"}
            or not context["known_ground_task_object"] or not context["gripper_open"]
            or context["active_place"] or _moving_target(color, context)
            or now - row["timestamp_s"] > MAXIMUM_CACHED_AGE_S):
        raise ValueError("Ground area reference cannot be established during pickup, carry, place or stale/unknown view")
    return {"policy": POLICY, "color": color, "reference": deepcopy(row), "qualified": deepcopy(row),
        "reference_kind": "explicit_qualified_ground_view_not_a_true_full_visibility_label",
        "statistical_visibility_guarantee": False, "bound_to_core": False}


def assess_candidate(state, candidate, *, now, context, policy):
    """Return a copied state and an observation-quality decision only.

    A low-area/conflicting view is deferred for clear-view reobservation. An
    older qualified estimate may be returned for provenance, but is explicitly
    marked cached, never refreshed, and never grants action authorization.
    Reliable current displacement is not rejected merely for moving its XY.
    """
    now = _number(now, "current time")
    context = _context(context)
    if not isinstance(policy, AreaQualityPolicy) or not isinstance(state, Mapping):
        raise ValueError("Explicit untuned policy and a qualified ground reference are required")
    result = deepcopy(state)
    color = result.get("color")
    reference = _measurement(result.get("reference"), color, now)
    old = _measurement(result.get("qualified"), color, now)
    identity = tuple(reference[key] for key in ("camera_id", "plane_z_m", "scope_id"))
    if tuple(old[key] for key in ("camera_id", "plane_z_m", "scope_id")) != identity:
        raise ValueError("Ground reference and current estimate have different observation identities")
    old_fresh = 0. <= now - old["timestamp_s"] <= MAXIMUM_CACHED_AGE_S
    def decision(status, accepted=False, ratio=None, row=None):
        chosen = deepcopy(row if accepted else old) if accepted or old_fresh else None
        if chosen is not None:
            chosen.update(is_new_measurement=accepted, cached_estimate=not accepted,
                          original_measurement_age_s=now - chosen["timestamp_s"])
        return result, {"status": status, "accepted_new_measurement": accepted,
            "record": chosen, "area_fraction_of_ground_reference": ratio,
            "requires_clear_view_reobservation": not accepted,
            "motion_authorized": False, "heuristic_only_not_statistical_coverage": True,
            "reference_area_not_automatically_maximized": True, "core_bound": False}
    if _moving_target(color, context):
        return decision("moving_payload_observation_excluded_from_ground_reference")
    if candidate is None:
        return decision("missing_detection_preserves_original_cached_timestamp")
    row = _measurement(candidate, color, now)
    if tuple(row[key] for key in ("camera_id", "plane_z_m", "scope_id")) != identity:
        return decision("camera_projection_or_task_scope_changed_requires_new_ground_reference")
    if now - row["timestamp_s"] > MAXIMUM_CACHED_AGE_S:
        return decision("stale_native_detection_not_accepted")
    if row["timestamp_s"] < old["timestamp_s"]:
        return decision("out_of_order_native_detection_not_accepted")
    ratio = row["area_px"] / reference["area_px"]
    if ratio < policy.minimum_visible_area_fraction:
        return decision("low_visible_area_deferred_without_centroid_overwrite", ratio=ratio)
    # Accept the new native XY/area/time together. An actual moved object is
    # not forced back to the old coordinate. The reference area stays anchored
    # until a caller explicitly obtains another qualified ground reference.
    result["qualified"] = deepcopy(row)
    return decision("current_native_measurement_accepted_requires_coordinated_target_use", True, ratio, row)


def assess_map(states, candidates, *, now, context, policy):
    """Preserve every input color identity; never omit a neighboring object."""
    if not isinstance(states, Mapping) or not isinstance(candidates, Mapping) or any(color not in COLORS for color in (*states, *candidates)):
        raise ValueError("Unknown or malformed scene identity map")
    if not set(candidates) <= set(states):
        raise ValueError("A new object needs its own explicit ground reference")
    updated, decisions = {}, {}
    for color, state in states.items():
        if state.get("color") != color:
            raise ValueError("Scene map identity differs from reference identity")
        updated[color], decisions[color] = assess_candidate(state, candidates.get(color), now=now,
            context=context, policy=policy)
    return updated, decisions
