"""Pure R6 release-height prediction from an already validated relative pose.

This helper does not query an environment, an object, RGB, FK or physics. The
caller supplies the CURRENT same-carry tool-relative telemetry after enforcing
its registration and freshness rules, and supplies the proposed tool rotation
from private FK. It must then redo IK/FK, check the resulting rotation/height,
and certify the full manipulation path. A height calculation never authorizes
release or overrides the existing support, contact, force or placement gates.

The carried cube may have any valid 3D relative orientation. The upright-yaw
envelope for ungrasped RGB obstacles is a separate geometric assumption.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from config import BLOCK_HALF, PLACE_DISC_TOP, PLACE_RELEASE_CLEARANCE
from payload_geometry_state_r6 import SOURCE, NUMERICAL_PADDING_M


# Canonical decimal 52 mm; avoid rejecting an explicitly supplied 0.052 only
# because summing the three configured decimals rounds to 0.052000000000000005.
MINIMUM_TOOL_Z_M = round(PLACE_DISC_TOP + BLOCK_HALF + PLACE_RELEASE_CLEARANCE, 12)
RELEASE_POSE_POLICY = "current_relative_6D_cube_projection_with_original_release_clearance_and_padding_v1"
COLORS = frozenset(("red", "blue", "yellow"))


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + " must be a finite number, not boolean")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(name + " must be finite")
    return result


def _vector(value, length, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(name + " must have exactly finite numeric entries")
    return result.copy()


def _rotation(value, name):
    """Accept a proper 3x3 rotation or a nonzero finite wxyz quaternion."""
    result = np.asarray(value, dtype=float)
    if result.shape == (4,):
        q = _vector(result, 4, name + " quaternion")
        norm = float(np.linalg.norm(q))
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError(name + " quaternion must be nonzero and finite")
        w, x, y, z = q / norm
        result = np.asarray([[1.-2.*(y*y+z*z), 2.*(x*y-w*z), 2.*(x*z+w*y)],
            [2.*(x*y+w*z), 1.-2.*(x*x+z*z), 2.*(y*z-w*x)],
            [2.*(x*z-w*y), 2.*(y*z+w*x), 1.-2.*(x*x+y*y)]])
    if (result.shape != (3, 3) or not np.all(np.isfinite(result))
            or not np.allclose(result.T @ result, np.eye(3), atol=1e-7, rtol=0.)
            or not math.isclose(float(np.linalg.det(result)), 1., abs_tol=1e-7)):
        raise ValueError(name + " must be a proper rotation")
    return result.copy()


def compute_release_pose(held_payload, *, tool_rotation_world,
        minimum_tool_z_m=MINIMUM_TOOL_Z_M, support_z_m=PLACE_DISC_TOP,
        release_clearance_m=PLACE_RELEASE_CLEARANCE,
        model_padding_m=NUMERICAL_PADDING_M, expected_color=None):
    """Return a nonlowered tool height for the supplied frozen relative pose.

    At tool height z, the cube bottom is
    z + (R_tool @ offset_tool)[2]
      - BLOCK_HALF * sum(abs((R_tool @ R_relative)[2, :])).
    Require that bottom to exceed support + the original 18 mm release
    clearance + at least the retained 2 mm model padding. This is a geometric
    prediction at one proposed pose, not a bound on later slip or tracking.
    Numeric or provenance errors return passed=False and no usable height.
    """
    try:
        if not isinstance(held_payload, Mapping):
            raise ValueError("a current registered relative-payload descriptor is required")
        color = held_payload.get("color")
        if color not in COLORS or (expected_color is not None and color != expected_color):
            raise ValueError("relative-payload color does not match the requested release")
        if held_payload.get("source") != SOURCE:
            raise ValueError("release height requires current simulation-relative telemetry, not initial or provisional pose")
        if ("offset_world_m" in held_payload or "rotation_world" in held_payload
                or held_payload.get("registered_transport") is False
                or held_payload.get("temporary_recovery_geometry_only") is True):
            raise ValueError("release height requires an unambiguous registered tool-frame pose")
        offset = _vector(held_payload.get("offset_tool_m"), 3, "tool-relative payload offset")
        relative_rotation = _rotation(held_payload.get("rotation_tool"), "tool-relative payload rotation")
        tool_rotation = _rotation(tool_rotation_world, "proposed world tool rotation")
        minimum = _number(minimum_tool_z_m, "minimum tool height")
        support = _number(support_z_m, "support height")
        clearance = _number(release_clearance_m, "release clearance")
        padding = _number(model_padding_m, "model padding")
        declared_padding = _number(held_payload.get("uncertainty_m", NUMERICAL_PADDING_M), "descriptor model padding")
        if (minimum < MINIMUM_TOOL_Z_M or support < PLACE_DISC_TOP
                or clearance < PLACE_RELEASE_CLEARANCE or padding < NUMERICAL_PADDING_M
                or declared_padding < 0.):
            raise ValueError("release pose cannot lower the original height/support/clearance/padding gates")
        padding = max(padding, declared_padding)
        payload_rotation_world = tool_rotation @ relative_rotation
        half_extent = float(BLOCK_HALF * np.sum(np.abs(payload_rotation_world[2])))
        offset_world_z = float((tool_rotation @ offset)[2])
        required_bottom = support + clearance + padding
        required_tool_z = required_bottom + half_extent - offset_world_z
        tool_z = max(minimum, required_tool_z)
        bottom = tool_z + offset_world_z - half_extent
        if not all(math.isfinite(item) for item in (half_extent, offset_world_z, required_bottom,
                required_tool_z, tool_z, bottom)):
            raise ValueError("release-pose arithmetic produced a nonfinite result")
        return {"passed": True, "reason": "release_height_computed_requires_IK_FK_and_full_geometry_revalidation",
            "policy": RELEASE_POSE_POLICY, "color": color, "tool_z_m": tool_z,
            "required_tool_z_m": required_tool_z, "minimum_tool_z_m": minimum,
            "raised_above_original_tool_height_m": tool_z - MINIMUM_TOOL_Z_M,
            "predicted_payload_bottom_z_m": bottom, "required_payload_bottom_z_m": required_bottom,
            "support_z_m": support, "original_release_clearance_m": clearance,
            "payload_model_padding_m": padding,
            "payload_half_extent_world_z_m": half_extent, "offset_world_z_m": offset_world_z,
            "tool_rotation_world": tool_rotation.tolist(),
            "payload_rotation_world": payload_rotation_world.tolist(),
            "payload_pose_source": SOURCE, "payload_orientation_domain": "full_6D_relative_rotation_not_upright_only",
            "payload_model_padding_kind": "retained_model_padding_not_a_slip_or_statistical_bound",
            "same_carry_identity_and_freshness_must_be_checked_by_caller": True,
            "new_IK_FK_and_full_path_clearance_checks_required": True,
            "release_authorization_granted": False, "object_world_pose_queries": 0,
            "full_state_sensor_estimated": False,
            "future_motion_and_intersample_slip_not_guaranteed": True}
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        return {"passed": False, "reason": "invalid_release_pose_input", "detail": str(exc),
            "policy": RELEASE_POSE_POLICY, "tool_z_m": None, "required_tool_z_m": None,
            "release_authorization_granted": False, "object_world_pose_queries": 0,
            "full_state_sensor_estimated": False}


def verify_release_pose(held_payload, *, tool_rotation_world, tool_z_m, **kwargs):
    """Recheck the final private-FK height/rotation, without moving anything."""
    result = compute_release_pose(held_payload, tool_rotation_world=tool_rotation_world, **kwargs)
    if not result["passed"]:
        return result
    try:
        actual_z = _number(tool_z_m, "private-FK tool height")
        bottom = actual_z + result["offset_world_z_m"] - result["payload_half_extent_world_z_m"]
        checks = {"original_minimum_tool_height_preserved": actual_z >= result["minimum_tool_z_m"] - 1e-12,
            "original_release_clearance_and_model_padding_preserved":
                bottom >= result["required_payload_bottom_z_m"] - 1e-12}
        return {**result, "passed": all(checks.values()), "reason": "release_pose_geometry_verified" if
            all(checks.values()) else "release_pose_height_or_orientation_requires_replanning",
            "verified_tool_z_m": actual_z, "predicted_payload_bottom_z_m": bottom,
            "verification_checks": checks, "release_authorization_granted": False}
    except (ValueError, TypeError, OverflowError) as exc:
        return {**result, "passed": False, "reason": "invalid_release_pose_input", "detail": str(exc),
                "tool_z_m": None, "required_tool_z_m": None}
