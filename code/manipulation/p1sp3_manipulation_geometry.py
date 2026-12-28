"""Isolated P1-SP3 unique-EE SAT kernel. Frozen R6 geometry source is not edited.

Install replaces the SAT helpers used by inspect and observed-cube yaw bounds.
Pair membership, clearance thresholds, sample budget and check_path stay on
the frozen methods.
"""
from __future__ import annotations

from copy import deepcopy
import math

import mujoco
import numpy as np

import manipulation_geometry_r6 as frozen_geom
from config import BLOCK_HALF


P1SP3_KERNEL_POLICY = {
    "version": "p1sp3_vectorized_sat_projection_gap_v1",
    "parent_inspect": "manipulation_geometry_r6.ManipulatorGeometry.inspect",
    "parent_certificate": "manipulation_geometry_r6.ManipulatorGeometry.check_path",
    "replaces": (
        "_sat_projection_gap",
        "_obb_separation_lower_bound",
        "_upright_cube_yaw_separation_lower_bound",
    ),
    "does_not_replace_check_path": True,
    "does_not_reduce_max_samples": True,
    "safety_thresholds_changed": False,
    "sample_budget_changed": False,
    "role": "isolated_p1sp3_candidate_not_promoted",
}

_FROZEN_SAT = frozen_geom._sat_projection_gap
_FROZEN_OBB = frozen_geom._obb_separation_lower_bound
_FROZEN_UPRIGHT = frozen_geom._upright_cube_yaw_separation_lower_bound
_INSTALLED = False
_WORLD_AXES = np.eye(3)
_SQRT2 = math.sqrt(2.)


def sat_axes_array(axes_a, axes_b):
    crossed = np.cross(axes_a[:, None, :], axes_b[None, :, :]).reshape(9, 3)
    return np.concatenate((axes_a, axes_b, crossed), axis=0)


def sat_projection_gap_fast(delta, axes_a, half_a, axes_b, half_b, axes):
    """Same skip (norm < 1e-10) and max-gap reduction as the frozen loop."""
    if isinstance(axes, np.ndarray) and getattr(axes, "ndim", 0) == 2:
        stacked = np.asarray(axes, dtype=float)
        if stacked.shape[-1] != 3:
            raise ValueError("SAT axes must be three-vectors")
    else:
        items = list(axes)
        if not items:
            raise TypeError("max() iterable argument is empty")
        stacked = np.stack(
            [np.asarray(axis, dtype=float).reshape(3) for axis in items], axis=0)
    lengths = np.linalg.norm(stacked, axis=1)
    keep = lengths >= 1e-10
    if not np.any(keep):
        raise TypeError("max() iterable argument is empty")
    units = stacked[keep] / lengths[keep, None]
    delta = np.asarray(delta, dtype=float).reshape(3)
    axes_a = np.asarray(axes_a, dtype=float)
    axes_b = np.asarray(axes_b, dtype=float)
    half_a = np.asarray(half_a, dtype=float).reshape(3)
    half_b = np.asarray(half_b, dtype=float).reshape(3)
    extent_a = np.abs(units @ axes_a.T) @ half_a
    extent_b = np.abs(units @ axes_b.T) @ half_b
    return float(np.max(np.abs(units @ delta) - extent_a - extent_b))


def obb_separation_lower_bound_fast(center_a, rotation_a, half_a, center_b, rotation_b, half_b):
    delta = np.asarray(center_b) - np.asarray(center_a)
    axes_a, axes_b = np.asarray(rotation_a).T, np.asarray(rotation_b).T
    return sat_projection_gap_fast(
        delta, axes_a, half_a, axes_b, half_b, sat_axes_array(axes_a, axes_b))


def upright_cube_yaw_separation_lower_bound_fast(center_a, rotation_a, size_a, kind_a, center_b):
    center_a, center_b = np.asarray(center_a), np.asarray(center_b)
    rotation_a, size_a = np.asarray(rotation_a), np.asarray(size_a)
    delta = center_b - center_a
    local_axes = rotation_a.T
    raw_axes = sat_axes_array(local_axes, _WORLD_AXES)
    axes = np.concatenate(
        (raw_axes, delta.reshape(1, 3), np.asarray([[delta[0], delta[1], 0.]])), axis=0)
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-10] / lengths[lengths > 1e-10, None]
    if kind_a == int(mujoco.mjtGeom.mjGEOM_BOX):
        moving_support = np.abs(axes @ rotation_a) @ size_a
        outer_half_a = size_a
    elif kind_a == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        moving_support = np.full(len(axes), size_a[0])
        outer_half_a = np.full(3, size_a[0])
    elif kind_a == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        moving_support = size_a[0] + size_a[1] * np.abs(axes @ rotation_a[:, 2])
        outer_half_a = np.asarray([size_a[0], size_a[0], size_a[0] + size_a[1]])
    else:
        raise ValueError("unsupported observed-object query shape")
    cylinder_support = (_SQRT2 * BLOCK_HALF * np.linalg.norm(axes[:, :2], axis=1)
                        + BLOCK_HALF * np.abs(axes[:, 2]))
    cylinder_bound = float(np.max(np.abs(axes @ delta) - moving_support - cylinder_support))
    outer_half_b = np.asarray([_SQRT2 * BLOCK_HALF, _SQRT2 * BLOCK_HALF, BLOCK_HALF])
    outer_bound = sat_projection_gap_fast(
        delta, local_axes, outer_half_a, _WORLD_AXES, outer_half_b, raw_axes)
    return max(cylinder_bound, outer_bound)


def restore_frozen_sat_helpers():
    frozen_geom._sat_projection_gap = _FROZEN_SAT
    frozen_geom._obb_separation_lower_bound = _FROZEN_OBB
    frozen_geom._upright_cube_yaw_separation_lower_bound = _FROZEN_UPRIGHT


def install_p1sp3_sat_kernel():
    """Patch the frozen module globals used by inspect/observed-cube SAT."""
    global _INSTALLED
    if _INSTALLED:
        frozen_geom._sat_projection_gap = sat_projection_gap_fast
        frozen_geom._obb_separation_lower_bound = obb_separation_lower_bound_fast
        frozen_geom._upright_cube_yaw_separation_lower_bound = (
            upright_cube_yaw_separation_lower_bound_fast)
        return deepcopy(P1SP3_KERNEL_POLICY)
    if (frozen_geom._sat_projection_gap is not _FROZEN_SAT
            or frozen_geom._obb_separation_lower_bound is not _FROZEN_OBB
            or frozen_geom._upright_cube_yaw_separation_lower_bound is not _FROZEN_UPRIGHT):
        raise RuntimeError("manipulation_geometry_r6 SAT helpers are not the frozen functions")
    frozen_geom._sat_projection_gap = sat_projection_gap_fast
    frozen_geom._obb_separation_lower_bound = obb_separation_lower_bound_fast
    frozen_geom._upright_cube_yaw_separation_lower_bound = (
        upright_cube_yaw_separation_lower_bound_fast)
    _INSTALLED = True
    return deepcopy(P1SP3_KERNEL_POLICY)


def kernel_snapshot():
    return {
        "installed": _INSTALLED,
        "active": frozen_geom._sat_projection_gap is sat_projection_gap_fast,
        "policy": deepcopy(P1SP3_KERNEL_POLICY),
    }
