"""Opt-in post-placement ground-reference epoch with same-frame coverage.

One completed RGB-verified placement may request one additional RGB frame.
Only the original low-level Perception.locate runs on that frame, once, with
the original camera projection. There is no active perception fallback,
object-world pose query, movement or simulator step. A successful explicit
apply call may atomically replace the completed color's reference/map records.

Admission needs the modeled same-frame projection certificate built here from
robot-only private FK, static model geometry and qualified RGB neighbors.
This is an instantaneous declared-geometry check, not full visibility or a
statistical guarantee. Importing this module never installs runtime hooks.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
from itertools import product
import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import mujoco

from config import BLOCK_HALF, CARRY_FRONT, LIFT_Z, MIN_BLOB_AREA
from perception import Perception
from rgb_visibility_r6 import COLORS, MAXIMUM_CACHED_AGE_S, establish_ground_reference, native_measurement


POSTPLACEMENT_EPOCH_POLICY = {
    "version": "completed_RGB_placement_same_frame_clear_reference_epoch_v3_projected_OBB_hull",
    "maximum_attempts_per_completed_mission_receipt": 1,
    "extra_render_per_admitted_attempt": 1,
    "original_low_level_locate_calls_per_valid_frame": 1,
    "ground_projection_plane_z_m": .06,
    "existing_area_fraction_threshold_changed": False,
    "existing_cached_age_changed": False,
    "only_completed_target_reference_may_change": True,
    "same_frame_external_projected_occlusion_certificate_required": True,
    "external_clear_view_producer_implemented_here": True,
    "pure_modeled_OBB_projector_available": True,
    "native_ROI_and_real_scene_geometry_adapter_implemented_here": True,
    "reference_is_a_heuristic_not_statistical_full_visibility_proof": True,
    "motion_or_release_authorized": False,
    "projected_OBB_AABB_fast_path_retained": True,
    "overlapping_AABB_requires_same_eight_vertex_strict_hull_SAT": True,
    "projected_separation_minimum_numerical_reserve_px": 1e-6,
    "projection_numeric_domain_max_abs_coordinate_px": 1e6,
    "projection_numeric_domain_min_relative_positive_depth": 1e-6,
    "float64_reserve_is_guarded_software_policy_not_interval_arithmetic_proof": True,
    "failed_projection_producer_evidence_reported": True,
}
_BASE_LOCATE = Perception.locate
_ABORT_FIELDS = ("numerical_abort", "state_abort", "payload_abort", "manipulation_abort",
                 "pending_replan", "driver_fault")
CERTIFICATE_SCOPE = "declared_modeled_robot_static_and_observed_ground_neighbors_only"


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.floating)):
        raise ValueError("Finite real scalar required")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Finite real scalar required")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _receipt_facts(record, color):
    if not isinstance(record, Mapping) or record.get("target_color") != color or record.get("success") is not True:
        raise ValueError("The same target must have completed its task")
    attempts = record.get("attempts")
    if not isinstance(attempts, list) or not attempts or not isinstance(attempts[-1], Mapping):
        raise ValueError("Completed native attempt record required")
    last = attempts[-1]
    if not all(last.get(key) is True for key in
               ("success", "controller_success", "visual_verification_success")):
        raise ValueError("Both native controller and visual postcondition must pass")
    visual = last.get("final_visual_estimate_xy")
    if not isinstance(visual, (tuple, list)) or len(visual) != 2:
        raise ValueError("Actual final native RGB estimate is required")
    # Deliberately whitelist visual/software facts. The record's truth XY/Z
    # and final_state fields are never read, copied, hashed, or inferred.
    return {"color": color, "success": True, "attempt_count": len(attempts),
        "last_attempt": last.get("attempt"), "controller_success": True,
        "visual_verification_success": True,
        "final_visual_estimate_xy": [_number(item) for item in visual]}


@dataclass
class CompletedPlacementReceipt:
    mission_token: object
    mission_scope_id: str
    color: str
    record: Mapping
    last_attempt_object: Mapping
    facts: dict
    attempted: bool = False


def issue_completed_placement_receipt(record, *, mission_token, mission_scope_id,
                                      color, postcondition_source):
    """Caller binds the completed native result to its exact mission object.

    ``postcondition_source`` must come from the caller's actual RGB branch;
    success flags alone cannot distinguish a no-render truth postcondition.
    No transport registration, hardware sensing, or visibility is inferred.
    """
    if (mission_token is None or color not in COLORS or not isinstance(mission_scope_id, str)
            or not mission_scope_id or postcondition_source != "native_fixed_RGB_visual_postcondition"):
        raise ValueError("Explicit completed RGB mission identity/source is required")
    facts = _receipt_facts(record, color)
    return CompletedPlacementReceipt(mission_token, mission_scope_id, color, record,
                                     record["attempts"][-1], facts)


def _context(reader):
    context = reader()
    if not isinstance(context, Mapping):
        raise ValueError("Actual robot/task context is required")
    if (context.get("phase") != "completed_placement_reference"
            or context.get("perception_mode") != "rgb"
            or context.get("holding") is not False or context.get("carry_registration") is not None
            or context.get("active_pick") is not False or context.get("active_place") is not False
            or context.get("active_carry") is not False or context.get("arm_compact") is not True
            or context.get("gripper_open") is not True or context.get("wheels_stopped") is not True
            or context.get("navigation_blocked") is not False
            or any(key not in context or context[key] is not None for key in _ABORT_FIELDS)
            or not isinstance(context.get("robot_snapshot"), str) or not context["robot_snapshot"]):
        raise ValueError("Ground reference is forbidden in active, held, unsafe or unknown state")
    grip = context.get("gripper_qpos_m")
    wheels = context.get("wheel_commands")
    if (_number(context.get("gripper_command")) != 0.
            or not isinstance(grip, (tuple, list)) or len(grip) != 2
            or any(abs(_number(item)) > .002 for item in grip)
            or not isinstance(wheels, (tuple, list)) or len(wheels) != 4
            or any(_number(item) != 0. for item in wheels)):
        raise ValueError("Open measured jaw and zero wheel commands are required")
    return deepcopy(dict(context))


def renderer_camera_readback(env):
    """Read the ALREADY rendered camera; never call cam_pose/update_scene."""
    eyes = env.renderer.scene.camera
    if len(eyes) != 2:
        raise ValueError("Actual rendered mono eye pair is required")
    if any(bool(getattr(eye, "orthographic", False)) for eye in eyes):
        raise ValueError("Original native pinhole projection does not certify an orthographic camera")
    position = .5 * (np.asarray(eyes[0].pos, float) + np.asarray(eyes[1].pos, float))
    forward, up = np.asarray(eyes[0].forward, float), np.asarray(eyes[0].up, float)
    z = -forward / np.linalg.norm(forward)
    y = up - float(up @ z) * z
    y = y / np.linalg.norm(y)
    rotation = np.stack((np.cross(y, z), y, z))
    near, top = _number(eyes[0].frustum_near), _number(eyes[0].frustum_top)
    if near <= 0. or top <= 0.:
        raise ValueError("Actual rendered perspective frustum is invalid")
    fovy = math.degrees(2. * math.atan(top / near))
    position, rotation = np.asarray(position, float), np.asarray(rotation, float)
    if (position.shape != (3,) or rotation.shape != (3, 3)
            or not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation))
            or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0., atol=1e-7)):
        raise ValueError("Actual renderer camera pose is invalid")
    facts = {"source": "actual_cached_renderer_scene_camera_readback", "position_m": position.tolist(),
        "world_to_camera_R": rotation.tolist(), "fovy_deg": _number(fovy),
        "f_px": _number(env.f_px), "cx": _number(env.cx), "cy": _number(env.cy)}
    if not 0. < facts["fovy_deg"] < 180. or facts["f_px"] <= 0.:
        raise ValueError("Actual renderer projection is invalid")
    return {**facts, "sha256": _digest(facts)}


def original_measurement_and_roi(env, frame, color, *, metadata, native_perception=None, accounting=None):
    """Capture ROI from the SAME original base mask/detector invocation.

    A tiny local receiver captures ONE existing detector return and delegates
    its coordinate projection to the same original perception. It does not
    replace or mutate any method on the real perception. The original locate
    function receives these two delegates, so no locate fallback/area gate runs.
    One EXTRA mask evaluation is then honestly counted and independently
    reproduces the known original detector pixel centroid/area bitwise before
    its all-foreground bounding box may certify an unobscured scene.
    """
    base = Perception(env) if native_perception is None else native_perception
    if getattr(base, "env", None) is not env:
        raise ValueError("The original detector must belong to this actual RGB environment")
    method = getattr(base.detect_pixel, "__func__", None)
    projection = getattr(base.pixel_to_plane, "__func__", None)
    if projection is not Perception.pixel_to_plane:
        raise ValueError("Unknown native projection implementation")
    if method is Perception.detect_pixel:
        detector_kind, filename = "original_base", "perception.py"
    elif (getattr(method, "__module__", None) == "main_v2"
            and getattr(method, "__qualname__", None) == "V2Perception.detect_pixel"):
        detector_kind, filename = "original_V2_blue", "main_v2.py"
    else:
        raise ValueError("Unknown or replaced native pixel detector")
    root = Path(__file__).resolve().parent
    protocol = json.loads((root / "output/research/ub4_r5/paired_holdout/protocol.json").read_text(encoding="utf-8"))
    expected = protocol["source_sha256"][filename]
    actual_path = Path(inspect.getsourcefile(method)).resolve()
    if actual_path != root / filename or hashlib.sha256(actual_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Original native detector source identity changed")
    detections = []
    def capture_detect(rgb, requested_color):
        result = base.detect_pixel(rgb, requested_color)
        detections.append((rgb, requested_color, result))
        return result
    receiver = SimpleNamespace(detect_pixel=capture_detect, pixel_to_plane=base.pixel_to_plane)
    if accounting is not None:
        accounting["extra_low_level_locate_count"] += 1
    raw = _BASE_LOCATE(receiver, frame, color, plane_z=POSTPLACEMENT_EPOCH_POLICY["ground_projection_plane_z_m"])
    if len(detections) != 1 or detections[0][0] is not frame or detections[0][1] != color:
        raise ValueError("Original native pixel detector did not run exactly once on this frame")
    if raw is None:
        if detections[0][2] is not None:
            raise ValueError("Native missing result and detector disagree")
        return None, None
    if not isinstance(raw, (tuple, list)) or len(raw) != 3 or detections[0][2] is None:
        raise ValueError("Original base locate/detector result is malformed")
    u, v, area = (_number(value) for value in detections[0][2])
    if area != _number(raw[2]):
        raise ValueError("Original base detector and locate area disagree")
    if accounting is not None:
        accounting["extra_mask_evaluations"] += 1
    if detector_kind == "original_V2_blue" and color == "blue":
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.asarray((90, 60, 60), np.uint8), np.asarray((140, 255, 255), np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    else:
        mask = Perception._color_mask(base, frame, color)
    if type(mask) is not np.ndarray or mask.dtype != np.uint8 or mask.shape != frame.shape[:2]:
        raise ValueError("Original native color mask is malformed")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if detector_kind == "original_V2_blue" and color == "blue":
        candidates = [contour for contour in contours if MIN_BLOB_AREA <= cv2.contourArea(contour) <= 800.]
    else:
        candidates = [contour for contour in contours if cv2.contourArea(contour) >= MIN_BLOB_AREA]
    if not candidates:
        raise ValueError("Extra native-mask reconstruction did not reproduce a contour")
    selected = max(candidates, key=cv2.contourArea)
    moments = cv2.moments(selected)
    reproduced = (moments["m10"] / max(moments["m00"], 1e-6),
        moments["m01"] / max(moments["m00"], 1e-6), float(cv2.contourArea(selected)))
    if reproduced != (u, v, area):
        raise ValueError("Extra same-frame mask did not reproduce the original detector centroid/area exactly")
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError("Native detected contour has an empty original mask")
    roi = {"source": "same_original_native_color_segmentation", "target_color": color,
        "frame_sha256": metadata["sha256"], "timestamp_s": metadata["timestamp_s"],
        "bbox_px": [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())],
        "centroid_px": [u, v], "native_area_px": area,
        "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
        "bbox_scope": "all_foreground_pixels_superset_of_original_largest_contour",
        "additional_color_segmentations": 1, "additional_detector_calls": 0,
        "extra_mask_evaluations": 1, "native_detector_kind": detector_kind,
        "native_detector_source_sha256": expected, "reconstructed_pixel_result_bitwise_equal": True}
    return raw, roi


def _projected_hull_separation(vertices, roi):
    """Conservative float64 separation of one projected OBB and full ROI.

    A perspective projection of a convex OBB entirely in front of the camera
    is the convex hull of its eight projected vertices. All 28 vertex-pair
    normals (including every possible hull-edge normal) supply candidate
    axes; EVERY axis test uses ALL eight input vertices. Hull ordering cannot
    discard an extreme vertex. The rectangle's two axes are also tested.
    Touching and gaps within the explicit numerical
    reserve reject. The bounded coordinate/depth domain and scale-dependent
    reserve are an explicit conservative software policy, not an interval-
    arithmetic error proof for arbitrary real input magnitudes. This is
    instantaneous modeled geometry, not visibility completeness or calibrated
    uncertainty.
    """
    points = np.asarray(vertices, dtype=np.float64)
    rectangle = np.asarray(roi, dtype=np.float64)
    result = {"passed": False, "algorithm": "same_8_projected_OBB_vertices_vs_full_native_ROI_strict_SAT_float64_v1",
        "all_eight_vertices_used_for_axis_extrema": True, "axis_norm_is_one": True,
        "numerical_reserve_is_not_a_physical_or_visibility_threshold": True}
    if (points.shape != (8, 2) or rectangle.shape != (4,)
            or not np.all(np.isfinite(points)) or not np.all(np.isfinite(rectangle))
            or np.max(np.abs(points)) > 1e6 or np.max(np.abs(rectangle)) > 1e6
            or rectangle[0] >= rectangle[2] or rectangle[1] >= rectangle[3]):
        return {**result, "reason": "nonfinite_or_malformed_projected_hull_or_ROI"}
    origin = .5 * rectangle[:2] + .5 * rectangle[2:]
    centered = points - origin
    coordinate_scale = max(1., float(np.max(np.abs(points))), float(np.max(np.abs(rectangle))))
    extent = float(np.max(np.ptp(centered, axis=0)))
    reserve = max(1e-6, 4096. * np.finfo(np.float64).eps * coordinate_scale)
    if not np.all(np.isfinite(centered)) or not math.isfinite(extent) or extent <= reserve:
        return {**result, "reason": "degenerate_or_numerically_unresolved_projected_hull"}
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    twice_area = max(abs(float(cross(centered[i], centered[j], centered[k])))
        for i in range(8) for j in range(i + 1, 8) for k in range(j + 1, 8))
    if not math.isfinite(twice_area) or twice_area <= 2. * reserve * extent:
        return {**result, "reason": "numerically_unresolved_projected_hull_area"}
    box = np.array([[rectangle[0], rectangle[1]], [rectangle[2], rectangle[1]],
                    [rectangle[2], rectangle[3]], [rectangle[0], rectangle[3]]], dtype=np.float64) - origin
    axes = [(np.array([1., 0.]), extent), (np.array([0., 1.]), extent)]
    for i in range(8):
        for j in range(i + 1, 8):
            edge = centered[j] - centered[i]
            length = float(np.linalg.norm(edge))
            if not math.isfinite(length) or length <= reserve:
                continue
            axes.append((np.array([-edge[1], edge[0]]) / length, length))
    evidence = []
    for axis, edge_length in axes:
        # Centered dot products reduce cancellation. A small edge increases the
        # reserve instead of silently treating an ill-conditioned axis as exact.
        axis_reserve = max(reserve, 4096. * np.finfo(np.float64).eps * coordinate_scale * (1. + extent / edge_length))
        if not math.isfinite(axis_reserve) or not np.all(np.isfinite(axis)):
            continue
        a, b = centered @ axis, box @ axis
        gap = max(float(b.min() - a.max()), float(a.min() - b.max()))
        if not math.isfinite(gap):
            continue
        evidence.append({"unit_normal_axis": axis.tolist(), "axis_norm": float(np.linalg.norm(axis)),
            "strict_separating_gap_px": gap, "required_numerical_reserve_px": axis_reserve})
    if not evidence:
        return {**result, "reason": "no_numerically_valid_separating_axis"}
    best = max(evidence, key=lambda row: row["strict_separating_gap_px"] - row["required_numerical_reserve_px"])
    passed = best["strict_separating_gap_px"] > best["required_numerical_reserve_px"]
    return {**result, "passed": bool(passed), "reason": "strict_projected_hull_ROI_separation" if passed else "projected_hull_touches_overlaps_or_gap_within_numerical_reserve",
        "original_projected_OBB_vertices_px": points.tolist(), "separating_axis": best,
        "candidate_axis_policy": "all_28_vertex_pair_normals_plus_rectangle_XY",
        "tested_axis_count": len(evidence), "minimum_numerical_reserve_px": reserve}


def certify_modeled_projection_clear(*, frame_sha256, frame_shape, timestamp_s,
        camera_id, renderer_camera, target_color, native_roi, occluders,
        required_occluder_names, coverage_id, declared_background=()):
    """Pure conservative screen-space separation of declared modeled OBBs.

    Inputs are actual renderer camera readback, one ORIGINAL segmentation's
    bbox/centroid and robot-proprioception FK/known static OBBs. This function
    cannot obtain or validate those producers. It never accepts free-object
    transforms as geometry, and proves nothing about unmodeled occluders,
    object self-occlusion, illumination or completeness of a colored region.
    All OBB corners must have strictly positive camera depth. Original AABB
    separation remains a fast path. Otherwise the SAME eight vertices must
    strictly separate from the FULL native-mask ROI, with a numerical reserve.
    """
    result = {"passed": False, "reason": None,
        "visibility_scope": CERTIFICATE_SCOPE,
        "full_visibility_proven": False, "statistical_visibility_guarantee": False,
        "projection_inputs": deepcopy({"frame_sha256": frame_sha256, "frame_shape": frame_shape,
            "timestamp_s": timestamp_s, "camera_id": camera_id, "renderer_camera": renderer_camera,
            "target_color": target_color, "native_roi": native_roi, "occluders": occluders,
            "required_occluder_names": required_occluder_names, "coverage_id": coverage_id,
            "declared_background": declared_background})}
    projections, rejections = [], []
    try:
        if (target_color not in COLORS or not isinstance(camera_id, str) or not camera_id
                or not isinstance(frame_sha256, str) or len(frame_sha256) != 64
                or any(character not in "0123456789abcdef" for character in frame_sha256)
                or not isinstance(frame_shape, (tuple, list)) or len(frame_shape) != 3
                or any(type(item) is not int for item in frame_shape)
                or min(frame_shape[:2]) <= 0 or frame_shape[2] != 3
                or not isinstance(coverage_id, str) or not coverage_id):
            raise ValueError("Explicit actual frame, target and modeled-coverage identity required")
        stamp = _number(timestamp_s)
        if stamp < 0. or not isinstance(renderer_camera, Mapping):
            raise ValueError("Actual renderer camera/time required")
        facts = {key: deepcopy(value) for key, value in renderer_camera.items() if key != "sha256"}
        if (facts.get("source") != "actual_cached_renderer_scene_camera_readback"
                or renderer_camera.get("sha256") != _digest(facts)):
            raise ValueError("Scene camera declarations cannot replace renderer camera readback")
        camera_pos = np.asarray(facts.get("position_m"), float)
        camera_R = np.asarray(facts.get("world_to_camera_R"), float)
        if (camera_pos.shape != (3,) or camera_R.shape != (3, 3)
                or not np.all(np.isfinite(camera_pos)) or not np.all(np.isfinite(camera_R))
                or not np.allclose(camera_R @ camera_R.T, np.eye(3), atol=1e-7, rtol=0.)):
            raise ValueError("Invalid renderer camera pose")
        focal, cx, cy = (_number(facts.get(key)) for key in ("f_px", "cx", "cy"))
        if focal <= 0. or not 0. < _number(facts.get("fovy_deg")) < 180.:
            raise ValueError("Invalid renderer camera projection")
        if (not isinstance(native_roi, Mapping) or native_roi.get("source") != "same_original_native_color_segmentation"
                or native_roi.get("target_color") != target_color
                or native_roi.get("frame_sha256") != frame_sha256
                or native_roi.get("timestamp_s") != stamp):
            raise ValueError("Object ROI must come from this same original native segmentation")
        bbox = [_number(value) for value in native_roi.get("bbox_px", ())]
        centroid = [_number(value) for value in native_roi.get("centroid_px", ())]
        if (len(bbox) != 4 or len(centroid) != 2 or not 0. <= bbox[0] <= centroid[0] <= bbox[2] < frame_shape[1]
                or not 0. <= bbox[1] <= centroid[1] <= bbox[3] < frame_shape[0]
                or bbox[0] == bbox[2] or bbox[1] == bbox[3]):
            raise ValueError("Same-frame native ROI is invalid or outside the image")
        if (not isinstance(required_occluder_names, (tuple, list)) or not required_occluder_names
                or any(not isinstance(name, str) or not name for name in required_occluder_names)
                or len(set(required_occluder_names)) != len(required_occluder_names)
                or not isinstance(occluders, (tuple, list))):
            raise ValueError("Explicit finite modeled robot/static geometry coverage is required")
        names = [item.get("name") if isinstance(item, Mapping) else None for item in occluders]
        if len(names) != len(set(names)) or set(names) != set(required_occluder_names):
            raise ValueError("Declared modeled occluder coverage is incomplete or duplicated")
        background_names = []
        for item in declared_background:
            if (not isinstance(item, Mapping) or item.get("kind") not in ("known_floor_background", "known_visual_support_marker_background")
                    or item.get("source") != "known_static_model_geometry"
                    or not isinstance(item.get("name"), str) or not item["name"]):
                raise ValueError("Only explicitly known floor/visual-marker backgrounds may be excluded")
            background_names.append(item["name"])
        if len(background_names) != len(set(background_names)) or set(background_names) & set(names):
            raise ValueError("Background and occluder coverage identities overlap or duplicate")
        for geometry in occluders:
            category = geometry.get("category")
            expected_source = {"robot": "robot_proprioception_FK", "static_obstacle": "known_static_model_geometry",
                "observed_neighbor": "qualified_RGB_ground_observation_upright_envelope"}.get(category)
            if expected_source is None or geometry.get("source") != expected_source:
                raise ValueError("Unknown or free-object truth geometry is forbidden")
            center = np.asarray(geometry.get("center_world_m"), float)
            rotation = np.asarray(geometry.get("rotation_world"), float)
            half = np.asarray(geometry.get("half_size_m"), float)
            if (center.shape != (3,) or rotation.shape != (3, 3) or half.shape != (3,)
                    or not all(np.all(np.isfinite(value)) for value in (center, rotation, half))
                    or np.any(half <= 0.) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7, rtol=0.)):
                raise ValueError("Finite modeled OBB pose/half-extents required")
            corners = np.asarray(list(product((-1., 1.), repeat=3))) * half
            world = corners @ rotation.T + center
            camera = (world - camera_pos) @ camera_R.T
            depth = -camera[:, 2]
            depth_scale = max(1., float(np.max(np.abs(camera))))
            if (not np.all(np.isfinite(camera)) or not np.all(depth > 0.)
                    or float(np.min(depth)) < 1e-6 * depth_scale):
                raise ValueError("All modeled OBB vertices need bounded strictly positive camera depth")
            pixels = np.column_stack((cx + focal * camera[:, 0] / depth,
                                      cy - focal * camera[:, 1] / depth))
            if not np.all(np.isfinite(pixels)) or np.max(np.abs(pixels)) > 1e6:
                raise ValueError("Modeled projected coordinates exceed the finite numerical domain")
            bounds = [float(pixels[:, 0].min()), float(pixels[:, 1].min()),
                      float(pixels[:, 0].max()), float(pixels[:, 1].max())]
            aabb_gap = max(bbox[0] - bounds[2], bounds[0] - bbox[2],
                           bbox[1] - bounds[3], bounds[1] - bbox[3])
            aabb_reserve = max(1e-6, 8192. * np.finfo(np.float64).eps *
                max(1., max(abs(value) for value in bounds + bbox)))
            # The original axis-aligned fast path remains; its added software
            # numerical reserve is conservative and uses the same unit axes.
            aabb_separated = aabb_gap > aabb_reserve
            hull = None if aabb_separated else _projected_hull_separation(pixels, bbox)
            separated = aabb_separated or hull["passed"]
            projections.append({"name": geometry["name"], "category": category,
                "bbox_px": bounds, "all_vertices_positive_depth": True,
                "projected_OBB_vertices_px": pixels.tolist(), "original_AABB_disjoint": aabb_gap > 0.,
                "AABB_fast_path_certified": aabb_separated, "AABB_unit_axis_gap_px": aabb_gap,
                "AABB_required_numerical_reserve_px": aabb_reserve,
                "projected_hull_SAT": hull, "object_ROI_disjoint": bool(separated)})
            if not separated:
                rejections.append("Modeled robot/static projected OBB hull overlaps, touches or is numerically unresolved at object ROI: " + geometry["name"])
        proof = {"frame_sha256": frame_sha256, "frame_shape": list(frame_shape), "timestamp_s": stamp,
            "camera_id": camera_id, "renderer_camera_sha256": renderer_camera["sha256"],
            "target_color": target_color, "native_roi": deepcopy(dict(native_roi)),
            "coverage_id": coverage_id, "required_occluder_names": list(required_occluder_names),
            "declared_background": deepcopy(list(declared_background)), "projections": projections}
        result["projection_proof"] = proof
        result["validated_geometry_count"] = len(projections)
        if rejections:
            raise ValueError("; ".join(rejections))
        result.update(passed=True, kind="same_frame_robot_and_static_projected_occlusion_clear",
            target_color=target_color, timestamp_s=stamp, frame_sha256=frame_sha256,
            camera_id=camera_id, renderer_camera_sha256=renderer_camera["sha256"],
            robot_projection_clear=True, static_obstacle_projection_clear=True,
            source="observed_scene_and_robot_projection_not_object_world_truth",
            algorithm_id="strict_positive_depth_same_OBB_AABB_or_full_vertex_hull_ROI_separation_v2",
            evidence_id=_digest(proof), projection_proof=proof,
            projection_inputs={"frame_sha256": frame_sha256, "frame_shape": list(frame_shape), "timestamp_s": stamp,
                "camera_id": camera_id, "renderer_camera": deepcopy(dict(renderer_camera)), "target_color": target_color,
                "native_roi": deepcopy(dict(native_roi)), "occluders": deepcopy(list(occluders)),
                "required_occluder_names": list(required_occluder_names), "coverage_id": coverage_id,
                "declared_background": deepcopy(list(declared_background))},
            reason="only_declared_modeled_robot_and_static_OBB_projections_are_screen_disjoint")
    except (KeyError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
        result["partial_geometry_projections"] = deepcopy(projections)
        result["validated_geometry_count"] = len(projections)
    return result


def _certificate(cert, *, frame, color, stamp, camera, camera_id, native_roi=None):
    if not isinstance(cert, Mapping):
        raise ValueError("An external same-frame clear-view certificate is mandatory")
    expected = {"kind": "same_frame_robot_and_static_projected_occlusion_clear",
        "target_color": color, "timestamp_s": stamp, "frame_sha256": frame,
        "camera_id": camera_id, "renderer_camera_sha256": camera["sha256"],
        "robot_projection_clear": True, "static_obstacle_projection_clear": True,
        "visibility_scope": CERTIFICATE_SCOPE,
        "full_visibility_proven": False,
        "source": "observed_scene_and_robot_projection_not_object_world_truth"}
    if (cert.get("passed") is not True or any(cert.get(key) != value for key, value in expected.items())
            or any(cert.get(key) is not True for key in
                   ("robot_projection_clear", "static_obstacle_projection_clear"))
            or cert.get("full_visibility_proven") is not False
            or not isinstance(cert.get("evidence_id"), str) or not cert["evidence_id"]
            or not isinstance(cert.get("algorithm_id"), str) or not cert["algorithm_id"]):
        raise ValueError("External clear-view evidence is missing, mismatched or inconclusive")
    inputs = cert.get("projection_inputs")
    if not isinstance(inputs, Mapping):
        raise ValueError("A True flag cannot replace the actual modeled projection producer inputs")
    recomputed = certify_modeled_projection_clear(**inputs)
    if (recomputed.get("passed") is not True or any(cert.get(key) != value for key, value in recomputed.items())
            or inputs.get("renderer_camera") != camera
            or native_roi is not None and inputs.get("native_roi") != native_roi):
        raise ValueError("Same-frame modeled projection certificate did not recompute")
    return deepcopy(dict(cert))


def propose_postplacement_epoch(env, *, receipt, expected_mission_token, color,
        previous_state, robot_context_reader, clear_view_certifier, camera_id,
        fixed_camera_declared, native_perception=None):
    """Propose one color's reference; never mutate the real reference or map.

    ``clear_view_certifier(frame, metadata)`` is an external producer for the
    exact RGB frame. No certifier implementation is supplied here. Failure
    preserves the input reference and its original timestamp, without caching
    a new coordinate. A call is not a navigation or manipulation permission.
    """
    result = {"passed": False, "state": deepcopy(previous_state), "measurement": None,
        "reason": None, "extra_render_count": 0, "extra_low_level_locate_count": 0,
        "extra_mask_evaluations": 0,
        "extra_sense_count": 0, "physics_steps_requested": 0, "object_world_pose_queries": 0,
        "motion_authorized": False, "reference_committed": False, "module_import_installs_hooks": False,
        "statistical_full_visibility_proof_claimed": False, "policy": deepcopy(POSTPLACEMENT_EPOCH_POLICY)}
    try:
        if (not isinstance(receipt, CompletedPlacementReceipt) or receipt.attempted
                or receipt.mission_token is not expected_mission_token or receipt.color != color
                or color not in COLORS or receipt.record["attempts"][-1] is not receipt.last_attempt_object
                or _receipt_facts(receipt.record, color) != receipt.facts):
            raise ValueError("Same completed mission/target receipt is absent, changed or already attempted")
        if (not isinstance(previous_state, Mapping) or previous_state.get("color") != color
                or not callable(robot_context_reader) or not callable(clear_view_certifier)
                or not isinstance(camera_id, str) or not camera_id or fixed_camera_declared is not True):
            raise ValueError("Explicit fixed camera, prior same-color state and certifier are required")
        before = _context(robot_context_reader)
        stamp = _number(env.data.time)
        if stamp < 0.:
            raise ValueError("Nonnegative simulation measurement time required")
        # The token is consumed before acquisition: a miss cannot become an
        # unbounded render/search loop under the same completed mission.
        receipt.attempted = True
        result["extra_render_count"] += 1
        rgb = env.render()
        if (type(rgb) is not np.ndarray or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or min(rgb.shape[:2]) <= 0):
            raise ValueError("One actual RGB uint8 frame is required")
        camera = renderer_camera_readback(env)
        frame_sha = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        frame_meta = {"sha256": frame_sha, "shape": list(rgb.shape), "timestamp_s": stamp,
            "camera_id": camera_id, "renderer_camera": camera, "target_color": color,
            "mission_scope_id": receipt.mission_scope_id,
            "frame_id": receipt.mission_scope_id + ":postplacement_epoch:" + color}
        result["frame"] = deepcopy(frame_meta)
        frame_input = rgb.copy()
        frame_input.setflags(write=False)
        # A fresh base instance bypasses all active mixin/fallback methods.
        # detect_pixel and pixel_to_plane remain the original native methods.
        raw, native_roi = original_measurement_and_roi(env, frame_input, color, metadata=frame_meta,
                                                      native_perception=native_perception, accounting=result)
        result["native_result"] = None if raw is None else [_number(item) for item in raw]
        if raw is None:
            raise ValueError("Native same-frame detection is missing; original reference retained")
        if not isinstance(raw, (tuple, list)) or len(raw) != 3:
            raise ValueError("Native locate result is malformed")
        frame_meta["native_roi"] = deepcopy(native_roi)
        result["frame"] = deepcopy(frame_meta)
        certificate = clear_view_certifier(frame_input, deepcopy(frame_meta))
        # Preserve the actual producer's failure reason/inputs before the strict
        # consumer can fold it into a generic missing/mismatched certificate.
        result["clear_view_producer_certificate"] = deepcopy(certificate)
        # Certification receives the same immutable frame bytes and its actual
        # camera/time identity. Its own producer still needs separate validation.
        if hashlib.sha256(np.ascontiguousarray(frame_input).tobytes()).hexdigest() != frame_sha:
            raise ValueError("Certificate producer changed the RGB frame")
        certificate = _certificate(certificate, frame=frame_sha, color=color, stamp=stamp,
                                   camera=camera, camera_id=camera_id, native_roi=native_roi)
        if (_number(env.data.time) != stamp or _context(robot_context_reader) != before
                or renderer_camera_readback(env) != camera
                or receipt.mission_token is not expected_mission_token or receipt.color != color
                or _receipt_facts(receipt.record, color) != receipt.facts
                or receipt.record["attempts"][-1] is not receipt.last_attempt_object):
            raise ValueError("Robot, mission, camera or time changed during the reference acquisition")
        scope = receipt.mission_scope_id + ":placed_ground_epoch:" + color
        measurement = native_measurement(color, raw[:2], raw[2], stamp,
            camera_id=camera_id, plane_z_m=POSTPLACEMENT_EPOCH_POLICY["ground_projection_plane_z_m"], scope_id=scope)
        measurement.update(measurement_id=frame_meta["frame_id"], frame_sha256=frame_sha,
            frame_shape=list(rgb.shape), measurement_producer="one_additional_render_original_base_locate_no_fallback",
            additional_render_count=1, original_locate_calls=1, extra_mask_evaluations=1,
            renderer_camera_sha256=camera["sha256"])
        context = {"phase": "clear_view_ground_target", "known_ground_task_object": True,
            "gripper_open": True, "active_place": False, "registered_held_color": None,
            "active_target_color": None}
        state = establish_ground_reference(measurement, now=stamp, context=context)
        # The shared helper validates/repackages only its old minimal fields.
        # Preserve this new SAME measurement's truthful extra-frame identity;
        # do not inherit its legacy "not an extra query" producer label.
        state["reference"], state["qualified"] = deepcopy(measurement), deepcopy(measurement)
        state.update(epoch_kind="completed_RGB_verified_placement_same_frame_external_clear_view",
            previous_reference=deepcopy(previous_state.get("reference")),
            completed_placement=deepcopy(receipt.facts), mission_scope_id=receipt.mission_scope_id,
            frame=frame_meta, external_clear_view_certificate=certificate,
            threshold_and_age_policy_changed=False, module_import_installs_hooks=False)
        result.update(passed=True, reason="qualified_same_frame_epoch_proposed_not_committed",
                      state=state, measurement=measurement, clear_view_certificate=certificate)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
    return result


class ModelProjectionCoverage:
    """Known scene coverage using private robot FK and explicit RGB neighbors.

    No live block qpos/xpos/geom_xpos is read or copied. A new free body,
    unsupported render shape or missing observed neighbor rejects coverage.
    The three known free cubes contribute only model dimensions and qualified
    RGB ground XY, within the existing upright-ground and 20 s domain.
    """
    def __init__(self, model):
        self.model = model
        if int(model.nmocap) != 0:
            raise ValueError("Mocap-driven geometry is outside this fixed robot/static coverage domain")
        self.robot_root = int(model.body("chassis").id)
        self.robot_bodies = {body for body in range(int(model.nbody)) if self._descendant(body, self.robot_root)}
        self.robot_joints = [joint for joint in range(int(model.njnt)) if int(model.jnt_bodyid[joint]) in self.robot_bodies]
        self.qpos_indices, self.qvel_indices = [], []
        for joint in self.robot_joints:
            kind = int(model.jnt_type[joint])
            nq, nv = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
                int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1), int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1)}[kind]
            self.qpos_indices.extend(range(int(model.jnt_qposadr[joint]), int(model.jnt_qposadr[joint]) + nq))
            self.qvel_indices.extend(range(int(model.jnt_dofadr[joint]), int(model.jnt_dofadr[joint]) + nv))
        if not self.robot_joints or len(set(self.qpos_indices)) != len(self.qpos_indices):
            raise ValueError("Robot joint coverage is missing or duplicated")
        self.free_cube_bodies = {color: int(model.body("block_" + color).id) for color in COLORS}
        for color, body in self.free_cube_bodies.items():
            joints = [joint for joint in range(int(model.njnt)) if int(model.jnt_bodyid[joint]) == body]
            if len(joints) != 1 or int(model.jnt_type[joints[0]]) != int(mujoco.mjtJoint.mjJNT_FREE):
                raise ValueError("Known ground cube must retain its known free-body identity")
        self.geometries, self.background, self.cube_geom_ids = [], [], {}
        names = []
        for geom in range(int(model.ngeom)):
            name = model.geom(geom).name
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("Every render geometry must have a unique explicit identity")
            names.append(name)
            body, kind = int(model.geom_bodyid[geom]), int(model.geom_type[geom])
            if name == "floor":
                if body != 0 or kind != int(mujoco.mjtGeom.mjGEOM_PLANE):
                    raise ValueError("Only the declared world floor may be excluded as background")
                self.background.append({"name": name, "kind": "known_floor_background", "source": "known_static_model_geometry"})
            elif name == "place_area":
                if (body != 0 or kind != int(mujoco.mjtGeom.mjGEOM_CYLINDER)
                        or int(model.geom_contype[geom]) != 0 or int(model.geom_conaffinity[geom]) != 0):
                    raise ValueError("Only the declared noncollision visual support marker is a background")
                self.background.append({"name": name, "kind": "known_visual_support_marker_background", "source": "known_static_model_geometry"})
            elif body in self.robot_bodies:
                self.geometries.append((geom, "robot", "robot_proprioception_FK"))
                self._half(geom)
            elif body in self.free_cube_bodies.values():
                color = next(color for color, value in self.free_cube_bodies.items() if value == body)
                if (name != "block_" + color + "_g" or color in self.cube_geom_ids
                        or kind != int(mujoco.mjtGeom.mjGEOM_BOX)
                        or not np.array_equal(model.geom_size[geom], np.full(3, BLOCK_HALF))):
                    raise ValueError("Unknown free-object geometry cannot enter an upright RGB envelope")
                self.cube_geom_ids[color] = geom
            elif self._static_body(body):
                self.geometries.append((geom, "static_obstacle", "known_static_model_geometry"))
                self._half(geom)
            else:
                raise ValueError("Unknown articulated/free obstacle is not a qualified scene observation: " + name)
        if set(self.cube_geom_ids) != set(COLORS) or not self.geometries:
            raise ValueError("Complete robot/static/known-cube geometry coverage required")
        self.private_data = mujoco.MjData(model)
        self.signature = self._model_signature()

    def _descendant(self, body, ancestor):
        while body != 0:
            if body == ancestor: return True
            body = int(self.model.body_parentid[body])
        return ancestor == 0

    def _static_body(self, body):
        while body != 0:
            if int(self.model.body_jntnum[body]) != 0 or int(self.model.body_mocapid[body]) >= 0: return False
            body = int(self.model.body_parentid[body])
        return True

    def _half(self, geom):
        kind, size = int(self.model.geom_type[geom]), np.asarray(self.model.geom_size[geom], float)
        if not np.all(np.isfinite(size)):
            raise ValueError("Nonfinite model geometry size")
        if kind in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
            result = size.copy()
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE): result = np.full(3, size[0])
        elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE): result = np.array([size[0], size[0], size[0] + size[1]])
        elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER): result = np.array([size[0], size[0], size[1]])
        else: raise ValueError("Unsupported/unknown render geometry cannot be projected: " + self.model.geom(geom).name)
        if np.any(result <= 0.): raise ValueError("Modeled OBB requires positive half-extents")
        return result

    def _model_signature(self):
        # No free-object world/default position is included or queried.
        allowed_bodies = [body for body in range(int(self.model.nbody)) if body in self.robot_bodies or self._static_body(body)]
        arrays = {key: np.asarray(getattr(self.model, key)) for key in
            ("body_parentid", "body_jntnum", "body_jntadr", "body_mocapid", "body_sameframe", "jnt_bodyid", "jnt_type", "jnt_qposadr", "jnt_dofadr",
             "geom_bodyid", "geom_type", "geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity")}
        arrays.update(body_pos=self.model.body_pos[allowed_bodies], body_quat=self.model.body_quat[allowed_bodies],
            robot_jnt_pos=self.model.jnt_pos[self.robot_joints], robot_jnt_axis=self.model.jnt_axis[self.robot_joints],
            robot_qpos0=self.model.qpos0[self.qpos_indices], geom_sameframe=self.model.geom_sameframe,
            site_pos=self.model.site_pos, site_quat=self.model.site_quat, site_bodyid=self.model.site_bodyid,
            site_sameframe=self.model.site_sameframe)
        return _digest({"names": [self.model.geom(index).name for index in range(int(self.model.ngeom))],
            "arrays": {key: {"shape": list(value.shape), "dtype": value.dtype.str,
                "sha256": hashlib.sha256(value.tobytes()).hexdigest()} for key, value in arrays.items()},
            "BLOCK_HALF": BLOCK_HALF})

    def snapshot(self, env):
        if env.model is not self.model or self._model_signature() != self.signature:
            raise ValueError("Projection model identity changed")
        qpos = np.asarray(env.data.qpos[self.qpos_indices], float)
        qvel = np.asarray(env.data.qvel[self.qvel_indices], float)
        if not np.all(np.isfinite(qpos)) or not np.all(np.isfinite(qvel)):
            raise ValueError("Nonfinite robot proprioception")
        return {"timestamp_s": _number(env.data.time), "qpos_indices": list(self.qpos_indices),
            "qpos": qpos.tolist(), "qvel_indices": list(self.qvel_indices), "qvel": qvel.tolist(),
            "model_sha256": self.signature,
            "scope": "robot_joints_only_no_block_free_qpos_or_live_geom_world_positions"}

    def geometry(self, snapshot, *, target_color, observed_records, now, camera_id):
        if (snapshot.get("model_sha256") != self.signature or self._model_signature() != self.signature
                or snapshot.get("qpos_indices") != self.qpos_indices or snapshot.get("qvel_indices") != self.qvel_indices
                or snapshot.get("timestamp_s") != _number(now) or target_color not in COLORS
                or not isinstance(observed_records, Mapping)):
            raise ValueError("Exact robot/time/model and explicit observed neighbor map required")
        qpos = np.asarray(snapshot.get("qpos"), float)
        if qpos.shape != (len(self.qpos_indices),) or not np.all(np.isfinite(qpos)):
            raise ValueError("Robot proprioception is malformed")
        self.private_data.qpos[self.qpos_indices] = qpos
        # Kinematics only: no mj_step, dynamics, contact, solver or live write.
        mujoco.mj_kinematics(self.model, self.private_data)
        result = [{"name": self.model.geom(geom).name, "category": category, "source": source,
            "center_world_m": self.private_data.geom_xpos[geom].tolist(),
            "rotation_world": self.private_data.geom_xmat[geom].reshape(3, 3).tolist(),
            "half_size_m": self._half(geom).tolist()} for geom, category, source in self.geometries]
        for color in COLORS:
            if color == target_color: continue
            row = observed_records.get(color)
            if (not isinstance(row, Mapping) or row.get("color") != color or row.get("source") != "fixed_rgb"
                    or row.get("camera_id") != camera_id or row.get("support_z_m") != 0.
                    or not isinstance(row.get("measurement_id"), str) or not row["measurement_id"]):
                raise ValueError("Missing or unknown RGB ground neighbor: " + color)
            age = _number(now) - _number(row.get("timestamp_s"))
            xy = row.get("xy_m")
            if not 0. <= age <= MAXIMUM_CACHED_AGE_S or not isinstance(xy, (tuple, list)) or len(xy) != 2:
                raise ValueError("Stale or malformed RGB neighbor: " + color)
            result.append({"name": "observed_ground_" + color, "category": "observed_neighbor",
                "source": "qualified_RGB_ground_observation_upright_envelope",
                "center_world_m": [_number(xy[0]), _number(xy[1]), BLOCK_HALF],
                "rotation_world": np.eye(3).tolist(),
                "half_size_m": [math.sqrt(2.) * BLOCK_HALF, math.sqrt(2.) * BLOCK_HALF, BLOCK_HALF],
                "observation_identity": {key: deepcopy(row[key]) for key in
                    ("color", "source", "timestamp_s", "measurement_id", "xy_m", "camera_id")},
                "upright_ground_domain_is_assumed_not_measured_full_SO3": True})
        return result

    def robot_tool_and_base(self, snapshot):
        self.private_data.qpos[self.qpos_indices] = np.asarray(snapshot["qpos"], float)
        mujoco.mj_kinematics(self.model, self.private_data)
        return (self.private_data.site_xpos[int(self.model.site("grip_site").id)].copy(),
                self.private_data.xpos[int(self.model.body("turret").id)].copy())


def actual_postplacement_context(env, controller, driver, *, coverage, mission_token, options):
    """Actual software/robot-state admission, no object localization query."""
    if (getattr(options, "no_render", None) is not False or getattr(env, "r6_task_context", None) is not mission_token
            or getattr(controller, "env", None) is not env or getattr(driver, "env", None) is not env
            or not callable(getattr(controller, "_r2_abort_reason", None))):
        raise ValueError("Same native RGB completed mission and actual controller/driver required")
    original_abort = controller._r2_abort_reason()
    env_aborts = {name: deepcopy(getattr(env, name, None)) for name in (
        "r2_numerical_abort_request", "state_confidence_abort_request", "state_estimation_abort_request",
        "payload_abort_request", "r6_manipulation_abort_request", "arm_tracking_abort_request",
        "r4_final_failure_recovery_abort_request", "r6_replan_request")}
    driver_aborts = {name: deepcopy(getattr(driver, name, None)) for name in
        ("_r5_bridge_abort_reason", "_speed_contract_fault")}
    if (original_abort is not None or any(value is not None for value in (*env_aborts.values(), *driver_aborts.values()))
            or getattr(driver, "_terminal_numerical_abort", False) or getattr(env, "r6_navigation_blocked", False)
            or any(getattr(controller, field, 0) != 0 for field in
                ("_r2_operation_depth", "_r2_recovery_depth", "_r4_reveal_depth"))
            or any(getattr(controller, field, None) is not None for field in
                ("_r6_retraction_token", "_r6_provisional_context", "_r6_provisional_retreat_pending"))
            or getattr(env, "r6_failed_probe_reset_scope", None) is not None):
        raise ValueError("Higher-priority, active recovery or provisional protection remains active")
    snapshot = coverage.snapshot(env)
    tool, base = coverage.robot_tool_and_base(snapshot)
    command = _number(env.data.ctrl[env.ctrl_grip])
    jaws = [_number(value) for value in env.data.qpos[env.gripper_qpos_idx]]
    wheels = [_number(env.data.ctrl[index]) for index in env.ctrl_wheels]
    operation = str(getattr(controller, "_r6_operation", "") or "")
    context = {"phase": "completed_placement_reference", "perception_mode": "rgb",
        "holding": getattr(env, "holding", None), "carry_registration": getattr(env, "_carry", "unknown"),
        "active_pick": operation.startswith("pick"), "active_place": operation.startswith("place")
            or getattr(env, "r6_active_manipulation_color", None) in COLORS,
        "active_carry": getattr(env, "_carry", None) is not None,
        "arm_compact": bool(tool[2] >= LIFT_Z - .02 and np.linalg.norm(tool[:2] - base[:2]) <= CARRY_FRONT + .035),
        "gripper_open": bool(command == 0. and len(jaws) == 2 and max(abs(value) for value in jaws) <= .002),
        "gripper_command": command, "gripper_qpos_m": jaws, "wheel_commands": wheels,
        "wheels_stopped": len(wheels) == 4 and all(value == 0. for value in wheels),
        "stop_scope": "zero_commands_after_native_successful_parking_not_a_claim_all_joint_velocities_are_zero",
        "navigation_blocked": False, "robot_snapshot": _digest(snapshot),
        "measured_robot_velocities": snapshot["qvel"], "measurement_time_s": snapshot["timestamp_s"],
        "physics_step_count": int(env._step_count), "instantaneous_no_step_scope_not_future_motion_bound": True,
        **{name: None for name in _ABORT_FIELDS}}
    _context(lambda: context)
    return context


def refresh_completed_placement_ground_epoch(env, per, controller, driver, *, record,
        mission_token, mission_scope_id, options, commit=False, coverage=None):
    """Explicit integration boundary; only ``commit=True`` writes maps.

    The owning main must call this AFTER its successful native RGB task return
    and BEFORE that exact mission context is removed. A failure keeps every
    existing color reference/map timestamp. The old mixin's zero-extra-render
    publisher/counter is deliberately not called or reused.
    """
    color = record.get("target_color") if isinstance(record, Mapping) else None
    result = {"passed": False, "reason": None, "reference_committed": False, "module_import_installs_hooks": False,
        "extra_render_count": 0, "extra_low_level_locate_count": 0, "object_world_pose_queries": 0,
        "motion_authorized": False}
    try:
        if (getattr(per, "env", None) is not env or getattr(options, "no_render", None) is not False
                or not isinstance(mission_token, dict) or mission_token.get("target_color") != color
                or env.r6_task_context is not mission_token):
            raise ValueError("Only this completed RGB mission can request its own reference epoch")
        declarations = getattr(per, "RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS", None)
        if not isinstance(declarations, Mapping) or declarations.get("known_fixed_camera") is not True:
            raise ValueError("Known fixed-camera declaration is required")
        camera_id = getattr(per, "RGB_CAMERA_ID", None)
        states, native_records = per._rgb_visibility_states, per._rgb_visibility_native_records
        maps = env.r6_observation_records
        positions = env.r6_observed_positions
        if (not all(isinstance(value, dict) for value in (states, native_records, maps, positions))
                or color not in states or maps != positions):
            raise ValueError("Existing qualified native RGB references/maps must agree")
        if mission_scope_id in getattr(per, "_rgb_postplacement_epoch_attempted_scopes", set()):
            raise ValueError("Completed mission scope already attempted its bounded reference epoch")
        old = deepcopy((states, native_records, maps, positions))
        coverage = ModelProjectionCoverage(env.model) if coverage is None else coverage
        receipt = issue_completed_placement_receipt(record, mission_token=mission_token,
            mission_scope_id=mission_scope_id, color=color, postcondition_source="native_fixed_RGB_visual_postcondition")
        before = coverage.snapshot(env)
        reader = lambda: actual_postplacement_context(env, controller, driver, coverage=coverage,
            mission_token=mission_token, options=options)
        # Validate actual compact/idle state before marking an acquisition scope.
        reader()
        if commit:
            attempted = set(getattr(per, "_rgb_postplacement_epoch_attempted_scopes", set()))
            attempted.add(mission_scope_id)
            per._rgb_postplacement_epoch_attempted_scopes = attempted
        def certificate(frame, metadata):
            if coverage.snapshot(env) != before:
                raise ValueError("Robot state/time changed from the completed-placement reference snapshot")
            geometries = coverage.geometry(before, target_color=color, observed_records=old[2],
                now=metadata["timestamp_s"], camera_id=camera_id)
            return certify_modeled_projection_clear(frame_sha256=metadata["sha256"],
                frame_shape=metadata["shape"], timestamp_s=metadata["timestamp_s"], camera_id=camera_id,
                renderer_camera=metadata["renderer_camera"], target_color=color, native_roi=metadata["native_roi"],
                occluders=geometries, required_occluder_names=[item["name"] for item in geometries],
                coverage_id=coverage.signature, declared_background=coverage.background)
        result = propose_postplacement_epoch(env, receipt=receipt, expected_mission_token=mission_token,
            color=color, previous_state=old[0][color], robot_context_reader=reader,
            clear_view_certifier=certificate, camera_id=camera_id, fixed_camera_declared=True,
            native_perception=per)
        result["actual_model_coverage_adapter_used"] = True
        result["robot_only_snapshot"] = before
        if not result["passed"]:
            return result
        row = {"color": color, "xy_m": list(result["measurement"]["xy_m"]),
            "timestamp_s": result["measurement"]["timestamp_s"], "source": "fixed_rgb", "support_z_m": 0.,
            "is_new_measurement": True, "measurement_id": result["measurement"]["measurement_id"],
            "area_px": result["measurement"]["area_px"], "camera_id": camera_id,
            "projection_plane_z_m": .06, "visibility_scope_id": result["measurement"]["scope_id"],
            "reference_area_px": result["measurement"]["area_px"],
            "reference_timestamp_s": result["measurement"]["timestamp_s"], "area_fraction_of_reference": 1.,
            "measurement_context": "completed_RGB_placement_new_ground_epoch",
            "no_extra_render_sense_or_object_pose_queries": False,
            "additional_render_count": 1, "original_base_locate_calls": 1, "additional_object_pose_queries": 0,
            "extra_mask_evaluations": 1,
            "native_fallback_used": False, "RGB_frame_sha256": result["frame"]["sha256"],
            "reference_is_heuristic_not_full_visibility_proof": True,
            "clear_view_evidence_id": result["clear_view_certificate"]["evidence_id"]}
        result["observation_record"] = row
        if commit:
            if (env.r6_task_context is not mission_token or coverage.snapshot(env) != before
                    or (per._rgb_visibility_states, per._rgb_visibility_native_records,
                        env.r6_observation_records, env.r6_observed_positions) != old):
                raise ValueError("Mission, robot or reference/map changed before atomic epoch commit")
            reader()
            new_states, new_native, new_maps, new_positions = deepcopy(old)
            new_states[color], new_native[color] = deepcopy(result["state"]), deepcopy(row)
            new_maps[color], new_positions[color] = deepcopy(row), deepcopy(row)
            per._rgb_visibility_states, per._rgb_visibility_native_records = new_states, new_native
            env.r6_observation_records, env.r6_observed_positions = new_maps, new_positions
            result["reference_committed"] = True
            result["reason"] = "qualified_same_frame_completed_placement_epoch_committed"
        return result
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        result.update(passed=False, reason=str(exc), reference_committed=False)
        return result


def apply_completed_placement_epoch(env, per, ctrl, driver, options, target, mission_context, record):
    """Opt-in owning-entry seam, never installed merely by importing this file.

    It cannot change task success, run recovery, move the base/arm or lower a
    gate. The original native task result must already be successful. Only the
    own-color reference and synchronized native map records may be replaced.
    """
    report = getattr(per, "_rgb_postplacement_epoch_report", None)
    if report is None:
        report = {"counts": {"requests": 0, "commits": 0, "rejections": 0,
            "extra_render_calls": 0, "original_base_locate_calls": 0, "extra_mask_evaluations": 0}, "events": []}
        per._rgb_postplacement_epoch_report = report
    report["counts"]["requests"] += 1
    result = {"passed": False, "reference_committed": False, "extra_render_count": 0,
        "extra_low_level_locate_count": 0, "motion_authorized": False, "reason": None}
    try:
        if (target not in COLORS or not isinstance(record, Mapping) or record.get("target_color") != target
                or not isinstance(mission_context, dict) or mission_context.get("target_color") != target
                or getattr(env, "r6_task_context", None) is not mission_context):
            raise ValueError("Completed task, target and current mission identity must match")
        trial = record.get("trial")
        if type(trial) is not int or trial < 1:
            raise ValueError("Native trial identity is required for the reference epoch")
        result = refresh_completed_placement_ground_epoch(env, per, ctrl, driver, record=record,
            mission_token=mission_context, mission_scope_id=f"native_trial_{trial}_completed_{target}",
            options=options, commit=True)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
    report["counts"]["extra_render_calls"] += result.get("extra_render_count", 0)
    report["counts"]["original_base_locate_calls"] += result.get("extra_low_level_locate_count", 0)
    report["counts"].setdefault("extra_mask_evaluations", 0)
    report["counts"]["extra_mask_evaluations"] += result.get("extra_mask_evaluations", 0)
    report["counts"]["commits" if result.get("reference_committed") is True else "rejections"] += 1
    try:
        event_stamp = _number(env.data.time)
    except (AttributeError, TypeError, ValueError):
        event_stamp = None
    report["events"].append({"target_color": target, "time_s": event_stamp,
        "diagnostic_time_invalid": event_stamp is None,
        "passed": result.get("passed") is True, "reference_committed": result.get("reference_committed") is True,
        "reason": result.get("reason"), "extra_render_count": result.get("extra_render_count", 0),
        "original_base_locate_count": result.get("extra_low_level_locate_count", 0),
        "extra_mask_evaluations": result.get("extra_mask_evaluations", 0),
        "measurement_id": (result.get("observation_record") or {}).get("measurement_id"),
        "area_px": (result.get("observation_record") or {}).get("area_px"),
        "clear_view_evidence_id": (result.get("clear_view_certificate") or {}).get("evidence_id"),
        "clear_view_producer_certificate": deepcopy(result.get("clear_view_producer_certificate")),
        "snapshot_velocities": (result.get("robot_only_snapshot") or {}).get("qvel"),
        "visibility_scope": "declared_robot_static_and_RGB_upright_neighbor_envelopes_only",
        "postcondition_task_success_overridden": False, "future_motion_bound_claimed": False})
    del report["events"][:-128]
    result["explicit_entry_invoked"] = True
    return result


def postplacement_epoch_summary(per):
    report = getattr(per, "_rgb_postplacement_epoch_report", {"counts": {
        "requests": 0, "commits": 0, "rejections": 0, "extra_render_calls": 0,
        "original_base_locate_calls": 0, "extra_mask_evaluations": 0}, "events": []})
    return {"policy": deepcopy(POSTPLACEMENT_EPOCH_POLICY), **deepcopy(report),
        "source": "one_additional_RGB_frame_original_base_locate_no_fallback",
        "no_extra_render_claimed": False, "area_fraction_threshold_changed": False,
        "cached_age_limit_changed": False, "object_world_positions_used_for_control": False,
        "ground_neighbor_domain": "known_upright_cubes_on_floor_from_qualified_RGB; not_full_SO3_estimation",
        "marker_is_background_not_a_physical_4mm_support": True,
        "projection_certificate_scope": "declared_robot_static_and_observed_ground_neighbor_envelopes_at_one_instant",
        "full_visibility_or_statistical_motion_bound_claimed": False,
        "physics_steps_requested_by_component": 0, "motion_authorized_by_component": False}
