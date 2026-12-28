"""R6 manipulator geometry, with private FK and explicit observed objects.

This module never steps physics, reads an object's simulated position, changes
the model, or writes the live MjData. Distances use the actual MJCF collision
geometries (visual finger boxes and touch sites are not collision shapes).
``check_path`` certifies the supplied joint polyline, not unknown servo motion.
An escape certificate is deliberately labelled sampled and still needs the
runtime guard's per-step contact/force checks.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import mujoco
import numpy as np

from config import BLOCK_HALF, LIFT_Z, PLACE_DISC_TOP, PLACE_RELEASE_CLEARANCE

GRASP_TOOL_Z = .0435
PLACE_TOOL_Z = PLACE_DISC_TOP + BLOCK_HALF + PLACE_RELEASE_CLEARANCE
HAND_GEOMS = ("wrist_joint_g", "wrist_g", "palm_g",
              "finger_left_pad_g", "finger_right_pad_g")
PAD_GEOMS = frozenset(("finger_left_pad_g", "finger_right_pad_g"))
ARM_GEOMS = ("shoulder_g", "link1_g", "elbow_g", "link2_g")
COLORS = ("red", "blue", "yellow")
UNKNOWN_UPRIGHT_CUBE_YAW_ENVELOPE_POLICY = "upright_all_yaw_cylinder_support_projection_lower_bound_v1"
_EPS = 1e-9


def _vector(value, length, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(name + " must contain exactly finite numbers")
    return result.copy()


def _rotation(value, name):
    result = np.asarray(value, dtype=float)
    if (result.shape != (3, 3) or not np.all(np.isfinite(result)) or
            not np.allclose(result.T @ result, np.eye(3), atol=1e-7, rtol=0.) or
            not math.isclose(float(np.linalg.det(result)), 1., abs_tol=1e-7)):
        raise ValueError(name + " must be a proper rotation")
    return result.copy()


def _nonnegative(value, name):
    result = float(value)
    if not math.isfinite(result) or result < 0.:
        raise ValueError(name + " must be finite and nonnegative")
    return result


def _quaternion(value):
    result = _vector(value, 4, "chassis quaternion")
    norm = float(np.linalg.norm(result))
    if norm < 1e-9:
        raise ValueError("zero chassis quaternion")
    return result / norm


SAT_PROJECTION_POLICY = "batch_nine_cross_products_original_axis_order_and_scalar_reductions_v1"


def _sat_axes(axes_a, axes_b):
    # Preserve the original a-outer/b-inner order and the first six strided
    # views. Only independent multiply/subtract cross products are batched;
    # no norm, dot product, filter predicate or reduction is vectorized here.
    crossed = np.cross(axes_a[:, None, :], axes_b[None, :, :]).reshape(9, 3)
    return list(axes_a) + list(axes_b) + list(crossed)


def _sat_projection_gap(delta, axes_a, half_a, axes_b, half_b, axes):
    gaps = []
    for axis in axes:
        norm = float(np.linalg.norm(axis))
        if norm < 1e-10:
            continue
        axis = axis / norm
        extent_a = float(np.abs(axes_a @ axis) @ half_a)
        extent_b = float(np.abs(axes_b @ axis) @ half_b)
        gaps.append(abs(float(delta @ axis)) - extent_a - extent_b)
    return max(gaps)


def _obb_separation_lower_bound(center_a, rotation_a, half_a, center_b, rotation_b, half_b):
    """SAT projection gap: positive values lower-bound Euclidean separation."""
    delta = np.asarray(center_b) - np.asarray(center_a)
    axes_a, axes_b = np.asarray(rotation_a).T, np.asarray(rotation_b).T
    return _sat_projection_gap(delta, axes_a, half_a, axes_b, half_b,
                               _sat_axes(axes_a, axes_b))


def _segment_box_distance(a, b, half):
    """Exact nonnegative segment/AABB distance via piecewise quadratics."""
    a, b, half = np.asarray(a), np.asarray(b), np.asarray(half)
    direction = b - a
    points = {0., 1.}
    for index in range(3):
        if abs(direction[index]) > 1e-14:
            for boundary in (-half[index], half[index]):
                t = float((boundary-a[index]) / direction[index])
                if 0. < t < 1.:
                    points.add(t)
    cuts = sorted(points)
    candidates = list(cuts)
    for lo, hi in zip(cuts, cuts[1:]):
        mid = a + .5*(lo+hi)*direction
        active = np.abs(mid) > half
        if np.any(active):
            offset = a[active] - np.sign(mid[active]) * half[active]
            slope = direction[active]
            norm2 = float(slope @ slope)
            if norm2 > 1e-20:
                candidates.append(float(np.clip(-(offset @ slope)/norm2, lo, hi)))
    return min(float(np.linalg.norm(np.maximum(np.abs(a+t*direction)-half, 0.))) for t in candidates)


def _upright_cube_yaw_separation_lower_bound(center_a, rotation_a, size_a, kind_a, center_b):
    """Conservative signed separation from every upright yaw of the cube.

    Their union is the vertical cylinder of radius sqrt(2)*BLOCK_HALF and
    half-height BLOCK_HALF. For each unit n, |delta.n|-h_A(n)-h_cylinder(n)
    lower-bounds signed minimum-translation separation; taking a finite maximum
    preserves that direction of the bound, including when it is negative.
    This is an upright-yaw domain, not an envelope of unknown roll or pitch.
    """
    center_a, center_b = np.asarray(center_a), np.asarray(center_b)
    rotation_a, size_a = np.asarray(rotation_a), np.asarray(size_a)
    delta = center_b - center_a
    local_axes = rotation_a.T
    world_axes = np.eye(3)
    raw_axes = _sat_axes(local_axes, world_axes)
    # Include the old outer-box SAT directions, as well as center directions
    # useful for curved surfaces. Each is only an additional valid unit axis.
    axes = np.asarray(raw_axes + [delta, np.asarray([delta[0], delta[1], 0.])])
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-10] / lengths[lengths > 1e-10, None]
    if kind_a == int(mujoco.mjtGeom.mjGEOM_BOX):
        moving_support = np.abs(axes @ rotation_a) @ size_a
        outer_half_a = size_a
    elif kind_a == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        moving_support = np.full(len(axes), size_a[0])
        outer_half_a = np.full(3, size_a[0])
    elif kind_a == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        # MJCF capsule size[1] is the center-line half-length, not full length.
        moving_support = size_a[0] + size_a[1] * np.abs(axes @ rotation_a[:, 2])
        outer_half_a = np.asarray([size_a[0], size_a[0], size_a[0]+size_a[1]])
    else:
        raise ValueError("unsupported observed-object query shape")
    cylinder_support = (math.sqrt(2.) * BLOCK_HALF * np.linalg.norm(axes[:, :2], axis=1)
                        + BLOCK_HALF * np.abs(axes[:, 2]))
    cylinder_bound = float(np.max(np.abs(axes @ delta) - moving_support - cylinder_support))
    # The old box is also a valid enclosing shape. Use its signed SAT bound,
    # not segment-to-box distance minus radius: the latter is not a signed
    # penetration lower bound when a sphere/capsule center lies inside the box.
    outer_half_b = np.asarray([math.sqrt(2.)*BLOCK_HALF, math.sqrt(2.)*BLOCK_HALF, BLOCK_HALF])
    # Reuse identical RAW axes only. The OBB's scalar norm<1e-10 predicate
    # remains distinct from the cylinder's vector lengths>1e-10 predicate.
    outer_bound = _sat_projection_gap(delta, local_axes, outer_half_a,
                                      world_axes, outer_half_b, raw_axes)
    return max(cylinder_bound, outer_bound)


def snapshot_proprioception(env):
    """Read robot joints only; deliberately do not copy the full qpos array."""
    model, data = env.model, env.data
    chassis = model.body("chassis").id
    joint = int(model.body_jntadr[chassis])
    adr = int(model.jnt_qposadr[joint])
    return {
        "chassis_position_m": np.asarray(data.qpos[adr:adr + 3], float).copy().tolist(),
        "chassis_quaternion_wxyz": np.asarray(data.qpos[adr + 3:adr + 7], float).copy().tolist(),
        "arm_qpos": [float(data.qpos[int(model.jnt_qposadr[model.joint(f'j{i}').id])]) for i in range(4)],
        "gripper_qpos": [float(data.qpos[int(model.jnt_qposadr[model.joint(name).id])])
                         for name in ("gripper_l", "gripper_r")],
        "source": "robot_joint_proprioception_only_no_object_world_pose",
    }


def observed_obstacles_from_positions(positions):
    """Normalize color->xy or color->{xy_m,center_z_m,...} observations.

    Default height is the known 60 mm cube resting on z=0. A caller predicting
    another support height supplies support_z_m. Uncertainty is an explicit
    radial inflation; it is never silently obtained from simulated objects.
    """
    if not isinstance(positions, Mapping):
        raise ValueError("observed obstacles must have explicit color identities")
    result = []
    for color, value in positions.items():
        if color not in COLORS:
            raise ValueError("unknown observed obstacle identity: " + str(color))
        item = dict(value) if isinstance(value, Mapping) else {"xy_m": value}
        xy = _vector(item.get("xy_m", item.get("xy")), 2, "observed xy")
        support = float(item.get("support_z_m", 0.))
        height = float(item.get("height_m", 2. * BLOCK_HALF))
        if not math.isfinite(support) or not math.isclose(height, 2. * BLOCK_HALF, abs_tol=1e-9):
            raise ValueError("observation must describe the known 60 mm cube")
        z = float(item.get("center_z_m", support + BLOCK_HALF))
        if not math.isfinite(z):
            raise ValueError("nonfinite observed center height")
        if "orientation_known" in item and not isinstance(item["orientation_known"], (bool, np.bool_)):
            raise ValueError("orientation_known must be an explicit boolean")
        result.append({"color": color, "xy_m": xy.tolist(), "center_z_m": z,
            "rotation_world": _rotation(item.get("rotation_world", np.eye(3)), "observed rotation").tolist(),
            "orientation_known": bool(item.get("orientation_known", "rotation_world" in item)),
            "uncertainty_m": _nonnegative(item.get("uncertainty_m", 0.), "observation uncertainty"),
            "source": str(item.get("source", "explicit_observed_or_forecast_position"))})
    return result


def _observations(value):
    if isinstance(value, Mapping):
        return observed_obstacles_from_positions(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError("explicit observed obstacles are required")
    normalized = {}
    for item in value:
        if not isinstance(item, Mapping) or item.get("color") in normalized:
            raise ValueError("duplicate or malformed obstacle identity")
        normalized[item.get("color")] = item
    return observed_obstacles_from_positions(normalized)


def _pair_key(pair):
    if not isinstance(pair, Mapping) or not isinstance(pair.get("moving_geom"), str) or not isinstance(pair.get("obstacle"), str):
        raise ValueError("pair must name moving_geom and obstacle")
    return pair["moving_geom"] + "|" + pair["obstacle"]


class ManipulatorGeometry:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.chassis_body = model.body("chassis").id
        joint = int(model.body_jntadr[self.chassis_body])
        self.chassis_adr = int(model.jnt_qposadr[joint])
        self.arm_adr = [int(model.jnt_qposadr[model.joint(f"j{i}").id]) for i in range(4)]
        self.grip_adr = [int(model.jnt_qposadr[model.joint(name).id]) for name in ("gripper_l", "gripper_r")]
        self.hand = {name: model.geom(name).id for name in HAND_GEOMS}
        self.arm = {name: model.geom(name).id for name in ARM_GEOMS}
        self.templates = {color: model.geom(f"block_{color}_g").id for color in COLORS}
        self.fixed = {name: model.geom(name).id for name in ("obs1", "obs2", "obs3")}
        self.self_obstacles = {name: model.geom(name).id for name in ("chassis_g", "pedestal_g", "turret_g")}
        self.floor = model.geom("floor").id
        self.site = model.site("grip_site").id
        self.turret = model.body("turret").id
        self.reach_bound_m = max(self._reach_bound(g) for g in self.hand.values())
        self._box_overrides = {}

    def _reach_bound(self, geom):
        radius = float(np.linalg.norm(self.model.geom_pos[geom]) + self.model.geom_rbound[geom])
        body = int(self.model.geom_bodyid[geom])
        while body != self.chassis_body:
            if body == 0:
                raise ValueError("hand geometry is not on chassis")
            radius += float(np.linalg.norm(self.model.body_pos[body]))
            body = int(self.model.body_parentid[body])
        # Include each possible prismatic finger travel, even when fully open.
        return radius + .05

    def _fk(self, proprioception, q, grip, base_xy, base_yaw):
        pos = _vector(proprioception["chassis_position_m"], 3, "chassis position")
        quat = _quaternion(proprioception["chassis_quaternion_wxyz"])
        if base_xy is not None:
            pos[:2] = _vector(base_xy, 2, "planned base xy")
        if base_yaw is not None:
            yaw = float(base_yaw)
            if not math.isfinite(yaw):
                raise ValueError("nonfinite planned base yaw")
            old = math.atan2(2. * (quat[0] * quat[3] + quat[1] * quat[2]),
                             1. - 2. * (quat[2] ** 2 + quat[3] ** 2))
            d = .5 * (yaw - old)
            w, z = math.cos(d), math.sin(d)
            a, b, c, e = quat
            quat = np.asarray([w*a-z*e, w*b-z*c, w*c+z*b, w*e+z*a])
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.chassis_adr:self.chassis_adr + 7] = np.r_[pos, quat]
        self.data.qpos[self.arm_adr] = q
        self.data.qpos[self.grip_adr] = grip
        mujoco.mj_kinematics(self.model, self.data)

    def tool_pose(self, *, proprioception, q=None, gripper_qpos=None, base_xy=None, base_yaw=None):
        q = _vector(proprioception["arm_qpos"] if q is None else q, 4, "arm qpos")
        grip = _vector(proprioception["gripper_qpos"] if gripper_qpos is None else gripper_qpos, 2, "gripper qpos")
        self._fk(proprioception, q, grip, base_xy, base_yaw)
        return {"position_m": self.data.site_xpos[self.site].copy().tolist(),
                "rotation_world": self.data.site_xmat[self.site].reshape(3, 3).copy().tolist(),
                "arm_base_position_m": self.data.xpos[self.turret].copy().tolist(),
                "arm_base_rotation_world": self.data.xmat[self.chassis_body].reshape(3, 3).copy().tolist()}

    def _floor_gap(self, geom):
        kind = int(self.model.geom_type[geom])
        size = self.model.geom_size[geom]
        rotation = self.data.geom_xmat[geom].reshape(3, 3)
        if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            extent = float(np.abs(rotation[2]) @ self._box_overrides.get(geom, size))
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            extent = float(size[0])
        elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            extent = float(size[0] + abs(rotation[2, 2]) * size[1])
        else:
            raise ValueError("unsupported moving geometry type")
        return float(self.data.geom_xpos[geom, 2] - extent)

    def _distance(self, geom, other):
        if geom in self._box_overrides or other in self._box_overrides:
            return _obb_separation_lower_bound(self.data.geom_xpos[geom], self.data.geom_xmat[geom].reshape(3, 3),
                self._enclosing_half_size(geom), self.data.geom_xpos[other], self.data.geom_xmat[other].reshape(3, 3),
                self._enclosing_half_size(other))
        value = float(mujoco.mj_geomDistance(self.model, self.data, geom, other, 4., None))
        if not math.isfinite(value):
            raise ValueError("nonfinite geometry distance")
        return value

    def _enclosing_half_size(self, geom):
        if geom in self._box_overrides:
            return self._box_overrides[geom]
        kind, size = int(self.model.geom_type[geom]), self.model.geom_size[geom]
        if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            return size.copy()
        if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            return np.full(3, size[0])
        if kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            return np.asarray([size[0], size[0], size[1]])
        if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            return np.asarray([size[0], size[0], size[0] + size[1]])
        raise ValueError("unsupported bounding geometry type")

    def _distance_observed(self, geom, object_geom, item):
        if item["orientation_known"] and geom not in self._box_overrides:
            return self._distance(geom, object_geom)
        kind = int(self.model.geom_type[geom])
        size = self.model.geom_size[geom]
        center = np.asarray([*item["xy_m"], item["center_z_m"]])
        if not item["orientation_known"]:
            return _upright_cube_yaw_separation_lower_bound(self.data.geom_xpos[geom],
                self.data.geom_xmat[geom].reshape(3, 3), self._box_overrides.get(geom, size), kind, center)
        # Known observed orientation keeps the existing exact collision query
        # above or the same outer-union box SAT for a swept finger override.
        rotation_b = np.asarray(item["rotation_world"]) if item["orientation_known"] else np.eye(3)
        outer_half = (np.full(3, BLOCK_HALF) if item["orientation_known"] else
            np.asarray([math.sqrt(2.) * BLOCK_HALF, math.sqrt(2.) * BLOCK_HALF, BLOCK_HALF]))
        if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = self._box_overrides.get(geom, size).copy()
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            return float(np.linalg.norm(np.maximum(np.abs(self.data.geom_xpos[geom]-center)-outer_half, 0.)) - size[0])
        elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            axis = self.data.geom_xmat[geom].reshape(3, 3)[:, 2] * size[1]
            local_center = self.data.geom_xpos[geom] - center
            return _segment_box_distance(local_center-axis, local_center+axis, outer_half) - float(size[0])
        else:
            raise ValueError("unsupported observed-object query shape")
        return _obb_separation_lower_bound(self.data.geom_xpos[geom], self.data.geom_xmat[geom].reshape(3, 3), half,
            center, rotation_b, outer_half)

    def inspect(self, q=None, gripper_qpos=None, *, proprioception, observed_obstacles,
                base_xy=None, base_yaw=None, allowed_target=None, held_payload=None,
                clearance_m=.012, floor_clearance_m=None, include_arm=True,
                payload_floor_clearance_m=None, commanded_target_pad_contact=False,
                gripper_range=None, _measured_departure=False):
        """Inspect physical hand/arm, known world obstacles, and explicit payload.

        allowed_target is one color identity (or {color,max_penetration_m}).
        Its pads get only a bounded contact test by default. An explicit
        commanded_target_pad_contact authorizes closure/provisional trial-lift
        contact without pretending the command's full travel is physically
        reached. Existing force/grasp checks still apply. Wrist/palm are always
        checked. Supplied
        payload rotation is a recorded/estimated *relative* pose, not live XY.
        """
        try:
            margin = _nonnegative(clearance_m, "clearance")
            floor_margin = margin if floor_clearance_m is None else _nonnegative(floor_clearance_m, "floor clearance")
            payload_floor = floor_margin if payload_floor_clearance_m is None else _nonnegative(payload_floor_clearance_m, "payload floor clearance")
            objects = _observations(observed_obstacles)
            q = _vector(proprioception["arm_qpos"] if q is None else q, 4, "arm qpos")
            grip = _vector(proprioception["gripper_qpos"] if gripper_qpos is None else gripper_qpos, 2, "gripper qpos")
            jaw_range = None
            if gripper_range is not None:
                jaw_range = np.asarray(gripper_range, dtype=float)
                if jaw_range.shape != (2, 2) or not np.all(np.isfinite(jaw_range)) or np.any(jaw_range[:, 0] > jaw_range[:, 1]):
                    raise ValueError("gripper_range must contain two finite min/max intervals")
                for interval, adr in zip(jaw_range, self.grip_adr):
                    joint = int(np.flatnonzero(self.model.jnt_qposadr == adr)[0])
                    if interval[0] < self.model.jnt_range[joint, 0] - _EPS or interval[1] > self.model.jnt_range[joint, 1] + _EPS:
                        raise ValueError("planned jaw range exceeds physical stroke")
                grip = np.mean(jaw_range, axis=1)
            measured = list(_vector(proprioception["arm_qpos"], 4, "measured arm qpos")) + list(
                _vector(proprioception["gripper_qpos"], 2, "measured gripper qpos"))
            measured_deviations = []
            for adr, value, actual in zip(self.arm_adr + self.grip_adr, list(q) + list(grip), measured):
                joint = int(np.flatnonzero(self.model.jnt_qposadr == adr)[0])
                if self.model.jnt_limited[joint]:
                    lo, hi = self.model.jnt_range[joint]
                    if not lo - _EPS <= value <= hi + _EPS:
                        exact_measured = abs(float(value-actual)) <= 1e-12
                        departing = (_measured_departure and
                            min(actual, lo) - _EPS <= value <= max(actual, hi) + _EPS)
                        if not exact_measured and not departing:
                            raise ValueError("new planned joint value is outside MJCF limits")
                        measured_deviations.append({"joint": self.model.joint(joint).name,
                            "measured": float(actual), "evaluated": float(value),
                            "actual_state_not_clamped": True})
            allowed = {"color": allowed_target} if isinstance(allowed_target, str) else dict(allowed_target or {})
            if allowed and allowed.get("color") not in COLORS:
                raise ValueError("unknown allowed-target identity")
            permitted_penetration = _nonnegative(allowed.get("max_penetration_m", .004), "intended pad penetration")
            if not isinstance(commanded_target_pad_contact, (bool, np.bool_)):
                raise ValueError("commanded target contact authorization must be boolean")
            if commanded_target_pad_contact and not allowed:
                raise ValueError("commanded contact needs an explicit target identity")
            self._fk(proprioception, q, grip, base_xy, base_yaw)
            self._box_overrides = {}
            if jaw_range is not None:
                # A pad is a box translated on its local x slide. Its union
                # over a closed interval is exactly one longer box centered
                # at the interval midpoint: no model dimensions are changed.
                for index, name in enumerate(("finger_left_pad_g", "finger_right_pad_g")):
                    geom = self.hand[name]
                    half = self.model.geom_size[geom].copy()
                    half[0] += .5 * float(jaw_range[index, 1] - jaw_range[index, 0])
                    self._box_overrides[geom] = half
            objects_by_geom = {}
            for item in objects:
                geom = self.templates[item["color"]]
                self.data.geom_xpos[geom] = [*item["xy_m"], item["center_z_m"]]
                self.data.geom_xmat[geom] = np.asarray(item["rotation_world"]).reshape(9)
                objects_by_geom[f"block_{item['color']}_g"] = (geom, item)
            payload = None
            rigid_payload_tool_frame = False
            if held_payload is not None:
                payload = dict(held_payload)
                color = payload["color"]
                if color not in COLORS or not isinstance(payload.get("source"), str):
                    raise ValueError("payload needs explicit known color and provenance")
                if payload.get("orientation_bound") == "sphere":
                    raise ValueError("sphere payload is not a certified low-placement box pose")
                tool_rot = self.data.site_xmat[self.site].reshape(3, 3)
                tool = self.data.site_xpos[self.site]
                if "offset_tool_m" in payload:
                    center = tool + tool_rot @ _vector(payload["offset_tool_m"], 3, "payload tool offset")
                elif "offset_world_m" in payload:
                    center = tool + _vector(payload["offset_world_m"], 3, "payload world offset")
                else:
                    raise ValueError("payload needs explicit registered or nominal offset")
                if "rotation_tool" in payload:
                    rotation = tool_rot @ _rotation(payload["rotation_tool"], "payload relative rotation")
                elif "rotation_world" in payload:
                    rotation = _rotation(payload["rotation_world"], "payload world rotation")
                else:
                    raise ValueError("payload orientation or orientation bound is missing")
                payload["uncertainty_m"] = _nonnegative(payload.get("uncertainty_m", 0.), "payload uncertainty")
                rigid_payload_tool_frame = ("offset_tool_m" in payload and "rotation_tool" in payload and
                    "offset_world_m" not in payload and "rotation_world" not in payload)
                payload["geom"] = self.templates[color]
                payload["name"] = "payload_" + color
                self.data.geom_xpos[payload["geom"]] = center
                self.data.geom_xmat[payload["geom"]] = rotation.reshape(9)
                objects_by_geom.pop("block_" + color + "_g", None)
            pairs = []
            def add(name, other, gap, required, kind, authorized=False, rigid_body_id=None):
                pairs.append({"pair": {"moving_geom": name, "obstacle": other},
                    "gap_m": float(gap), "required_clearance_m": float(required),
                    "slack_m": float(gap - required), "category": kind,
                    "explicit_target_pad_contact_authorized": bool(authorized),
                    "predicted_motion_bound_kind": "fixed_tool_pose_same_site_body" if rigid_body_id is not None else "global_reach_bound",
                    "rigid_site_body_id": None if rigid_body_id is None else int(rigid_body_id)})
            moving = dict(self.hand)
            if include_arm:
                moving.update(self.arm)
            for name, geom in moving.items():
                add(name, "floor", self._floor_gap(geom), floor_margin, "floor")
                for other, fixed in self.fixed.items():
                    add(name, other, self._distance(geom, fixed), margin, "fixed_obstacle")
                if name in self.hand:
                    for other, fixed in self.self_obstacles.items():
                        add(name, other, self._distance(geom, fixed), margin, "self_obstacle")
                for other, (object_geom, item) in objects_by_geom.items():
                    intentional = name in PAD_GEOMS and item["color"] == allowed.get("color")
                    required = -permitted_penetration if intentional else margin + item["uncertainty_m"]
                    add(name, other, self._distance_observed(geom, object_geom, item), required,
                        "explicit_target_pad_contact" if intentional else "observed_non_target",
                        intentional and commanded_target_pad_contact)
            if payload is not None:
                geom, name, uncertainty = payload["geom"], payload["name"], payload["uncertainty_m"]
                add(name, "floor", self._floor_gap(geom) - uncertainty, payload_floor, "payload_floor")
                for other, fixed in {**self.fixed, **self.self_obstacles}.items():
                    add(name, other, self._distance(geom, fixed) - uncertainty, margin, "payload_environment")
                for other, (object_geom, item) in objects_by_geom.items():
                    add(name, other, self._distance_observed(geom, object_geom, item) - uncertainty,
                        margin + item["uncertainty_m"], "payload_non_target")
                for other, moving_geom in self.hand.items():
                    # Existing verified gripping necessarily permits its two
                    # pads. Palm/wrist remain forbidden even for held target.
                    if other not in PAD_GEOMS:
                        body = int(self.model.geom_bodyid[moving_geom])
                        rigid_body = (body if rigid_payload_tool_frame and body == int(self.model.site_bodyid[self.site]) else None)
                        add(name, other, self._distance(geom, moving_geom) - uncertainty, margin,
                            "payload_palm_wrist", rigid_body_id=rigid_body)
            enforced = [item for item in pairs if not item["explicit_target_pad_contact_authorized"]]
            violations = [item for item in enforced if item["slack_m"] < -_EPS]
            closest = min(enforced, key=lambda item: item["slack_m"])
            return {"passed": not violations, "reason": "clear" if not violations else "physical_geometry_clearance",
                "minimum_gap_m": min(item["gap_m"] for item in pairs), "min_gap_m": min(item["gap_m"] for item in pairs),
                "floor_gap_m": min(item["gap_m"] for item in pairs if item["pair"]["obstacle"] == "floor"),
                "minimum_slack_m": closest["slack_m"], "closest_pair": closest["pair"],
                "violations": violations, "pairs": pairs, "tool_position_m": self.data.site_xpos[self.site].copy().tolist(),
                "private_FK_only": True, "object_coordinates_source": "explicit_observations_or_forecast_only",
                "unknown_cube_yaw_uses_horizontal_outer_bound": any(not item["orientation_known"] for item in objects),
                "unknown_upright_cube_yaw_envelope_policy": UNKNOWN_UPRIGHT_CUBE_YAW_ENVELOPE_POLICY,
                "measured_soft_limit_deviations": measured_deviations,
                "authorized_target_pad_force_and_grasp_checks_still_required": bool(allowed),
                "commanded_target_pad_contact_authorized": bool(commanded_target_pad_contact),
                "jaw_interval_outer_union_m": None if jaw_range is None else jaw_range.tolist(),
                "held_payload_source": None if payload is None else payload["source"]}
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            return {"passed": False, "reason": "invalid_geometry_input", "detail": str(exc),
                    "violations": [], "closest_pair": None, "private_FK_only": True}

    def check_path(self, q_path, gripper_path=None, *, escape_pairs=(), max_samples=1025,
                   max_escape_motion_m=.004, **kwargs):
        """Conservative interval bounds for the supplied joint polyline.

        All ordinary intervals require both endpoint gaps minus half a bound
        on the maximum geometry motion to retain their margin. Contact escape
        additionally samples at <=4mm motion bounds and requires monotone
        separation of exactly the explicitly named initial deficient pairs.
        """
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
            # Only actual measured soft-limit overshoot may be held or left.
            # A newly proposed illegal vertex is never laundered as feedback.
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
            # A pair between two moving objects can move by twice the reach
            # bound. This deliberately also overbounds world-fixed pairs.
            def motion_bound(segment, a, b):
                end = min(segment + 1, len(qpath) - 1)
                angular = float(np.sum(np.abs(qpath[end] - qpath[segment])))
                sliding = float(np.max(np.abs(grips[end] - grips[segment])))
                payload = kwargs.get("held_payload") or {}
                offset = payload.get("offset_tool_m", payload.get("offset_world_m", [0., 0., 0.]))
                reach = self.reach_bound_m + float(np.linalg.norm(offset)) + .052
                return abs(b-a) * 2. * (reach * angular + sliding)
            def certify(segment, a, b, depth=0):
                ra, rb = evaluate(segment, a), evaluate(segment, b)
                bound = motion_bound(segment, a, b)
                first = {_pair_key(item["pair"]): item for item in ra["pairs"]}
                second = {_pair_key(item["pair"]): item for item in rb["pairs"]}
                if set(first) != set(second):
                    raise ValueError("geometry pair membership changed within a certified interval")
                interval_clear = True
                for key in first:
                    left, right = first[key], second[key]
                    if key in escape or (left["explicit_target_pad_contact_authorized"] and right["explicit_target_pad_contact_authorized"]):
                        continue
                    rigid = (left["category"] == right["category"] == "payload_palm_wrist" and
                        left["predicted_motion_bound_kind"] == right["predicted_motion_bound_kind"] == "fixed_tool_pose_same_site_body" and
                        left["rigid_site_body_id"] is not None and left["rigid_site_body_id"] == right["rigid_site_body_id"])
                    pair_bound = 0. if rigid else bound
                    if rigid:
                        zero_motion_pairs[key] = {"pair": left["pair"], "body_id": left["rigid_site_body_id"],
                            "scope": "fixed_relative_pose_prediction_only_not_a_claim_of_zero_physical_slip"}
                    if min(left["slack_m"], right["slack_m"]) + _EPS < .5 * pair_bound:
                        interval_clear = False
                if interval_clear and (not escape or bound <= max_escape_motion_m):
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
            return {"passed": True, "reason": "sampled_monotone_contact_escape" if escape else "joint_polyline_certified",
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


class _PathCollision(Exception):
    def __init__(self, result):
        self.result = result


def evaluate_manipulation(env, *, base_xy, base_yaw, target_xy, stage,
                          obstacles, target_color, low_tool_z=None,
                          clearance_m=.012, floor_clearance_m=None,
                          geometry=None, max_samples=1025,
                          gripper_qpos=None, held_payload=None, placed_object_xy=None):
    """Planning gate at nominal Cartesian heights and jaw-open/close stages.

    Uses only explicit scene observations/forecast and robot proprioception.
    The high-level envelope is a joint polyline through 10 mm Cartesian IK
    samples; it is not a proof of unknown servo tracking or object slip.
    """
    from control import APPROACH_HEIGHT, Controller
    try:
        if stage not in ("pick", "place") or target_color not in COLORS:
            raise ValueError("stage and target color must be explicit")
        geometry = geometry or ManipulatorGeometry(env.model)
        proprioception = snapshot_proprioception(env)
        xy = _vector(target_xy, 2, "target xy")
        if placed_object_xy is not None and stage != "place":
            raise ValueError("Explicit placed-object prediction belongs only to placement")
        object_xy = xy if placed_object_xy is None else _vector(placed_object_xy, 2, "placed object xy")
        low = float((GRASP_TOOL_Z if stage == "pick" else PLACE_TOOL_Z) if low_tool_z is None else low_tool_z)
        if not math.isfinite(low):
            raise ValueError("nonfinite low tool height")
        actual_grip = None if gripper_qpos is None else _vector(gripper_qpos, 2, "explicit actual gripper state")
        if held_payload is not None and (not isinstance(held_payload, Mapping) or held_payload.get("color") != target_color):
            raise ValueError("explicit held-payload identity does not match target")
        pose = geometry.tool_pose(proprioception=proprioception, base_xy=base_xy, base_yaw=base_yaw)
        base = np.asarray(pose["arm_base_position_m"])
        rotation = np.asarray(pose["arm_base_rotation_world"])
        objects = _observations(obstacles)
        # Current target is never removed by a proximity rule. Its role in
        # place is an explicitly held forecast, not its old observed world XY.
        target_objects = {item["color"]: item for item in objects}
        target_objects[target_color] = {"xy_m": object_xy.tolist(), "support_z_m": 0.,
            "source": "explicit_target_request_not_simulated_world_pose"}
        stages = []
        def line(z0, z1, g0, g1, held=None, target_present=True, commanded_contact=False,
                 jaw_range=None):
            count = max(1, int(math.ceil(abs(z1-z0) / .01)))
            qs, gs = [], []
            for t in np.linspace(0., 1., count + 1):
                q = Controller.ik_for_base([*xy, z0 + t*(z1-z0)], base, rotation)
                if q is None:
                    raise ValueError("IK unavailable on manipulation height trajectory")
                qs.append(q)
                a, b = np.broadcast_to(g0, (2,)), np.broadcast_to(g1, (2,))
                gs.append(np.asarray(a + t*(b-a), dtype=float))
            observed = dict(target_objects)
            if not target_present:
                observed.pop(target_color, None)
            result = geometry.check_path(qs, gs, proprioception=proprioception,
                base_xy=base_xy, base_yaw=base_yaw, observed_obstacles=observed,
                allowed_target=target_color, held_payload=held, clearance_m=clearance_m,
                commanded_target_pad_contact=commanded_contact,
                gripper_range=jaw_range,
                floor_clearance_m=floor_clearance_m,
                # Placing a held cube may approach its intended support, but
                # must not penetrate it. Hand-floor clearance is unchanged.
                payload_floor_clearance_m=0. if stage == "place" else None,
                max_samples=max_samples)
            stages.append(result)
            if not result["passed"]:
                raise _PathCollision(result)
        nominal_payload = {"color": target_color, "offset_tool_m": [0., 0., BLOCK_HALF - GRASP_TOOL_Z],
            "rotation_tool": np.eye(3).tolist(), "uncertainty_m": .002,
            "uncertainty_kind": "retained_model_clearance_padding_not_a_calibrated_slip_or_noise_bound",
            "source": "planned_nominal_verified_grasp_geometry_not_current_object_truth"}
        payload = dict(held_payload) if held_payload is not None else nominal_payload
        if stage == "pick":
            line(APPROACH_HEIGHT, low, 0., 0.)
            line(low, low, 0., .025, commanded_contact=True)
            line(low, min(low + .035, LIFT_Z), .025, .025, commanded_contact=True)
            line(min(low + .035, LIFT_Z), LIFT_Z, .025, .025, payload, False)
        else:
            # A future verified grasp can stop anywhere on the physical slide.
            # Planning uses the exact union of every pad pose on [0,.025].
            # Runtime callers supply the actual measured jaw and registered
            # relative payload pose instead of a fictitious fully shut jaw.
            jaw = np.full(2, .0125) if actual_grip is None else actual_grip
            outer = [[0., .025], [0., .025]] if actual_grip is None else None
            line(LIFT_Z, low, jaw, jaw, payload, False, jaw_range=outer)
            line(low, low, jaw, np.zeros(2), payload, False, jaw_range=outer)
            line(low, LIFT_Z, 0., 0.)
        return {"passed": True, "reason": "observed_scene_full_hand_envelope_passed", "stage": stage,
            "target_color": target_color, "low_tool_z_m": low,
            "tool_target_xy_m": xy.tolist(), "placed_object_xy_m": object_xy.tolist(),
            "minimum_gap_m": min(item["min_gap_m"] for item in stages),
            "sample_count": sum(item["sample_count"] for item in stages),
            "source": "private_FK_explicit_observations_and_forecast", "stages": stages,
            "jaw_source": "full_physical_stroke_outer_union" if stage == "place" and actual_grip is None else
                          "explicit_measured_jaw" if actual_grip is not None else "planned_open_and_commanded_closure",
            "payload_source": payload["source"],
            "payload_padding_m": float(payload.get("uncertainty_m", 0.)),
            "payload_padding_kind": payload.get("uncertainty_kind", "explicit_caller_model_padding"),
            "tracking_and_payload_pose_uncertainty_not_a_servo_proof": True}
    except _PathCollision as exc:
        return {"passed": False, "reason": "manipulation_geometry_rejected", "stage": stage,
            "target_color": target_color, "rejection": exc.result}
    except (ValueError, KeyError, TypeError) as exc:
        return {"passed": False, "reason": "invalid_or_unreachable_manipulation_geometry",
            "stage": stage, "target_color": target_color, "detail": str(exc)}
