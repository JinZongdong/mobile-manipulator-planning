"""UNBOUND exact-current-pose final-turn prototype; never installs itself.

Only a single returned point at the current measured position and raw-equal
headings can use this branch. All real rotations call the inherited method.
The unchanged nonpivot envelope is an extra nominal-forward reference gate,
not a calibrated stationary envelope and not a command to move forward.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from mechanics import WHEEL_ORDER
from nav_v6 import LOAD_LIMIT
from task_search_ub4_9_r2 import exact_key


NO_ROTATION_POLICY = {
    "version": "unbound_exact_current_single_point_pick_final_turn_v1",
    "stage": "execution.pick_final_turn",
    "route_stage": "execution.pick_route",
    "raw_heading_equality_only": True,
    "input_scalar_domain": "Python_float_or_numpy_float64_only_no_narrowing",
    "requires_empty_current_payload": True,
    "wheel_load_fraction_limit": LOAD_LIMIT,
    "static_load_limit": "unchanged_profile_min_load_fraction_limit",
    "reference": "original_nominal_forward_nonpivot_zero_distance_zero_angle",
    "reference_is_stationary_calibration": False,
    "real_rotation_model_or_threshold_changes": False,
}


def _number(value):
    # All real MuJoCo/current-profile scalars here use binary64. Reject
    # extended-precision/fractional inputs instead of silently narrowing a
    # distinct pose, a nonzero yaw or a sub-limit measured force into equality.
    if type(value) not in (float, np.float64):
        raise ValueError("Expected a native binary64 scalar without narrowing")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite scalar")
    return result


def _xy(value):
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError("Expected exact XY")
    return tuple(_number(item) for item in value)


def _same_true(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


class ExactCurrentPoseNoRotationMixin:
    """Candidate mixin; combine with the original session in a future build.

    This module creates no Env/MjData, changes no globals and binds no entry.
    Object identity is used only privately to bind the exact queried grid;
    no id, repr, object token or process-specific value enters its key/trace.
    """

    def model_signature(self):
        return exact_key((super().model_signature(),
            "r6_exact_current_pose_no_rotation", deepcopy(NO_ROTATION_POLICY)))

    def plan(self, grid, start, goal, yaw, planner, stage, goal_yaw=None, _raw=None):
        self._no_rotation_plan_witness = None
        path = super().plan(grid, start, goal, yaw, planner, stage,
                            goal_yaw=goal_yaw, _raw=_raw)
        if stage != NO_ROTATION_POLICY["route_stage"] or path is None:
            return path
        try:
            start_xy, goal_xy = _xy(start), _xy(goal)
            start_yaw = _number(yaw)
            point = _xy(path[0]) if len(path) == 1 else None
        except (TypeError, ValueError, IndexError):
            return path
        info = getattr(grid, "last_plan_info", None)
        if (point is None or start_xy != goal_xy or point != start_xy
                or not isinstance(info, dict) or info.get("accepted") is not True
                or not isinstance(info.get("route_mechanics"), dict)
                or info["route_mechanics"].get("feasible") is not True):
            return path
        self._no_rotation_plan_witness = {
            "grid_object": grid, "grid_key": self.map_key(grid),
            "start_xy": start_xy, "goal_xy": goal_xy, "point": point,
            "start_yaw": start_yaw, "planner": planner,
            "snapshot": self.snapshot_signature,
            "original_returned_path": (point,),
            "original_route_mechanics_passed": True,
        }
        return path

    def _no_rotation_binding(self, grid, path_yaw, goal_yaw, planner, stage):
        if stage != NO_ROTATION_POLICY["stage"] or planner not in ("stable", "ustable", "zmp"):
            return None
        if (type(path_yaw) not in (float, np.float64)
                or type(goal_yaw) not in (float, np.float64)
                or path_yaw != goal_yaw):
            return None
        try:
            raw_path, raw_goal = _number(path_yaw), _number(goal_yaw)
        except ValueError:
            return None
        # Never test wrapped_delta==0 here: adding pi can erase tiny nonzero
        # raw differences. A nextafter difference must take the parent path.
        if raw_path != raw_goal:
            return None
        witness = getattr(self, "_no_rotation_plan_witness", None)
        if (not isinstance(witness, dict) or witness["grid_object"] is not grid
                or witness["planner"] != planner
                or witness["snapshot"] != self.snapshot_signature
                or witness["grid_key"] != self.map_key(grid)):
            return None
        try:
            chassis, yaw = self.env.chassis_pose()
            current_xy, current_yaw = _xy(chassis[:2]), _number(yaw)
        except (TypeError, ValueError):
            return None
        if (witness["start_xy"] != current_xy or witness["goal_xy"] != current_xy
                or witness["point"] != current_xy
                or witness["start_yaw"] != current_yaw or raw_goal != current_yaw
                or getattr(self.env, "holding", None) is not False
                or getattr(self.env, "_carry", None) is not None):
            return None
        return {key: deepcopy(value) for key, value in witness.items()
                if key != "grid_object"}

    def _no_rotation_current_measurement(self, grid, binding):
        """Fresh force/static checks on every call, INCLUDING cache hits."""
        result = {"passed": False, "reason": "invalid_current_static_measurement"}
        try:
            profile = grid.mechanics
            now = _number(self.env.data.time)
            static = profile.static_loads()
            minimum = _number(static.min_load_fraction)
            profile_limit = _number(profile.min_load_fraction_limit)
            if profile_limit < LOAD_LIMIT:
                raise ValueError("Profile support limit cannot undercut the old LOAD_LIMIT")
            loads, counts, _, _ = self.env.wheel_contact_state()
            if set(loads) != set(WHEEL_ORDER) or set(counts) != set(WHEEL_ORDER):
                raise ValueError("Need all four original wheel identities")
            measured_loads = {wheel: _number(loads[wheel]) for wheel in WHEEL_ORDER}
            measured_counts = {}
            for wheel in WHEEL_ORDER:
                count = counts[wheel]
                if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
                    raise ValueError("Wheel contact count must be integral")
                measured_counts[wheel] = int(count)
            # Same normalization as the existing R6 physical-step guard. The
            # narrow branch is empty, so no block/world-pose query is needed.
            mass = sum(_number(self.env.model.body_mass[index])
                       for index in self.env.robot_body_ids)
            gravity = np.asarray(self.env.model.opt.gravity, dtype=float)
            if gravity.shape != (3,) or not np.all(np.isfinite(gravity)):
                raise ValueError("Malformed gravity")
            weight = _number(mass * float(np.linalg.norm(gravity)))
            if mass <= 0. or weight <= 0. or profile_limit <= 0.:
                raise ValueError("Invalid mass or support normalization")
            fractions = {wheel: value / weight for wheel, value in measured_loads.items()}
            occupied = not bool(grid.free(*binding["point"]))
            passed = bool(not occupied and _same_true(static.feasible)
                and minimum >= profile_limit
                and all(count > 0 for count in measured_counts.values())
                and all(value >= LOAD_LIMIT for value in fractions.values()))
            return {"passed": passed,
                "reason": "current_static_and_contact_gates_passed" if passed else "current_static_or_contact_gate_failed",
                "timestamp_s": now, "point_free": not occupied,
                "static_feasible": _same_true(static.feasible),
                "static_min_load_fraction": minimum, "static_original_limit": profile_limit,
                "wheel_load_N": measured_loads, "wheel_contact_counts": measured_counts,
                "wheel_load_fraction": fractions, "weight_N": weight,
                "original_current_load_limit": LOAD_LIMIT}
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            result["reason"] = type(exc).__name__ + ":" + str(exc)
            return result

    def final_turn(self, grid, path_yaw, goal_yaw, planner, stage):
        binding = self._no_rotation_binding(grid, path_yaw, goal_yaw, planner, stage)
        if binding is None:
            return super().final_turn(grid, path_yaw, goal_yaw, planner, stage)
        # Preserve current subclass authorization/numerical/payload priorities;
        # these checks also surround the fresh force/static measurement.
        self.ensure_control_ready(stage + ".before_no_rotation_measurement")
        self.assert_snapshot(stage + ".before_no_rotation_measurement")
        measurement = self._no_rotation_current_measurement(grid, binding)
        self.ensure_control_ready(stage + ".after_no_rotation_measurement")
        self.assert_snapshot(stage + ".after_no_rotation_measurement")
        key = ("r6_exact_no_additional_rotation_v1", self.map_key(grid), binding,
               float(path_yaw), float(goal_yaw), measurement,
               self.snapshot_signature, deepcopy(NO_ROTATION_POLICY))

        def compute():
            proof = {"passed": False, "current_measurement": deepcopy(measurement),
                "no_motion": True, "pivot_primitive_evaluated": False,
                "reference_primitive": None,
                "reference_is_nominal_forward_not_stationary_calibration": True,
                "reference_is_not_an_executed_forward_command": True}
            if not measurement["passed"]:
                return proof
            reference = grid.mechanics.assess_primitive(0., 0., pivot=False)
            proof["reference_primitive"] = self.primitive_detail(reference, 0., 0., False)
            proof["passed"] = _same_true(reference.feasible)
            return proof

        # Namespace in the inherited bucket: real ensure/snapshot/deepcopy on
        # cache access, without a second cache implementation or budget reset.
        proof = self.cached("routes", key, compute)
        self.trace.append({"stage": stage, "action": "no_additional_rotation",
            "raw_path_yaw_rad": float(path_yaw), "raw_goal_yaw_rad": float(goal_yaw),
            "bound_single_point_xy_m": list(binding["point"]),
            "passed": proof["passed"], "no_motion_certificate": deepcopy(proof)})
        return proof["passed"] is True
