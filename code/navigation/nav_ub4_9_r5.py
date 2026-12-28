"""R5 opt-in geometric escape refinement; all frozen R4 files stay untouched.

Legacy eight-ray success is returned unchanged. Only its failure enables
fixed finer rays, and the *returned* start-to-grid bridge is certified. Every
candidate still returns to the inherited route mechanics and speed gates.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import is_dataclass
import hashlib
import json
import math
from numbers import Real

import numpy as np

import nav
from nav_ub4_9_r3 import R3GridMap
from task_search_ub4_9_r2 import exact_key


POLICY = {
    "extra_direction_tiers_deg": [[22.5 + 45. * index for index in range(8)],
                                  [11.25 + 22.5 * index for index in range(16)],
                                  [5.625 + 11.25 * index for index in range(32)]],
    "tier_selection": "first_tier_with_candidates_then_shortest_actual_returned_path",
    "distance_step_m": .01, "max_escape_distance_m": .40,
    "max_actual_bridge_distance_m": .40,
    "drawdown_limit_m": .002, "original_escape_absolute_min_m": -.005,
    "physical_clearance_min_m": .012, "planning_extra_margin_m": .04,
    "drawdown_sample_spacing_max_m": .0005,
    "max_refined_rays": 56, "max_distance_samples": 2240,
    "max_rest_astar_queries": 56,
    "arrival_ball_radius_m": .067,
    "arrival_ball_rule": "closed_67mm_ball_disjoint_from_all_closed_occupied_grid_Voronoi_squares_and_inside_map",
    "execution_handoff": "consume_exact_full_gate_query_token_drive_only_bridge_then_replan_within_parent_budget",
    "bridge_representation": "actual_start_directly_to_rest_first_quantized_point",
    "rest_rules": "inherited_fine_grid_Astar_no_diagonal_corner_cut",
}
_EVENTS = []
_INPUT_REJECTIONS = []
# Rounding is bounded conservatively: subtract from minima and add to an
# upper bound. It never increases a safety threshold or accepts a near miss.
_ROUNDING_ALLOWANCE_M = 1e-12


def _point(value):
    try:
        if isinstance(value, (str, bytes)) or any(not isinstance(item, Real) or isinstance(item, (bool, np.bool_)) for item in value):
            return None
        values = tuple(float(item) for item in value)
    except (TypeError, ValueError, OverflowError):
        return None
    return values if len(values) == 2 and all(math.isfinite(item) for item in values) else None


def _numeric_row(value, size):
    if isinstance(value, (str, bytes)):
        raise ValueError("Geometry rows must contain explicit finite numbers")
    values = tuple(value)
    if len(values) != size or any(not isinstance(item, Real) or isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError("Geometry rows must contain explicit finite numbers")
    return tuple(float(item) for item in values)


def _path_sha256(path):
    points = [_point(point) for point in path]
    if not points or any(point is None for point in points):
        raise ValueError("Unknown/nonfinite path identity")
    return hashlib.sha256(json.dumps(points, ensure_ascii=True, separators=(",", ":"),
                                    allow_nan=False).encode("ascii")).hexdigest()


def _snapshot_sha256(signature):
    return hashlib.sha256(repr(signature).encode("ascii")).hexdigest()


def _point_segment_distance(start, finish, center):
    delta = tuple(finish[k] - start[k] for k in (0, 1))
    length_sq = sum(item * item for item in delta)
    fraction = (sum((center[k] - start[k]) * delta[k] for k in (0, 1)) / length_sq
                if length_sq else 0.)
    fraction = max(0., min(1., fraction))
    return math.dist(tuple(start[k] + fraction * delta[k] for k in (0, 1)), center)


def _rectangle_segment_distance(start, finish, rectangle):
    ox, oy, hw, hh = rectangle
    low, high = (ox - hw, oy - hh), (ox + hw, oy + hh)
    delta = tuple(finish[k] - start[k] for k in (0, 1))
    breaks = {0., 1.}
    for axis in (0, 1):
        if delta[axis]:
            for edge in (low[axis], high[axis]):
                fraction = (edge - start[axis]) / delta[axis]
                if 0. < fraction < 1.:
                    breaks.add(fraction)
    breaks = sorted(breaks)
    fractions = list(breaks)
    for left, right in zip(breaks, breaks[1:]):
        mid = (left + right) / 2.
        constant, slope = [], []
        for axis in (0, 1):
            value = start[axis] + mid * delta[axis]
            if value < low[axis]:
                constant.append(low[axis] - start[axis]); slope.append(-delta[axis])
            elif value > high[axis]:
                constant.append(start[axis] - high[axis]); slope.append(delta[axis])
            else:
                constant.append(0.); slope.append(0.)
        denominator = sum(value * value for value in slope)
        if denominator:
            optimum = -sum(a * b for a, b in zip(constant, slope)) / denominator
            fractions.append(max(left, min(right, optimum)))
    return min(math.hypot(*(max(low[k] - (start[k] + t * delta[k]),
        start[k] + t * delta[k] - high[k], 0.) for k in (0, 1))) for t in fractions)


class BridgeGeometry:
    """Immutable explicit collision bounds, not a learned/mechanics model."""

    def __init__(self, rectangles, dynamic, robot_radius, extra_margin):
        self.rectangles = tuple(_numeric_row(row, 4) for row in rectangles)
        self.dynamic = tuple(_numeric_row(row, 3) for row in dynamic)
        if any(not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
               for value in (robot_radius, extra_margin)):
            raise ValueError("Geometry radii must be explicit finite numbers")
        self.robot_radius, self.extra_margin = float(robot_radius), float(extra_margin)
        if (not math.isfinite(self.robot_radius) or self.robot_radius <= 0. or
                not math.isfinite(self.extra_margin) or self.extra_margin != POLICY["planning_extra_margin_m"] or
                any(len(row) != 4 or not all(math.isfinite(value) for value in row) or
                    row[2] < 0. or row[3] < 0. for row in self.rectangles) or
                any(len(row) != 3 or not all(math.isfinite(value) for value in row) or
                    row[2] < 0. for row in self.dynamic)):
            raise ValueError("Unknown/nonfinite geometric collision inputs")

    def physical_clearance(self, point):
        x, y = point
        values = [math.hypot(max(abs(x - ox) - hw, 0.), max(abs(y - oy) - hh, 0.)) - self.robot_radius
                  for ox, oy, hw, hh in self.rectangles]
        values.extend(math.hypot(x - ox, y - oy) - self.robot_radius - min(radius, .05)
                      for ox, oy, radius in self.dynamic)
        if not values:
            raise ValueError("No finite obstacle-clearance oracle")
        return min(values)

    def certificate(self, start, finish):
        start, finish = _point(start), _point(finish)
        if start is None or finish is None:
            raise ValueError("Unknown/nonfinite bridge endpoint")
        physical, planning = {}, {}
        for index, rectangle in enumerate(self.rectangles):
            value = _rectangle_segment_distance(start, finish, rectangle) - self.robot_radius
            physical[f"static_{index}"] = planning[f"static_{index}"] = value
        for index, (ox, oy, radius) in enumerate(self.dynamic):
            value = _point_segment_distance(start, finish, (ox, oy)) - self.robot_radius
            physical[f"dynamic_{index}"] = value - min(radius, .05)
            # Never clip a planning protection radius to the physical proxy.
            planning[f"dynamic_{index}"] = value - radius
        if not physical:
            raise ValueError("No finite obstacle bounds")
        physical_min = min(physical.values()) - _ROUNDING_ALLOWANCE_M
        planning_min = min(planning.values()) - _ROUNDING_ALLOWANCE_M
        length = math.dist(start, finish)
        divisions = max(1, math.ceil(length / POLICY["drawdown_sample_spacing_max_m"]))
        step = length / divisions
        peak = self.physical_clearance(start)
        drawdown = 0.
        for index in range(divisions + 1):
            point = tuple(start[k] + (finish[k] - start[k]) * index / divisions for k in (0, 1))
            value = self.physical_clearance(point)
            peak = max(peak, value)
            drawdown = max(drawdown, peak - value)
        upper = drawdown + 2. * step + _ROUNDING_ALLOWANCE_M
        reasons = []
        if length > POLICY["max_actual_bridge_distance_m"]:
            reasons.append("actual_quantized_bridge_exceeds_original_40cm_bound")
        if physical_min < POLICY["physical_clearance_min_m"]:
            reasons.append("physical_clearance_below_existing_12mm_guard")
        if planning_min < self.extra_margin:
            reasons.append("full_planning_protection_plus_40mm_not_maintained")
        if upper > POLICY["drawdown_limit_m"]:
            reasons.append("continuous_physical_clearance_drawdown_not_certified")
        return {"valid": not reasons, "rejection_reasons": reasons,
            "start_xy_m": list(start), "rest_first_xy_m": list(finish), "length_m": length,
            "physical_min_clearance_m": physical_min,
            "minimum_planning_clearance_m": planning_min,
            "planning_margin_residual_m": planning_min - self.extra_margin,
            "per_obstacle_analytic_physical_min_m": physical,
            "per_obstacle_analytic_planning_min_m": planning,
            "sampled_drawdown_m": drawdown, "drawdown_upper_bound_m": upper,
            "max_sample_spacing_m": step, "sample_count": divisions + 1,
            "clearance_Lipschitz_constant": 1.,
            "bound_formula": "sampled_prefix_drawdown + 2*actual_max_sample_spacing + conservative_rounding_allowance",
            "rounding_allowance_m": _ROUNDING_ALLOWANCE_M,
            "physical_block_radius_cap_m": .05,
            "full_dynamic_planning_radii_retained": True,
            "planning_extra_margin_m": self.extra_margin}


class RefinedEscapeMixin:
    """Keep the parent's successful eight-ray result and work completely intact."""

    def _r5_snapshot(self):
        values = (float(self.res), float(self.xmin), float(self.ymin), float(self.xmax), float(self.ymax))
        if not all(math.isfinite(value) for value in values) or values[0] <= 0.:
            raise ValueError("Unknown/nonfinite map bounds")
        if getattr(self.physical_clearance, "__func__", None) is not nav.GridMap.physical_clearance:
            raise ValueError("Unsupported overridden physical-clearance oracle")
        geometry = BridgeGeometry(nav.OBS, self.dynamic_obstacles, nav.ROBOT_RADIUS, nav.OBS_INFLATE)
        grid = np.asarray(self.grid)
        if grid.dtype != np.bool_ or grid.shape != (self.nx, self.ny):
            raise ValueError("Unknown occupancy grid")
        signature = (values, geometry.rectangles, geometry.dynamic, geometry.robot_radius,
                     geometry.extra_margin, grid.shape, hashlib.sha256(grid.tobytes()).hexdigest())
        return geometry, signature

    def _r5_arrival_ball_certificate(self, center, geometry):
        """Cover every rounded occupancy cell, not just the centre's clearance.

        Closed Voronoi squares over-approximate Python round's tie ownership.
        A strict separation therefore remains safe at every quantization tie.
        The independent analytic sphere bound also keeps all protection radii.
        """
        radius = POLICY["arrival_ball_radius_m"]
        half = self.res / 2.
        occupied = np.argwhere(self.grid)
        if len(occupied):
            centres = np.column_stack((self.xmin + occupied[:, 0] * self.res,
                                       self.ymin + occupied[:, 1] * self.res))
            delta = np.maximum(np.abs(centres - np.asarray(center)) - half, 0.)
            nearest = float(np.min(np.linalg.norm(delta, axis=1))) - _ROUNDING_ALLOWANCE_M
        else:
            # No occupied grid nodes exist, but the independent obstacle
            # certificate below still requires a known finite geometry.
            nearest = math.hypot(self.xmax-self.xmin, self.ymax-self.ymin)
        boundary = min(center[0]-self.xmin, self.xmax-center[0],
                       center[1]-self.ymin, self.ymax-center[1]) - _ROUNDING_ALLOWANCE_M
        analytic = geometry.certificate(center, center)
        planning = analytic["minimum_planning_clearance_m"] - radius
        reasons = []
        if nearest <= radius:
            reasons.append("arrival_ball_intersects_closed_occupied_grid_Voronoi_square")
        if boundary <= radius:
            reasons.append("arrival_ball_not_strictly_inside_map")
        if planning < POLICY["planning_extra_margin_m"]:
            reasons.append("arrival_ball_loses_full_protection_plus40mm")
        return {"valid": not reasons, "rejection_reasons": reasons,
            "radius_m": radius, "center_xy_m": list(center),
            "minimum_occupied_cell_distance_m": nearest,
            "map_boundary_distance_m": boundary,
            "grid_voronoi_half_width_m": half,
            "grid_voronoi_cells_closed_for_conservative_rounding_ties": True,
            "all_grid_cells_free": nearest > radius and boundary > radius,
            "minimum_planning_clearance_m": planning,
            "full_planning_protection_maintained": planning >= POLICY["planning_extra_margin_m"],
            "full_dynamic_planning_radii_retained": True,
            "planning_extra_margin_m": POLICY["planning_extra_margin_m"],
            "rounding_allowance_m": _ROUNDING_ALLOWANCE_M}

    def _r5_clear_execution_bridge(self):
        self._r5_execution_bridge = None
        self._r5_refined_geometry_result = None

    def plan(self, start_xy, goal_xy, start_yaw=0.0, planner="astar", goal_yaw=None):
        # A near start may share the parent's rounded plan-cache key. New
        # refined paths are never retained there: they must receive a fresh
        # exact-start certificate and parent mechanics assessment each query.
        self._r5_clear_execution_bridge()
        self._r5_plan_depth = getattr(self, "_r5_plan_depth", 0) + 1
        try:
            path = super().plan(start_xy, goal_xy, start_yaw, planner=planner, goal_yaw=goal_yaw)
            token = getattr(self, "_r5_execution_bridge", None)
            refined = getattr(self, "_r5_refined_geometry_result", None)
            refined_returned = bool(path is not None and refined is not None and
                _path_sha256(path) == refined["source_path_sha256"])
            if token is not None or refined_returned:
                refined_sha = (token["source_path_sha256"] if token is not None else
                               refined["source_path_sha256"])
                for key, (cached_path, _info) in list(self._plan_cache.items()):
                    if cached_path is not None and _path_sha256(cached_path) == refined_sha:
                        del self._plan_cache[key]
            if refined_returned and token is None:
                # Geometric A*, nominal stable and load-only calls are useful
                # diagnostics, but cannot authorize this new motion fallback.
                self.last_plan_info = dict(self.last_plan_info or {})
                self.last_plan_info.update(accepted=False, path_found=False,
                    failure_reason="new_refined_bridge_requires_full_uncertainty_gate",
                    r5_refined_requires_full_uncertainty_gate=True)
                return None
            return path
        finally:
            self._r5_plan_depth -= 1

    def _resample_path(self, path, spacing=.25):
        token = getattr(self, "_r5_execution_bridge", None)
        if token is None:
            return super()._resample_path(path, spacing=spacing)
        if _path_sha256(path) != token["source_path_sha256"]:
            # Retain the unmatched token so take() rejects instead of silently
            # treating a stale/new path as ordinary parent navigation.
            return super()._resample_path(path, spacing=spacing)
        prefix = [tuple(token["start_xy_m"]), tuple(token["rest_first_xy_m"])]
        tail = super()._resample_path(path[1:], spacing=spacing)
        result = prefix + list(tail[1:])
        token["execution_path_sha256"] = _path_sha256(result)
        token["resample_preserved_certified_first_grid_point"] = True
        return result

    def take_r5_execution_bridge(self, waypoints):
        token = getattr(self, "_r5_execution_bridge", None)
        refined = getattr(self, "_r5_refined_geometry_result", None)
        if token is None:
            if refined is not None:
                # Public helper/geometry/load-only APIs must not turn their
                # unapproved new bridge into an ordinary unhooked path.
                self._r5_refined_geometry_result = None
                certificate = refined["event"]["certificate"]
                return {"binding_valid": False, "full_mechanics_accepted": False,
                    "constraint_mode": None, "event_id": refined["event"]["event_id"],
                    "start_xy_m": list(certificate["start_xy_m"]),
                    "rest_first_xy_m": list(certificate["rest_first_xy_m"]),
                    "certificate": deepcopy(certificate),
                    "source_path_sha256": refined["source_path_sha256"],
                    "binding_rejection_reason": "new_geometry_bridge_missing_full_uncertainty_gate"}
            return None
        self._r5_execution_bridge = None
        self._r5_refined_geometry_result = None
        result = deepcopy(token)
        try:
            expected = token.get("execution_path_sha256", token["source_path_sha256"])
            actual = _path_sha256(waypoints)
            prefix_matches = (len(waypoints) >= 2 and
                _point(waypoints[0]) == tuple(token["start_xy_m"]) and
                _point(waypoints[1]) == tuple(token["rest_first_xy_m"]))
            result["binding_valid"] = bool(actual == expected and prefix_matches and
                token["full_mechanics_accepted"] is True and token["constraint_mode"] == "full" and
                self.r5_bridge_snapshot_matches(token))
            result["received_execution_path_sha256"] = actual
        except (TypeError, ValueError, AttributeError, OverflowError):
            result["binding_valid"] = False
        return result

    def r5_bridge_snapshot_matches(self, token):
        try:
            mechanics_signature, mechanics_exact_sha = self._r5_mechanics_snapshot()
            return (_snapshot_sha256(self._r5_snapshot()[1]) == token["geometry_signature_sha256"] and
                    mechanics_signature == token["mechanics_signature"] and
                    mechanics_exact_sha == token["mechanics_exact_snapshot_sha256"])
        except (TypeError, ValueError, AttributeError, OverflowError, KeyError):
            return False

    def _r5_mechanics_snapshot(self):
        if not is_dataclass(self.mechanics):
            raise ValueError("Unsupported non-dataclass mechanics snapshot")
        signature = json.loads(json.dumps(self.mechanics.signature, allow_nan=False,
            default=lambda item: item.item() if isinstance(item, np.generic) else
                (_ for _ in ()).throw(TypeError("Unknown mechanics signature value"))))
        # The released public signature rounds to 5 decimals. Keep it for
        # provenance, but additionally bind every exact dataclass field.
        exact_sha = hashlib.sha256(repr(exact_key(self.mechanics)).encode("utf-8")).hexdigest()
        return signature, exact_sha

    def _r5_rest_matches_native_rules(self, rest, expected_first, goal):
        if not isinstance(rest, (list, tuple)) or not rest:
            return False
        points = [_point(point) for point in rest]
        if any(point is None for point in points) or points[0] != expected_first:
            return False
        indices = [self.to_idx(*point) for point in points]
        if any(point != tuple(self.to_xy(*index)) or not self.free(*point)
               for point, index in zip(points, indices)):
            return False
        if indices[-1] != self.to_idx(*goal):
            return False
        for (i, j), (ni, nj) in zip(indices, indices[1:]):
            di, dj = ni - i, nj - j
            if max(abs(di), abs(dj)) > 1 or not (di or dj):
                return False
            if di and dj and (self.grid[i + di, j] or self.grid[i, j + dj]):
                return False
        return True

    def _escape_blocked_start(self, start_xy, goal_xy):
        if not getattr(self, "_r5_plan_depth", 0) and not getattr(self, "_r5_route_contexts", []):
            self._r5_clear_execution_bridge()
        start, goal = _point(start_xy), _point(goal_xy)
        if (start is None or goal is None or not all(
                self.xmin <= point[0] <= self.xmax and self.ymin <= point[1] <= self.ymax
                for point in (start, goal))):
            _INPUT_REJECTIONS.append({"reason": "nonfinite_malformed_or_out_of_bounds_helper_endpoint"})
            self.last_plan_info = {"planner": "refined_escape", "accepted": False,
                "path_found": False, "failure_reason": "nonfinite_malformed_or_out_of_bounds_helper_endpoint",
                "r5_fallback_invoked": False, "r5_input_rejected": True}
            return None
        original = super()._escape_blocked_start(start_xy, goal_xy)
        if original is not None:
            return original
        if getattr(self, "_r5_refinement_depth", 0):
            return None
        event = {"event": "refined_escape", "start_xy_m": list(start), "goal_xy_m": list(goal),
            "original_eight_ray_path_found": False, "geometry_candidate_returned": False,
            "rejection_reason": None, "certificate": None, "selected_tier": None,
            "work": {"rays_considered": 0, "distance_samples": 0, "bridge_certificates": 0, "rest_astar_queries": 0},
            "rejection_counts": {}, "rays": [],
            "parent_route_validation": {"status": "not_evaluated_by_geometry_helper",
                "requested_constraint_mode": None, "full_mechanics_accepted": None,
                "mechanics_gate_bypassed": False}}
        _EVENTS.append(event)
        event["event_id"] = len(_EVENTS)
        for context in getattr(self, "_r5_route_contexts", []):
            context.append(event)
        # Only a genuinely invoked new fallback clears stale diagnostics.
        # Ordinary queries and successful legacy escapes are not touched.
        self.last_plan_info = {}
        rejected = Counter()
        try:
            geometry, signature = self._r5_snapshot()
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            event["rejection_reason"] = "unsupported_or_nonfinite_geometry"
            event["geometry_error"] = str(exc)
            self.last_plan_info = {"planner": "refined_escape", "accepted": False,
                "path_found": False, "failure_reason": event["rejection_reason"], "r5_fallback_invoked": True}
            return None
        if not self.free(*goal):
            event["rejection_reason"] = "goal_not_free"
            self.last_plan_info = {"planner": "refined_escape", "accepted": False,
                "path_found": False, "failure_reason": "goal_not_free", "r5_fallback_invoked": True}
            return None
        self._r5_refinement_depth = 1
        try:
            for tier_index, angles in enumerate(POLICY["extra_direction_tiers_deg"], 1):
                options = []
                for degrees in angles:
                    angle = math.radians(degrees)
                    direction = math.cos(angle), math.sin(angle)
                    previous = self.physical_clearance(*start)
                    ray = {"angle_deg": degrees, "tier": tier_index, "samples": 0,
                           "result": "distance_bound_exhausted", "bridge_attempts": []}
                    event["rays"].append(ray)
                    event["work"]["rays_considered"] += 1
                    for index in range(1, 41):
                        distance = index * POLICY["distance_step_m"]
                        point = tuple(start[k] + distance * direction[k] for k in (0, 1))
                        ray["samples"] += 1
                        event["work"]["distance_samples"] += 1
                        clearance = self.physical_clearance(*point)
                        if (not math.isfinite(clearance) or clearance < POLICY["original_escape_absolute_min_m"] or
                                clearance < previous - POLICY["drawdown_limit_m"]):
                            ray["result"] = "original_sampled_clearance_guard_rejected"
                            rejected[ray["result"]] += 1
                            break
                        previous = max(previous, clearance)
                        if not (self.xmin <= point[0] <= self.xmax and self.ymin <= point[1] <= self.ymax):
                            ray["result"] = "sample_out_of_bounds"
                            rejected[ray["result"]] += 1
                            break
                        if not self.free(*point):
                            continue
                        first = tuple(self.to_xy(*self.to_idx(*point)))
                        certificate = geometry.certificate(start, first)
                        arrival_ball = self._r5_arrival_ball_certificate(first, geometry)
                        certificate["arrival_ball_certificate"] = arrival_ball
                        # Flat fields are explicit execution-contract claims;
                        # all underlying measurements remain in the nested proof.
                        certificate["arrival_ball_radius_m"] = arrival_ball["radius_m"]
                        certificate["arrival_ball_all_grid_cells_free"] = arrival_ball["all_grid_cells_free"]
                        certificate["arrival_ball_full_planning_protection_maintained"] = arrival_ball["full_planning_protection_maintained"]
                        if not arrival_ball["valid"]:
                            certificate["valid"] = False
                            certificate["rejection_reasons"].append("whole_existing_arrival_ball_not_certified")
                        event["work"]["bridge_certificates"] += 1
                        ray["bridge_attempts"].append({"distance_m": distance,
                            "generating_sample_xy_m": list(point), "certificate": certificate})
                        if not certificate["valid"]:
                            rejected["returned_quantized_bridge_not_certified"] += 1
                            # The first free grid cell is not automatically a
                            # valid bridge. Continue this same bounded ray.
                            continue
                        event["work"]["rest_astar_queries"] += 1
                        rest = self.astar(point, goal)
                        if rest is None:
                            ray["result"] = "inherited_rest_Astar_unreachable"
                            rejected[ray["result"]] += 1
                            break
                        if not self._r5_rest_matches_native_rules(rest, first, goal):
                            ray["result"] = "rest_path_not_native_grid_or_corner_safe"
                            rejected[ray["result"]] += 1
                            break
                        path = [start] + rest
                        length = math.dist(start, first) + sum(math.dist(a, b) for a, b in zip(rest, rest[1:]))
                        options.append((length, path, certificate, degrees))
                        ray["result"] = "certified_geometry_candidate"
                        break
                if options:
                    if self._r5_snapshot()[1] != signature:
                        event["rejection_reason"] = "geometry_changed_during_refinement"
                        break
                    _, path, certificate, degrees = min(options, key=lambda item: item[0])
                    event.update(geometry_candidate_returned=True, certificate=certificate,
                                 selected_tier=tier_index, selected_angle_deg=degrees)
                    self._r5_refined_geometry_result = {"event": event,
                        "source_path_sha256": _path_sha256(path),
                        "geometry_signature_sha256": _snapshot_sha256(signature)}
                    self.last_plan_info = {"planner": "refined_escape_geometry", "path_found": True,
                        "geometry_candidate_returned": True, "full_mechanics_accepted": None,
                        "r5_fallback_invoked": True}
                    return path
            if event["rejection_reason"] is None:
                event["rejection_reason"] = "no_certified_refined_exit_within_fixed_bounds"
            self.last_plan_info = {"planner": "refined_escape", "accepted": False,
                "path_found": False, "failure_reason": event["rejection_reason"], "r5_fallback_invoked": True}
            return None
        except BaseException as exc:
            event["rejection_reason"] = "exception_during_refinement"
            event["exception_type"] = type(exc).__name__
            raise
        finally:
            self._r5_refinement_depth = 0
            event["rejection_counts"] = dict(sorted(rejected.items()))

    def astar_uncertainty(self, start_xy, goal_xy, start_yaw: float,
                          constraint_mode="full", max_expansions=80000):
        if not getattr(self, "_r5_plan_depth", 0) and not getattr(self, "_r5_route_contexts", []):
            self._r5_clear_execution_bridge()
        contexts = getattr(self, "_r5_route_contexts", None)
        if contexts is None:
            self._r5_route_contexts = contexts = []
        events = []
        contexts.append(events)
        try:
            path = super().astar_uncertainty(start_xy, goal_xy, start_yaw,
                constraint_mode=constraint_mode, max_expansions=max_expansions)
            if events:
                info = dict(self.last_plan_info or {})
                route = info.get("route_mechanics")
                for event in events:
                    if event["geometry_candidate_returned"] and isinstance(route, dict):
                        certificate = event["certificate"]
                        if (path is not None and (len(path) < 2 or
                                _point(path[0]) != tuple(certificate["start_xy_m"]) or
                                _point(path[1]) != tuple(certificate["rest_first_xy_m"]))):
                            event["parent_route_validation"] = {
                                "status": "geometry_reference_not_selected_as_returned_bridge",
                                "requested_constraint_mode": constraint_mode,
                                "full_mechanics_accepted": None, "mechanics_gate_bypassed": False}
                            continue
                        mode = "full" if constraint_mode == "full" else "load_only"
                        accepted = path is not None
                        event["parent_route_validation"] = {
                            "status": ("accepted" if accepted else "rejected") + "_by_parent_" + mode + "_gate",
                            "requested_constraint_mode": constraint_mode,
                            "full_mechanics_accepted": accepted if mode == "full" else None,
                            "mechanics_gate_bypassed": False,
                            "recommended_speed_scale": info.get("recommended_speed_scale", 1.),
                            "route_feasible": route.get("feasible"),
                            "active_constraint": route.get("active_constraint")}
                if path is None:
                    info.update(path_found=False, accepted=False, r5_fallback_invoked=True,
                                r5_current_query_diagnostics=True)
                    self.last_plan_info = info
                refined = getattr(self, "_r5_refined_geometry_result", None)
                if (path is not None and refined is not None and constraint_mode == "full" and
                        refined["event"] in events and
                        refined["event"]["parent_route_validation"]["full_mechanics_accepted"] is True):
                    event = refined["event"]
                    certificate = event["certificate"]
                    matches = (_point(path[0]) == _point(start_xy) == tuple(certificate["start_xy_m"]) and
                        len(path) >= 2 and _point(path[1]) == tuple(certificate["rest_first_xy_m"]) and
                        _path_sha256(path) == refined["source_path_sha256"])
                    self._r5_execution_bridge = {"event_id": event["event_id"],
                        "start_xy_m": list(certificate["start_xy_m"]),
                        "rest_first_xy_m": list(certificate["rest_first_xy_m"]),
                        "certificate": deepcopy(certificate), "constraint_mode": constraint_mode,
                        "full_mechanics_accepted": True, "exact_query_path_matches": matches,
                        "source_path_sha256": refined["source_path_sha256"],
                        "geometry_signature_sha256": refined["geometry_signature_sha256"]}
                    mechanics_signature, mechanics_exact_sha = self._r5_mechanics_snapshot()
                    self._r5_execution_bridge["mechanics_signature"] = mechanics_signature
                    self._r5_execution_bridge["mechanics_exact_snapshot_sha256"] = mechanics_exact_sha
                    # A mismatch remains a consumable invalid binding rather
                    # than becoming an unguarded ordinary path.
                    if not matches:
                        self._r5_execution_bridge["full_mechanics_accepted"] = False
                elif path is not None and refined is not None:
                    certificate = refined["event"]["certificate"]
                    if (len(path) < 2 or _point(path[0]) != tuple(certificate["start_xy_m"]) or
                            _point(path[1]) != tuple(certificate["rest_first_xy_m"])):
                        # An actual uncertainty route can use the geometric
                        # result only as a search reference. Its different
                        # prefix is not this fallback bridge/checkpoint.
                        self._r5_refined_geometry_result = None
            return path
        finally:
            contexts.pop()


class R5GridMap(RefinedEscapeMixin, R3GridMap):
    """The exact R4 map/cache, with a separately qualified opt-in fallback."""


def navigation_recovery_summary():
    return {"enabled": True, "detached": True, "policy": deepcopy(POLICY),
        "fallback_invoked_count": len(_EVENTS),
        "geometry_candidate_returned_count": sum(event["geometry_candidate_returned"] for event in _EVENTS),
        "input_rejection_count": len(_INPUT_REJECTIONS),
        "input_rejections": deepcopy(_INPUT_REJECTIONS), "events": deepcopy(_EVENTS),
        "geometry_candidate_is_not_full_action_acceptance": True,
        "mechanics_and_safety_thresholds_changed": False}
