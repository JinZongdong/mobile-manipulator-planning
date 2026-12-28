"""Release hardening for the promoted U-B4.9 planner.

The frozen U-B4.9 candidate remains untouched so its preregistered holdout
hashes stay verifiable.  This release patch preserves the candidate's alias
recovery algorithm while restoring the parent GridMap public signature,
default 80 000-state search budget, and input validation contract.
"""
from __future__ import annotations

import math

from nav_ub4_9 import AliasSafeGridMap


class ReleaseAliasSafeGridMap(AliasSafeGridMap):
    """U-B4.9 alias recovery with the parent planner API contract."""

    _ALIAS_MIN_PHYSICAL_CLEARANCE_M = 0.012

    def _reject_alias(self, reason, start, coarse_start, clearance,
                      constraint_mode):
        self.last_plan_info = {
            "planner": ("ustable_alias_escape"
                        if constraint_mode == "full" else
                        "zmp_alias_escape"),
            "expanded": 0,
            "cost": None,
            "mechanics_rejections": 0,
            "accepted": False,
            "failure_reason": reason,
            "coarse_start_alias_triggered": True,
            "coarse_start_alias_escape_found": False,
            "coarse_start_alias_mechanics_accepted": False,
            "coarse_start_alias_recovered": False,
            "continuous_start_xy": [float(value) for value in start],
            "coarse_start_xy": [float(value) for value in coarse_start],
            "start_physical_clearance_m": float(clearance),
        }
        return None

    def _alias_path_has_safe_bridge(self, path, start, goal):
        if not path:
            return False
        points = [tuple(float(value) for value in point) for point in path]
        if not all(math.isfinite(value) for point in points for value in point):
            return False
        if math.dist(points[0], start) > 1e-9:
            return False
        # Fine-grid A* ends at the nearest 20 mm cell centre.  Its worst-case
        # endpoint quantization is sqrt(2) * 10 mm, which the base planner and
        # controller already accept.
        if math.dist(points[-1], goal) > self.res / math.sqrt(2.0) + 1e-9:
            return False
        if len(points) < 2:
            return math.dist(start, goal) <= 1e-6
        first = points[1]
        distance = math.dist(start, first)
        samples = max(1, int(math.ceil(distance / 0.010)))
        for index in range(samples + 1):
            fraction = index / samples
            xy = (
                start[0] + (first[0] - start[0]) * fraction,
                start[1] + (first[1] - start[1]) * fraction,
            )
            # The path deliberately exits a conservatively inflated grid
            # band.  Match the execution guard: require real-body clearance,
            # not occupancy-grid freedom, along this short bridge.
            if (self.physical_clearance(*xy) + 1e-12 <
                    self._ALIAS_MIN_PHYSICAL_CLEARANCE_M):
                return False
        return True

    def astar_uncertainty(self, start_xy, goal_xy, start_yaw: float,
                          constraint_mode: str = "full",
                          max_expansions: int = 80000):
        if self.mechanics is None:
            raise ValueError("不确定性力学规划器需要MechanicsProfile")
        if constraint_mode not in ("full", "load_only"):
            raise ValueError(f"未知约束模式: {constraint_mode}")

        start = tuple(float(value) for value in start_xy)
        goal = tuple(float(value) for value in goal_xy)
        if (len(start) != 2 or len(goal) != 2 or
                not all(math.isfinite(value) for value in (*start, *goal)) or
                not math.isfinite(float(start_yaw))):
            self.last_plan_info = {
                "planner": "ustable", "expanded": 0, "cost": None,
                "mechanics_rejections": 0, "accepted": False,
                "failure_reason": "nonfinite_or_malformed_endpoint",
                "coarse_start_alias_triggered": False,
            }
            return None
        if not (self.xmin <= start[0] <= self.xmax and
                self.ymin <= start[1] <= self.ymax):
            self.last_plan_info = {
                "planner": "ustable", "expanded": 0, "cost": None,
                "mechanics_rejections": 0, "accepted": False,
                "failure_reason": "start_out_of_bounds",
                "coarse_start_alias_triggered": False,
            }
            return None
        if not (self.xmin <= goal[0] <= self.xmax and
                self.ymin <= goal[1] <= self.ymax and self.free(*goal)):
            self.last_plan_info = {
                "planner": "ustable", "expanded": 0, "cost": None,
                "mechanics_rejections": 0, "accepted": False,
                "failure_reason": "goal_out_of_bounds_or_occupied",
                "coarse_start_alias_triggered": False,
            }
            return None
        coarse = self._UNCERTAINTY_COARSE_RES_M
        coarse_start = (
            self.xmin + int(round((start[0] - self.xmin) / coarse)) * coarse,
            self.ymin + int(round((start[1] - self.ymin) / coarse)) * coarse,
        )
        alias_triggered = bool(
            self.free(*start) and not self.free(*coarse_start))

        clearance = float(self.physical_clearance(*start))
        if (alias_triggered and
                clearance + 1e-12 < self._ALIAS_MIN_PHYSICAL_CLEARANCE_M):
            return self._reject_alias(
                "coarse_start_alias_insufficient_physical_clearance",
                start, coarse_start, clearance, constraint_mode)

        path = super().astar_uncertainty(
            start, goal, start_yaw,
            max_expansions=max_expansions,
            constraint_mode=constraint_mode,
        )
        info = dict(self.last_plan_info or {})
        info["coarse_start_alias_triggered"] = alias_triggered
        if alias_triggered:
            escape_found = info.get("route_mechanics") is not None
            mechanics_accepted = bool(info.get("accepted", path is not None))
            if path is not None and not self._alias_path_has_safe_bridge(
                    path, start, goal):
                path = None
                info["accepted"] = False
                info["failure_reason"] = "coarse_start_alias_bridge_unsafe"
            info["coarse_start_alias_escape_found"] = escape_found
            info["coarse_start_alias_mechanics_accepted"] = mechanics_accepted
            info["coarse_start_alias_recovered"] = bool(path is not None)
            if path is None and "failure_reason" not in info:
                info["failure_reason"] = (
                    "coarse_start_alias_mechanics_rejected" if escape_found
                    else "coarse_start_alias_escape_failed")
            recommended = float(info.get("recommended_speed_scale", 1.0))
            registered = (1.0, 0.85, 0.70, 0.55, 0.40)
            if path is None and escape_found:
                tested = list(registered)
            else:
                tested = []
                for scale in registered:
                    tested.append(scale)
                    if abs(scale - recommended) <= 1e-12:
                        break
            info["alias_registered_speed_scales_tested"] = tested
        self.last_plan_info = info
        return path

