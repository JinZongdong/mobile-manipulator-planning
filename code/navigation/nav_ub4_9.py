"""U-B4.9 planner correction for coarse-grid start-cell aliasing.

The U-B4 uncertainty planner searches on a 40 mm lattice over a 20 mm
occupancy grid.  A physically clear continuous start can round to an occupied
coarse cell next to a placed block.  The parent planner then expands only a
tiny disconnected pocket even though its geometric A* finds a valid route.

This subclass changes no mechanics model or threshold.  It reuses the
parent's existing monotone-clearance escape routine only for that precisely
identified alias condition, and subjects the resulting route to the same
route-level mechanics gate and registered speed scales.
"""
from __future__ import annotations

from dataclasses import replace

from main_ub4_7 import frozen_main


ParentGridMap = frozen_main.GridMap


class AliasSafeGridMap(ParentGridMap):
    """Recover a safe route when coarse quantization occupies the start."""

    _UNCERTAINTY_COARSE_RES_M = 0.04

    def _assess_alias_escape(self, path, start_yaw, constraint_mode,
                             start_xy, coarse_start_xy):
        recommended_speed_scale = 1.0
        route = self.mechanics.assess_route(path, start_yaw)
        if constraint_mode == "full" and not route["feasible"]:
            for scale in (0.85, 0.70, 0.55, 0.40):
                scaled = replace(
                    self.mechanics,
                    nominal_speed_mps=(
                        self.mechanics.nominal_speed_mps * scale),
                    nominal_turn_rate_rps=(
                        self.mechanics.nominal_turn_rate_rps * scale),
                )
                candidate = scaled.assess_route(path, start_yaw)
                if candidate["feasible"]:
                    route = candidate
                    recommended_speed_scale = scale
                    break
        accepted = (
            route["feasible"] if constraint_mode == "full" else
            route["max_utilization_components"]["wheel_load"] <= 1.0
        )
        self.last_plan_info = {
            "planner": ("ustable_alias_escape" if constraint_mode == "full"
                        else "zmp_alias_escape"),
            "expanded": None,
            "cost": None,
            "mechanics_rejections": 0,
            "route_mechanics": route,
            "accepted": bool(accepted),
            "heuristic_weight": 1.08,
            "recommended_speed_scale": float(recommended_speed_scale),
            "coarse_start_alias_recovered": bool(accepted),
            "continuous_start_xy": [float(v) for v in start_xy],
            "coarse_start_xy": [float(v) for v in coarse_start_xy],
            "start_physical_clearance_m": float(
                self.physical_clearance(*start_xy)),
        }
        return path if accepted else None

    def astar_uncertainty(self, start_xy, goal_xy, start_yaw,
                          max_expansions=120000, constraint_mode="full"):
        start_xy = tuple(float(v) for v in start_xy)
        coarse = self._UNCERTAINTY_COARSE_RES_M
        coarse_ix = int(round((start_xy[0] - self.xmin) / coarse))
        coarse_iy = int(round((start_xy[1] - self.ymin) / coarse))
        coarse_start_xy = (
            self.xmin + coarse_ix * coarse,
            self.ymin + coarse_iy * coarse,
        )
        if (self.free(*start_xy) and
                not self.free(*coarse_start_xy)):
            escape = self._escape_blocked_start(start_xy, goal_xy)
            if escape is None:
                self.last_plan_info = {
                    "planner": ("ustable_alias_escape"
                                if constraint_mode == "full"
                                else "zmp_alias_escape"),
                    "expanded": 0,
                    "cost": None,
                    "mechanics_rejections": 0,
                    "failure_reason": "coarse_start_alias_escape_failed",
                    "coarse_start_alias_recovered": False,
                    "continuous_start_xy": [float(v) for v in start_xy],
                    "coarse_start_xy": [float(v) for v in coarse_start_xy],
                    "start_physical_clearance_m": float(
                        self.physical_clearance(*start_xy)),
                }
                return None
            return self._assess_alias_escape(
                escape, float(start_yaw), constraint_mode,
                start_xy, coarse_start_xy)
        return super().astar_uncertainty(
            start_xy, goal_xy, start_yaw,
            max_expansions=max_expansions, constraint_mode=constraint_mode)

