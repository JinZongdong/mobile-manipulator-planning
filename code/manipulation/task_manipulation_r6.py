"""Candidate-only manipulation gates inside the finite R3 task search.

All parent route, speed, parking and mechanics checks run first. New checks
use observed object identities, private forward kinematics and the complete
end effector; they do not edit any frozen source or reinterpret old results.
"""
from __future__ import annotations

from copy import deepcopy
import time

import numpy as np

import control
import manipulation_geometry_r6 as geometry_module
import task_search_ub4_9_r2 as r2
import task_search_ub4_9_r3 as r3
from manipulation_geometry_r6 import (GRASP_TOOL_Z, PLACE_TOOL_Z,
                                      ManipulatorGeometry, evaluate_manipulation)
from exact_zero_turn_r6 import ExactCurrentPoseNoRotationMixin
from geometric_astar_memo_r6 import GEOMETRIC_ASTAR_MEMO_POLICY
from nav_phase_lattice_r6 import PHASE_LATTICE_POLICY
from clearance_penalty_precompute_r6 import CLEARANCE_TABLE_POLICY


GRASP_TOOL_Z_M = GRASP_TOOL_Z
PLACE_TOOL_Z_M = PLACE_TOOL_Z

# Inputs not listed by the frozen parent but read by private FK, ID lookup,
# or its conservative motion bounds. Exact byte changes invalidate a session.
_R6_FK_MODEL_ARRAY_FIELDS = (
    "site_pos", "site_quat", "site_bodyid", "site_sameframe",
    "geom_bodyid", "geom_rbound", "geom_sameframe", "geom_dataid",
    "body_parentid", "body_jntadr", "body_jntnum", "body_mocapid", "body_sameframe",
    "jnt_qposadr", "jnt_type", "jnt_bodyid", "qpos0",
    "name_bodyadr", "name_jntadr", "name_geomadr", "name_siteadr", "names",
)
_R6_EE_POLICY = {
    "clearance_m": .012, "floor_clearance_m": None, "max_samples": 1025,
    "gripper_qpos": None, "held_payload": None,
    "nominal_jaw_policy": "open_descent_commanded_closure_and_full_stroke_place_union",
    "nominal_jaw_ranges_m": ((0., .025), (0., .025)),
    "nominal_payload_policy": "tool_relative_upright_verified_grasp_forecast",
    "nominal_payload_padding_m": .002,
    "probe_lift_m": .035,
}


def _module_constants(module):
    # Include new envelope-policy constants as well as BLOCK_HALF and _EPS.
    # These modules expose only data under uppercase names; exact_key retains
    # arrays' dtype, shape and bytes, without decimal rounding.
    def canonical(value):
        if isinstance(value, (set, frozenset)):
            return tuple(sorted((canonical(item) for item in value), key=repr))
        if isinstance(value, dict):
            return {key: canonical(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return tuple(canonical(item) for item in value)
        return deepcopy(value)
    return {name: canonical(value) for name, value in vars(module).items()
            if name.isupper()}


class _PlanningGeometry(ManipulatorGeometry):
    """Count real private FK calls, without changing a live model/data value."""
    def __init__(self, model):
        self.r6_fk_calls = 0
        super().__init__(model)

    def _fk(self, *args, **kwargs):
        self.r6_fk_calls += 1
        return super()._fk(*args, **kwargs)


class _R6SessionWithoutExactZeroTurn(r3.R3TaskSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache["r6_end_effector"] = {}
        self.r6_geometry = _PlanningGeometry(self.env.model)
        self.r6_actual_evaluations = 0
        self.record["immutable_model_signature"]["r6_fk_model_array_fields"] = list(_R6_FK_MODEL_ARRAY_FIELDS)
        self.record["immutable_model_signature"]["r6_geometry_and_control_constants"] = {
            "geometry": sorted(_module_constants(geometry_module)),
            "control": sorted(_module_constants(control)),
            "policy": deepcopy(_R6_EE_POLICY),
        }

    def model_signature(self):
        # Called during parent construction, before r6_geometry exists.
        model = getattr(self.env, "model", None)
        return r2.exact_key((super().model_signature(), {
            "r6_fk_arrays": {name: np.asarray(getattr(model, name)).copy()
                for name in _R6_FK_MODEL_ARRAY_FIELDS if hasattr(model, name)},
            "r6_model_dimensions": {name: getattr(model, name)
                for name in ("nq", "nv", "njnt", "ngeom", "nsite", "nbody") if hasattr(model, name)},
            "r6_geometry_constants": _module_constants(geometry_module),
            "r6_control_constants": _module_constants(control),
            "r6_planning_policy": deepcopy(_R6_EE_POLICY),
            "r6_low_heights_m": (GRASP_TOOL_Z_M, PLACE_TOOL_Z_M),
            "r6_geometric_astar_reference_policy": deepcopy(GEOMETRIC_ASTAR_MEMO_POLICY),
            "r6_coarse_lattice_phase_policy": deepcopy(PHASE_LATTICE_POLICY),
            "r6_native_clearance_table_policy": deepcopy(CLEARANCE_TABLE_POLICY),
        }))

    def end_effector_assessment(self, positions, color, stage, spot, target, goal_yaw, low_z):
        """Memoize only this pure EE query after the full parent gate passed.

        The inherited cache checks the original live snapshot on hits and
        before/after computations, and deep-copies positive and negative data.
        Route/parking/mechanics validation and logical work counts stay outside.
        """
        key = {"positions": positions, "color": color, "stage": stage,
            "spot": spot, "target": target, "yaw": goal_yaw, "height": low_z,
            "snapshot_signature": self.snapshot_signature,
            "policy": _R6_EE_POLICY,
            "nominal_payload_offset_tool_m": (0., 0., geometry_module.BLOCK_HALF - GRASP_TOOL_Z_M),
            "nominal_payload_rotation_tool": np.eye(3)}
        hits_before = self.cache_stats["r6_end_effector_hits"]
        evaluations_before = self.r6_actual_evaluations
        fk_before = self.r6_geometry.r6_fk_calls

        def compute():
            self.r6_actual_evaluations += 1
            return evaluate_manipulation(self.env, base_xy=spot,
                base_yaw=goal_yaw, target_xy=target, stage=stage,
                obstacles=positions, target_color=color, low_tool_z=low_z,
                geometry=self.r6_geometry, clearance_m=_R6_EE_POLICY["clearance_m"],
                floor_clearance_m=_R6_EE_POLICY["floor_clearance_m"],
                max_samples=_R6_EE_POLICY["max_samples"],
                gripper_qpos=_R6_EE_POLICY["gripper_qpos"],
                held_payload=_R6_EE_POLICY["held_payload"])

        result = self.cached("r6_end_effector", key, compute)
        telemetry = {"cache_hit": self.cache_stats["r6_end_effector_hits"] > hits_before,
            "cached_report_sample_count": result.get("sample_count"),
            "actual_evaluate_calls": self.r6_actual_evaluations - evaluations_before,
            "actual_private_fk_calls": self.r6_geometry.r6_fk_calls - fk_before}
        return result, telemetry

    def end_effector_cache_metrics(self):
        return {"scope": "one_task_session_only; exact_inputs; deep_copy_positive_and_negative",
            "entries": len(self.cache["r6_end_effector"]),
            "hits": self.cache_stats["r6_end_effector_hits"],
            "misses": self.cache_stats["r6_end_effector_misses"],
            "actual_evaluate_calls": self.r6_actual_evaluations,
            "actual_private_fk_calls": self.r6_geometry.r6_fk_calls,
            "cached_report_sample_counts_are_not_new_fk_computations": True,
            "controller_cache_or_cross_session_reuse": False,
            "parent_work_budgets_and_safety_thresholds_changed": False}

    def ensure_control_ready(self, stage):
        super().ensure_control_ready(stage)
        if (getattr(self.env, "r6_manipulation_abort_request", None) is not None
                or getattr(self.env, "r6_navigation_blocked", False)
                or getattr(self.env, "r6_replan_request", None) is not None
                or getattr(self.env, "r6_post_release_departure_request", None) is not None
                or getattr(self.env, "arm_tracking_abort_request", None) is not None):
            raise r2.PlanningSafetyAbort("manipulation_recovery_required",
                                        "unresolved_R6_manipulation_event:" + stage)

    def _validate(self, positions, zone, start, yaw, action, overrides):
        checked, reason = super()._validate(positions, zone, start, yaw, action, overrides)
        if checked is None:
            return None, reason
        color = action["color"]
        route = checked["execution_route_check"]
        stages = (("pick", action["pick_spot"], positions[color],
                   route["pick_goal_yaw_rad"], GRASP_TOOL_Z_M),
                  ("place", action["drop_spot"], action["drop_xy"],
                   route["delivery_goal_yaw_rad"], PLACE_TOOL_Z_M))
        accepted = {}
        for stage, spot, target, goal_yaw, low_z in stages:
            result, telemetry = self.end_effector_assessment(
                positions, color, stage, spot, target, goal_yaw, low_z)
            self.trace.append({"stage": "execution.complete_end_effector_" + stage,
                "color": color, "base_xy_m": list(spot),
                "base_yaw_rad": float(goal_yaw), "assessment": deepcopy(result),
                "r6_end_effector_cache": telemetry})
            if result.get("passed") is not True:
                return None, ("pick" if stage == "pick" else "delivery") + "_end_effector_sweep_rejected"
            accepted[stage] = result
        checked["r6_manipulation_geometry"] = accepted
        checked["r6_grasp_tool_z_m"] = GRASP_TOOL_Z_M
        return checked, None

    def validate_yaws(self, positions, zone, start, yaw, action):
        # Keep the original total yaw-retry ceiling. Every alternative repeats
        # the full parent's mechanics gate as well as the new geometry gate.
        queue, seen, attempts = [{}], set(), 0
        last_reason = "no_verified_manipulation_yaw"
        while queue and attempts <= self.policy.yaw_retries:
            override = queue.pop(0)
            key = r2.exact_key(override)
            if key in seen:
                continue
            seen.add(key)
            checked, reason = self.validate(positions, zone, start, yaw, action, override)
            if checked is not None:
                if attempts:
                    checked["r6_alternative_terminal_yaw_queries"] = attempts
                return checked, None, attempts
            last_reason = reason
            retryable = {"pick_goal_yaw_turn_rejected_by_mechanics": "pick",
                "delivery_goal_yaw_turn_rejected_by_mechanics": "delivery",
                "pick_end_effector_sweep_rejected": "pick",
                "delivery_end_effector_sweep_rejected": "delivery"}
            leg = retryable.get(reason)
            if leg is None:
                return None, reason, attempts
            context = self.validation_context.get(self._validation_key, {})
            reference = context.get("pick_path_yaw" if leg == "pick" else "delivery_path_yaw", yaw)
            target = positions[action["color"]] if leg == "pick" else action["drop_xy"]
            spot = action["pick_spot"] if leg == "pick" else action["drop_spot"]
            for alternative in self.rank_yaws(spot, target, reference):
                candidate = {**override, leg: float(alternative)}
                if r2.exact_key(candidate) not in seen:
                    queue.append(candidate)
            if not queue or attempts >= self.policy.yaw_retries:
                break
            attempts += 1
        return None, last_reason, attempts


class R6TaskSession(ExactCurrentPoseNoRotationMixin, _R6SessionWithoutExactZeroTurn):
    """Full original action gates with a narrowly witnessed no-extra-turn case."""


class R6TaskSearchEngine(r3.R3TaskSearchEngine):
    def choose_target(self, env, per, args, done, failed):
        # Explicit session construction avoids mutating the R3 module's class
        # binding or wrapping its exact leaf caches a second time.
        session = R6TaskSession(self, env, per, args, done, failed)
        scope = r3.LeafCacheScope()
        scope.r6_geometric_session = session
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            session.ensure_control_ready("choose_entry")
            target, info = (session.choose() if args.task_planner == "full" else
                            self._legacy_choose(env, per, args, done, failed))
            session.ensure_control_ready("choose_return")
            session.assert_snapshot("choose_return")
            scope.assert_immutable()
        except r2.WorkBudgetExhausted:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_work_budget_exhausted"
        except r2.SnapshotChanged:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_snapshot_changed_reobserve_required"
        except r2.PlanningSafetyAbort as exc:
            target, info = None, session.info
            session.record["terminal_category"] = exc.category
            session.record["planning_safety_abort_reason"] = exc.reason
        finally:
            r3._ACTIVE_SCOPE.reset(token)
            session.record["planning_wall_s"] = float(time.perf_counter() - session.started)
            session.record["work"] = dict(session.work)
            session.record["cache"] = dict(session.cache_stats)
            session.record["r6_end_effector_cache"] = session.end_effector_cache_metrics()
            session.record["r6_lattice_phase"] = [
                {"map_index": index, **grid.phase_lattice_summary()}
                for index, grid in enumerate(session.r3_maps)
                if getattr(grid, "r6_phase_events", None)]
            session.record["r3_performance"] = {"leaf": dict(scope.metrics),
                "geometry": session.geometry_metrics(),
                "leaf_cache_scope": "one_choose_target; exact_inputs; deep_copy",
                "array_preparation": "same_calibrated_model_and_numpy_operations",
                "parent_work_budgets_and_mechanics_thresholds_changed": False}
        selected = (info or {}).get("_selected_plan")
        if target is None:
            info.pop("_selected_plan", None)
            selected = None
        session.record["selected_color"] = target
        session.record["selected_action"] = deepcopy(selected)
        session.record["budget_exit_paths"] = r2.budget_paths(session.record)
        if target is None:
            self.parent7._terminal_task_events.append({"event": "task_planner_returned_no_action",
                "category": session.record.get("terminal_category", "no_verified_executable_action"),
                "r2_session_index": len(self.history),
                "budget_exit_paths": session.record["budget_exit_paths"],
                "done": sorted(done), "failed": sorted(failed), "remaining": session.remaining,
                "full_search": deepcopy(info.get("_full_search", {})),
                "geometric_search": deepcopy(info.get("_geometric_search", {})),
                "expanded_recovery": deepcopy(info.get("_expanded_task_recovery", {})),
                "adaptive_drop_recovery": deepcopy(info.get("_adaptive_drop_slot_recovery", {}))})
        info["_r2_search_session"] = {"index": len(self.history), "selected_color": target,
            "budget_basis": "logical work", "work": dict(session.work), "cache": dict(session.cache_stats)}
        self.history.append(deepcopy(session.record))
        print(f"[task-r6] selected={target} work={dict(session.work)} "
              f"wall={session.record['planning_wall_s']:.2f}s")
        return target, info

    def summary(self):
        result = super().summary()
        result["r6_manipulation_gate"] = {"enabled": True,
            "parent_mechanics_and_speed_gates_preserved": True,
            "observed_color_identity_required": True,
            "full_rolling_expanded_and_adaptive_paths_covered": True,
            "grasp_tool_z_m": GRASP_TOOL_Z_M,
            "place_tool_z_m": PLACE_TOOL_Z_M,
            "old_probe_centering_and_drop_thresholds_changed": False}
        return result
