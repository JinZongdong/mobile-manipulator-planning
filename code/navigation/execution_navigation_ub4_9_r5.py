"""A certified new escape is a checkpoint, never an unverified tail splice.

Ordinary paths inherit the frozen R4 driver without extra motion. For a
query-bound R5 bridge, every tracker first uses the original guarded drive_to
and original arrival tolerance. Measured stopping conditions are then checked,
and False requests the parent's existing bounded fresh-plan loop. No recursive
retry, pose write, holding override, or safety-threshold relaxation is added.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math

import main_ub4_9_r4 as parent
from nav_v6 import SafetyReplan


class R5KinematicDriver(parent.R4KinematicDriver):
    def __init__(self, *args, **kwargs):
        self._r5_bridge_abort_reason = None
        super().__init__(*args, **kwargs)
        self.refined_exit_execution_events = []

    def _r2_motion_entry_rejected(self):
        if self._r5_bridge_abort_reason is not None:
            self.env.stop_wheels()
            return True
        return super()._r2_motion_entry_rejected()

    def plan_and_drive(self, *args, **kwargs):
        if self._r5_bridge_abort_reason is not None:
            self.env.stop_wheels()
            self.gmap.last_plan_info = {"path_found": False, "accepted": False,
                "failure_reason": self._r5_bridge_abort_reason,
                "r5_terminal_navigation_abort": True}
            return False, None
        return super().plan_and_drive(*args, **kwargs)

    def _recover_from_safety_replan(self):
        if self._r5_bridge_abort_reason is not None:
            self.env.stop_wheels()
            return
        return super()._recover_from_safety_replan()

    def _r5_terminal_bridge_abort(self, event):
        self._r5_bridge_abort_reason = "refined_exit_payload_state_or_numerical_abort"
        event.update(task_navigation_terminal_abort=True,
                     failure_reason=self._r5_bridge_abort_reason)
        self.env.stop_wheels()
        self._observe_execution_state()
        # Also covers a future estimator's separately named latch, which the
        # frozen monitor may not know. It must not become an ordinary replan.
        raise SafetyReplan(self._r5_bridge_abort_reason)

    def _r5_abort_latch_active(self):
        return any(getattr(self.env, name, None) is not None for name in (
            "payload_abort_request", "state_confidence_abort_request",
            "state_estimation_abort_request", "r2_numerical_abort_request")) or any(
            bool(getattr(self, name, False)) for name in (
                "_payload_abort_active", "_state_confidence_abort_active",
                "_terminal_numerical_abort"))

    def _r5_current_speed_contract_matches(self):
        contract = self.route_speed_contract
        if contract is None:
            return False
        record = asdict(contract)
        info = self.gmap.last_plan_info
        profile = self.gmap.mechanics
        return bool(record == info.get("speed_contract") and
            record["recommendation"] == info.get("recommended_speed_scale", 1.) == self.planning_speed_scale and
            record["holding"] == bool(getattr(self.env, "holding", False)) and
            record["feedback_scale"] == self.feedback_speed_scale and
            record["transport_scale"] == self.transport_speed_scale and
            (record["profile_linear_limit_mps"], record["profile_angular_limit_rps"]) == self._speed_profile_limits and
            record["profile_linear_limit_mps"] == profile.nominal_speed_mps and
            record["profile_angular_limit_rps"] == profile.nominal_turn_rate_rps)

    def follow_path(self, waypoints, goal_yaw=None):
        if self._r5_bridge_abort_reason is not None:
            self.env.stop_wheels()
            return False
        take = getattr(self.gmap, "take_r5_execution_bridge", None)
        try:
            token = take(waypoints) if callable(take) else None
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            token = {"binding_valid": False, "token_error_type": type(exc).__name__}
        except BaseException:
            self.env.stop_wheels()
            raise
        if token is None:
            return super().follow_path(waypoints, goal_yaw=goal_yaw)

        event = {
            "event": "protected_refined_exit_checkpoint",
            "binding_valid": False,
            "motion_invoked": False,
            "inherited_drive_returned_success": False,
            "actual_exit_verified": False,
            "fresh_plan_required": True,
            "direct_tail_execution_permitted": False,
            "parent_three_round_budget_changed": False,
            "failure_reason": None,
            "source_path_sha256": token.get("source_path_sha256") if isinstance(token, dict) else None,
            "navigation_event_id": token.get("event_id") if isinstance(token, dict) else None,
        }
        self.refined_exit_execution_events.append(event)
        try:
            if self._r2_motion_entry_rejected():
                event["failure_reason"] = "inherited_terminal_or_speed_guard_rejected"
                return False
            if self._r5_abort_latch_active():
                self._r5_terminal_bridge_abort(event)
            if (not isinstance(token, dict) or token.get("binding_valid") is not True or
                    token.get("full_mechanics_accepted") is not True or
                    token.get("constraint_mode") != "full"):
                event["failure_reason"] = "missing_current_full_mechanics_execution_binding"
                return False
            if not self._r5_current_speed_contract_matches():
                event["failure_reason"] = "missing_or_mismatched_current_route_speed_contract"
                return False
            start = tuple(float(value) for value in token["start_xy_m"])
            goal = tuple(float(value) for value in token["rest_first_xy_m"])
            actual = tuple(float(value) for value in self.env.chassis_xy())
            if (len(start) != 2 or len(goal) != 2 or len(actual) != 2 or
                    not all(math.isfinite(value) for point in (start, goal, actual) for value in point) or
                    start != actual or not self.gmap.r5_bridge_snapshot_matches(token)):
                event["failure_reason"] = "bridge_start_or_geometry_no_longer_matches_evaluated_query"
                return False
            certificate = token.get("certificate", {})
            if (certificate.get("valid") is not True or
                    certificate.get("arrival_ball_radius_m") != .067 or
                    certificate.get("arrival_ball_all_grid_cells_free") is not True or
                    certificate.get("arrival_ball_full_planning_protection_maintained") is not True):
                event["failure_reason"] = "missing_complete_existing_arrival_ball_certificate"
                return False
            event.update(binding_valid=True, start_xy_m=list(start), target_xy_m=list(goal),
                         motion_invoked=True, start_time_s=float(self.env.data.time),
                         full_mechanics_accepted=True, constraint_mode="full",
                         route_speed_contract=asdict(self.route_speed_contract))
            # The inherited loaded driver already uses max(tol, .067); do not
            # pretend a tighter requested tolerance overrides that policy.
            distance = math.dist(actual, goal)
            returned = bool(self.drive_to(goal, tol=.050,
                timeout=max(45., distance / .050 + 25.)))
            stopped = tuple(float(value) for value in self.env.chassis_xy())
            finite = len(stopped) == 2 and all(math.isfinite(value) for value in stopped)
            remaining = math.dist(stopped, goal) if finite else None
            free = bool(finite and self.gmap.free(*stopped))
            clearance = self.gmap.physical_clearance(*stopped) if finite else None
            unchanged = bool(self.gmap.r5_bridge_snapshot_matches(token))
            terminal = bool(self._r2_motion_entry_rejected())
            abort_latched = self._r5_abort_latch_active()
            verified = bool(returned and finite and free and unchanged and not terminal and
                not abort_latched and
                remaining <= .067 and math.isfinite(clearance) and clearance >= .012)
            event.update(inherited_drive_returned_success=returned,
                final_xy_m=list(stopped), final_distance_to_checkpoint_m=remaining,
                final_grid_free=free, final_physical_clearance_m=clearance,
                geometry_unchanged=unchanged, actual_exit_verified=verified,
                inherited_abort_latch_active=abort_latched,
                finished_time_s=float(self.env.data.time),
                outcome=("exit_verified_requires_fresh_plan" if verified else
                         "exit_unverified_stop_and_parent_bounded_replan"))
            if not verified:
                event["failure_reason"] = "inherited_motion_or_measured_exit_postcondition_failed"
            if abort_latched:
                self._r5_terminal_bridge_abort(event)
            # Even a successful exit must get a new model/speed contract/path
            # from the actual stopping state. Never splice P to the old tail.
            return False
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            event.update(failure_reason="invalid_execution_bridge_or_postcondition",
                         error_type=type(exc).__name__, error=str(exc))
            return False
        finally:
            self.env.stop_wheels()

    def refined_exit_execution_summary(self):
        events = deepcopy(self.refined_exit_execution_events)
        return {"enabled": True, "detached": True,
            "guard_chain": "inherited_frozen_R4_R2_R1",
            "policy": "query_bound_bridge_checkpoint_then_measured_exit_and_parent_fresh_plan",
            "all_trackers_intercepted_before_lookahead_or_waypoint_skipping": True,
            "original_empty_or_loaded_arrival_tolerances_preserved": True,
            "parent_three_round_budget_changed": False,
            "terminal_bridge_abort_latched": self._r5_bridge_abort_reason is not None,
            "terminal_bridge_abort_reason": self._r5_bridge_abort_reason,
            "checkpoint_count": len(events),
            "verified_exit_count": sum(event["actual_exit_verified"] for event in events),
            "events": events}

    def planning_summary(self):
        result = super().planning_summary()
        result["refined_exit_execution"] = self.refined_exit_execution_summary()
        return result
