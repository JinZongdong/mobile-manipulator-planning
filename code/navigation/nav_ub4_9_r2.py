"""R2 speed-state hardening; frozen R1 navigation and mechanics remain intact.

The route recommendation is relative to the profile evaluated in that route.
The previous route's recommendation must therefore not enter a new profile.
Persistent feedback and transport limits do enter it, exactly once.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from execution_safety_ub4_9_r2 import numerical_abort_reason
from nav_ub4_7 import ClosedLoopKinematicDriver
from nav_v6 import SafetyReplan


MECHANICS_MODES = frozenset(("stable", "ustable", "zmp"))


@dataclass(frozen=True)
class RouteSpeedContract:
    """Immutable evaluated upper limits, not a claim about actual vehicle speed."""

    index: int
    holding: bool
    profile_linear_limit_mps: float
    profile_angular_limit_rps: float
    recommendation: float
    feedback_scale: float
    transport_scale: float
    evaluated_linear_limit_mps: float
    evaluated_angular_limit_rps: float


class R2KinematicDriver(ClosedLoopKinematicDriver):
    """Retain U-B4.7 feedback/recovery but bind execution to each route model."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.route_speed_contract = None
        self.speed_contract_records = []
        self.speed_contract_faults = []
        self.speed_contract_cap_count = 0
        self._speed_profile_limits = None
        self._building_speed_profile = False
        self._speed_contract_fault = None

    def _r2_check_terminal_numerical_abort(self):
        reason = numerical_abort_reason(self.env)
        if reason is None and not self._terminal_numerical_abort:
            return False
        reason = reason or "latched_driver_numerical_abort"
        existing = getattr(self.env, "r2_numerical_abort_request", None)
        if isinstance(existing, dict):
            reason = existing.get("reason", reason)
        now = float(self.env.data.time)
        timestamp = now if math.isfinite(now) else None
        if not self._terminal_numerical_abort:
            self.numerical_abort_count += 1
            self.feedback_events.append({
                "time_s": timestamp, "action": "numerical_abort",
                "reason": reason, "state_source": "mujoco_state_and_warning_monitor",
            })
        self._terminal_numerical_abort = True
        if existing is None:
            self.env.r2_numerical_abort_request = {
                "reason": reason, "time_s": timestamp}
        stop = getattr(self.env, "stop_wheels", None)
        if callable(stop):
            stop()
        return True

    def _observe_execution_state(self):
        if self._r2_check_terminal_numerical_abort():
            raise SafetyReplan("terminal numerical failure; no ordinary retry")
        return super()._observe_execution_state()

    def _r2_motion_entry_rejected(self):
        if self._r2_check_terminal_numerical_abort():
            return True
        reason = self._speed_contract_fault or self._invalid_configuration()
        if reason is not None:
            self._latch_speed_fault(reason)
            return True
        return False

    @staticmethod
    def _valid_scale(value):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(number) and 0.0 < number <= 1.0

    def _invalid_configuration(self):
        for name in ("feedback_speed_scale", "transport_speed_scale",
                     "planning_speed_scale"):
            if not self._valid_scale(getattr(self, name)):
                return f"invalid_{name}"
        for name in ("MAX_LIN", "MAX_ANG", "stable_linear_scale", "stable_turn_scale"):
            try:
                number = float(getattr(self, name))
            except (TypeError, ValueError, OverflowError):
                return f"invalid_{name}"
            if not math.isfinite(number) or number <= 0.0:
                return f"invalid_{name}"
        return None

    def _latch_speed_fault(self, reason):
        if self._speed_contract_fault != reason:
            self.speed_contract_faults.append({
                "time_s": float(self.env.data.time), "reason": reason,
                "action": "stop_and_reject_unverified_speed_configuration",
            })
        self._speed_contract_fault = reason
        stop = getattr(self.env, "stop_wheels", None)
        if callable(stop):
            stop()

    def nominal_motion_limits(self, holding=None):
        if self._speed_contract_fault is not None:
            raise SafetyReplan(self._speed_contract_fault)
        reason = self._invalid_configuration()
        if reason is not None:
            self._latch_speed_fault(reason)
            raise SafetyReplan(reason)
        linear, angular = super().nominal_motion_limits(holding)
        if not all(math.isfinite(v) and v > 0.0 for v in (linear, angular)):
            self._latch_speed_fault("invalid_derived_motion_limits")
            raise SafetyReplan("invalid_derived_motion_limits")
        contract = self.route_speed_contract
        if contract is not None and not self._building_speed_profile:
            capped = (min(linear, contract.evaluated_linear_limit_mps),
                      min(angular, contract.evaluated_angular_limit_rps))
            if capped[0] < linear - 1e-12 or capped[1] < angular - 1e-12:
                self.speed_contract_cap_count += 1
            linear, angular = capped
            if self.last_motion_limit_state is not None:
                self.last_motion_limit_state = {
                    **self.last_motion_limit_state,
                    "route_speed_contract_index": contract.index,
                    "uncapped_feedback_adjusted_linear_limit_mps": float(
                        self.last_motion_limit_state.get(
                            "feedback_adjusted_linear_limit_mps", linear)),
                    "uncapped_feedback_adjusted_turn_limit_rps": float(
                        self.last_motion_limit_state.get(
                            "feedback_adjusted_turn_limit_rps", angular)),
                    "feedback_adjusted_linear_limit_mps": float(linear),
                    "feedback_adjusted_turn_limit_rps": float(angular),
                    "contract_bounded_linear_limit_mps": float(linear),
                    "contract_bounded_turn_limit_rps": float(angular),
                }
        return float(linear), float(angular)

    def _refresh_mechanics_for_current_limit(self):
        if self.planner_mode not in MECHANICS_MODES:
            return
        # Feedback and transport are persistent constraints.  The old route's
        # planning multiplier is not; it is replaced, not multiplied, by the
        # recommendation returned after this new profile has been evaluated.
        self.route_speed_contract = None
        self.planning_speed_scale = 1.0
        self._speed_profile_limits = None
        self._building_speed_profile = True
        try:
            linear, angular = self.nominal_motion_limits(
                bool(getattr(self.env, "holding", False)))
            self.gmap.set_mechanics(self.env.mechanics_profile(
                nominal_speed_mps=linear, nominal_turn_rate_rps=angular,
                uncertainty_enabled=self.planner_mode in ("ustable", "zmp")))
            self._speed_profile_limits = (linear, angular)
        finally:
            self._building_speed_profile = False

    def _recover_from_safety_replan(self):
        if self._speed_contract_fault is not None:
            # Malformed speed input is not an ordinary physical disturbance.
            # Do not step the simulator or keep retrying an invalid command.
            stop = getattr(self.env, "stop_wheels", None)
            if callable(stop):
                stop()
            self._clear_feedback_window()
            return
        return super()._recover_from_safety_replan()

    def plan_and_drive(self, start_xy, goal_xy, goal_yaw=None):
        if self._r2_check_terminal_numerical_abort():
            self.gmap.last_plan_info = {
                "planner": self.planner_mode, "path_found": False,
                "failure_reason": "numerical_state_abort",
                "feedback_terminal_abort": True,
            }
            return False, None
        self._speed_contract_fault = None
        reason = self._invalid_configuration()
        if reason is not None:
            self._latch_speed_fault(reason)
            self.gmap.last_plan_info = {
                "planner": self.planner_mode, "path_found": False,
                "failure_reason": reason, "speed_contract_rejected": True,
            }
            return False, None
        original_plan = self.gmap.plan

        def plan_with_speed_contract(*args, **kwargs):
            if self._speed_contract_fault is not None:
                self.gmap.last_plan_info = {
                    "planner": self.planner_mode, "path_found": False,
                    "failure_reason": self._speed_contract_fault,
                    "speed_contract_rejected": True,
                }
                return None
            path = original_plan(*args, **kwargs)
            if path is None or self.planner_mode not in MECHANICS_MODES:
                return path
            info = dict(getattr(self.gmap, "last_plan_info", {}) or {})
            recommendation = info.get("recommended_speed_scale", 1.0)
            if not self._valid_scale(recommendation) or self._speed_profile_limits is None:
                reason = ("invalid_recommended_speed_scale" if
                          not self._valid_scale(recommendation) else
                          "missing_evaluated_speed_profile")
                self._latch_speed_fault(reason)
                # Keep rejected NaN/Inf/None out of numeric report fields.
                # The rejection is retained explicitly, not coerced to a
                # usable recommendation or an executable route.
                info.pop("recommended_speed_scale", None)
                info.update({"path_found": False, "failure_reason": reason,
                             "speed_contract_rejected": True,
                             "rejected_speed_scale_repr": repr(recommendation)})
                self.gmap.last_plan_info = info
                return None
            linear, angular = self._speed_profile_limits
            scale = float(recommendation)
            contract = RouteSpeedContract(
                index=len(self.speed_contract_records) + 1,
                holding=bool(getattr(self.env, "holding", False)),
                profile_linear_limit_mps=float(linear),
                profile_angular_limit_rps=float(angular),
                recommendation=scale,
                feedback_scale=float(self.feedback_speed_scale),
                transport_scale=float(self.transport_speed_scale),
                evaluated_linear_limit_mps=float(linear * scale),
                evaluated_angular_limit_rps=float(angular * scale),
            )
            self.route_speed_contract = contract
            record = asdict(contract)
            self.speed_contract_records.append(record)
            info["speed_contract"] = record
            self.gmap.last_plan_info = info
            return path

        self.gmap.plan = plan_with_speed_contract
        try:
            try:
                result = super().plan_and_drive(start_xy, goal_xy, goal_yaw=goal_yaw)
                if self._r2_check_terminal_numerical_abort():
                    return False, None
                return result
            except SafetyReplan:
                self._recover_from_safety_replan()
                return False, None
        finally:
            self.gmap.plan = original_plan

    def turn_to(self, *args, **kwargs):
        if self._r2_motion_entry_rejected():
            return False
        result = super().turn_to(*args, **kwargs)
        return False if self._r2_check_terminal_numerical_abort() else result

    def drive_to(self, *args, **kwargs):
        if self._r2_motion_entry_rejected():
            return False
        result = super().drive_to(*args, **kwargs)
        return False if self._r2_check_terminal_numerical_abort() else result

    def back_up(self, *args, **kwargs):
        if self._r2_motion_entry_rejected():
            return False
        result = super().back_up(*args, **kwargs)
        return False if self._r2_check_terminal_numerical_abort() else result

    def planning_summary(self):
        summary = super().planning_summary()
        summary["speed_contract"] = {
            "policy": "fresh_base_profile_per_route; immutable_evaluated_execution_caps",
            "old_route_scale_excluded_from_new_profile": True,
            "persistent_feedback_and_transport_preserved": True,
            "fault_count": len(self.speed_contract_faults),
            "faults": list(self.speed_contract_faults),
            "execution_cap_application_count": int(self.speed_contract_cap_count),
            "records": list(self.speed_contract_records),
        }
        return summary
