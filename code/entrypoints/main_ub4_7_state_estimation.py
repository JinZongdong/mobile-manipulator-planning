"""Optional U-B4.7 entry with onboard-style planar state estimation.

The controller consumes EKF pose estimates.  MuJoCo chassis truth is confined
to simulated sensor generation and offline error scoring.  Confidence limits
are latched control events, not report-only counters.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import main_ub4_7 as candidate
from state_estimation import (PlanarStateEstimator, SensorNoise,
                              SimulatedOnboardSensors, wrap_angle)


POSITION_STD_LIMIT_M = 0.030
YAW_STD_LIMIT_DEG = 3.0
CONFIDENCE_STREAK_TO_ABORT = 3
SAFE_STREAK_TO_CLEAR = 5
_state_seed = 20261010
_candidate_writer = candidate.frozen_main.write_report


def _configure_state_cli() -> None:
    global _state_seed
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--state-estimation-seed", type=int,
                        default=_state_seed)
    known, remaining = parser.parse_known_args(sys.argv[1:])
    _state_seed = int(known.state_estimation_seed)
    sys.argv = [sys.argv[0], *remaining]


class StateEstimatedU_B4_7Env(candidate.U_B4_7SimEnv):
    latest_instance = None

    def __init__(self, *args, **kwargs):
        self._state_estimator_ready = False
        super().__init__(*args, **kwargs)
        truth_position, truth_yaw = super().chassis_pose()
        self._state_nominal_chassis_z = float(truth_position[2])
        self._state_estimator = PlanarStateEstimator(
            (truth_position[0], truth_position[1], truth_yaw))
        self._state_sensors = SimulatedOnboardSensors(
            _state_seed, SensorNoise())
        self._state_estimator_ready = True
        self._state_sample_accumulator_s = 0.0
        self._state_last_vision_s = -1e9
        self._state_position_errors = []
        self._state_yaw_errors_deg = []
        self._state_confidence_exceeded_samples = 0
        self._state_confidence_streak = 0
        self._state_confidence_safe_streak = 0
        self._state_confidence_abort_events = []
        self.state_confidence_abort_request = None
        StateEstimatedU_B4_7Env.latest_instance = self
        # The base U-B4.7 report writer also owns payload-feedback metadata.
        candidate.U_B4_7SimEnv.latest_instance = self

    def truth_chassis_pose(self):
        return super().chassis_pose()

    def chassis_pose(self):
        if not getattr(self, "_state_estimator_ready", False):
            return super().chassis_pose()
        estimated_xy, estimated_yaw = self._state_estimator.pose
        return np.asarray([
            estimated_xy[0], estimated_xy[1],
            self._state_nominal_chassis_z], dtype=float), estimated_yaw

    def _update_state_estimator(self, dt: float) -> None:
        encoder_linear, encoder_yaw, gyro = self._state_sensors.encoder_imu(self)
        self._state_estimator.predict(encoder_linear, gyro, dt)
        self._state_estimator.update_wheel_yaw_rate(encoder_yaw, gyro)
        now = float(self.data.time)
        if now - self._state_last_vision_s >= 0.10 - 1e-9:
            truth_position, truth_yaw = self.truth_chassis_pose()
            measurement = self._state_sensors.absolute_pose(
                truth_position, truth_yaw)
            noise = self._state_sensors.noise
            self._state_estimator.update_absolute_pose(
                measurement, noise.vision_position_std_m,
                noise.vision_yaw_std_rad)
            self._state_last_vision_s = now

        truth_position, truth_yaw = self.truth_chassis_pose()
        estimated_xy, estimated_yaw = self._state_estimator.pose
        self._state_position_errors.append(float(np.linalg.norm(
            estimated_xy - np.asarray(truth_position[:2], dtype=float))))
        self._state_yaw_errors_deg.append(abs(float(np.degrees(
            wrap_angle(estimated_yaw - truth_yaw)))))

        position_std = float(self._state_estimator.position_std_m)
        yaw_std_deg = float(np.degrees(self._state_estimator.yaw_std_rad))
        exceeded = bool(
            position_std > POSITION_STD_LIMIT_M or
            yaw_std_deg > YAW_STD_LIMIT_DEG)
        if exceeded:
            self._state_confidence_exceeded_samples += 1
            self._state_confidence_streak += 1
            self._state_confidence_safe_streak = 0
            if (self._state_confidence_streak >= CONFIDENCE_STREAK_TO_ABORT and
                    self.state_confidence_abort_request is None):
                request = {
                    "event": "state_confidence_abort",
                    "time_s": now,
                    "state_source": "encoder_imu_absolute_pose_ekf",
                    "reason": "state_confidence_exceeded",
                    "position_std_m": position_std,
                    "yaw_std_deg": yaw_std_deg,
                    "cleared_for_retry": False,
                }
                self.state_confidence_abort_request = request
                self._state_confidence_abort_events.append(request)
        else:
            self._state_confidence_streak = 0
            self._state_confidence_safe_streak += 1

    def step(self, n: int = 1):
        if not getattr(self, "_state_estimator_ready", False):
            return super().step(n)
        timestep = float(self.model.opt.timestep)
        for _ in range(int(n)):
            super().step(1)
            self._state_sample_accumulator_s += timestep
            if self._state_sample_accumulator_s >= 0.01 - 1e-12:
                dt = self._state_sample_accumulator_s
                self._state_sample_accumulator_s = 0.0
                self._update_state_estimator(dt)

    def clear_state_confidence_abort(self) -> bool:
        request = self.state_confidence_abort_request
        if request is None:
            return False
        position_std = float(self._state_estimator.position_std_m)
        yaw_std_deg = float(np.degrees(self._state_estimator.yaw_std_rad))
        safe = bool(
            position_std <= POSITION_STD_LIMIT_M and
            yaw_std_deg <= YAW_STD_LIMIT_DEG and
            self._state_confidence_safe_streak >= SAFE_STREAK_TO_CLEAR)
        if not safe:
            return False
        request["cleared_for_retry"] = True
        request["cleared_time_s"] = float(self.data.time)
        self.state_confidence_abort_request = None
        return True

    def state_estimation_summary(self) -> dict:
        position = np.asarray(self._state_position_errors, dtype=float)
        yaw = np.asarray(self._state_yaw_errors_deg, dtype=float)
        return {
            "pose_source_for_control": "encoder_imu_absolute_pose_ekf",
            "truth_pose_directly_used_by_control": False,
            "truth_use": "simulated_sensor_generation_and_offline_scoring_only",
            "absolute_pose_sensor_model": "simulated_onboard_rgbd_or_fiducial",
            "state_estimation_seed": int(_state_seed),
            "position_error_p95_m": (
                float(np.quantile(position, .95)) if len(position) else None),
            "maximum_position_error_m": (
                float(np.max(position)) if len(position) else None),
            "yaw_error_p95_deg": (
                float(np.quantile(yaw, .95)) if len(yaw) else None),
            "maximum_yaw_error_deg": float(np.max(yaw)) if len(yaw) else None,
            "position_std_limit_m": POSITION_STD_LIMIT_M,
            "yaw_std_limit_deg": YAW_STD_LIMIT_DEG,
            "vision_update_count": self._state_estimator.vision_update_count,
            "wheel_update_count": self._state_estimator.wheel_update_count,
            "slip_gated_sample_count": self._state_estimator.slip_event_count,
            "confidence_exceeded_sample_count": int(
                self._state_confidence_exceeded_samples),
            "confidence_abort_count": len(
                self._state_confidence_abort_events),
            "confidence_abort_active": (
                self.state_confidence_abort_request is not None),
            "confidence_abort_events": [
                dict(event) for event in self._state_confidence_abort_events],
        }


class StateEstimatedU_B4_7Controller(candidate.U_B4_7Controller):
    def recover_for_retry(self, target_color, block_top_z):
        lines = super().recover_for_retry(target_color, block_top_z)
        clear = getattr(self.env, "clear_state_confidence_abort", None)
        if clear is not None:
            if clear():
                lines.append(
                    "[state-feedback] 绝对位姿更新已恢复置信度，允许重新规划")
            elif getattr(
                    self.env, "state_confidence_abort_request", None) is not None:
                lines.append(
                    "[state-feedback] 状态估计仍不可信，保持停止")
        return lines


def _write_state_estimation_report(*args, **kwargs):
    path = _candidate_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 14
    report["software_variant"] = "ub4_7_optional_state_estimation_candidate"
    instance = StateEstimatedU_B4_7Env.latest_instance
    state = instance.state_estimation_summary() if instance is not None else None
    report["state_estimation"] = state
    report["ub4_v7"]["state_estimation"] = (
        "optional encoder/IMU/absolute-pose EKF control path")
    report["ub4_v7"]["evidence_role"] = (
        "conditional development extension; requires separate holdout")
    if state is not None:
        report["summary"]["state_confidence_abort_count"] = state[
            "confidence_abort_count"]
        report["summary"]["state_position_error_p95_m"] = state[
            "position_error_p95_m"]
        report["summary"]["state_yaw_error_p95_deg"] = state[
            "yaw_error_p95_deg"]
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


candidate.frozen_main.SimEnv = StateEstimatedU_B4_7Env
candidate.frozen_main.Controller = StateEstimatedU_B4_7Controller
candidate.frozen_main.write_report = _write_state_estimation_report


if __name__ == "__main__":
    _configure_state_cli()
    candidate.main_v2._configure_v2_cli()
    candidate.frozen_main.main()
