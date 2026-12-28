"""Planar encoder/IMU/absolute-vision state estimator for the mobile base.

The estimator itself never reads MuJoCo truth.  Truth is accessed only by the
sensor-model adapter and the offline evaluator.  A real platform can replace
that adapter with timestamped encoder, IMU, and fiducial/RGB-D messages while
keeping the same estimator interface.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import WHEEL_RADIUS, WHEEL_Y


WHEELS_LEFT = ("fl", "rl")
WHEELS_RIGHT = ("fr", "rr")


def wrap_angle(value: float) -> float:
    return float((value + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class SensorNoise:
    encoder_std_rps: float = 0.020
    gyro_std_rps: float = 0.004
    gyro_bias_rps: float = 0.006
    vision_position_std_m: float = 0.004
    vision_yaw_std_rad: float = np.radians(0.40)


class SimulatedOnboardSensors:
    """Noise adapter used for simulation validation only."""

    def __init__(self, seed: int, noise: SensorNoise = SensorNoise()):
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def encoder_imu(self, env) -> tuple[float, float, float]:
        wheel = {
            name: float(env.data.qvel[env.wheel_qvel[name]]) +
            float(self.rng.normal(0.0, self.noise.encoder_std_rps))
            for name in (*WHEELS_LEFT, *WHEELS_RIGHT)
        }
        left = float(np.mean([wheel[name] for name in WHEELS_LEFT]))
        right = float(np.mean([wheel[name] for name in WHEELS_RIGHT]))
        linear = WHEEL_RADIUS * 0.5 * (left + right)
        yaw_rate = WHEEL_RADIUS * (right - left) / max(2.0 * WHEEL_Y, 1e-9)
        gyro = (float(env.chassis_yaw_rate()) + self.noise.gyro_bias_rps +
                float(self.rng.normal(0.0, self.noise.gyro_std_rps)))
        return float(linear), float(yaw_rate), float(gyro)

    def absolute_pose(self, truth_position, truth_yaw: float) -> np.ndarray:
        return np.asarray([
            float(truth_position[0]) + self.rng.normal(
                0.0, self.noise.vision_position_std_m),
            float(truth_position[1]) + self.rng.normal(
                0.0, self.noise.vision_position_std_m),
            wrap_angle(float(truth_yaw) + self.rng.normal(
                0.0, self.noise.vision_yaw_std_rad)),
        ], dtype=float)


class PlanarStateEstimator:
    """EKF over ``[x, y, yaw, gyro_bias]`` with slip-aware wheel fusion."""

    def __init__(self, initial_pose, initial_covariance=None):
        x, y, yaw = (float(v) for v in initial_pose)
        self.state = np.asarray([x, y, wrap_angle(yaw), 0.0], dtype=float)
        self.covariance = (np.diag([1e-4, 1e-4, np.radians(.5) ** 2, 2e-4])
                           if initial_covariance is None else
                           np.asarray(initial_covariance, dtype=float).copy())
        self.slip_event_count = 0
        self.vision_update_count = 0
        self.wheel_update_count = 0
        self.last_encoder_linear_mps = 0.0
        self.last_fused_yaw_rate_rps = 0.0

    def predict(self, encoder_linear_mps: float, gyro_yaw_rate_rps: float,
                dt: float) -> None:
        dt = max(float(dt), 1e-6)
        x, y, yaw, bias = self.state
        linear = float(encoder_linear_mps)
        omega = float(gyro_yaw_rate_rps) - bias
        middle_yaw = yaw + 0.5 * omega * dt
        self.state[0] = x + linear * np.cos(middle_yaw) * dt
        self.state[1] = y + linear * np.sin(middle_yaw) * dt
        self.state[2] = wrap_angle(yaw + omega * dt)
        self.last_encoder_linear_mps = linear
        self.last_fused_yaw_rate_rps = omega

        f = np.eye(4)
        f[0, 2] = -linear * np.sin(middle_yaw) * dt
        f[1, 2] = linear * np.cos(middle_yaw) * dt
        f[2, 3] = -dt
        q = np.diag([
            (0.003 * dt) ** 2,
            (0.003 * dt) ** 2,
            (np.radians(0.20) * dt) ** 2,
            (2e-4 * np.sqrt(dt)) ** 2,
        ])
        self.covariance = f @ self.covariance @ f.T + q

    def update_wheel_yaw_rate(self, encoder_yaw_rate_rps: float,
                              gyro_yaw_rate_rps: float) -> bool:
        # z = gyro - bias.  Large wheel/gyro disagreement is treated as slip,
        # not as evidence for a sudden gyro-bias change.
        innovation = float(encoder_yaw_rate_rps) - (
            float(gyro_yaw_rate_rps) - self.state[3])
        # Skid-steer wheel kinematics systematically overstate achieved yaw in
        # a turn.  Bias learning is therefore allowed only in near-straight
        # motion; elsewhere disagreement is a slip indicator, not an IMU bias
        # observation.
        if abs(float(encoder_yaw_rate_rps)) > 0.06:
            if abs(innovation) > 0.08:
                self.slip_event_count += 1
            return False
        if abs(innovation) > 0.08:
            self.slip_event_count += 1
            return False
        h = np.asarray([[0.0, 0.0, 0.0, -1.0]])
        variance = 0.012 ** 2
        s = float((h @ self.covariance @ h.T)[0, 0] + variance)
        k = (self.covariance @ h.T)[:, 0] / s
        self.state += k * innovation
        self.state[2] = wrap_angle(self.state[2])
        identity = np.eye(4)
        self.covariance = (identity - np.outer(k, h[0])) @ self.covariance
        self.wheel_update_count += 1
        return True

    def update_absolute_pose(self, measurement, position_std_m: float,
                             yaw_std_rad: float) -> None:
        z = np.asarray(measurement, dtype=float)
        h = np.zeros((3, 4), dtype=float)
        h[:3, :3] = np.eye(3)
        innovation = z - self.state[:3]
        innovation[2] = wrap_angle(innovation[2])
        r = np.diag([position_std_m ** 2, position_std_m ** 2,
                     yaw_std_rad ** 2])
        s = h @ self.covariance @ h.T + r
        k = self.covariance @ h.T @ np.linalg.inv(s)
        self.state += k @ innovation
        self.state[2] = wrap_angle(self.state[2])
        identity = np.eye(4)
        self.covariance = (identity - k @ h) @ self.covariance
        self.vision_update_count += 1

    @property
    def pose(self) -> tuple[np.ndarray, float]:
        return self.state[:2].copy(), float(self.state[2])

    @property
    def position_std_m(self) -> float:
        return float(np.sqrt(max(self.covariance[0, 0],
                                 self.covariance[1, 1])))

    @property
    def yaw_std_rad(self) -> float:
        return float(np.sqrt(max(0.0, self.covariance[2, 2])))


class PoseProvider:
    """Narrow interface consumed by navigation and control."""

    def pose(self) -> tuple[np.ndarray, float]:
        raise NotImplementedError


class EstimatedPoseProvider(PoseProvider):
    def __init__(self, estimator: PlanarStateEstimator):
        self.estimator = estimator

    def pose(self) -> tuple[np.ndarray, float]:
        xy, yaw = self.estimator.pose
        return np.asarray([xy[0], xy[1], 0.0], dtype=float), yaw
