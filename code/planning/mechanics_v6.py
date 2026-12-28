"""U-B4.4 signed cross-speed empirical mechanics envelope.

The model keeps the analytic static, friction and suspension calculations, but
replaces the previous unsigned turning load/slip uncertainty with a calibrated
local envelope.  It fails closed when a query has no development support.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from mechanics import MechanicsProfile, PrimitiveAssessment


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "output" / "research" / "data" / "ub4_v6_joint_model.json"
SPEED_SCALES = (1.00, 0.85, 0.70, 0.55, 0.40)
MIN_EXECUTABLE_ACHIEVED_TURN_RPS = 0.03


def _load_artifact():
    artifact = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if artifact.get("version") != "U-B4.4":
        raise RuntimeError("unexpected U-B4.4 model version")
    required = tuple(
        f"{regime}_{primitive}"
        for regime in ("unladen", "loaded")
        for primitive in ("straight", "curve", "pivot"))
    if any(name not in artifact.get("models", {}) for name in required):
        raise RuntimeError("U-B4.4 model artifact is incomplete")
    return artifact


MODEL_ARTIFACT = _load_artifact()
MODEL_SHA256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()


def _base_fields(profile):
    return {item.name: getattr(profile, item.name) for item in fields(MechanicsProfile)}


@dataclass(frozen=True)
class MechanicsProfileV6(MechanicsProfile):
    """Versioned U-B4.4 profile with explicit support and failure reasons."""

    v6_arm_extension_ratio: float = 0.0
    v6_payload_mass_kg: float = 0.0

    def _features(self, assessment: PrimitiveAssessment, delta_yaw: float,
                  pivot: bool) -> dict[str, float]:
        sign = float(np.sign(delta_yaw)) if abs(float(delta_yaw)) > 1e-12 else 0.0
        yaw = sign * abs(float(assessment.achieved_turn_rate_rps))
        speed = 0.0 if pivot else float(self.nominal_speed_mps)
        sx, sy = (float(v) for v in self.terrain_slope_xy_rad)
        extension = float(self.v6_arm_extension_ratio)
        payload = float(self.v6_payload_mass_kg)
        return {
            "baseline_min_load": float(assessment.min_load_fraction),
            "static_min_load": float(assessment.static.min_load_fraction),
            "baseline_slip": float(assessment.predicted_slip_mps),
            "friction_utilization": float(assessment.friction_utilization),
            "yaw_signed": yaw, "yaw_abs": abs(yaw), "yaw_sq": yaw * yaw,
            "speed": speed, "speed_sq": speed * speed,
            "slope_x": sx, "slope_y": sy,
            "slope_norm": float(np.hypot(sx, sy)),
            "extension": extension, "payload": payload,
            "payload_extension": payload * extension,
            "mu": float(self.friction_coefficient),
            "total_mass": float(self.total_mass_kg),
            "com_x": float(self.com_xyz_m[0]),
            "com_y": float(self.com_xyz_m[1]),
            "com_z": float(self.com_xyz_m[2]),
            "lateral_accel": speed * yaw,
            "yaw_slope_x": yaw * sx, "yaw_slope_y": yaw * sy,
            "yaw_extension": yaw * extension, "yaw_payload": yaw * payload,
            "speed_slope_x": speed * sx, "speed_slope_y": speed * sy,
        }

    @staticmethod
    def _primitive(delta_yaw: float, pivot: bool) -> str:
        if pivot:
            return "pivot"
        return "curve" if abs(float(delta_yaw)) > 1e-12 else "straight"

    def _local_envelope(self, primitive: str, features: dict[str, float]):
        regime = "unladen" if self.v6_payload_mass_kg <= 0.01 else "loaded"
        model = MODEL_ARTIFACT["models"][f"{regime}_{primitive}"]
        names = tuple(model["feature_names"])
        raw = np.asarray([features[name] for name in names], dtype=float)
        low = np.asarray(model["feature_min"], dtype=float)
        high = np.asarray(model["feature_max"], dtype=float)
        tolerance = np.maximum(1e-9, 0.05 * np.maximum(high - low, 1e-9))
        in_box = bool(np.all(raw >= low - tolerance) and
                      np.all(raw <= high + tolerance))
        center = np.asarray(model["center"], dtype=float)
        scale = np.asarray(model["scale"], dtype=float)
        train = np.asarray(model["training_features"], dtype=float)
        query = (raw - center) / scale
        normalized = (train - center) / scale
        distances = np.sqrt(np.mean((normalized - query) ** 2, axis=1))
        k = int(model["k"])
        indices = np.argsort(distances)[:k]
        kth = float(distances[indices[-1]])
        supported = bool(in_box and kth <= float(model["support_radius"]) + 1e-12)
        safe = np.asarray(model["training_safe"], dtype=bool)[indices]
        neighbor_safe = bool(
            np.mean(safe) + 1e-12 >=
            float(model.get("neighbor_safe_fraction", 1.0)))
        neighbor_load = np.asarray(
            model["training_load_fraction"], dtype=float)[indices]
        neighbor_slip = np.asarray(
            model["training_slip_mps"], dtype=float)[indices]
        tail = float(model.get("envelope_tail_fraction", 0.0))
        if tail <= 0.0:
            load_point = float(np.min(neighbor_load))
            slip_point = float(np.max(neighbor_slip))
        else:
            load_point = float(np.quantile(
                neighbor_load, tail, method="lower"))
            slip_point = float(np.quantile(
                neighbor_slip, 1.0 - tail, method="higher"))
        lower = max(0.0, load_point - float(model["load_padding_fraction"]))
        upper = float(slip_point + float(model["slip_padding_mps"]))
        return lower, upper, supported, neighbor_safe, kth

    def assess_primitive(self, distance_m: float, delta_yaw_rad: float,
                         pivot: bool = False) -> PrimitiveAssessment:
        # Use the common analytic model for deterministic state, friction and
        # suspension; U-B4.4 supplies the load/slip uncertainty boundary.
        base = MechanicsProfile.assess_primitive(
            self, distance_m, delta_yaw_rad, pivot=pivot)
        if not self.uncertainty_enabled:
            return base
        primitive = self._primitive(delta_yaw_rad, pivot)
        features = self._features(base, delta_yaw_rad, pivot)
        lower, upper, supported, neighbor_safe, kth = self._local_envelope(
            primitive, features)
        components = dict(base.utilization_components)
        components["wheel_load"] = float(
            self.min_load_fraction_limit / max(lower, 1e-9))
        components["slip"] = float(upper / max(self.slip_limit_mps, 1e-9))
        turning = bool(pivot or abs(float(delta_yaw_rad)) > 1e-12)
        components["turn_response"] = (
            float(MIN_EXECUTABLE_ACHIEVED_TURN_RPS /
                  max(abs(float(base.achieved_turn_rate_rps)), 1e-9))
            if turning else 0.0)
        empirical_safe = bool(
            supported and neighbor_safe and
            lower >= self.min_load_fraction_limit and
            upper <= self.slip_limit_mps)
        predicted_safe = bool(
            base.static.feasible and empirical_safe and
            components["friction"] <= 1.0 + 1e-12 and
            components["suspension_travel"] <= 1.0 + 1e-12)
        turn_response_executable = bool(
            components["turn_response"] <= 1.0 + 1e-12)
        if not supported:
            active = "applicability"
            utilization = max(1.001, max(components.values()))
        elif not neighbor_safe:
            active = "empirical_safety"
            utilization = max(1.001, max(components.values()))
        else:
            active = max(components, key=components.get)
            utilization = float(components[active])
        # ``feasible`` intentionally means executable, while the two flags
        # below keep physical safety and actuator-response capability separate
        # for fair calibration metrics and explicit route recovery.
        feasible = bool(predicted_safe and turn_response_executable)
        exposure = float(base.duration_s * utilization ** 2)
        margins = dict(base.uncertainty_margins)
        margins.update({
            "load_fraction": float(max(0.0, base.min_load_fraction - lower)),
            "slip_mps": float(max(0.0, upper - base.predicted_slip_mps)),
            "v6_supported": 1.0 if supported else 0.0,
            "v6_neighbor_safe": 1.0 if neighbor_safe else 0.0,
            "v6_neighbor_distance": kth,
            "v6_empirical_lower_load_fraction": lower,
            "v6_empirical_upper_slip_mps": upper,
            "v6_predicted_safe": 1.0 if predicted_safe else 0.0,
            "v6_turn_response_executable": (
                1.0 if turn_response_executable else 0.0),
        })
        return replace(
            base, feasible=feasible,
            conservative_min_load_fraction=float(lower),
            conservative_predicted_slip_mps=float(upper),
            risk_cost=float(self.nominal_speed_mps * exposure +
                            0.002 * base.mechanical_work_proxy_j),
            safety_utilization=float(utilization),
            safety_headroom=float(1.0 - utilization),
            active_constraint=active,
            utilization_components=components,
            safety_exposure_s=exposure,
            uncertainty_margins=margins,
        )

    def fastest_feasible_primitive(
            self, distance_m: float, delta_yaw_rad: float, pivot: bool = False,
            speed_scales: Optional[Sequence[float]] = None):
        scales = SPEED_SCALES if speed_scales is None else tuple(
            float(value) for value in speed_scales)
        if not scales:
            raise ValueError("speed_scales must not be empty")
        last = None
        for value in scales:
            scaled = replace(
                self,
                nominal_speed_mps=self.nominal_speed_mps * value,
                nominal_turn_rate_rps=self.nominal_turn_rate_rps * value,
            )
            last = scaled.assess_primitive(distance_m, delta_yaw_rad, pivot=pivot)
            if last.feasible:
                return float(value), last
        return float(scales[-1]), last


def upgrade_profile(profile: MechanicsProfile, *, arm_extension_ratio: float,
                    payload_mass_kg: float) -> MechanicsProfileV6:
    if isinstance(profile, MechanicsProfileV6):
        return replace(profile,
                       v6_arm_extension_ratio=float(arm_extension_ratio),
                       v6_payload_mass_kg=float(payload_mass_kg))
    return MechanicsProfileV6(
        **_base_fields(profile),
        v6_arm_extension_ratio=float(arm_extension_ratio),
        v6_payload_mass_kg=float(payload_mass_kg),
    )


def model_metadata():
    return {
        "version": MODEL_ARTIFACT["version"],
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256": MODEL_SHA256,
        "method": MODEL_ARTIFACT["method"],
        "speed_scales": list(SPEED_SCALES),
        "domain_policy": MODEL_ARTIFACT["domain_policy"],
    }
