"""U-B4.1 mechanics profile with a conditional wheel-load lower bound.

The frozen V2 implementation in :mod:`mechanics` remains untouched.  This
module wraps the same profile and replaces only the turning wheel-load
uncertainty component.  Slip, friction, suspension travel, thresholds, and the
underlying deterministic mechanics model are inherited unchanged.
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
MODEL_PATH = ROOT / "output" / "research" / "data" / "ub4_v3_load_model.json"
DEFAULT_MIN_SPEED_SCALE = 0.40
BISECTION_STEPS = 7


def _load_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "U-B4.1 model artifact is missing; run ub4_v3_calibration.py first")
    artifact = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if artifact.get("version") != "U-B4.1":
        raise RuntimeError("unexpected U-B4.1 model version")
    for primitive in ("curve", "pivot"):
        if primitive not in artifact.get("models", {}):
            raise RuntimeError(f"U-B4.1 artifact lacks {primitive} model")
    return artifact


MODEL_ARTIFACT = _load_artifact()
MODEL_SHA256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()


def _predict_from_features(primitive: str, feature_values: dict[str, float]):
    model = MODEL_ARTIFACT["models"][primitive]
    names = tuple(model["feature_names"])
    raw = np.asarray([feature_values[name] for name in names], dtype=float)
    center = np.asarray(model["center"], dtype=float)
    scale = np.asarray(model["scale"], dtype=float)
    coefficients = np.asarray(model["coefficients"], dtype=float)
    standardized = (raw - center) / scale
    point = float(coefficients[0] + standardized @ coefficients[1:])

    low = np.asarray(model["feature_min"], dtype=float)
    high = np.asarray(model["feature_max"], dtype=float)
    tolerance = np.maximum(1e-9, 0.05 * np.maximum(high - low, 1e-9))
    in_domain = bool(np.all(raw >= low - tolerance) and
                     np.all(raw <= high + tolerance))
    lower = max(0.0, point - float(model["lower_bound_margin_fraction"]))
    return lower, point, in_domain


def _profile_fields(profile: MechanicsProfile) -> dict:
    return {item.name: getattr(profile, item.name) for item in fields(MechanicsProfile)}


@dataclass(frozen=True)
class MechanicsProfileV3(MechanicsProfile):
    """Versioned profile used only by U-B4.1 experiments."""

    v3_arm_extension_ratio: float = 0.0
    v3_payload_mass_kg: float = 0.0

    def _conditional_features(self, assessment: PrimitiveAssessment,
                              pivot: bool) -> dict[str, float]:
        yaw = abs(float(assessment.achieved_turn_rate_rps))
        speed = 0.0 if pivot else float(self.nominal_speed_mps)
        slope = float(np.linalg.norm(self.terrain_slope_xy_rad))
        extension = float(self.v3_arm_extension_ratio)
        payload = float(self.v3_payload_mass_kg)
        return {
            "baseline_min_load": float(assessment.min_load_fraction),
            "static_min_load": float(assessment.static.min_load_fraction),
            "yaw_rate": yaw,
            "yaw_rate_sq": yaw * yaw,
            "speed": speed,
            "slope_norm": slope,
            "extension": extension,
            "payload": payload,
            "mu": float(self.friction_coefficient),
            "total_mass": float(self.total_mass_kg),
            "com_x": float(self.com_xyz_m[0]),
            "com_abs_y": abs(float(self.com_xyz_m[1])),
            "com_z": float(self.com_xyz_m[2]),
            "yaw_slope": yaw * slope,
            "yaw_extension": yaw * extension,
            "yaw_payload": yaw * payload,
            "speed_slope": speed * slope,
        }

    def assess_primitive(self, distance_m: float, delta_yaw_rad: float,
                         pivot: bool = False) -> PrimitiveAssessment:
        base = super().assess_primitive(distance_m, delta_yaw_rad, pivot=pivot)
        turning = bool(pivot or abs(base.achieved_turn_rate_rps) > 1e-9)
        if not self.uncertainty_enabled or not turning:
            return base

        primitive = "pivot" if pivot else "curve"
        features = self._conditional_features(base, pivot)
        conditional, point, in_domain = _predict_from_features(
            primitive, features)
        if not in_domain:
            return base

        # Never claim a lower bound above the deterministic load estimate.
        lower = min(float(base.min_load_fraction), float(conditional))
        components = dict(base.utilization_components)
        components["wheel_load"] = float(
            self.min_load_fraction_limit / max(lower, 1e-9))
        active = max(components, key=components.get)
        utilization = float(components[active])
        exposure = float(base.duration_s * utilization ** 2)
        risk_cost = float(
            self.nominal_speed_mps * exposure +
            0.002 * base.mechanical_work_proxy_j)
        margins = dict(base.uncertainty_margins)
        margins.update({
            "load_fraction": float(max(0.0, base.min_load_fraction - lower)),
            "v3_point_load_fraction": float(point),
            "v3_conditional_lower_load_fraction": float(lower),
            "v3_in_domain": 1.0,
        })
        return replace(
            base,
            feasible=bool(base.static.feasible and utilization <= 1.0 + 1e-12),
            conservative_min_load_fraction=float(lower),
            risk_cost=risk_cost,
            safety_utilization=utilization,
            safety_headroom=float(1.0 - utilization),
            active_constraint=active,
            utilization_components=components,
            safety_exposure_s=exposure,
            uncertainty_margins=margins,
        )

    def fastest_feasible_primitive(
            self, distance_m: float, delta_yaw_rad: float, pivot: bool = False,
            speed_scales: Optional[Sequence[float]] = None):
        """Return the fastest safe scale; adapt continuously by default.

        Explicit ``speed_scales`` preserve registered fixed-scale controls.
        The adaptive policy brackets feasibility between 0.40 and 1.00 and
        then performs seven bisection steps.  If the lower endpoint is still
        infeasible, its assessment is returned for an interpretable rejection.
        """
        if speed_scales is not None:
            last = None
            scales = tuple(float(value) for value in speed_scales)
            if not scales:
                raise ValueError("speed_scales must not be empty")
            for speed_scale in scales:
                scaled = replace(
                    self,
                    nominal_speed_mps=self.nominal_speed_mps * speed_scale,
                    nominal_turn_rate_rps=self.nominal_turn_rate_rps * speed_scale,
                )
                last = scaled.assess_primitive(distance_m, delta_yaw_rad,
                                               pivot=pivot)
                if last.feasible:
                    return speed_scale, last
            return scales[-1], last

        full = self.assess_primitive(distance_m, delta_yaw_rad, pivot=pivot)
        if full.feasible:
            return 1.0, full

        low = DEFAULT_MIN_SPEED_SCALE
        low_profile = replace(
            self,
            nominal_speed_mps=self.nominal_speed_mps * low,
            nominal_turn_rate_rps=self.nominal_turn_rate_rps * low,
        )
        low_assessment = low_profile.assess_primitive(
            distance_m, delta_yaw_rad, pivot=pivot)
        if not low_assessment.feasible:
            return low, low_assessment

        high = 1.0
        best_scale = low
        best = low_assessment
        for _ in range(BISECTION_STEPS):
            middle = 0.5 * (low + high)
            scaled = replace(
                self,
                nominal_speed_mps=self.nominal_speed_mps * middle,
                nominal_turn_rate_rps=self.nominal_turn_rate_rps * middle,
            )
            assessment = scaled.assess_primitive(
                distance_m, delta_yaw_rad, pivot=pivot)
            if assessment.feasible:
                best_scale, best, low = middle, assessment, middle
            else:
                high = middle
        return float(best_scale), best


def upgrade_profile(profile: MechanicsProfile, *, arm_extension_ratio: float,
                    payload_mass_kg: float) -> MechanicsProfileV3:
    """Copy a frozen V2 profile into the versioned U-B4.1 profile."""
    if isinstance(profile, MechanicsProfileV3):
        return replace(
            profile,
            v3_arm_extension_ratio=float(arm_extension_ratio),
            v3_payload_mass_kg=float(payload_mass_kg),
        )
    return MechanicsProfileV3(
        **_profile_fields(profile),
        v3_arm_extension_ratio=float(arm_extension_ratio),
        v3_payload_mass_kg=float(payload_mass_kg),
    )


def model_metadata() -> dict:
    return {
        "version": MODEL_ARTIFACT["version"],
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256": MODEL_SHA256,
        "confidence": MODEL_ARTIFACT["confidence"],
        "adaptive_min_speed_scale": DEFAULT_MIN_SPEED_SCALE,
        "adaptive_bisection_steps": BISECTION_STEPS,
    }
