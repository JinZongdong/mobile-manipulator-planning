"""Validate the prediction--measurement evidence behind core Figures 2 and 3."""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
FIGURES = ROOT / "output" / "research" / "figures"


def _load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _require(condition: bool, message: str):
    if not condition:
        raise AssertionError(message)


def main():
    payload = _load("payload_stability_sweep.json")
    turning = _load("turning_dynamics.json")

    _require(len(payload["records"]) == 36, "Figure 2 must contain 36 cases")
    for key in ("analytical_min_wheel_load_fraction",
                "mujoco_min_wheel_load_p01_fraction",
                "mujoco_min_wheel_load_p05_fraction",
                "model_signed_error_fraction",
                "raw_contact_open_count",
                "persistent_contact_loss_event_count",
                "max_wheel_ground_gap_m"):
        values = np.asarray(payload[key], dtype=float)
        _require(values.shape == (6, 6), f"Figure 2 field {key} must be 6x6")
        _require(bool(np.isfinite(values).all()), f"Figure 2 field {key} is non-finite")
    for record in payload["records"]:
        _require("analytical_prediction" in record, "missing analytical prediction")
        _require("mujoco_measurement" in record, "missing MuJoCo measurement")
        _require("model_error" in record, "missing model error")

    static_rmse = float(payload["error_summary"]["minimum_load_fraction_rmse"])
    static_max_error = float(payload["error_summary"]["maximum_absolute_error_fraction"])
    static_raw_open = int(np.asarray(payload["raw_contact_open_count"]).sum())
    static_persistent = int(np.asarray(
        payload["persistent_contact_loss_event_count"]).sum())
    static_max_gap = float(np.asarray(payload["max_wheel_ground_gap_m"]).max())
    _require(static_rmse <= 0.005, "static wheel-load RMSE exceeds 0.5 percentage point")
    _require(static_max_error <= 0.01, "static maximum error exceeds 1 percentage point")

    required_trials = {
        "standard_2ms", "tight_2ms", "pivot_2ms",
        "standard_ref_0p5ms", "tight_ref_1ms", "tight_ref_0p5ms",
        "pivot_ref_0p5ms",
    }
    _require(set(turning["trials"]) == required_trials,
             "Figure 3 trial set is incomplete or contains unreviewed cases")
    for name, trial in turning["trials"].items():
        for key in ("analytical_prediction", "mujoco_measurement",
                    "model_error", "summary", "samples"):
            _require(key in trial, f"{name} missing {key}")
        _require(len(trial["samples"]) > 0, f"{name} has no time series")
    comparison = turning["reference_comparison"]
    for maneuver in ("standard", "tight", "pivot"):
        _require("reference_0p5ms" in comparison[maneuver],
                 f"{maneuver} lacks a 0.5 ms reference")
        for result in comparison[maneuver].values():
            _require(result["persistent_contact_loss_event_count"] == 0,
                     f"{maneuver} contains physical airborne events")
    _require(comparison["standard"]["task_2ms"]["raw_contact_open_count"] == 0,
             "standard turn chatters at 2 ms")
    _require(comparison["standard"]["reference_0p5ms"]["raw_contact_open_count"] == 0,
             "standard turn chatters at 0.5 ms")

    errors = turning["prediction_measurement_error"]
    yaw_rmse = float(errors["yaw_rate_rmse_rps"])
    slip_rmse = float(errors["lateral_slip_rmse_mps"])
    _require(yaw_rmse <= 0.01, "turn-rate prediction RMSE exceeds 0.01 rad/s")
    _require(slip_rmse <= 0.015, "slip prediction RMSE exceeds 0.015 m/s")
    _require(math.isfinite(float(errors["minimum_load_fraction_rmse"])),
             "turning load error is non-finite")

    exports = []
    for stem in ("fig02_payload_stability_heatmap", "fig03_turning_dynamics"):
        for suffix in ("png", "pdf", "svg"):
            path = FIGURES / f"{stem}.{suffix}"
            _require(path.exists() and path.stat().st_size > 0,
                     f"missing or empty figure export: {path.name}")
            exports.append(str(path.relative_to(ROOT)))

    report = {
        "passed": True,
        "figure02": {
            "case_count": len(payload["records"]),
            "minimum_load_fraction_rmse": static_rmse,
            "maximum_absolute_error_fraction": static_max_error,
            "raw_contact_open_count": static_raw_open,
            "persistent_contact_loss_event_count": static_persistent,
            "max_wheel_ground_gap_m": static_max_gap,
        },
        "figure03": {
            "trial_count": len(turning["trials"]),
            "yaw_rate_rmse_rps": yaw_rmse,
            "lateral_slip_rmse_mps": slip_rmse,
            "minimum_load_fraction_rmse": float(
                errors["minimum_load_fraction_rmse"]),
            "all_reference_cases_present": True,
            "persistent_contact_loss_event_count": 0,
        },
        "exports": exports,
    }
    path = DATA / "core_figures_validation.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
