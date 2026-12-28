"""冻结标定参数后，在未参与标定的摩擦、坡度、速度和载荷上做外推验收。"""
from __future__ import annotations

import csv
import json
import pathlib
from dataclasses import replace
from datetime import datetime

import mujoco
import numpy as np

from dynamic_mechanics_validation import _run_motion
from mechanics_acceptance import _configure
from sim import SimEnv


ROOT = pathlib.Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "mechanics_extrapolation.json"
CSV_OUTPUT = ROOT / "output" / "research" / "data" / "mechanics_extrapolation.csv"

# 这些阈值在读取结果前冻结；口径与规划硬约束一致。
ACCEPTANCE_LIMITS = {
    "wheel_load_fraction_rmse": 0.08,
    "lateral_slip_rmse_mps": 0.04,
    "feasibility_classification_accuracy": 0.80,
}

# 标定集只使用mu=1.05、0坡度、载荷{0,.05,.25}、姿态{0,.5,.85}、
# 速度{(.08,.35),(.14,.55),(.20,.75)}。以下工况均至少有一个维度未出现。
# extension 是收拢姿态到完全前伸姿态的无量纲插值比例，并非机械臂长度（m）。
CASES = (
    {"name": "low_mu_mid_speed", "mu": 0.60, "slope_deg": (0.0, 0.0),
     "extension": 0.20, "payload_kg": 0.10, "linear": 0.105, "angular": 0.43},
    {"name": "low_mu_high_speed", "mu": 0.60, "slope_deg": (0.0, 0.0),
     "extension": 0.65, "payload_kg": 0.14, "linear": 0.26, "angular": 1.00},
    {"name": "medium_mu_extrapolated_speed", "mu": 0.76, "slope_deg": (0.0, 0.0),
     "extension": 0.20, "payload_kg": 0.14, "linear": 0.23, "angular": 0.88},
    {"name": "high_mu_extrapolated_speed", "mu": 1.38, "slope_deg": (0.0, 0.0),
     "extension": 0.65, "payload_kg": 0.10, "linear": 0.26, "angular": 1.00},
    {"name": "uphill_3p5deg", "mu": 0.86, "slope_deg": (3.5, 0.0),
     "extension": 0.20, "payload_kg": 0.10, "linear": 0.165, "angular": 0.60},
    {"name": "downhill_7deg", "mu": 0.86, "slope_deg": (-7.0, 0.0),
     "extension": 0.65, "payload_kg": 0.14, "linear": 0.165, "angular": 0.60},
    {"name": "cross_slope_left_4p5deg", "mu": 1.18, "slope_deg": (0.0, 4.5),
     "extension": 0.20, "payload_kg": 0.14, "linear": 0.165, "angular": 0.60},
    {"name": "cross_slope_right_4p5deg", "mu": 1.18, "slope_deg": (0.0, -4.5),
     "extension": 0.65, "payload_kg": 0.10, "linear": 0.165, "angular": 0.60},
)


def _set_pair_friction(env, coefficient):
    for wheel in ("fl", "fr", "rl", "rr"):
        pair_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_PAIR, f"floor_{wheel}")
        env.model.pair_friction[pair_id, 0:2] = float(coefficient)


def _configure_slope(env, slope_rad):
    sx, sy = slope_rad
    magnitude = float(np.hypot(sx, sy))
    env.model.opt.gravity[:] = [9.81 * np.sin(sx), 9.81 * np.sin(sy),
                                -9.81 * np.cos(magnitude)]


def _record_phase(case, phase, prediction, measured):
    measured_feasible = bool(
        measured["measured_p05_min_wheel_load_fraction"] >= 0.025 and
        measured["measured_peak_lateral_slip_mps"] <= 0.10 and
        measured["measured_contact_loss_s"] <= 0.05)
    return {
        "case": case["name"], "phase": phase,
        "mu": case["mu"], "slope_x_deg": case["slope_deg"][0],
        "slope_y_deg": case["slope_deg"][1],
        "extension_ratio": case["extension"], "payload_kg": case["payload_kg"],
        "linear_speed_mps": case["linear"], "turn_rate_rps": case["angular"],
        "predicted_min_load_fraction": prediction.min_load_fraction,
        "measured_min_load_fraction": measured["measured_p05_min_wheel_load_fraction"],
        "predicted_lateral_slip_mps": prediction.predicted_slip_mps,
        "conservative_predicted_lateral_slip_mps": (
            prediction.conservative_predicted_slip_mps),
        "measured_lateral_slip_mps": measured["measured_peak_lateral_slip_mps"],
        "predicted_safety_utilization": prediction.safety_utilization,
        "predicted_active_constraint": prediction.active_constraint,
        "predicted_feasible": prediction.feasible,
        "measured_feasible": measured_feasible,
        "measured_contact_loss_s": measured["measured_contact_loss_s"],
        "measured_peak_abs_roll_deg": measured["measured_peak_abs_roll_deg"],
        "measured_peak_abs_pitch_deg": measured["measured_peak_abs_pitch_deg"],
    }


def _prepared_env(case):
    env = SimEnv(render=False, carry_mode="weld", operation_hold="brake")
    if float(case["payload_kg"]) >= 0.20:
        env.model.opt.timestep = 0.001
        env.model.opt.iterations = max(int(env.model.opt.iterations), 100)
    _configure(env, case["extension"], case["payload_kg"])
    slope = tuple(np.radians(case["slope_deg"]))
    _set_pair_friction(env, case["mu"])
    _configure_slope(env, slope)
    mujoco.mj_forward(env.model, env.data)
    env.step(max(1, int(round(1.8 / env.model.opt.timestep))))
    profile = replace(
        env.mechanics_profile(), friction_coefficient=float(case["mu"]),
        nominal_speed_mps=float(case["linear"]),
        nominal_turn_rate_rps=float(case["angular"]),
        terrain_slope_xy_rad=tuple(float(v) for v in slope))
    return env, profile


def run():
    rows = []
    for case in CASES:
        env, profile = _prepared_env(case)
        forward_prediction = profile.assess_primitive(
            case["linear"] * 0.8, 0.0, pivot=False)
        forward = _run_motion(env, case["linear"], 0.0)
        rows.append(_record_phase(case, "forward", forward_prediction, forward))
        env.close_visual()

        # 两类原语必须从相同的静止初态启动，避免转向结果继承前一段直行的
        # 车位、车速、航向和悬架振动，从而破坏工况独立性。
        env, profile = _prepared_env(case)
        pivot_prediction = profile.assess_primitive(
            0.0, case["angular"] * 0.8, pivot=True)
        pivot = _run_motion(env, 0.0, case["angular"])
        rows.append(_record_phase(case, "pivot", pivot_prediction, pivot))
        env.close_visual()
        print(f"[extrapolation] {case['name']}", flush=True)

    load_error = np.asarray([r["predicted_min_load_fraction"] -
                             r["measured_min_load_fraction"] for r in rows])
    slip_error = np.asarray([r["predicted_lateral_slip_mps"] -
                             r["measured_lateral_slip_mps"] for r in rows])
    accuracy = float(np.mean([r["predicted_feasible"] == r["measured_feasible"]
                              for r in rows]))
    metrics = {
        "wheel_load_fraction_rmse": float(np.sqrt(np.mean(load_error ** 2))),
        "wheel_load_fraction_mae": float(np.mean(np.abs(load_error))),
        "lateral_slip_rmse_mps": float(np.sqrt(np.mean(slip_error ** 2))),
        "lateral_slip_mae_mps": float(np.mean(np.abs(slip_error))),
        "feasibility_classification_accuracy": accuracy,
    }
    checks = {
        "load_rmse_within_limit": metrics["wheel_load_fraction_rmse"] <=
                                  ACCEPTANCE_LIMITS["wheel_load_fraction_rmse"],
        "slip_rmse_within_limit": metrics["lateral_slip_rmse_mps"] <=
                                  ACCEPTANCE_LIMITS["lateral_slip_rmse_mps"],
        "classification_accuracy_within_limit": accuracy >=
                                                ACCEPTANCE_LIMITS["feasibility_classification_accuracy"],
        "contains_unseen_friction": len({r["mu"] for r in rows}) >= 4,
        "contains_unseen_slope": any(abs(r["slope_x_deg"]) > 0 or
                                     abs(r["slope_y_deg"]) > 0 for r in rows),
        "contains_speed_above_calibration": any(r["linear_speed_mps"] > 0.20 or
                                                r["turn_rate_rps"] > 0.75 for r in rows),
    }
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "independent MuJoCo extrapolation; no physical-hardware evidence",
        "calibration_frozen_before_holdout": True,
        "calibration_domain": {
            "friction": [1.05], "slope_deg": [0.0],
            "extension_ratio": [0.0, 0.5, 0.85],
            "payload_kg": [0.0, 0.05, 0.25],
            "linear_speed_mps": [0.08, 0.14, 0.20],
            "turn_rate_rps": [0.35, 0.55, 0.75],
        },
        "acceptance_limits": ACCEPTANCE_LIMITS,
        "metrics": metrics, "checks": checks,
        "passed": bool(all(checks.values())), "rows": rows,
    }


def main():
    report = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with CSV_OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    print(json.dumps({"output": str(OUTPUT), "csv": str(CSV_OUTPUT),
                      "passed": report["passed"], "metrics": report["metrics"],
                      "checks": report["checks"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
