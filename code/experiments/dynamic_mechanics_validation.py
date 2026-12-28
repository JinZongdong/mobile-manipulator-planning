"""方向一动态验证：三臂姿、三载荷、三速度下比较预测与MuJoCo响应。"""
import json
import pathlib
from dataclasses import replace
from datetime import datetime

import numpy as np

from mechanics import WHEEL_ORDER
from mechanics_acceptance import _configure
from sim import SimEnv


ROOT = pathlib.Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "dynamic_mechanics_validation.json"
POSES = {"tucked": 0.0, "middle": 0.5, "extended": 0.85}
PAYLOADS = (0.0, 0.05, 0.25)
SPEEDS = {
    "low": (0.08, 0.35),
    "nominal": (0.14, 0.55),
    "high": (0.20, 0.75),
}


def _run_motion(env, linear, angular, duration_s=0.8):
    start_time = float(env.data.time)
    env.reset_dynamics_summary()
    env.start_telemetry(every=5)
    cycles = max(1, int(round(duration_s / (env.model.opt.timestep * 5))))
    for _ in range(cycles):
        env.set_wheel_vel(linear, angular)
        env.step(5)
    env.stop_wheels()
    settle_steps = max(1, int(round(0.20 / env.model.opt.timestep)))
    env.step(settle_steps)
    samples = env.stop_telemetry()
    expected_end = start_time + float(duration_s) + 0.20
    if (float(env.data.time) < expected_end - 2.5 * env.model.opt.timestep or
            not np.all(np.isfinite(env.data.qpos)) or
            not np.all(np.isfinite(env.data.qvel))):
        raise RuntimeError("MuJoCo在动态标定工况中发生数值复位或非有限状态")
    if env._carry is not None and env.carry_mode == "assisted":
        eq_id = env.carry_eq[env._carry[0]]
        if not bool(env.data.eq_active[eq_id]):
            raise RuntimeError("动态标定载荷夹具在工况执行中意外失效")
    load = np.asarray([[sample["wheel_load_fraction"][w] for w in WHEEL_ORDER]
                       for sample in samples], dtype=float)
    lateral = np.asarray([max(abs(sample["lateral_slip_proxy_mps"][w])
                              for w in WHEEL_ORDER) for sample in samples])
    roll = np.degrees(np.asarray([sample["roll_rad"] for sample in samples]))
    pitch = np.degrees(np.asarray([sample["pitch_rad"] for sample in samples]))
    contacts = np.asarray([[sample["wheel_contacts"][w] > 0 for w in WHEEL_ORDER]
                           for sample in samples], dtype=bool)
    stepwise = env.dynamics_summary()
    total_weight = float(samples[-1]["system_mass_kg"] *
                         np.linalg.norm(env.model.opt.gravity))
    return {
        "samples": len(samples),
        "measured_p05_min_wheel_load_fraction": float(np.quantile(load.min(axis=1), 0.05)),
        "measured_median_min_wheel_load_fraction": float(np.median(load.min(axis=1))),
        "measured_peak_lateral_slip_mps": float(np.max(lateral)),
        "measured_peak_abs_roll_deg": float(np.max(np.abs(roll))),
        "measured_peak_abs_pitch_deg": float(np.max(np.abs(pitch))),
        # 旧10 ms抽样值仅保留为诊断；安全分类使用逐物理步的持续离地。
        "sampled_zero_contact_s_legacy": float(np.count_nonzero(~contacts) *
                                                env.model.opt.timestep * 5),
        "measured_contact_loss_s": float(stepwise["total_contact_loss_s"]),
        "raw_zero_contact_s": float(sum(stepwise["raw_zero_contact_s"].values())),
        "raw_contact_open_count": int(sum(stepwise["raw_contact_open_count"].values())),
        "persistent_contact_loss_events": int(sum(
            stepwise["persistent_contact_loss_events"].values())),
        "max_wheel_clearance_m": float(max(
            stepwise["max_wheel_clearance_m"].values())),
        "wheel_load_p01_n": stepwise["wheel_load_p01_n"],
        "wheel_load_p05_n": stepwise["wheel_load_p05_n"],
        "measured_p01_min_wheel_load_fraction": float(min(
            value for value in stepwise["wheel_load_p01_n"].values()
            if value is not None) / max(total_weight, 1e-9)),
    }


def run():
    records = []
    for pose, extension in POSES.items():
        for payload in PAYLOADS:
            for speed_group, (linear_speed, turn_rate) in SPEEDS.items():
                env = SimEnv(render=False, carry_mode="weld", operation_hold="brake")
                if payload >= 0.20:
                    # 重载与腕部伺服耦合的最高频模态需要1 ms积分步长；
                    # 该设置在读取工况结果前固定，并保留相同的物理持续时间。
                    env.model.opt.timestep = 0.001
                    env.model.opt.iterations = max(int(env.model.opt.iterations), 100)
                _configure(env, extension, payload)
                env.step(max(1, int(round(1.8 / env.model.opt.timestep))))
                base_profile = env.mechanics_profile()
                profile = replace(base_profile, nominal_speed_mps=linear_speed,
                                  nominal_turn_rate_rps=turn_rate)
                forward_prediction = profile.assess_primitive(
                    linear_speed * 0.8, 0.0, pivot=False)
                forward = _run_motion(env, linear_speed, 0.0)
                env.step(250)
                turn_prediction = profile.assess_primitive(
                    0.0, turn_rate * 0.8, pivot=True)
                turn = _run_motion(env, 0.0, turn_rate)
                records.append({
                    "pose": pose, "extension_ratio": extension,
                    "payload_kg": payload, "speed_group": speed_group,
                    "linear_speed_mps": linear_speed, "turn_rate_rps": turn_rate,
                    "forward": {
                        **forward,
                        "predicted_min_wheel_load_fraction": forward_prediction.min_load_fraction,
                        "predicted_friction_utilization": forward_prediction.friction_utilization,
                        "predicted_lateral_slip_mps": forward_prediction.predicted_slip_mps,
                        "predicted_suspension_margin_m": forward_prediction.min_suspension_margin_m,
                        "predicted_feasible": forward_prediction.feasible,
                    },
                    "pivot": {
                        **turn,
                        "predicted_min_wheel_load_fraction": turn_prediction.min_load_fraction,
                        "predicted_friction_utilization": turn_prediction.friction_utilization,
                        "predicted_lateral_slip_mps": turn_prediction.predicted_slip_mps,
                        "predicted_suspension_margin_m": turn_prediction.min_suspension_margin_m,
                        "predicted_feasible": turn_prediction.feasible,
                    },
                })
                env.close_visual()
                print(f"[dynamic] {pose}, payload={payload:.2f}kg, {speed_group}", flush=True)

    predicted_slip = np.asarray([row["pivot"]["predicted_lateral_slip_mps"]
                                 for row in records])
    measured_slip = np.asarray([row["pivot"]["measured_peak_lateral_slip_mps"]
                                for row in records])
    slip_scale = float(np.dot(predicted_slip, measured_slip) /
                       max(np.dot(predicted_slip, predicted_slip), 1e-12))
    predicted_load = np.asarray([row["pivot"]["predicted_min_wheel_load_fraction"]
                                 for row in records])
    measured_load = np.asarray([row["pivot"]["measured_p05_min_wheel_load_fraction"]
                                for row in records])
    load_rmse = float(np.sqrt(np.mean((predicted_load - measured_load) ** 2)))
    slip_rmse_before = float(np.sqrt(np.mean((predicted_slip - measured_slip) ** 2)))
    slip_rmse_after = float(np.sqrt(np.mean((slip_scale * predicted_slip - measured_slip) ** 2)))
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "design": {"poses": POSES, "payloads_kg": PAYLOADS, "speeds": SPEEDS,
                   "full_factorial_cases": len(records)},
        "calibration": {
            "yaw_load_drop_per_rps2": 0.18585134266538747,
            "forward_load_drop_per_mps": 0.5274129459461514,
            "one_sided_slip_uncertainty_mps": 0.020,
            "pivot_slip_scale_least_squares": slip_scale,
            "pivot_slip_rmse_before_mps": slip_rmse_before,
            "pivot_slip_rmse_after_mps": slip_rmse_after,
            "pivot_p05_load_fraction_rmse": load_rmse,
        },
        "coverage_checks": {
            "three_arm_poses": len({row["pose"] for row in records}) >= 3,
            "three_payload_levels": len({row["payload_kg"] for row in records}) >= 3,
            "three_speed_levels": len({row["speed_group"] for row in records}) >= 3,
            "all_predicted_primitives_feasible": all(
                row[phase]["predicted_feasible"] for row in records
                for phase in ("forward", "pivot")),
        },
        "records": records,
    }


def main():
    report = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "design": report["design"],
                      "calibration": report["calibration"],
                      "coverage_checks": report["coverage_checks"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
