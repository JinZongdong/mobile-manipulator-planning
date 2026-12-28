"""方向一验收：比较悬架兼容轮载模型与MuJoCo静态结果并检查数值收敛。"""
import argparse
import json
import pathlib
from datetime import datetime

import mujoco
import numpy as np

from mechanics import WHEEL_ORDER
from sim import SimEnv


ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_REPORT = ROOT / "output" / "mechanics_acceptance.json"
POSES = {"tucked": 0.0, "middle": 0.5, "extended": 0.85}
PAYLOADS_KG = (0.0, 0.05, 0.25)


def _configure(env, extension, payload_kg):
    tuck = np.radians([0.0, -80.5, 126.9, -46.4])
    forward = np.radians([0.0, 0.0, 0.0, 0.0])
    q = (1.0 - float(extension)) * tuck + float(extension) * forward
    env.data.qpos[env.arm_qpos_idx] = q
    env.data.ctrl[env.ctrl_arm] = q
    mujoco.mj_forward(env.model, env.data)
    if payload_kg > 0.0:
        body_id = env.block_ids["red"]
        original = float(env.model.body_mass[body_id])
        scale = float(payload_kg) / max(original, 1e-12)
        env.model.body_mass[body_id] = float(payload_kg)
        env.model.body_inertia[body_id] *= scale
        block = env.block_qpos["red"]
        env.data.qpos[block.start:block.start + 3] = (
            env.tool_pos() + np.asarray([0.0, 0.0, -0.08]))
        env.data.qpos[block.start + 3:block.stop] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[env.block_qvel["red"]] = 0.0
        mujoco.mj_forward(env.model, env.data)
        # 静力标定使用预装载荷夹具，不评测夹爪抓取；显式声明后才允许
        # 建立辅助约束，避免普通任务绕过 Controller.pick 的真实试抬。
        # 标定覆盖到 0.25 kg，远高于任务方块的 0.05 kg。若沿用运输阶段
        # 的刚性 weld 参数，重载自由体会把高频约束振动注入 freejoint，
        # 使 MuJoCo 在约 1.6 s 后数值复位。这里使用柔和、临界阻尼的专用
        # 标定夹具；它仍把载荷的重量和惯性传给腕部，但不改变正式任务模型。
        eq_id = env.carry_eq["red"]
        # 不同臂姿的等效柔度不同。用三段预先固定的夹具参数避免自由载荷
        # 与腕部位置伺服形成高频耦合；分段只依赖给定姿态，不读取结果。
        if extension < 0.20:
            fixture_solref = (0.04, 1.0)
        elif extension < 0.90:
            fixture_solref = (0.05, 2.0)
        else:
            fixture_solref = (0.12, 1.0)
        env.model.eq_solref[eq_id] = fixture_solref
        env.model.eq_solimp[eq_id] = [0.80, 0.95, 0.001, 0.5, 2.0]
        env.carry_on("red", grasp_verified=True)


def _contact_loads_and_wrench(env):
    loads = {wheel: 0.0 for wheel in WHEEL_ORDER}
    force_body = np.zeros(3, dtype=float)
    moment_body = np.zeros(3, dtype=float)
    chassis_pos, _ = env.chassis_pose()
    rotation = np.asarray(env.data.xmat[env.chassis_body], dtype=float).reshape(3, 3)
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        if env.floor_geom_id not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == env.floor_geom_id else contact.geom1
        wheel = env.wheel_geom_ids.get(other)
        if wheel is None:
            continue
        local_force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(env.model, env.data, index, local_force)
        frame = np.asarray(contact.frame, dtype=float).reshape(3, 3)
        world_force = frame.T @ local_force[:3]
        world_torque = frame.T @ local_force[3:]
        if world_force[2] < 0.0:
            world_force *= -1.0
            world_torque *= -1.0
        normal = abs(float(world_force[2]))
        contact_body = rotation.T @ (np.asarray(contact.pos, dtype=float) - chassis_pos)
        contact_force_body = rotation.T @ world_force
        contact_torque_body = rotation.T @ world_torque
        loads[wheel] += normal
        force_body += contact_force_body
        moment_body += np.cross(contact_body, contact_force_body) + contact_torque_body
    return np.asarray([loads[w] for w in WHEEL_ORDER]), force_body, moment_body


def _mean_loads(env, settle_s=1.8, sample_s=0.5):
    dt = float(env.model.opt.timestep)
    env.step(max(1, int(round(settle_s / dt))))
    samples, force_samples, moment_samples = [], [], []
    count = max(10, int(round(sample_s / max(dt * 5, 1e-9))))
    for _ in range(count):
        env.step(5)
        loads, forces, moments = _contact_loads_and_wrench(env)
        samples.append(loads)
        force_samples.append(forces)
        moment_samples.append(moments)
    return (np.mean(np.asarray(samples, dtype=float), axis=0),
            np.mean(np.asarray(force_samples, dtype=float), axis=0),
            np.mean(np.asarray(moment_samples, dtype=float), axis=0))


def _case(pose_name, extension, payload_kg, timestep=0.002, iterations=50):
    env = SimEnv(render=False, carry_mode="weld", operation_hold="brake")
    env.model.opt.timestep = float(timestep)
    env.model.opt.iterations = int(iterations)
    _configure(env, extension, payload_kg)
    actual, contact_force, contact_moment = _mean_loads(env)
    profile = env.mechanics_profile()
    prediction = profile.static_loads()
    predicted = np.asarray([prediction.wheel_load_n[w] for w in WHEEL_ORDER])
    wheel_xy = np.asarray(profile.wheel_xy_m, dtype=float)
    weight = profile.total_mass_kg * profile.gravity_mps2
    com = np.asarray(profile.com_xyz_m[:2], dtype=float)
    rotation = np.asarray(env.data.xmat[env.chassis_body], dtype=float).reshape(3, 3)
    gravity_body = rotation.T @ np.asarray([0.0, 0.0, -weight])
    force_residual = contact_force + gravity_body
    moment_residual = contact_moment + np.cross(
        np.asarray(profile.com_xyz_m, dtype=float), gravity_body)
    nrmse = float(np.sqrt(np.mean((predicted - actual) ** 2)) /
                  max(float(np.mean(actual)), 1e-12))
    result = {
        "pose": pose_name, "extension_ratio": float(extension),
        "payload_kg": float(payload_kg), "timestep_s": float(timestep),
        "iterations": int(iterations), "system_mass_kg": profile.total_mass_kg,
        "com_chassis_m": list(profile.com_xyz_m),
        "actual_wheel_load_n": {w: float(v) for w, v in zip(WHEEL_ORDER, actual)},
        "predicted_wheel_load_n": dict(prediction.wheel_load_n),
        "active_contacts": list(prediction.active_contacts),
        "total_load_relative_error": abs(float(actual.sum() - weight)) / max(weight, 1e-12),
        "normalized_force_residual": float(np.linalg.norm(force_residual) / max(weight, 1e-12)),
        "normalized_moment_residual": float(np.linalg.norm(moment_residual[:2]) /
                                             max(weight * np.max(np.abs(wheel_xy)), 1e-12)),
        "wheel_load_nrmse": nrmse,
        "predicted_min_load_fraction": prediction.min_load_fraction,
        "predicted_support_margin_m": prediction.support_margin_m,
        "model_feasible": prediction.feasible,
    }
    env.close_visual()
    return result


def run_acceptance():
    cases = []
    for pose_name, extension in POSES.items():
        for payload in PAYLOADS_KG:
            cases.append(_case(pose_name, extension, payload))

    by_pose_payload = {(c["pose"], c["payload_kg"]): c for c in cases}
    increments = []
    for pose_name in POSES:
        baseline = by_pose_payload[(pose_name, 0.0)]
        baseline_sum = sum(baseline["actual_wheel_load_n"].values())
        for payload in PAYLOADS_KG[1:]:
            loaded = by_pose_payload[(pose_name, payload)]
            measured = sum(loaded["actual_wheel_load_n"].values()) - baseline_sum
            expected = payload * 9.81
            increments.append({
                "pose": pose_name, "payload_kg": payload,
                "measured_increment_n": measured,
                "expected_increment_n": expected,
                "relative_error": abs(measured - expected) / max(expected, 1e-12),
            })

    convergence = []
    for timestep in (0.002, 0.001, 0.0005):
        for iterations in (50, 100, 200):
            convergence.append(_case("middle", POSES["middle"], 0.25,
                                     timestep=timestep, iterations=iterations))
    reference = next(c for c in convergence
                     if c["timestep_s"] == 0.0005 and c["iterations"] == 200)
    reference_load = np.asarray([reference["actual_wheel_load_n"][w]
                                 for w in WHEEL_ORDER])
    for case in convergence:
        load = np.asarray([case["actual_wheel_load_n"][w] for w in WHEEL_ORDER])
        case["load_change_from_reference"] = float(
            np.linalg.norm(load - reference_load) / max(np.linalg.norm(reference_load), 1e-12))
        case["peak_change_from_reference"] = float(
            np.max(np.abs(load - reference_load)) / max(np.max(reference_load), 1e-12))

    limits = {
        "total_load_relative_error": 0.01,
        "normalized_moment_residual": 0.01,
        "wheel_load_nrmse": 0.05,
        "payload_increment_relative_error": 0.05,
        "convergence_load_change": 0.05,
        "convergence_peak_change": 0.10,
    }
    checks = {
        "all_static_cases_feasible": all(c["model_feasible"] for c in cases),
        "total_load_error_below_1pct": max(c["total_load_relative_error"] for c in cases) < limits["total_load_relative_error"],
        "moment_residual_below_1pct": max(c["normalized_moment_residual"] for c in cases) < limits["normalized_moment_residual"],
        "model_nrmse_below_5pct": max(c["wheel_load_nrmse"] for c in cases) < limits["wheel_load_nrmse"],
        "payload_increment_error_below_5pct": max(c["relative_error"] for c in increments) < limits["payload_increment_relative_error"],
        "numerical_aggregate_change_below_5pct": max(c["load_change_from_reference"] for c in convergence) < limits["convergence_load_change"],
        "numerical_peak_change_below_10pct": max(c["peak_change_from_reference"] for c in convergence) < limits["convergence_peak_change"],
    }
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "MuJoCo static wheel-load model acceptance",
        "poses": POSES, "payloads_kg": list(PAYLOADS_KG),
        "limits": limits, "checks": checks,
        "all_checks_pass": all(checks.values()),
        "maxima": {
            "total_load_relative_error": max(c["total_load_relative_error"] for c in cases),
            "normalized_moment_residual": max(c["normalized_moment_residual"] for c in cases),
            "wheel_load_nrmse": max(c["wheel_load_nrmse"] for c in cases),
            "payload_increment_relative_error": max(c["relative_error"] for c in increments),
            "convergence_load_change": max(c["load_change_from_reference"] for c in convergence),
            "convergence_peak_change": max(c["peak_change_from_reference"] for c in convergence),
        },
        "static_cases": cases,
        "payload_increment_cases": increments,
        "numerical_convergence_cases": convergence,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = run_acceptance()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "all_checks_pass": report["all_checks_pass"],
                      "checks": report["checks"], "maxima": report["maxima"]},
                     ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["all_checks_pass"] else 2)


if __name__ == "__main__":
    main()
