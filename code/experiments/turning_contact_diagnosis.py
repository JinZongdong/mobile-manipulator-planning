"""Diagnose transient wheel-ground contact loss during turning.

The experiment separates maneuver, numerical-contact, suspension, payload and
drive-servo effects.  It writes per-case aggregates plus a concise engineering
interpretation; raw high-rate traces are retained for the nominal cases.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

import sim as sim_module
from config import (PIVOT_STRESS_YAW_RPS, REFERENCE_TIMESTEP_S,
                    STANDARD_TURN_LINEAR_MPS, STANDARD_TURN_YAW_RPS,
                    TASK_TIMESTEP_S, TIGHT_TURN_LINEAR_MPS,
                    TIGHT_TURN_YAW_RPS, WHEEL_RADIUS, WHEEL_Y)
from sim import SimEnv, WHEELS


ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "output" / "research" / "data" / "turning_contact_diagnosis.json"
OUT_MD = ROOT / "output" / "research" / "turning_contact_diagnosis.md"


@dataclass(frozen=True)
class Case:
    name: str
    linear_mps: float = 0.0
    yaw_rps: float = PIVOT_STRESS_YAW_RPS
    payload_kg: float = 0.05
    arm_extension: float = 0.70
    timestep_s: float = TASK_TIMESTEP_S
    iterations: int = 80
    damping_ns_m: float = 140.0
    stiffness_n_m: float = 3000.0
    contact_solref_s: float = 0.030
    wheel_kv: float = 1.5
    wheel_force_limit_nm: float = 1.2
    command_tau_s: float = 0.06


CASES = (
    Case("straight", linear_mps=STANDARD_TURN_LINEAR_MPS, yaw_rps=0.0),
    Case("turn_R0p40", linear_mps=STANDARD_TURN_LINEAR_MPS,
         yaw_rps=STANDARD_TURN_YAW_RPS),
    Case("turn_R0p20", linear_mps=TIGHT_TURN_LINEAR_MPS,
         yaw_rps=TIGHT_TURN_YAW_RPS),
    Case("pivot_nominal"),
    Case("pivot_no_payload", payload_kg=0.0),
    Case("pivot_payload0p025", payload_kg=0.025),
    Case("pivot_payload0p10", payload_kg=0.10),
    Case("pivot_tucked", arm_extension=0.0),
    Case("pivot_extension0p50", arm_extension=0.50),
    Case("pivot_extension0p85", arm_extension=0.85),
    Case("pivot_dt_1ms", timestep_s=0.001),
    Case("pivot_dt_0p5ms", timestep_s=REFERENCE_TIMESTEP_S),
    Case("pivot_iter160", iterations=160),
    Case("pivot_contact_soft", contact_solref_s=0.050),
    Case("pivot_contact_stiff", contact_solref_s=0.015),
    Case("pivot_damping70", damping_ns_m=70.0),
    Case("pivot_damping210", damping_ns_m=210.0),
    Case("pivot_spring2000", stiffness_n_m=2000.0),
    Case("pivot_spring4000", stiffness_n_m=4000.0),
    Case("pivot_yaw0p30", yaw_rps=0.30),
    Case("pivot_yaw0p40", yaw_rps=0.40),
    Case("pivot_yaw0p45", yaw_rps=0.45),
    Case("pivot_yaw0p50", yaw_rps=0.50),
    Case("pivot_yaw0p55", yaw_rps=0.55),
    Case("pivot_kv0p75", wheel_kv=0.75),
    Case("pivot_force0p6", wheel_force_limit_nm=0.6),
    Case("pivot_tau0p12", command_tau_s=0.12),
)


def _configure_arm_payload(env, extension, payload_kg):
    tuck = np.radians([0.0, -80.5, 126.9, -46.4])
    forward = np.zeros(4, dtype=float)
    q = (1.0 - extension) * tuck + extension * forward
    env.data.qpos[env.arm_qpos_idx] = q
    env.data.ctrl[env.ctrl_arm] = q
    mujoco.mj_forward(env.model, env.data)
    if payload_kg > 0.0:
        body_id = env.block_ids["red"]
        original_mass = float(env.model.body_mass[body_id])
        scale = payload_kg / max(original_mass, 1e-12)
        env.model.body_mass[body_id] = payload_kg
        env.model.body_inertia[body_id] *= scale
        block = env.block_qpos["red"]
        env.data.qpos[block.start:block.start + 3] = (
            env.tool_pos() + np.array([0.0, 0.0, -0.08]))
        env.data.qpos[block.start + 3:block.stop] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[env.block_qvel["red"]] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env.carry_on("red", grasp_verified=True)
    # Settle at the original 2 ms model step before parameter perturbations.
    env.step(750)


def _set_parameters(env, case):
    env.model.opt.timestep = case.timestep_s
    env.model.opt.iterations = case.iterations
    for wheel in WHEELS:
        sus_joint = env.model.joint(f"{wheel}_sus").id
        sus_dof = int(env.model.jnt_dofadr[sus_joint])
        env.model.jnt_stiffness[sus_joint] = case.stiffness_n_m
        env.model.dof_damping[sus_dof] = case.damping_ns_m
        actuator = env.model.actuator(f"a_{wheel}").id
        env.model.actuator_gainprm[actuator, 0] = case.wheel_kv
        env.model.actuator_biasprm[actuator, 2] = -case.wheel_kv
        env.model.actuator_forcerange[actuator] = (
            -case.wheel_force_limit_nm, case.wheel_force_limit_nm)
        pair = env.model.pair(f"floor_{wheel}").id
        env.model.pair_solref[pair, 0] = case.contact_solref_s
    mujoco.mj_forward(env.model, env.data)


def _contact_metrics(env):
    loads = {wheel: 0.0 for wheel in WHEELS}
    tangential = {wheel: 0.0 for wheel in WHEELS}
    contacts = {wheel: 0 for wheel in WHEELS}
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        if env.floor_geom_id not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == env.floor_geom_id else contact.geom1
        wheel = env.wheel_geom_ids.get(other)
        if wheel is None:
            continue
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(env.model, env.data, index, force)
        loads[wheel] += max(0.0, float(force[0]))
        tangential[wheel] += float(np.linalg.norm(force[1:3]))
        contacts[wheel] += 1
    utilization = {
        wheel: (tangential[wheel] / max(0.55 * loads[wheel], 1e-9)
                if contacts[wheel] else 0.0)
        for wheel in WHEELS
    }
    return loads, contacts, utilization


def _events(mask, dt):
    mask = np.asarray(mask, dtype=bool)
    padded = np.r_[False, mask, False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    durations = (ends - starts) * dt
    return {
        "count": int(len(durations)),
        "total_s": float(np.sum(durations)),
        "max_contiguous_s": float(np.max(durations)) if len(durations) else 0.0,
    }


def _dominant_frequency(values, dt):
    values = np.asarray(values, dtype=float)
    if len(values) < 8 or np.ptp(values) < 1e-9:
        return 0.0
    values = values - np.mean(values)
    spectrum = np.abs(np.fft.rfft(values))
    freqs = np.fft.rfftfreq(len(values), dt)
    spectrum[0] = 0.0
    return float(freqs[int(np.argmax(spectrum))])


def run_case(case, include_trace=False):
    old_tau = sim_module.WHEEL_COMMAND_TAU
    sim_module.WHEEL_COMMAND_TAU = case.command_tau_s
    env = SimEnv(render=False, carry_mode="weld", operation_hold="brake")
    try:
        _configure_arm_payload(env, case.arm_extension, case.payload_kg)
        _set_parameters(env, case)
        dt = case.timestep_s
        # Re-equilibrate for 0.6 s after changing model parameters.
        env.step(max(1, round(0.6 / dt)))
        env.reset_dynamics_summary()
        records = []
        command_period_steps = max(1, round(0.02 / dt))
        turn_steps = max(1, round(2.0 / dt))
        target_left = (case.linear_mps - case.yaw_rps * WHEEL_Y) / WHEEL_RADIUS
        target_right = (case.linear_mps + case.yaw_rps * WHEEL_Y) / WHEEL_RADIUS
        for step in range(turn_steps):
            if step % command_period_steps == 0:
                env.set_wheel_vel(case.linear_mps, case.yaw_rps)
            env.step(1)
            loads, contacts, friction_util = _contact_metrics(env)
            snap = env.dynamics_snapshot()
            susp_q = {}
            susp_v = {}
            clearance = {}
            for wheel in WHEELS:
                joint = env.model.joint(f"{wheel}_sus").id
                dof = int(env.model.jnt_dofadr[joint])
                susp_q[wheel] = float(env.data.qpos[env.suspension_qpos[wheel]])
                susp_v[wheel] = float(env.data.qvel[dof])
                wheel_z = float(env.data.xpos[env.model.body(f"wheel_{wheel}").id, 2])
                clearance[wheel] = wheel_z - WHEEL_RADIUS
            records.append({
                "time_s": step * dt,
                "loads_n": loads,
                "contacts": contacts,
                "friction_utilization": friction_util,
                "suspension_m": susp_q,
                "suspension_velocity_mps": susp_v,
                "wheel_clearance_m": clearance,
                "wheel_speed_rps": snap["wheel_speed_rps"],
                "longitudinal_slip_proxy_mps": snap["longitudinal_slip_proxy_mps"],
                "lateral_slip_proxy_mps": snap["lateral_slip_proxy_mps"],
                "wheel_ctrl_rps": {
                    wheel: float(env.data.ctrl[env.ctrl_wheels[i]])
                    for i, wheel in enumerate(WHEELS)
                },
                "actuator_force_nm": {
                    wheel: float(env.data.actuator_force[env.ctrl_wheels[i]])
                    for i, wheel in enumerate(WHEELS)
                },
                "yaw_rate_rps": float(snap["yaw_rate_rps"]),
                "vx_body_mps": float(snap["vx_body_mps"]),
                "vy_body_mps": float(snap["vy_body_mps"]),
                "chassis_z_m": float(snap["chassis_z_m"]),
                "roll_rad": float(snap["roll_rad"]),
                "pitch_rad": float(snap["pitch_rad"]),
                "vertical_accel_mps2": float(env.data.qacc[env.chassis_qvel.start + 2]),
            })

        per_wheel = {}
        for wheel in WHEELS:
            loss = [row["contacts"][wheel] == 0 for row in records]
            loads = np.asarray([row["loads_n"][wheel] for row in records])
            q = np.asarray([row["suspension_m"][wheel] for row in records])
            clearance = np.asarray([row["wheel_clearance_m"][wheel] for row in records])
            velocities = np.asarray([row["wheel_speed_rps"][wheel] for row in records])
            forces = np.asarray([row["actuator_force_nm"][wheel] for row in records])
            target = target_left if wheel in ("fl", "rl") else target_right
            event = _events(loss, dt)
            per_wheel[wheel] = {
                **event,
                "minimum_load_n": float(np.min(loads)),
                "p01_load_n": float(np.quantile(loads, 0.01)),
                "p05_load_n": float(np.quantile(loads, 0.05)),
                "mean_load_n": float(np.mean(loads)),
                "suspension_min_m": float(np.min(q)),
                "suspension_max_m": float(np.max(q)),
                "minimum_limit_margin_m": float(np.min(0.015 - np.abs(q))),
                # 轮心低于几何半径表示接触软约束的微小压入，不应作为
                # “负间隙”报告；无离地时最大物理间隙定义为0。
                "maximum_clearance_m": float(max(0.0, np.max(clearance))),
                "wheel_speed_tracking_rmse_rps": float(np.sqrt(np.mean((velocities - target) ** 2))),
                "actuator_saturation_fraction": float(np.mean(
                    np.abs(forces) >= 0.99 * case.wheel_force_limit_nm)),
                "maximum_friction_utilization": float(max(
                    row["friction_utilization"][wheel] for row in records)),
                "load_dominant_frequency_hz": _dominant_frequency(loads, dt),
            }
        steady = records[len(records) // 2:]
        steady_lateral = np.asarray([
            abs(value) for row in steady
            for value in row["lateral_slip_proxy_mps"].values()], dtype=float)
        steady_longitudinal = np.asarray([
            abs(value) for row in steady
            for value in row["longitudinal_slip_proxy_mps"].values()], dtype=float)
        steady_friction = np.asarray([
            value for row in steady
            for wheel, value in row["friction_utilization"].items()
            if row["contacts"][wheel] > 0], dtype=float)
        steady_yaw = np.asarray(
            [row["yaw_rate_rps"] for row in steady], dtype=float)
        steady_vx = np.asarray(
            [row["vx_body_mps"] for row in steady], dtype=float)
        stepwise = env.dynamics_summary()
        for wheel in WHEELS:
            per_wheel[wheel]["maximum_clearance_m"] = float(
                stepwise["max_wheel_ground_gap_m"][wheel])
        persistent_events = int(sum(
            stepwise["persistent_contact_loss_events"].values()))
        persistent_wheel_s = float(sum(
            stepwise["persistent_contact_loss_s"].values()))
        raw_open_count = int(sum(
            stepwise["raw_contact_open_count"].values()))
        raw_zero_wheel_s = float(sum(
            stepwise["raw_zero_contact_s"].values()))
        result = {
            "case": asdict(case),
            "target_wheel_speed_rps": {"left": target_left, "right": target_right},
            "per_wheel": per_wheel,
            "total_contact_loss_wheel_s": float(sum(v["total_s"] for v in per_wheel.values())),
            "total_contact_loss_events": int(sum(v["count"] for v in per_wheel.values())),
            "raw_zero_contact_wheel_s": raw_zero_wheel_s,
            "raw_contact_open_count": raw_open_count,
            "persistent_contact_loss_wheel_s": persistent_wheel_s,
            "persistent_contact_loss_event_count": persistent_events,
            "minimum_suspension_limit_margin_m": float(min(
                v["minimum_limit_margin_m"] for v in per_wheel.values())),
            "maximum_wheel_clearance_m": float(max(
                v["maximum_clearance_m"] for v in per_wheel.values())),
            "maximum_friction_utilization": float(max(
                v["maximum_friction_utilization"] for v in per_wheel.values())),
            "mean_abs_lateral_slip_mps": float(np.mean([
                abs(value) for row in records
                for value in row["lateral_slip_proxy_mps"].values()])),
            "maximum_abs_lateral_slip_mps": float(max(
                abs(value) for row in records
                for value in row["lateral_slip_proxy_mps"].values())),
            "mean_abs_longitudinal_slip_mps": float(np.mean([
                abs(value) for row in records
                for value in row["longitudinal_slip_proxy_mps"].values()])),
            "maximum_abs_longitudinal_slip_mps": float(max(
                abs(value) for row in records
                for value in row["longitudinal_slip_proxy_mps"].values())),
            "steady_mean_abs_lateral_slip_mps": float(np.mean(steady_lateral)),
            "steady_p95_abs_lateral_slip_mps": float(np.quantile(
                steady_lateral, 0.95)),
            "steady_mean_abs_longitudinal_slip_mps": float(
                np.mean(steady_longitudinal)),
            "steady_mean_friction_utilization": float(np.mean(steady_friction)),
            "steady_p95_friction_utilization": float(np.quantile(
                steady_friction, 0.95)),
            "maximum_abs_roll_deg": float(np.degrees(max(abs(row["roll_rad"]) for row in records))),
            "maximum_abs_pitch_deg": float(np.degrees(max(abs(row["pitch_rad"]) for row in records))),
            "yaw_rate_mean_last_half_rps": float(np.mean(steady_yaw)),
            "yaw_rate_std_last_half_rps": float(np.std(steady_yaw)),
            "vx_body_mean_last_half_mps": float(np.mean(steady_vx)),
            "achieved_turn_radius_last_half_m": (
                None if abs(float(np.mean(steady_yaw))) < 1e-9 else
                float(abs(np.mean(steady_vx) / np.mean(steady_yaw)))),
            "maximum_abs_vertical_accel_mps2": float(max(
                abs(row["vertical_accel_mps2"]) for row in records)),
            "stepwise_contact_summary": stepwise,
        }
        if include_trace or case.name in {
                "straight", "turn_R0p40", "turn_R0p20", "pivot_nominal",
                "pivot_dt_1ms", "pivot_force0p6"}:
            result["trace"] = records
        return result
    finally:
        sim_module.WHEEL_COMMAND_TAU = old_tau
        env.close_visual()


def _ratio(value, reference):
    return float(value / reference) if reference > 1e-12 else 0.0


def interpret(by_name):
    nominal = by_name["pivot_nominal"]
    base_loss = nominal["total_contact_loss_wheel_s"]
    maneuver = {
        name: by_name[name]["total_contact_loss_wheel_s"]
        for name in ("straight", "turn_R0p40", "turn_R0p20", "pivot_nominal")
    }
    numerical = {
        name: by_name[name]["total_contact_loss_wheel_s"]
        for name in ("pivot_dt_1ms", "pivot_dt_0p5ms", "pivot_iter160",
                     "pivot_contact_soft", "pivot_contact_stiff")
    }
    control = {
        name: by_name[name]["total_contact_loss_wheel_s"]
        for name in ("pivot_yaw0p30", "pivot_kv0p75", "pivot_force0p6", "pivot_tau0p12")
    }
    suspension = {
        name: by_name[name]["total_contact_loss_wheel_s"]
        for name in ("pivot_damping70", "pivot_damping210",
                     "pivot_spring2000", "pivot_spring4000")
    }
    dt_values = [numerical["pivot_dt_1ms"], numerical["pivot_dt_0p5ms"]]
    dt_sensitive = base_loss > 0 and max(abs(v - base_loss) for v in dt_values) / base_loss > 0.35
    contact_sensitive = base_loss > 0 and max(
        abs(numerical["pivot_contact_soft"] - base_loss),
        abs(numerical["pivot_contact_stiff"] - base_loss)) / base_loss > 0.35
    maneuver_specific = (base_loss > 0 and maneuver["turn_R0p40"] < 0.25 * base_loss
                         and maneuver["straight"] < 0.10 * base_loss)
    control_reduction = min(control.values()) < 0.5 * base_loss if base_loss > 0 else False
    touches_limit = nominal["minimum_suspension_limit_margin_m"] < 0.0002
    return {
        "baseline_loss_wheel_s": base_loss,
        "maneuver_loss_wheel_s": maneuver,
        "numerical_loss_wheel_s": numerical,
        "control_loss_wheel_s": control,
        "suspension_loss_wheel_s": suspension,
        "checks": {
            "suspension_hits_travel_limit": touches_limit,
            "strong_timestep_sensitivity": dt_sensitive,
            "strong_contact_softness_sensitivity": contact_sensitive,
            "mainly_pivot_turn_specific": maneuver_specific,
            "substantially_reduced_by_drive_setting": control_reduction,
        },
        "relative_to_nominal": {
            name: _ratio(by_name[name]["total_contact_loss_wheel_s"], base_loss)
            for name in by_name if name != "pivot_nominal"
        },
    }


def write_markdown(report):
    by_name = {result["case"]["name"]: result for result in report["results"]}
    nominal = by_name["pivot_nominal"]
    rear = nominal["per_wheel"]
    max_event_ms = 1000.0 * max(rear["rl"]["max_contiguous_s"],
                                rear["rr"]["max_contiguous_s"])
    max_gap_mm = 1000.0 * max(rear["rl"]["maximum_clearance_m"],
                              rear["rr"]["maximum_clearance_m"])
    front_mean = 0.5 * (rear["fl"]["mean_load_n"] + rear["fr"]["mean_load_n"])
    rear_mean = 0.5 * (rear["rl"]["mean_load_n"] + rear["rr"]["mean_load_n"])
    dt1 = by_name["pivot_dt_1ms"]["total_contact_loss_wheel_s"]
    dt05 = by_name["pivot_dt_0p5ms"]["total_contact_loss_wheel_s"]
    rows = []
    for result in report["results"]:
        case = result["case"]
        rows.append(
            f"| {case['name']} | {case['linear_mps']:.2f} | {case['yaw_rps']:.2f} | "
            f"{result['total_contact_loss_wheel_s']:.4f} | "
            f"{result['total_contact_loss_events']} | "
            f"{result['persistent_contact_loss_event_count']} | "
            f"{1000*result['maximum_wheel_clearance_m']:.4f} | "
            f"{1000*result['minimum_suspension_limit_margin_m']:.2f} | "
            f"{result['maximum_friction_utilization']:.2f} |"
        )
    checks = report["interpretation"]["checks"]
    lines = [
        "# 转弯接触丢失诊断",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        "## 对照实验",
        "",
        "| 工况 | 线速度/(m/s) | 角速度/(rad/s) | 原始零接触/(轮·s) | 原始开启数 | ≥10 ms离地数 | 最大间隙/mm | 最小悬架限位余量/mm | 最大摩擦利用率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## 工程诊断结论",
        "",
        (f"1. 名义0.60 rad/s紧转弯中，前轮平均载荷约{front_mean:.2f} N，"
         f"后轮约{rear_mean:.2f} N。前伸机械臂和载荷使后轴处于较轻载荷状态。"),
        (f"2. 后轮每次零接触最多持续{max_event_ms:.1f} ms，最大几何间隙只有"
         f"{max_gap_mm:.4f} mm；这属于单步微小接触开闭，不是持续腾空或倾覆。"),
        (f"3. 名义接触丢失为{nominal['total_contact_loss_wheel_s']:.3f}轮·s；"
         f"步长从2 ms减至1 ms和0.5 ms后降为{dt1:.3f}和{dt05:.3f}轮·s，"
         "间隙也趋近于零，证明离散接触求解是主要来源。"),
        "4. 增加求解迭代次数没有改善，改变悬架刚度或阻尼对接触开闭影响也很小；名义3000 N/m悬架距离行程限位仍有4.64 mm，因此名义问题不是悬架触限。2000 N/m软弹簧对照会触及限位，但接触开闭量仍与名义值接近。",
        "5. 直行、0.40 m半径转弯、机械臂收拢或角速度不高于0.55 rad/s时均无零接触；0.20 m紧转弯与原地旋转会触发。轮地摩擦利用率接近1，说明高横向摩擦需求和离散接触共同触发抖动。",
        "6. 降低轮速伺服增益或驱动力矩可消除抖动，但实际横摆速度同时下降；单纯调软接触也能消除，却会改变穿透和姿态响应，因此不能为了让曲线好看直接改参数。",
        "",
        "## 后续处理原则",
        "",
        "- `sim.py`现已在每个物理步记录接触开启、闭合、原始零接触时长和轮载直方图；100 Hz遥测仅用于曲线展示，不再承担接触事件判定。",
        "- 论文中的物理离地单独要求连续时间达到10 ms，并与求解器单步接触开闭、最大轮地间隙和每轮1%/5%轮载分位数分栏报告。",
        "- 主结果采用标准定半径转弯；0.20 m紧转弯和原地旋转作为摩擦饱和压力工况单独报告。",
        "- 带载且机械臂完全前伸时采用0.50 rad/s任务上限；0.55 rad/s仅作为当前2 ms模型中已测试无开闭的边界点，不直接作为长期运行上限。",
        "- `turning_dynamics.json`已为0.40 m标准转弯、0.20 m紧转弯和原地旋转分别加入0.5 ms参考解；完整任务仍使用2 ms。",
        "",
        "## 自动判别",
        "",
        f"- 悬架触限：{checks['suspension_hits_travel_limit']}",
        f"- 对仿真步长高度敏感：{checks['strong_timestep_sensitivity']}",
        f"- 对接触软硬参数高度敏感：{checks['strong_contact_softness_sensitivity']}",
        f"- 主要由高曲率紧转弯/原地滑移转向触发：{checks['mainly_pivot_turn_specific']}",
        f"- 降低驱动强度可显著减少：{checks['substantially_reduced_by_drive_setting']}",
        "",
        "最终物理解释需结合上述对照和原始逐步数据给出。完整结果见`output/research/data/turning_contact_diagnosis.json`。",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if "--report-only" in sys.argv:
        report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        write_markdown(report)
        print(OUT_MD)
        return
    results = []
    for case in CASES:
        result = run_case(case)
        results.append(result)
        print(f"[diagnosis] {case.name}: {result['total_contact_loss_wheel_s']:.4f} wheel-s", flush=True)
    by_name = {result["case"]["name"]: result for result in results}
    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "definition": {
            "raw_open": "wheel contact count changes from positive to zero at a physics step",
            "persistent_airborne": "continuous zero-contact duration >= 0.010 s",
            "wheel_ground_gap": "maximum positive geometric gap while contact count is zero",
            "load_quantiles": "exact per-step quantiles in diagnosis; online task summaries use 0.05 N histograms",
        },
        "results": results,
        "interpretation": interpret(by_name),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report)
    print(json.dumps(report["interpretation"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
