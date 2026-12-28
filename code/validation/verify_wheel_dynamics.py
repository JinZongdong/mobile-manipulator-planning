"""验证四轮滑移转向底盘的拓扑、轮地耦合与接触稳定性。

本脚本只把可由模型直接证明的结论判为通过：
1. 每个驱动轮经独立竖向顺应和滚动铰链连接到底盘；
2. 底盘保留 freejoint，默认驻车制动不把车体锚定到世界坐标；
3. 无地面接触时，轮轴内力不能平移整机重心；
4. 有接触时，同向轮速驱动车体前进，左右反向轮速产生滑移转向；
5. 转弯轮心速度使用 MuJoCo 刚体速度计算，区分滚动滑移、必要的横向
   擦滑和“轮心偏离刚体运动”的数值残差。
"""

from __future__ import annotations

import json
import math
import pathlib

import mujoco
import numpy as np

from config import WHEEL_RADIUS, WHEEL_X, WHEEL_Y
from sim import SimEnv


WHEELS = ("fl", "fr", "rl", "rr")
LEFT = ("fl", "rl")
RIGHT = ("fr", "rr")


def _body_velocity_world(env: SimEnv, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 body 原点的世界系角速度和线速度。

    直接调用 mj_objectVelocity，避免把 freejoint 的 qvel 分量误当作任意
    指定点的速度，也避免轮体自身旋转后的局部坐标轴污染前进方向。
    """
    velocity = np.zeros(6, dtype=float)
    mujoco.mj_objectVelocity(
        env.model, env.data, mujoco.mjtObj.mjOBJ_BODY,
        int(body_id), velocity, 0,
    )
    return velocity[:3].copy(), velocity[3:].copy()


def _wheel_floor_contacts(env: SimEnv) -> dict[str, int]:
    floor = env.model.geom("floor").id
    wheel_geoms = {env.model.geom(f"wheel_{wheel}_g").id: wheel for wheel in WHEELS}
    hits = {wheel: 0 for wheel in WHEELS}
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        if contact.geom1 == floor and contact.geom2 in wheel_geoms:
            hits[wheel_geoms[contact.geom2]] += 1
        elif contact.geom2 == floor and contact.geom1 in wheel_geoms:
            hits[wheel_geoms[contact.geom1]] += 1
    return hits


def _wheel_loads(env: SimEnv) -> dict[str, float]:
    floor = env.model.geom("floor").id
    wheel_geoms = {env.model.geom(f"wheel_{wheel}_g").id: wheel for wheel in WHEELS}
    loads = {wheel: 0.0 for wheel in WHEELS}
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        if floor not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        if other not in wheel_geoms:
            continue
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(env.model, env.data, index, force)
        loads[wheel_geoms[other]] += max(0.0, float(force[0]))
    return loads


def _chassis_pose(env: SimEnv) -> tuple[np.ndarray, float]:
    position, yaw = env.chassis_pose()
    return np.asarray(position, dtype=float), float(yaw)


def _angle_delta(final: float, initial: float) -> float:
    return float((final - initial + math.pi) % (2.0 * math.pi) - math.pi)


def _robot_com(env: SimEnv) -> np.ndarray:
    return np.asarray(env.system_mass_com()[1], dtype=float)


def inspect_structure(env: SimEnv) -> dict:
    """审计 body/joint/geom/actuator 拓扑，不依赖渲染外观。"""
    model = env.model
    chassis = model.body("chassis").id
    chassis_joint = int(np.atleast_1d(model.body("chassis").jntadr)[0])
    structure = {}
    for wheel in WHEELS:
        wheel_body = model.body(f"wheel_{wheel}").id
        suspension = model.body(f"susp_{wheel}").id
        wheel_joint = model.joint(wheel).id
        suspension_joint = model.joint(f"{wheel}_sus").id
        collision = model.geom(f"wheel_{wheel}_g").id
        visual = model.geom(f"wheel_{wheel}_vis").id
        axle = model.geom(f"axle_{wheel}_g").id
        carrier = model.geom(f"carrier_{wheel}_g").id
        guide = model.geom(f"guide_{wheel}_g").id
        actuator = model.actuator(f"a_{wheel}").id
        structure[wheel] = {
            "wheel_parent": model.body(int(model.body_parentid[wheel_body])).name,
            "suspension_parent": model.body(int(model.body_parentid[suspension])).name,
            "wheel_joint": model.joint(wheel_joint).name,
            "wheel_joint_type": int(model.jnt_type[wheel_joint]),
            "wheel_joint_axis": [float(v) for v in model.jnt_axis[wheel_joint]],
            "suspension_joint": model.joint(suspension_joint).name,
            "suspension_joint_type": int(model.jnt_type[suspension_joint]),
            "suspension_axis": [float(v) for v in model.jnt_axis[suspension_joint]],
            "wheel_center_chassis_m": [float(v) for v in model.body_pos[suspension]],
            "collision_geom_type": int(model.geom_type[collision]),
            "visual_geom_type": int(model.geom_type[visual]),
            "collision_radius_m": float(model.geom_size[collision, 0]),
            "visual_has_contact": bool(
                model.geom_contype[visual] or model.geom_conaffinity[visual]),
            "axle_body": model.body(int(model.geom_bodyid[axle])).name,
            "carrier_body": model.body(int(model.geom_bodyid[carrier])).name,
            "guide_body": model.body(int(model.geom_bodyid[guide])).name,
            "actuator_joint": model.joint(int(model.actuator_trnid[actuator, 0])).name,
            "motor_force_limited": bool(model.actuator_forcelimited[actuator]),
            "motor_torque_range_nm": [
                float(v) for v in model.actuator_forcerange[actuator]],
            "axle_frictionloss_nm": float(
                model.dof_frictionloss[model.jnt_dofadr[wheel_joint]]),
            "suspension_stiffness_n_per_m": float(
                model.jnt_stiffness[suspension_joint]),
            "suspension_damping_ns_per_m": float(
                model.dof_damping[model.jnt_dofadr[suspension_joint]]),
            "suspension_travel_m": [
                float(v) for v in model.jnt_range[suspension_joint]],
        }

    robot_body_ids = set(int(value) for value in env.robot_body_ids)
    active_world_constraints = []
    for equality_id in range(model.neq):
        if not bool(model.eq_active0[equality_id]):
            continue
        equality_type = int(model.eq_type[equality_id])
        if equality_type not in (
                int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
            continue
        body1 = int(model.eq_obj1id[equality_id])
        body2 = int(model.eq_obj2id[equality_id])
        if (body1 in robot_body_ids or body2 in robot_body_ids) and (
                body1 == 0 or body2 == 0):
            active_world_constraints.append(model.equality(equality_id).name)

    return {
        "chassis_joint_type": int(model.jnt_type[chassis_joint]),
        "chassis_parent": model.body(int(model.body_parentid[chassis])).name,
        "default_operation_hold": env.operation_hold,
        "active_robot_to_world_constraints": active_world_constraints,
        "wheels": structure,
    }


def resting_loads() -> dict:
    env = SimEnv(render=False)
    env.step(1200)
    model, data = env.model, env.data
    loads = _wheel_loads(env)
    chassis = env.chassis_body
    robot_mass = float(model.body_subtreemass[chassis])
    rotation = data.xmat[chassis].reshape(3, 3)
    com_chassis = rotation.T @ (data.subtree_com[chassis] - data.xpos[chassis])
    gravity = float(np.linalg.norm(model.opt.gravity))
    spring_support = {}
    unsprung_weight = {}
    for wheel in WHEELS:
        joint = model.joint(f"{wheel}_sus").id
        qpos = float(data.qpos[model.jnt_qposadr[joint]])
        spring_support[wheel] = float(model.jnt_stiffness[joint] * qpos)
        unsprung_weight[wheel] = float(
            model.body_subtreemass[model.body(f"susp_{wheel}").id] * gravity)
    load_sum = float(sum(loads.values()))
    return {
        "robot_mass_kg": robot_mass,
        "center_of_mass_chassis_frame_m": [float(v) for v in com_chassis],
        "wheel_normal_load_n": loads,
        "suspension_spring_support_n": spring_support,
        "unsprung_weight_n": unsprung_weight,
        "static_support_margin_m": float(min(
            WHEEL_X - abs(com_chassis[0]), WHEEL_Y - abs(com_chassis[1]))),
        "load_sum_n": load_sum,
        "weight_n": robot_mass * gravity,
        "front_load_fraction": (
            (loads["fl"] + loads["fr"]) / load_sum if load_sum > 0 else None),
    }


def resting_stability() -> dict:
    """静置后连续记录 2 s，检查抖动、漂移和掉轮。"""
    env = SimEnv(render=False)
    env.step(1200)
    positions = []
    roll_pitch = []
    suspension = {wheel: [] for wheel in WHEELS}
    minimum_contacts = {wheel: 100 for wheel in WHEELS}
    zero_contact_samples = {wheel: 0 for wheel in WHEELS}
    for _ in range(1000):
        env.step()
        position, _ = _chassis_pose(env)
        positions.append(position)
        roll, pitch, _ = env.chassis_rpy()
        roll_pitch.append((math.degrees(roll), math.degrees(pitch)))
        contacts = _wheel_floor_contacts(env)
        for wheel in WHEELS:
            joint = env.model.joint(f"{wheel}_sus").id
            suspension[wheel].append(
                float(env.data.qpos[env.model.jnt_qposadr[joint]]))
            minimum_contacts[wheel] = min(minimum_contacts[wheel], contacts[wheel])
            zero_contact_samples[wheel] += int(contacts[wheel] == 0)
    xyz = np.asarray(positions)
    rp = np.asarray(roll_pitch)
    return {
        "chassis_z_peak_to_peak_mm": float(np.ptp(xyz[:, 2]) * 1000.0),
        "chassis_xy_drift_mm": float(
            np.linalg.norm(xyz[-1, :2] - xyz[0, :2]) * 1000.0),
        "roll_peak_to_peak_deg": float(np.ptp(rp[:, 0])),
        "pitch_peak_to_peak_deg": float(np.ptp(rp[:, 1])),
        "suspension_peak_to_peak_mm": {
            wheel: float(np.ptp(values) * 1000.0)
            for wheel, values in suspension.items()},
        "minimum_wheel_floor_contacts": minimum_contacts,
        "zero_contact_samples": zero_contact_samples,
    }


def _kinematic_state(env: SimEnv) -> dict:
    return {
        "chassis_position": np.asarray(
            env.data.xpos[env.chassis_body], dtype=float).copy(),
        "chassis_rotation": np.asarray(
            env.data.xmat[env.chassis_body], dtype=float).reshape(3, 3).copy(),
        "wheel_position": {
            wheel: np.asarray(
                env.data.xpos[env.model.body(f"wheel_{wheel}").id],
                dtype=float).copy()
            for wheel in WHEELS},
    }


def wheel_kinematics_sample(
        env: SimEnv, previous: dict, sample_dt: float) -> tuple[dict, dict]:
    """用 body 原点有限差分计算轮心速度和接触点滑移速度。

    MuJoCo 的空间速度以刚体惯性参考点表达；车架惯性中心不一定与
    chassis body 原点重合。这里对 xpos 做有限差分，保证车架原点和
    轮心使用同一参考点，再用瞬时角速度构造 v + omega×r。
    """
    model, data = env.model, env.data
    current = _kinematic_state(env)
    chassis_rotation = np.asarray(
        data.xmat[env.chassis_body], dtype=float).reshape(3, 3)
    chassis_linear_world = (
        current["chassis_position"] - previous["chassis_position"]) / sample_dt
    chassis_linear = chassis_rotation.T @ chassis_linear_world
    chassis_position = current["chassis_position"]
    result = {}
    for wheel in WHEELS:
        body = model.body(f"wheel_{wheel}").id
        wheel_linear_world = (
            current["wheel_position"][wheel] -
            previous["wheel_position"][wheel]) / sample_dt
        wheel_linear = chassis_rotation.T @ wheel_linear_world
        relative_position = chassis_rotation.T @ (
            np.asarray(data.xpos[body], dtype=float) - chassis_position)
        previous_relative_position = previous["chassis_rotation"].T @ (
            previous["wheel_position"][wheel] -
            previous["chassis_position"])
        # 在底盘随动系直接求轮心相对安装点速度。理想铰链允许滚转，
        # 等效悬架只允许 z 位移，因此 x/y 分量应接近零。
        mount_relative_velocity = (
            relative_position - previous_relative_position) / sample_dt
        rigid_prediction = wheel_linear - mount_relative_velocity
        spin = float(data.qvel[env.wheel_qvel[wheel]])
        result[wheel] = {
            "wheel_center_velocity_body_mps": [float(v) for v in wheel_linear],
            "rigid_body_prediction_mps": [float(v) for v in rigid_prediction],
            "rigid_body_residual_mps": [
                float(v) for v in mount_relative_velocity],
            # 正轮速在本模型中对应 +x 方向滚动。
            "longitudinal_contact_slip_mps": float(
                wheel_linear[0] - WHEEL_RADIUS * spin),
            # 轮自转不产生 y 方向速度，故轮心 y 速度就是横向擦滑速度。
            "lateral_contact_slip_mps": float(wheel_linear[1]),
            "wheel_speed_rps": spin,
        }
    return result, current


def run_drive(v_linear: float, v_angular: float, duration_s: float = 2.0) -> dict:
    env = SimEnv(render=False)
    env.step(1200)
    env._reset_dynamics_summary()
    start_position, start_yaw = _chassis_pose(env)
    start_angles = {
        wheel: float(env.data.qpos[env.wheel_qpos[wheel]]) for wheel in WHEELS}
    minimum_contacts = {wheel: 100 for wheel in WHEELS}
    dropout_samples = {wheel: 0 for wheel in WHEELS}
    z_values, tilts = [], []
    kinematics = []
    sample_stride = 10
    sample_dt = sample_stride * float(env.model.opt.timestep)
    samples = max(1, int(duration_s / (sample_stride * env.model.opt.timestep)))
    previous_state = _kinematic_state(env)
    for _ in range(samples):
        env.set_wheel_vel(v_linear, v_angular)
        env.step(sample_stride)
        position, _ = _chassis_pose(env)
        z_values.append(float(position[2]))
        roll, pitch, _ = env.chassis_rpy()
        tilts.append(max(abs(math.degrees(roll)), abs(math.degrees(pitch))))
        contacts = _wheel_floor_contacts(env)
        for wheel in WHEELS:
            minimum_contacts[wheel] = min(minimum_contacts[wheel], contacts[wheel])
            dropout_samples[wheel] += int(contacts[wheel] == 0)
        sample, previous_state = wheel_kinematics_sample(
            env, previous_state, sample_dt)
        kinematics.append(sample)
    env.stop_wheels()
    final_position, final_yaw = _chassis_pose(env)
    angle_change = {
        wheel: float(env.data.qpos[env.wheel_qpos[wheel]] - start_angles[wheel])
        for wheel in WHEELS}

    # 速度滤波起步阶段不参与稳态统计。
    steady = kinematics[max(1, len(kinematics) // 4):]
    mean_center = {}
    mean_longitudinal_slip = {}
    mean_lateral_slip = {}
    max_rigid_residual = {}
    for wheel in WHEELS:
        mean_center[wheel] = [
            float(np.mean([sample[wheel]["wheel_center_velocity_body_mps"][axis]
                           for sample in steady]))
            for axis in range(3)]
        mean_longitudinal_slip[wheel] = float(np.mean([
            abs(sample[wheel]["longitudinal_contact_slip_mps"])
            for sample in steady]))
        mean_lateral_slip[wheel] = float(np.mean([
            abs(sample[wheel]["lateral_contact_slip_mps"])
            for sample in steady]))
        max_rigid_residual[wheel] = float(max(
            np.linalg.norm(sample[wheel]["rigid_body_residual_mps"][:2])
            for sample in steady))
    return {
        "command": {"linear_mps": v_linear, "angular_rps": v_angular},
        "body_displacement_xyz_m": [
            float(v) for v in final_position - start_position],
        "body_yaw_change_deg": math.degrees(_angle_delta(final_yaw, start_yaw)),
        "wheel_angle_change_rad": angle_change,
        "mean_wheel_center_velocity_body_mps": mean_center,
        "mean_abs_longitudinal_contact_slip_mps": mean_longitudinal_slip,
        "mean_abs_lateral_contact_slip_mps": mean_lateral_slip,
        "max_wheel_center_rigid_body_residual_mps": max_rigid_residual,
        "minimum_wheel_floor_contacts": minimum_contacts,
        "wheel_contact_dropout_samples": dropout_samples,
        "dropout_fraction": {
            wheel: dropout_samples[wheel] / samples for wheel in WHEELS},
        "chassis_z_peak_to_peak_mm": float(np.ptp(z_values) * 1000.0),
        "chassis_tilt_peak_to_peak_deg": float(np.ptp(tilts)),
        "dynamics_100hz": env.dynamics_summary(),
    }


def free_space_internal_force_test() -> dict:
    """关闭接触和重力，验证四轮内力不能凭空平移整机重心。"""
    env = SimEnv(render=False)
    env.step(800)
    model, data = env.model, env.data
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    model.opt.gravity[:] = 0.0
    # 只清零轮电机，保留机械臂当前的位置伺服目标。若把全部 ctrl 清零，
    # 机械臂会从驻车姿态回摆到各关节零位，使本实验不再是“仅轮子内力”测试。
    data.ctrl[env.ctrl_wheels] = 0.0
    data.qvel[:] = 0.0
    for wheel in WHEELS:
        data.qpos[env.suspension_qpos[wheel]] = 0.0
    mujoco.mj_forward(model, data)
    com_before = _robot_com(env)
    chassis_before, _ = _chassis_pose(env)
    for _ in range(600):
        env.set_wheel_vel(0.12, 0.0)
        env.step()
    com_after = _robot_com(env)
    chassis_after, _ = _chassis_pose(env)
    com_delta = com_after - com_before
    return {
        "robot_com_displacement_xyz_m": [float(value) for value in com_delta],
        "robot_com_displacement_m": float(np.linalg.norm(com_delta)),
        "robot_com_xy_displacement_m": float(
            np.linalg.norm(com_delta[:2])),
        "chassis_origin_displacement_m": float(
            np.linalg.norm(chassis_after - chassis_before)),
        "wheel_speed_rps": {
            wheel: float(data.qvel[env.wheel_qvel[wheel]]) for wheel in WHEELS},
        "wheel_floor_contacts": _wheel_floor_contacts(env),
    }


def individual_motor_reaction_tests() -> dict:
    """逐轮在自由空间加速，检查电机反扭矩是否传回底盘。"""
    results = {}
    for commanded_wheel in WHEELS:
        env = SimEnv(render=False)
        env.step(500)
        model, data = env.model, env.data
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        model.opt.gravity[:] = 0.0
        # 保持机械臂位置伺服目标不变，只对轮电机施加单轮激励。
        data.ctrl[env.ctrl_wheels] = 0.0
        data.qvel[:] = 0.0
        for wheel in WHEELS:
            data.qpos[env.suspension_qpos[wheel]] = 0.0
        mujoco.mj_forward(model, data)
        before_com = _robot_com(env)
        actuator = model.actuator(f"a_{commanded_wheel}").id
        data.ctrl[actuator] = 8.0
        for _ in range(300):
            mujoco.mj_step(model, data)
        chassis_omega_world, _ = _body_velocity_world(env, env.chassis_body)
        rotation = np.asarray(
            data.xmat[env.chassis_body], dtype=float).reshape(3, 3)
        chassis_omega = rotation.T @ chassis_omega_world
        wheel_speed = float(data.qvel[env.wheel_qvel[commanded_wheel]])
        results[commanded_wheel] = {
            "wheel_speed_rps": wheel_speed,
            "chassis_reaction_angular_velocity_body_rps": [
                float(v) for v in chassis_omega],
            "opposite_reaction_about_axle": bool(
                wheel_speed * chassis_omega[1] < 0.0),
            "robot_com_displacement_m": float(
                np.linalg.norm(_robot_com(env) - before_com)),
            "robot_com_xy_displacement_m": float(
                np.linalg.norm((_robot_com(env) - before_com)[:2])),
        }
    return results


def suspension_axis_independence() -> dict:
    """轮子转过 90° 后，悬架行程仍必须沿底盘 z 轴。"""
    env = SimEnv(render=False)
    model, data = env.model, env.data
    results = {}
    for wheel in WHEELS:
        spin = int(model.jnt_qposadr[model.joint(wheel).id])
        suspension_qpos = int(model.jnt_qposadr[model.joint(f"{wheel}_sus").id])
        body = model.body(f"wheel_{wheel}").id
        wheel_results = {}
        for angle in (0.0, math.pi / 2.0):
            data.qpos[spin] = angle
            data.qpos[suspension_qpos] = 0.0
            mujoco.mj_forward(model, data)
            position0 = data.xpos[body].copy()
            data.qpos[suspension_qpos] = 0.01
            mujoco.mj_forward(model, data)
            wheel_results[str(round(math.degrees(angle)))] = [
                float(v) for v in data.xpos[body] - position0]
        results[wheel] = wheel_results
    return results


def parking_brake_is_not_world_lock() -> dict:
    env = SimEnv(render=False, operation_hold="brake")
    env.step(500)
    env.hold_chassis()
    try:
        return {
            "operation_hold": env.operation_hold,
            "coordinate_lock_active": bool(env._hold_lock),
            "wheel_brake_active": bool(env._parking_brake),
            "chassis_joint_type": int(
                env.model.jnt_type[int(np.atleast_1d(
                    env.model.body("chassis").jntadr)[0])]),
        }
    finally:
        env.release_chassis()


def main() -> None:
    env = SimEnv(render=False)
    structure = inspect_structure(env)
    resting = resting_loads()
    stability = resting_stability()
    forward = run_drive(0.12, 0.0)
    turn = run_drive(0.0, 0.8)
    free_space = free_space_internal_force_test()
    motor_reaction = individual_motor_reaction_tests()
    suspension_motion = suspension_axis_independence()
    parking = parking_brake_is_not_world_lock()

    wheel_structure = structure["wheels"]
    forward_arc = float(np.mean([
        forward["wheel_angle_change_rad"][wheel] for wheel in WHEELS
    ]) * WHEEL_RADIUS)
    forward_distance = float(forward["body_displacement_xyz_m"][0])
    turn_center_drift = float(np.linalg.norm(
        turn["body_displacement_xyz_m"][:2]))
    checks = {
        "chassis_is_free_and_not_world_anchored": (
            structure["chassis_parent"] == "world" and
            structure["chassis_joint_type"] == int(mujoco.mjtJoint.mjJNT_FREE) and
            not structure["active_robot_to_world_constraints"]),
        "default_parking_uses_wheel_brake_not_coordinate_lock": (
            parking["operation_hold"] == "brake" and
            parking["wheel_brake_active"] and
            not parking["coordinate_lock_active"]),
        "all_wheels_connected_via_independent_suspension_and_hinge": all(
            wheel_structure[wheel]["wheel_parent"] == f"susp_{wheel}" and
            wheel_structure[wheel]["suspension_parent"] == "chassis" and
            wheel_structure[wheel]["wheel_joint"] == wheel and
            wheel_structure[wheel]["wheel_joint_type"] ==
            int(mujoco.mjtJoint.mjJNT_HINGE) and
            np.allclose(wheel_structure[wheel]["wheel_joint_axis"], [0, 1, 0]) and
            wheel_structure[wheel]["suspension_joint"] == f"{wheel}_sus" and
            wheel_structure[wheel]["suspension_joint_type"] ==
            int(mujoco.mjtJoint.mjJNT_SLIDE) and
            np.allclose(wheel_structure[wheel]["suspension_axis"], [0, 0, 1]) and
            wheel_structure[wheel]["axle_body"] == f"susp_{wheel}" and
            wheel_structure[wheel]["carrier_body"] == f"susp_{wheel}" and
            wheel_structure[wheel]["guide_body"] == "chassis"
            for wheel in WHEELS),
        "wheel_collision_and_visual_geometries_are_separated": all(
            wheel_structure[wheel]["collision_geom_type"] ==
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID) and
            wheel_structure[wheel]["visual_geom_type"] ==
            int(mujoco.mjtGeom.mjGEOM_CYLINDER) and
            not wheel_structure[wheel]["visual_has_contact"]
            for wheel in WHEELS),
        "wheel_dimensions_match_config": all(
            abs(wheel_structure[wheel]["collision_radius_m"] - WHEEL_RADIUS) < 1e-9 and
            abs(abs(wheel_structure[wheel]["wheel_center_chassis_m"][0]) - WHEEL_X) < 1e-9 and
            abs(abs(wheel_structure[wheel]["wheel_center_chassis_m"][1]) - WHEEL_Y) < 1e-9
            for wheel in WHEELS),
        "each_motor_drives_its_own_wheel_with_finite_torque": all(
            wheel_structure[wheel]["actuator_joint"] == wheel and
            wheel_structure[wheel]["motor_force_limited"] and
            wheel_structure[wheel]["motor_torque_range_nm"][0] < 0 <
            wheel_structure[wheel]["motor_torque_range_nm"][1]
            for wheel in WHEELS),
        "suspension_is_compliant_and_damped": all(
            wheel_structure[wheel]["suspension_stiffness_n_per_m"] > 0 and
            wheel_structure[wheel]["suspension_damping_ns_per_m"] > 0 and
            wheel_structure[wheel]["suspension_travel_m"][0] < 0 <
            wheel_structure[wheel]["suspension_travel_m"][1]
            for wheel in WHEELS),
        "suspension_axis_does_not_rotate_with_wheel": all(
            abs(delta[0]) < 1e-7 and abs(delta[1]) < 1e-7 and
            abs(delta[2] - 0.01) < 1e-7
            for wheel_results in suspension_motion.values()
            for delta in wheel_results.values()),
        "all_wheels_carry_static_load": all(
            resting["wheel_normal_load_n"][wheel] > 1.0 for wheel in WHEELS),
        "wheel_ground_reaction_matches_robot_weight": abs(
            resting["load_sum_n"] - resting["weight_n"]) <
            0.06 * resting["weight_n"],
        "center_of_mass_inside_support_polygon": (
            resting["static_support_margin_m"] > 0.03),
        "resting_contact_is_stable": (
            stability["chassis_z_peak_to_peak_mm"] < 2.0 and
            stability["chassis_xy_drift_mm"] < 1.0 and
            all(value == 0 for value in stability["zero_contact_samples"].values())),
        "wheel_contact_propels_chassis": (
            forward_distance > 0.08 and
            abs(forward_arc - forward_distance) < 0.10),
        "wheel_internal_force_cannot_translate_robot_com": (
            free_space["robot_com_xy_displacement_m"] < 5e-5 and
            all(value == 0 for value in free_space["wheel_floor_contacts"].values())),
        "each_motor_reaction_is_transmitted_to_chassis": all(
            result["wheel_speed_rps"] > 1.0 and
            result["opposite_reaction_about_axle"] and
            result["robot_com_xy_displacement_m"] < 5e-5
            for result in motor_reaction.values()),
        "differential_wheel_motion_turns_chassis": (
            turn["body_yaw_change_deg"] > 15.0 and
            all(turn["wheel_angle_change_rad"][wheel] < 0 for wheel in LEFT) and
            all(turn["wheel_angle_change_rad"][wheel] > 0 for wheel in RIGHT) and
            all(turn["mean_wheel_center_velocity_body_mps"][wheel][0] < 0
                for wheel in LEFT) and
            all(turn["mean_wheel_center_velocity_body_mps"][wheel][0] > 0
                for wheel in RIGHT)),
        "wheel_center_velocity_matches_rigid_body_kinematics": all(
            residual < 0.015
            for residual in turn["max_wheel_center_rigid_body_residual_mps"].values()),
        "turn_contact_remains_stable": (
            max(turn["dropout_fraction"].values()) <= 0.05 and
            turn["chassis_z_peak_to_peak_mm"] < 6.0 and
            turn["chassis_tilt_peak_to_peak_deg"] < 2.0),
    }

    report = {
        "mujoco_version": mujoco.__version__,
        "method_notes": {
            "turning_velocity": (
                "轮心线速度由轮心 body 原点的世界坐标有限差分求得，再变换到"
                "底盘系；不再把底盘中心速度直接当作四个轮心速度。"),
            "lateral_slip": (
                "滑移转向时轮心横向速度是真实擦滑，不能减掉 omega×r 后再称为"
                "轮地侧滑；另列 rigid_body_residual 检查轮心相对车架安装点是否"
                "出现了悬架自由度之外的水平运动。"),
            "free_space_test": (
                "关闭接触与重力、保持机械臂位置伺服目标不变后测试整机重心；"
                "底盘原点可因内部反扭矩移动，但整机水平重心不能被轮轴内力"
                "平移。通过判据只使用 xy 位移，三维位移作为数值诊断量报告。"),
        },
        "structure": structure,
        "resting_loads": resting,
        "resting_stability": stability,
        "suspension_axis_motion_m": suspension_motion,
        "forward_with_contact": forward,
        "turn_with_contact": turn,
        "forward_wheel_arc_mean_m": forward_arc,
        "turn_center_drift_m": turn_center_drift,
        "free_space_internal_force_test": free_space,
        "individual_motor_reaction_tests": motor_reaction,
        "parking_brake": parking,
        "checks": checks,
    }
    output = pathlib.Path("output/wheel_dynamics_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError("四轮动力学检查未通过: " + ", ".join(failed))


if __name__ == "__main__":
    main()
