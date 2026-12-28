"""仿真封装：加载移动底盘场景、步进物理、渲染相机图、查询状态。"""
import itertools
import os
import pathlib
import time
from dataclasses import replace

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from config import (AUTO_DROP_OFFSETS, BLOCK_HALF, CARRY_FRONT,
                    MAP_XYMAX, MAP_XYMIN,
                    OBS_INFLATE, PARKING_STANDOFFS, ROBOT_RADIUS,
                    CAM_AZIMUTH, CAM_DISTANCE, CAM_ELEVATION,
                    CAM_LOOKAT, OBS, PLACE_POS, PLACE_RADIUS,
                    GROUND, PERSISTENT_CONTACT_LOSS_S,
                    TASK_TURN_LIMIT_RPS, WHEEL_RADIUS, WHEEL_Y)
from mechanics import MechanicsProfile, calibrated_turn_response

XML_PATH = pathlib.Path(__file__).resolve().parent / "scene.xml"

# 录像参数：
#   - 原始采样：每 4 个物理步采集一帧（物理步 0.002s → 125fps 等效），
#     与弹窗同级别连续，保证动作平滑不跳帧；
#   - 最终输出：任务结束后按目标时长均匀抽帧 → 30fps mp4（时长=--dur）。
VIDEO_EVERY = 4
RAW_VIDEO_FPS = 125
OUT_VIDEO_FPS = 30
RAW_VIDEO_NAME = "_raw_video.avi"
WHEEL_COMMAND_TAU = 0.06  # 轮速指令一阶滤波时间常数；减轻差速起转时的轮地冲击
VIEWER_SYNC_EVERY = 5    # 500 Hz 物理步进时，以 100 Hz 同步画面，避免重复刷新
DYNAMICS_SAMPLE_EVERY = 5  # 100 Hz 力学汇总；避免每个物理步都遍历接触造成额外开销
LOAD_HIST_BIN_N = 0.05             # 在线轮载分位数直方图分辨率
LOAD_HIST_MAX_N = 200.0            # 单轮载荷统计上限（远高于当前约35 N）
WHEELS = ("fl", "fr", "rl", "rr")


class SimEnv:
    """移动机械臂仿真环境的最小封装。"""

    def __init__(self, render: bool = True, width: int = 640, height: int = 480,
                 viewer: bool = False, carry_mode: str = "assisted",
                 operation_hold: str = "brake"):
        if carry_mode not in ("assisted", "physical", "virtual", "weld"):
            raise ValueError("carry_mode 必须是 assisted、physical 或 virtual")
        if operation_hold not in ("brake", "lock"):
            raise ValueError("operation_hold 必须是 brake 或 lock")
        # weld 是旧命令行与批处理脚本的兼容别名。assisted 必须先通过
        # 无约束试抬验证，之后才启用软 weld 承担长距离运输。
        self.carry_mode = "assisted" if carry_mode == "weld" else carry_mode
        self.carry_mode_requested = carry_mode
        self.operation_hold = operation_hold
        # 注意：mjcf 的 C 层在 Windows 上无法打开含中文的路径，
        # 因此读取文本后用 from_xml_string 加载（场景无外部资源文件）。
        xml_text = XML_PATH.read_text(encoding="utf-8")
        self.model = mujoco.MjModel.from_xml_string(xml_text)
        self.data = mujoco.MjData(self.model)
        self.width, self.height = width, height
        self._resolve_ids()
        self._setup_camera()

        self.renderer = None
        if render:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)

        self._viewer = None
        self._video = None
        self._video_path = None
        self._raw_path = None
        self._video_dur = 5.0
        self._frame_counter = 0
        self._viewer_step_count = 0
        self._hold_lock = False
        self._hold_depth = 0
        self._hold_xy = None
        self._hold_yaw = 0.0
        self._parking_brake = False
        self._brake_damping_backup = None
        self._brake_friction_backup = None
        self._wheel_ctrl_time = None
        self._carry = None  # (颜色, 相对 grip_site 偏移, 初始四元数)
        self._step_count = 0
        self._telemetry = None
        self._telemetry_every = DYNAMICS_SAMPLE_EVERY
        if viewer:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            # 弹窗与 RGB 感知使用相同的观察方向，避免默认相机只看到场景一角。
            with self._viewer.lock():
                cam = self._viewer.cam
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = self.viewer_cam.lookat
                cam.distance = self.viewer_cam.distance
                cam.azimuth = self.viewer_cam.azimuth
                cam.elevation = self.viewer_cam.elevation

        self.reset()
        if self.renderer is not None:
            _, _, fovy = self.cam_pose()
            self.f_px = (self.height / 2.0) / np.tan(np.radians(fovy / 2.0))
            self.cx, self.cy = self.width / 2.0, self.height / 2.0

    # ---------- 初始化 ----------
    def _resolve_ids(self):
        m = self.model
        # 底盘 freejoint（chassis body 的第一个关节；jntadr 可能返回标量）
        self.chassis_body = m.body("chassis").id
        chassis_joint = int(np.atleast_1d(m.body("chassis").jntadr)[0])
        _qa = int(m.jnt_qposadr[chassis_joint])
        self.chassis_qpos = slice(_qa, _qa + 7)   # pos(3)+quat(4)
        _da = int(m.jnt_dofadr[chassis_joint])
        self.chassis_qvel = slice(_da, _da + 6)   # lin(3)+ang(3)
        wheel_joints = {w: m.joint(w).id for w in WHEELS}
        self.wheel_qpos = {w: m.jnt_qposadr[j] for w, j in wheel_joints.items()}
        self.wheel_qvel = {w: m.jnt_dofadr[j] for w, j in wheel_joints.items()}
        self.suspension_qpos = {
            w: m.jnt_qposadr[m.joint(f"{w}_sus").id] for w in WHEELS}
        wheel_all_joints = []
        for w in WHEELS:
            wheel_all_joints.extend((m.joint(f"{w}_sus").id, m.joint(w).id))
        self.wheel_all_qpos = np.asarray(
            [m.jnt_qposadr[j] for j in wheel_all_joints], dtype=int)
        self.wheel_all_qvel = np.asarray(
            [m.jnt_dofadr[j] for j in wheel_all_joints], dtype=int)
        self.holding = False  # 是否夹持着方块（导航途中用于重新夹紧）
        # 机械臂
        self.arm_joint_ids = [m.joint(f"j{i}").id for i in range(4)]
        self.arm_qpos_idx = [m.jnt_qposadr[j] for j in self.arm_joint_ids]
        self.gripper_ids = [m.joint("gripper_l").id, m.joint("gripper_r").id]
        self.gripper_qpos_idx = [m.jnt_qposadr[j] for j in self.gripper_ids]
        self.ctrl_arm = [m.actuator(f"a_j{i}").id for i in range(4)]
        self.ctrl_grip = m.actuator("a_grip").id
        self.ctrl_wheels = [m.actuator(f"a_{w}").id for w in WHEELS]
        self.wrist_id = m.body("wrist").id
        self.grip_site_id = m.site("grip_site").id
        self.touch_sensor_ids = {
            side: m.sensor(f"touch_{side}").id for side in ("left", "right")
        }
        self.block_ids = {c: m.body(f"block_{c}").id for c in ("red", "blue", "yellow")}
        self.block_qpos = {}
        self.block_qvel = {}
        for c in ("red", "blue", "yellow"):
            j = int(np.atleast_1d(m.body(f"block_{c}").jntadr)[0])
            qa = int(m.jnt_qposadr[j])
            self.block_qpos[c] = slice(qa, qa + 7)
            da = int(m.jnt_dofadr[j])
            self.block_qvel[c] = slice(da, da + 6)
        self.place_geom_id = m.geom("place_area").id
        self.cam_id = m.camera("cam_top").id
        self.floor_geom_id = m.geom("floor").id
        self.wheel_geom_ids = {m.geom(f"wheel_{w}_g").id: w for w in WHEELS}
        self.wheel_geom_by_name = {
            w: m.geom(f"wheel_{w}_g").id for w in WHEELS}
        self.wheel_floor_pair_ids = np.asarray(
            [m.pair(f"floor_{w}").id for w in WHEELS], dtype=int)
        self.carry_eq = {c: m.equality(f"carry_{c}").id for c in ("red", "blue", "yellow")}
        robot_bodies = []
        for body_id in range(1, m.nbody):
            ancestor = body_id
            while ancestor > 0 and ancestor != self.chassis_body:
                ancestor = int(m.body_parentid[ancestor])
            if ancestor == self.chassis_body:
                robot_bodies.append(body_id)
        self.robot_body_ids = np.asarray(robot_bodies, dtype=int)

    def _setup_camera(self):
        """用 FREE 相机（lookat + 球坐标）精确控制视角（垂直俯视）。

        渲染时从 renderer.scene 回读实际相机位姿用于投影，
        保证"渲染与投影使用同一相机"。
        """
        self.viewer_cam = mujoco.MjvCamera()
        self.viewer_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.viewer_cam.lookat = np.asarray(CAM_LOOKAT, dtype=float)
        self.viewer_cam.distance = CAM_DISTANCE
        self.viewer_cam.azimuth = CAM_AZIMUTH
        self.viewer_cam.elevation = CAM_ELEVATION

    def reset(self):
        if self._brake_damping_backup is not None:
            idx, values = self._brake_damping_backup
            self.model.dof_damping[idx] = values
        if self._brake_friction_backup is not None:
            idx, values = self._brake_friction_backup
            self.model.pair_friction[idx] = values
        self._hold_lock = False
        self._hold_depth = 0
        self._hold_xy = None
        self._parking_brake = False
        self._brake_damping_backup = None
        self._brake_friction_backup = None
        self._wheel_ctrl_time = None
        self._viewer_step_count = 0
        self._carry = None
        self._step_count = 0
        self._telemetry = None
        self._reset_dynamics_summary()
        self.chassis_distance_m = 0.0
        self.chassis_abs_turn_rad = 0.0
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        # 驻车（tuck）姿态：臂朝车前方收缩到 0.3m、夹爪 z≈0.21（高于地面障碍），
        # 车行驶时不形成大范围扫掠，也不挡住近前方目标
        tuck = np.array([0.0, np.radians(-80.5), np.radians(126.9), np.radians(-46.4)])
        self.data.qpos[self.arm_qpos_idx] = tuck
        # 同步设置 position 伺服的 ctrl 目标，避免后续步进时臂被拉走
        self.data.ctrl[self.ctrl_arm] = tuck
        self.data.ctrl[self.ctrl_grip] = 0.0
        # 物理轮速执行器：复位时清零（不驱动）
        self.data.ctrl[self.ctrl_wheels] = 0.0
        self.holding = False
        mujoco.mj_forward(self.model, self.data)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    # ---------- 步进 ----------
    def step(self, n: int = 1):
        for _ in range(n):
            wall_start = time.perf_counter()
            if not self._hold_lock:
                before_xy = self.data.qpos[self.chassis_qpos.start:self.chassis_qpos.start + 2].copy()
                before_yaw = self.chassis_yaw()
            mujoco.mj_step(self.model, self.data)
            # 操作期间固定车体，避免臂的反作用力改变 IK 基座。
            if self._hold_lock:
                pos = self._hold_xy.copy()
                half = self._hold_yaw * 0.5
                q = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
                self.data.qpos[self.chassis_qpos] = np.concatenate([pos, q])
                self.data.qvel[self.chassis_qvel] = 0.0
                if len(self.wheel_all_qpos):
                    self.data.qpos[self.wheel_all_qpos] = self._hold_wheel_qpos
                    self.data.qvel[self.wheel_all_qvel] = 0.0
                mujoco.mj_forward(self.model, self.data)
            # 基线模式保留虚拟携带；assisted/physical 都不直接改写物块位姿。
            if self._carry is not None and self.carry_mode == "virtual":
                color, off, quat = self._carry
                t = self.tool_pos()
                self.data.qpos[self.block_qpos[color]] = np.concatenate(
                    [t + np.asarray(off, dtype=float), quat])
                self.data.qvel[self.block_qvel[color]] = 0.0
                mujoco.mj_forward(self.model, self.data)
            # 接触开闭必须按每个物理步检测。旧实现每5步采一次，会漏掉
            # 2 ms微开闭，也可能把命中的单步开闭按10 ms累计。
            self._update_contact_diagnostics()
            self._step_count += 1
            if self._step_count % DYNAMICS_SAMPLE_EVERY == 0:
                self._update_dynamics_summary()
            if (self._telemetry is not None and
                    self._step_count % self._telemetry_every == 0):
                self._telemetry.append(self.dynamics_snapshot())
            if not self._hold_lock:
                after_xy = self.data.qpos[self.chassis_qpos.start:self.chassis_qpos.start + 2]
                after_yaw = self.chassis_yaw()
                self.chassis_distance_m += float(np.linalg.norm(after_xy - before_xy))
                self.chassis_abs_turn_rad += abs(float((after_yaw - before_yaw + np.pi)
                                                       % (2.0 * np.pi) - np.pi))
            viewer_active = False
            if self._viewer is not None:
                if self._viewer.is_running():
                    self._viewer_step_count += 1
                    if self._viewer_step_count % VIEWER_SYNC_EVERY == 0:
                        self._viewer.sync()
                    viewer_active = True
                else:
                    # 用户主动关闭窗口时继续完成测试与报告，不让基准任务崩溃。
                    self._viewer = None
            if self._video is not None:
                self._frame_counter += 1
                if self._frame_counter % VIDEO_EVERY == 0:
                    rgb = self.render()
                    self._video.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            # 被动 viewer 不会替调用方限速。弹窗模式按物理 timestep 实时播放，
            # 这样人眼观看和窗口录制都不会在几百毫秒内一闪而过。
            if viewer_active:
                remaining = float(self.model.opt.timestep) - (time.perf_counter() - wall_start)
                if remaining > 0:
                    time.sleep(remaining)

    # ---------- 状态查询 ----------
    def qpos_arm(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_idx].copy()

    def tool_pos(self) -> np.ndarray:
        """夹持中心 grip_site 的世界坐标。"""
        return np.asarray(self.data.site_xpos[self.grip_site_id], dtype=float).copy()

    def block_pos(self, color: str) -> np.ndarray:
        return self.data.xpos[self.block_ids[color]].copy()

    def target_block_contacts(self, color: str) -> set[str]:
        """返回当前与目标物块接触的几何体名称集合。"""
        block_geom = self.model.geom(f"block_{color}_g").id
        touching = set()
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if block_geom not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == block_geom else contact.geom1
            name = self.model.geom(int(other)).name
            if name:
                touching.add(name)
        return touching

    def grip_touch(self) -> dict[str, float]:
        """读取左右软指垫 touch 传感器的合力标量。"""
        values = {}
        for side, sensor_id in self.touch_sensor_ids.items():
            adr = int(self.model.sensor_adr[sensor_id])
            dim = int(self.model.sensor_dim[sensor_id])
            values[side] = float(np.linalg.norm(self.data.sensordata[adr:adr + dim]))
        return values

    def block_on_floor(self, color: str) -> bool:
        """目标物块当前是否仍与地面接触。"""
        block_geom = self.model.geom(f"block_{color}_g").id
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if ({int(contact.geom1), int(contact.geom2)} ==
                    {int(block_geom), int(self.floor_geom_id)}):
                return True
        return False

    def grasp_state(self, color: str) -> dict:
        """汇总物块相对夹持中心的位姿、触觉和地面接触状态。"""
        grip_pos = self.tool_pos()
        grip_rotation = np.asarray(
            self.data.site_xmat[self.grip_site_id], dtype=float).reshape(3, 3)
        block_pos = self.block_pos(color)
        rel_pos = grip_rotation.T @ (block_pos - grip_pos)
        grip_quat = np.empty(4, dtype=float)
        mujoco.mju_mat2Quat(grip_quat, grip_rotation.reshape(-1))
        block_quat = np.asarray(self.data.xquat[self.block_ids[color]], dtype=float)
        rel_quat = self._quat_multiply(self._quat_conjugate(grip_quat), block_quat)
        rel_quat /= max(float(np.linalg.norm(rel_quat)), 1e-12)
        return {
            "grip_pos": grip_pos,
            "block_pos": block_pos,
            "relative_pos": rel_pos,
            "relative_quat": rel_quat,
            "contacts": self.target_block_contacts(color),
            "touch": self.grip_touch(),
            "floor_contact": self.block_on_floor(color),
        }

    def place_pos(self) -> np.ndarray:
        """固定目标区中心的世界坐标（用于标定/离线评测，不参与动作规划）。"""
        return self.model.geom_pos[self.place_geom_id].copy()

    # ---------- 底盘 ----------
    def chassis_pose(self):
        """返回底盘 (位置(3), yaw)。yaw 从 freejoint 四元数提取（只绕 z 转）。"""
        q = self.data.qpos[self.chassis_qpos]
        pos = np.asarray(q[:3], dtype=float).copy()
        w, x, y, z = q[3], q[4], q[5], q[6]
        yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        return pos, yaw

    def chassis_xy(self) -> np.ndarray:
        return self.chassis_pose()[0][:2]

    def chassis_yaw(self) -> float:
        return self.chassis_pose()[1]

    def chassis_yaw_rate(self) -> float:
        """车体系竖直轴角速度，用于差速转向的阻尼反馈。"""
        qvel = np.asarray(self.data.qvel[self.chassis_qvel], dtype=float)
        rotation = np.asarray(
            self.data.xmat[self.chassis_body], dtype=float).reshape(3, 3)
        return float((rotation.T @ qvel[3:6])[2])

    def set_wheel_vel(self, v_lin: float, v_ang: float):
        """物理差速驱动：给定车体线速度/角速度，换算左右轮角速度（rad/s）。
        v_ang>0 逆时针（左轮慢右轮快）；WHEEL_Y 为半轮距。
        指令按仿真时间滤波，避免控制调用频率改变电机响应。"""
        v_l = (v_lin - v_ang * WHEEL_Y) / WHEEL_RADIUS
        v_r = (v_lin + v_ang * WHEEL_Y) / WHEEL_RADIUS
        target = np.array([v_l, v_r, v_l, v_r], dtype=float)
        cur = self.data.ctrl[self.ctrl_wheels].copy()
        now = float(self.data.time)
        dt = 0.02 if self._wheel_ctrl_time is None else max(
            now - self._wheel_ctrl_time, float(self.model.opt.timestep))
        alpha = -np.expm1(-dt / WHEEL_COMMAND_TAU)
        self.data.ctrl[self.ctrl_wheels] = cur + alpha * (target - cur)
        self._wheel_ctrl_time = now

    def stop_wheels(self):
        """停轮（清零轮速执行器）。"""
        self.data.ctrl[self.ctrl_wheels] = 0.0
        self._wheel_ctrl_time = None

    @staticmethod
    def _quat_conjugate(q):
        q = np.asarray(q, dtype=float)
        return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)

    @staticmethod
    def _quat_multiply(a, b):
        aw, ax, ay, az = np.asarray(a, dtype=float)
        bw, bx, by, bz = np.asarray(b, dtype=float)
        return np.array([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ], dtype=float)

    def carry_on(self, color: str, offset=None, *, grasp_verified: bool = False):
        """记录已验证抓取；assisted 只接受显式通过试抬的调用。"""
        if self.carry_mode == "assisted" and not grasp_verified:
            raise RuntimeError(
                "assisted 运输约束只能在无约束物理试抬通过后启用；"
                "请由 Controller.pick 调用或在标定夹具脚本中显式声明")
        if offset is None:
            offset = self.block_pos(color) - self.tool_pos()
        block_quat = np.asarray(self.data.xquat[self.block_ids[color]], dtype=float).copy()
        quat = np.array([1.0, 0.0, 0.0, 0.0]) if self.carry_mode == "virtual" else block_quat
        if self.carry_mode == "assisted":
            eq_id = self.carry_eq[color]
            wrist_pos = np.asarray(self.data.xpos[self.wrist_id], dtype=float)
            wrist_rot = np.asarray(self.data.xmat[self.wrist_id], dtype=float).reshape(3, 3)
            wrist_quat = np.asarray(self.data.xquat[self.wrist_id], dtype=float)
            block_pos = self.block_pos(color)
            rel_pos = wrist_rot.T @ (block_pos - wrist_pos)
            rel_quat = self._quat_multiply(self._quat_conjugate(wrist_quat), block_quat)
            rel_quat /= max(float(np.linalg.norm(rel_quat)), 1e-12)
            self.model.eq_data[eq_id] = 0.0
            self.model.eq_data[eq_id, 3:6] = rel_pos
            self.model.eq_data[eq_id, 6:10] = rel_quat
            self.model.eq_data[eq_id, 10] = 1.0
            self.data.eq_active[eq_id] = 1
            mujoco.mj_forward(self.model, self.data)
        self._carry = (color, tuple(float(v) for v in offset), quat)

    def carry_offset(self):
        """返回携带方块中心相对工具点的世界坐标偏移。"""
        return None if self._carry is None else np.asarray(self._carry[1], dtype=float)

    def carry_off(self):
        """释放携带约束，方块恢复自由刚体。"""
        if self._carry is not None and self.carry_mode == "assisted":
            color = self._carry[0]
            self.data.eq_active[self.carry_eq[color]] = 0
            mujoco.mj_forward(self.model, self.data)
        self._carry = None

    def hold_chassis(self):
        """机械臂操作时停车；默认仅使用轮速伺服和轮轴阻尼。"""
        self._hold_depth += 1
        if self._hold_depth > 1:
            return
        self.stop_wheels()
        if self.operation_hold == "brake":
            wheel_dofs = np.asarray([self.wheel_qvel[w] for w in WHEELS], dtype=int)
            self._brake_damping_backup = (
                wheel_dofs, self.model.dof_damping[wheel_dofs].copy())
            # 真实驻车制动作用在轮轴上；车体仍可因轮地滑移、悬架和机械臂
            # 反力发生有限运动，不向 freejoint 施加世界坐标锁定力。
            self.model.dof_damping[wheel_dofs] = np.maximum(
                self.model.dof_damping[wheel_dofs], 8.0)
            # 驻车后同时提高两个接触切向方向的静摩擦水平，抵抗机械臂反力。
            # plane-ellipsoid 接触的切向基由碰撞算法确定，并不保证与轮体轴线
            # 对齐，因此两个方向必须保持相同，避免驻车性能随车身航向变化。
            # 仍完全通过轮地接触传力，不向 chassis freejoint 添加世界坐标约束。
            self._brake_friction_backup = (
                self.wheel_floor_pair_ids,
                self.model.pair_friction[self.wheel_floor_pair_ids].copy())
            self.model.pair_friction[self.wheel_floor_pair_ids, :2] = np.maximum(
                self.model.pair_friction[self.wheel_floor_pair_ids, :2], 0.85)
            self._parking_brake = True
            return
        pos, yaw = self.chassis_pose()
        self._hold_xy = pos.copy()
        self._hold_yaw = yaw
        self._hold_lock = True
        if len(self.wheel_all_qpos):
            self._hold_wheel_qpos = self.data.qpos[self.wheel_all_qpos].copy()

    def release_chassis(self):
        """解除停车保持（导航前调用）。"""
        if self._hold_depth <= 0:
            return
        self._hold_depth -= 1
        if self._hold_depth > 0:
            return
        if self._brake_damping_backup is not None:
            indices, values = self._brake_damping_backup
            self.model.dof_damping[indices] = values
            self._brake_damping_backup = None
        if self._brake_friction_backup is not None:
            indices, values = self._brake_friction_backup
            self.model.pair_friction[indices] = values
            self._brake_friction_backup = None
        self._parking_brake = False
        self._hold_xy = None
        self._hold_lock = False

    def ensure_chassis_released(self) -> bool:
        """导航前幂等地解除所有嵌套驻车状态，返回是否发现残留。"""
        had_residual = bool(
            self._hold_depth > 0 or self._parking_brake or self._hold_lock or
            self._brake_damping_backup is not None or
            self._brake_friction_backup is not None)
        while self._hold_depth > 0:
            self.release_chassis()
        # 防御异常/中断路径留下“深度为0但备份仍有效”的半释放状态。
        if self._brake_damping_backup is not None:
            indices, values = self._brake_damping_backup
            self.model.dof_damping[indices] = values
            self._brake_damping_backup = None
        if self._brake_friction_backup is not None:
            indices, values = self._brake_friction_backup
            self.model.pair_friction[indices] = values
            self._brake_friction_backup = None
        self._parking_brake = False
        self._hold_lock = False
        self._hold_xy = None
        return had_residual

    def payload_mass(self) -> float:
        if self._carry is None:
            return 0.0
        return float(self.model.body_mass[self.block_ids[self._carry[0]]])

    def system_mass_com(self):
        """返回机器人（以及当前载荷）的总质量与世界系重心。"""
        ids = list(int(v) for v in self.robot_body_ids)
        if self._carry is not None:
            ids.append(int(self.block_ids[self._carry[0]]))
        ids = np.asarray(ids, dtype=int)
        masses = np.asarray(self.model.body_mass[ids], dtype=float)
        total = float(masses.sum())
        com = np.sum(masses[:, None] * np.asarray(self.data.xipos[ids]), axis=0) / total
        return total, com

    def mechanics_profile(self, payload_color=None, payload_offset=None,
                          nominal_speed_mps=None, nominal_turn_rate_rps=None,
                          uncertainty_enabled=False):
        """生成规划用力学快照；可为尚未抓取的送达路线加入名义载荷。"""
        ids = np.asarray(self.robot_body_ids, dtype=int)
        masses = np.asarray(self.model.body_mass[ids], dtype=float)
        total = float(masses.sum())
        weighted = np.sum(masses[:, None] * np.asarray(self.data.xipos[ids]), axis=0)
        payload_mass = 0.0
        if self._carry is not None:
            payload_id = int(self.block_ids[self._carry[0]])
            payload_mass = float(self.model.body_mass[payload_id])
            weighted += payload_mass * np.asarray(self.data.xipos[payload_id], dtype=float)
            total += payload_mass
        elif payload_color is not None:
            payload_mass = float(self.model.body_mass[self.block_ids[payload_color]])
            chassis_pos, _ = self.chassis_pose()
            rotation = np.asarray(self.data.xmat[self.chassis_body], dtype=float).reshape(3, 3)
            offset = ([CARRY_FRONT, 0.0, 0.19] if payload_offset is None
                      else payload_offset)
            nominal_payload = chassis_pos + rotation @ np.asarray(offset, dtype=float)
            weighted += payload_mass * nominal_payload
            total += payload_mass
        com_world = weighted / total
        chassis_pos, _ = self.chassis_pose()
        rotation = np.asarray(self.data.xmat[self.chassis_body], dtype=float).reshape(3, 3)
        com_body = rotation.T @ (com_world - chassis_pos)

        wheel_xy, stiffness, unsprung, travel = [], [], [], []
        for wheel in WHEELS:
            suspension = self.model.body(f"susp_{wheel}")
            wheel_body = self.model.body(f"wheel_{wheel}")
            wheel_xy.append((float(suspension.pos[0]), float(suspension.pos[1])))
            joint = self.model.joint(f"{wheel}_sus")
            stiffness.append(float(self.model.jnt_stiffness[joint.id]))
            unsprung.append(float(np.atleast_1d(suspension.mass)[0]) +
                              float(np.atleast_1d(wheel_body.mass)[0]))
            travel.append(tuple(float(v) for v in self.model.jnt_range[joint.id]))
        _, contacts, frictions, _ = self.wheel_contact_state()
        measured_mu = [float(frictions[w][0]) for w in WHEELS
                       if contacts[w] and frictions[w] is not None]
        friction = min(measured_mu) if measured_mu else 1.05
        if payload_offset is not None:
            payload_reach = float(np.linalg.norm(
                np.asarray(payload_offset, dtype=float)[:2]))
            extension_ratio = float(np.clip(
                (payload_reach - 0.21) / max(0.52 - 0.21, 1e-9), 0.0, 1.0))
        else:
            tool_reach = float(np.linalg.norm(
                (self.tool_pos() - self.arm_base_world())[:2]))
            extension_ratio = float(np.clip(
                (tool_reach - 0.21) / max(0.52 - 0.21, 1e-9), 0.0, 1.0))
        response_slope, response_deadzone = calibrated_turn_response(
            payload_mass, extension_ratio)
        nominal_turn = (TASK_TURN_LIMIT_RPS
                        if nominal_turn_rate_rps is None else
                        float(nominal_turn_rate_rps))
        response_gain = (response_slope * max(
            0.0, nominal_turn - response_deadzone) /
            max(nominal_turn, 1e-9))
        profile = MechanicsProfile(
            total_mass_kg=total,
            com_xyz_m=tuple(float(v) for v in com_body),
            wheel_xy_m=tuple(wheel_xy),
            stiffness_npm=tuple(stiffness),
            unsprung_mass_kg=tuple(unsprung),
            suspension_range_m=tuple(travel),
            friction_coefficient=friction,
            turn_response_gain=float(response_gain),
            turn_response_slope=float(response_slope),
            turn_response_deadzone_rps=float(response_deadzone),
            uncertainty_enabled=bool(uncertainty_enabled),
        )
        if nominal_speed_mps is not None or nominal_turn_rate_rps is not None:
            profile = replace(
                profile,
                nominal_speed_mps=(profile.nominal_speed_mps if nominal_speed_mps is None
                                   else float(nominal_speed_mps)),
                nominal_turn_rate_rps=(profile.nominal_turn_rate_rps
                                       if nominal_turn_rate_rps is None
                                       else float(nominal_turn_rate_rps)),
            )
        return profile

    def wheel_contact_state(self):
        """返回四轮法向载荷、接触数和求解器实际接触参数。"""
        loads = {w: 0.0 for w in WHEELS}
        counts = {w: 0 for w in WHEELS}
        frictions = {w: None for w in WHEELS}
        condim = {w: None for w in WHEELS}
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if self.floor_geom_id not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == self.floor_geom_id else contact.geom1
            if other not in self.wheel_geom_ids:
                continue
            wheel = self.wheel_geom_ids[other]
            force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(self.model, self.data, i, force)
            loads[wheel] += max(0.0, float(force[0]))
            counts[wheel] += 1
            frictions[wheel] = [float(v) for v in contact.friction]
            condim[wheel] = int(contact.dim)
        return loads, counts, frictions, condim

    def chassis_rpy(self):
        R = np.asarray(self.data.xmat[self.chassis_body], dtype=float).reshape(3, 3)
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return roll, pitch, yaw

    def dynamics_snapshot(self):
        loads, contacts, frictions, condim = self.wheel_contact_state()
        pos, yaw = self.chassis_pose()
        roll, pitch, _ = self.chassis_rpy()
        qvel = np.asarray(self.data.qvel[self.chassis_qvel], dtype=float)
        R = np.asarray(self.data.xmat[self.chassis_body], dtype=float).reshape(3, 3)
        body_linear = R.T @ qvel[:3]
        # freejoint 的角速度按世界坐标存储。轮心速度必须包含
        # omega x r，否则转弯时会把刚体转动误报成轮胎侧滑。
        omega_world = qvel[3:6]
        omega_body = R.T @ omega_world
        yaw_rate = float(omega_body[2])
        wheel_speed = {w: float(self.data.qvel[self.wheel_qvel[w]]) for w in WHEELS}
        chassis_pos = np.asarray(self.data.xpos[self.chassis_body], dtype=float)
        wheel_center_velocity = {}
        for wheel in WHEELS:
            wheel_pos = np.asarray(
                self.data.xpos[self.model.body(f"wheel_{wheel}").id], dtype=float)
            point_world = qvel[:3] + np.cross(omega_world, wheel_pos - chassis_pos)
            wheel_center_velocity[wheel] = R.T @ point_world
        slip_long = {
            w: float(WHEEL_RADIUS * wheel_speed[w] - wheel_center_velocity[w][0])
            for w in WHEELS
        }
        lateral_proxy = {
            w: float(wheel_center_velocity[w][1]) for w in WHEELS
        }
        total_mass, com_world = self.system_mass_com()
        normalized = {w: loads[w] / max(total_mass * np.linalg.norm(self.model.opt.gravity), 1e-9)
                      for w in WHEELS}
        return {
            "time_s": float(self.data.time),
            "chassis_x_m": float(pos[0]), "chassis_y_m": float(pos[1]),
            "chassis_z_m": float(pos[2]), "yaw_rad": yaw,
            "roll_rad": roll, "pitch_rad": pitch,
            "vx_body_mps": float(body_linear[0]), "vy_body_mps": float(body_linear[1]),
            "yaw_rate_rps": yaw_rate, "payload_mass_kg": self.payload_mass(),
            "system_mass_kg": total_mass,
            "com_x_m": float(com_world[0]), "com_y_m": float(com_world[1]),
            "com_z_m": float(com_world[2]),
            "wheel_load_n": loads, "wheel_load_fraction": normalized,
            "wheel_contacts": contacts, "contact_friction": frictions,
            "contact_dim": condim, "wheel_speed_rps": wheel_speed,
            "longitudinal_slip_proxy_mps": slip_long,
            "lateral_slip_proxy_mps": lateral_proxy,
            "suspension_m": {w: float(self.data.qpos[self.suspension_qpos[w]]) for w in WHEELS},
            "arm_q_rad": [float(v) for v in self.qpos_arm()],
        }

    def _reset_dynamics_summary(self):
        self._dynamics_summary = {
            "samples": 0, "min_normalized_wheel_load": float("inf"),
            "max_abs_roll_deg": 0.0, "max_abs_pitch_deg": 0.0,
            "max_abs_lateral_slip_proxy_mps": 0.0,
        }
        self._contact_diag = {
            wheel: {
                "previous_contact": None,
                "window_started_without_contact": False,
                "raw_open_count": 0,
                "raw_close_count": 0,
                "raw_zero_contact_s": 0.0,
                "current_zero_contact_s": 0.0,
                "max_raw_zero_contact_s": 0.0,
                "completed_persistent_loss_s": 0.0,
                "completed_persistent_event_count": 0,
                "max_persistent_event_s": 0.0,
                "max_clearance_m": 0.0,
            }
            for wheel in WHEELS
        }
        bins = int(round(LOAD_HIST_MAX_N / LOAD_HIST_BIN_N)) + 1
        self._wheel_load_hist = {wheel: np.zeros(bins, dtype=np.int64)
                                 for wheel in WHEELS}
        self._wheel_load_hist_samples = {wheel: 0 for wheel in WHEELS}
        self._contact_physics_steps = 0

    def reset_dynamics_summary(self):
        """在场景落稳后开始新的力学统计窗口。"""
        self._reset_dynamics_summary()

    def _update_contact_diagnostics(self):
        """逐物理步记录接触开闭；持续事件与数值微开闭分开保存。"""
        loads, contacts, _, _ = self.wheel_contact_state()
        dt = float(self.model.opt.timestep)
        self._contact_physics_steps += 1
        for wheel in WHEELS:
            state = self._contact_diag[wheel]
            in_contact = contacts[wheel] > 0
            previous = state["previous_contact"]
            if previous is None:
                state["previous_contact"] = in_contact
                if not in_contact:
                    state["window_started_without_contact"] = True
            elif not in_contact and previous:
                state["raw_open_count"] += 1
            elif in_contact and not previous:
                state["raw_close_count"] += 1

            if in_contact:
                duration = state["current_zero_contact_s"]
                if duration + 1e-12 >= PERSISTENT_CONTACT_LOSS_S:
                    state["completed_persistent_loss_s"] += duration
                    state["completed_persistent_event_count"] += 1
                    state["max_persistent_event_s"] = max(
                        state["max_persistent_event_s"], duration)
                state["current_zero_contact_s"] = 0.0
            else:
                state["raw_zero_contact_s"] += dt
                state["current_zero_contact_s"] += dt
                state["max_raw_zero_contact_s"] = max(
                    state["max_raw_zero_contact_s"],
                    state["current_zero_contact_s"])

            # 接触处于打开状态时才把几何净空解释为“轮地间隙”。碰撞轮是
            # 椭球，使用其沿世界z方向的支撑半径，避免车身横滚/俯仰时仍
            # 简单减去常数半径。接触软约束中的正距离不计作物理离地。
            if not in_contact:
                geom_id = self.wheel_geom_by_name[wheel]
                rotation = np.asarray(
                    self.data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
                half_axes = np.asarray(self.model.geom_size[geom_id], dtype=float)
                vertical_radius = float(np.sqrt(np.sum(
                    (half_axes * rotation[2, :]) ** 2)))
                center_z = float(self.data.geom_xpos[geom_id, 2])
                clearance = max(0.0, center_z - vertical_radius - GROUND)
                state["max_clearance_m"] = max(
                    state["max_clearance_m"], clearance)
            state["previous_contact"] = in_contact

            load = float(np.clip(loads[wheel], 0.0, LOAD_HIST_MAX_N))
            index = min(len(self._wheel_load_hist[wheel]) - 1,
                        int(round(load / LOAD_HIST_BIN_N)))
            self._wheel_load_hist[wheel][index] += 1
            self._wheel_load_hist_samples[wheel] += 1

    def _wheel_load_quantile(self, wheel, quantile):
        histogram = self._wheel_load_hist[wheel]
        count = int(self._wheel_load_hist_samples[wheel])
        if count <= 0:
            return None
        target = max(1, int(np.ceil(float(quantile) * count)))
        index = int(np.searchsorted(np.cumsum(histogram), target, side="left"))
        return float(index * LOAD_HIST_BIN_N)

    def _update_dynamics_summary(self):
        snapshot = self.dynamics_snapshot()
        summary = self._dynamics_summary
        summary["samples"] += 1
        summary["min_normalized_wheel_load"] = min(
            summary["min_normalized_wheel_load"],
            min(snapshot["wheel_load_fraction"].values()))
        summary["max_abs_roll_deg"] = max(
            summary["max_abs_roll_deg"], abs(float(np.degrees(snapshot["roll_rad"]))))
        summary["max_abs_pitch_deg"] = max(
            summary["max_abs_pitch_deg"], abs(float(np.degrees(snapshot["pitch_rad"]))))
        summary["max_abs_lateral_slip_proxy_mps"] = max(
            summary["max_abs_lateral_slip_proxy_mps"],
            max(abs(v) for v in snapshot["lateral_slip_proxy_mps"].values()))

    def dynamics_summary(self):
        persistent = {}
        persistent_events = {}
        max_persistent = {}
        raw_open = {}
        raw_close = {}
        raw_transition = {}
        raw_zero = {}
        max_raw_zero = {}
        window_started_open = {}
        max_clearance = {}
        p01 = {}
        p05 = {}
        for wheel in WHEELS:
            state = self._contact_diag[wheel]
            ongoing = state["current_zero_contact_s"]
            ongoing_persistent = (ongoing if ongoing + 1e-12 >=
                                  PERSISTENT_CONTACT_LOSS_S else 0.0)
            persistent[wheel] = float(
                state["completed_persistent_loss_s"] + ongoing_persistent)
            persistent_events[wheel] = int(
                state["completed_persistent_event_count"] +
                (1 if ongoing_persistent > 0.0 else 0))
            max_persistent[wheel] = float(max(
                state["max_persistent_event_s"], ongoing_persistent))
            raw_open[wheel] = int(state["raw_open_count"])
            raw_close[wheel] = int(state["raw_close_count"])
            raw_transition[wheel] = int(
                state["raw_open_count"] + state["raw_close_count"])
            raw_zero[wheel] = float(state["raw_zero_contact_s"])
            max_raw_zero[wheel] = float(max(
                state["max_raw_zero_contact_s"], ongoing))
            window_started_open[wheel] = bool(
                state["window_started_without_contact"])
            max_clearance[wheel] = float(state["max_clearance_m"])
            p01[wheel] = self._wheel_load_quantile(wheel, 0.01)
            p05[wheel] = self._wheel_load_quantile(wheel, 0.05)
        result = {
            **self._dynamics_summary,
            # 保留旧字段名供现有实验脚本使用，但语义升级为持续物理离地。
            "contact_loss_s": persistent,
            "persistent_contact_loss_s": persistent,
            "persistent_contact_loss_events": persistent_events,
            "max_persistent_contact_loss_s": max_persistent,
            "raw_contact_open_count": raw_open,
            "raw_contact_close_count": raw_close,
            "raw_contact_transition_count": raw_transition,
            "raw_zero_contact_s": raw_zero,
            "max_raw_zero_contact_s": max_raw_zero,
            "contact_window_started_without_contact": window_started_open,
            "max_wheel_ground_gap_m": max_clearance,
            # 兼容既有绘图/报告字段。
            "max_wheel_clearance_m": max_clearance,
            "wheel_load_p01_n": p01,
            "wheel_load_p05_n": p05,
            "contact_loss_persistence_threshold_s": PERSISTENT_CONTACT_LOSS_S,
            "contact_physics_steps": int(self._contact_physics_steps),
            "contact_measurement_time_s": float(
                self._contact_physics_steps * self.model.opt.timestep),
            "wheel_load_quantile_method": "per-step histogram, 0.05 N bins",
        }
        if not np.isfinite(result["min_normalized_wheel_load"]):
            result["min_normalized_wheel_load"] = None
        result["total_contact_loss_s"] = float(sum(result["contact_loss_s"].values()))
        return result

    def start_telemetry(self, every=DYNAMICS_SAMPLE_EVERY):
        self._telemetry = []
        self._telemetry_every = max(1, int(every))

    def stop_telemetry(self):
        samples = [] if self._telemetry is None else self._telemetry
        self._telemetry = None
        return samples

    def arm_base_world(self) -> np.ndarray:
        """肩部回转关节中心的世界坐标，作为解析 IK 的动态基座。"""
        return self.data.xpos[self.model.body("turret").id].copy()

    def arm_base_rotation(self) -> np.ndarray:
        """机械臂安装坐标到世界坐标的旋转矩阵（不包含j0自身转角）。"""
        return self.data.xmat[self.chassis_body].reshape(3, 3).copy()

    # ---------- 可视化辅助 ----------
    def attach_video(self, path, dur: float = 5.0):
        """开始录制：先写高帧率临时 AVI，任务结束后按目标时长抽帧为 mp4。

        path: 最终 mp4 路径（如 output/demo.mp4）
        dur : 目标视频时长（秒），建议 3-6s
        """
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_path = path.parent / RAW_VIDEO_NAME
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self._video = cv2.VideoWriter(str(raw_path), fourcc, RAW_VIDEO_FPS,
                                      (self.width, self.height))
        self._video_path = str(path)
        self._raw_path = str(raw_path)
        self._video_dur = float(dur)
        self._frame_counter = 0
        return path

    def finalize_video(self):
        """抽帧压缩为最终 mp4（时长≈dur），并清理临时 AVI。"""
        if self._video is None:
            return
        self._video.release()
        self._video = None
        raw_path = self._raw_path
        try:
            cap = cv2.VideoCapture(raw_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                cap.release()
                return
            target = max(30, int(round(self._video_dur * OUT_VIDEO_FPS)))
            # 均匀抽帧：从原始 125fps 帧流中线性选取 target 帧
            idxs = np.round(np.linspace(0, total - 1, target)).astype(int)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(self._video_path, fourcc, OUT_VIDEO_FPS,
                                  (self.width, self.height))
            i = 0
            for k in range(total):
                ok, frame = cap.read()
                if not ok:
                    break
                if i < target and k == idxs[i]:
                    out.write(frame)
                    i += 1
                if i >= target:
                    break
            out.release()
            cap.release()
            print(f"[video] 已抽帧 {i} 帧 → 时长 {i / OUT_VIDEO_FPS:.1f}s")
        finally:
            if os.path.exists(raw_path):
                os.remove(raw_path)

    def close_visual(self):
        """结束录像（抽帧成片）并关闭实时视窗。"""
        if self._video is not None:
            self.finalize_video()
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    # ---------- 渲染 ----------
    def render(self) -> np.ndarray:
        """渲染一帧 RGB 图像 (H, W, 3)。"""
        if self.renderer is None:
            raise RuntimeError("渲染器未启用（SimEnv(render=False)）")
        self.renderer.update_scene(self.data, self.viewer_cam)
        return self.renderer.render().copy()

    def cam_pose(self):
        """从渲染器场景回读实际相机位姿。

        返回 (pos, R_world2cam, fovy_deg)。R 的行 = 相机局部轴的世界坐标。
        """
        if self.renderer is None:
            raise RuntimeError("渲染器未启用（SimEnv(render=False)）")
        self.renderer.update_scene(self.data, self.viewer_cam)
        glcam = self.renderer.scene.camera[0]
        # MONO 模式渲染器仍存两只眼的相机位置；实际图像使用其中点。
        other = self.renderer.scene.camera[1]
        pos = (np.asarray(glcam.pos, dtype=float) +
               np.asarray(other.pos, dtype=float)) / 2.0
        forward = np.asarray(glcam.forward, dtype=float)
        up = np.asarray(glcam.up, dtype=float)
        z = -forward
        z /= np.linalg.norm(z)
        y = up - (up @ z) * z
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        R = np.stack([x, y, z])
        fovy = float(np.degrees(2.0 * np.arctan(glcam.frustum_top / glcam.frustum_near)))
        return pos, R, fovy

    # ---------- 随机化（地面布局：避障碍、避放置区、避车） ----------
    @staticmethod
    def _parking_positions(x: float, y: float):
        """按导航器实际使用的八个方向和三档距离枚举停车点。"""
        for angle in np.arange(8) * (np.pi / 4.0):
            drx, dry = float(np.cos(angle)), float(np.sin(angle))
            for stop in PARKING_STANDOFFS:
                sx, sy = x + stop * drx, y + stop * dry
                if not (MAP_XYMIN[0] + 0.06 <= sx <= MAP_XYMAX[0] - 0.06 and
                        MAP_XYMIN[1] + 0.06 <= sy <= MAP_XYMAX[1] - 0.06):
                    continue
                yield sx, sy

    @staticmethod
    def _parking_ok(x: float, y: float, used: list) -> bool:
        """快速预筛：至少一个实际导航停车点有静态及方块避让空间。"""
        park_r = ROBOT_RADIUS + OBS_INFLATE + 0.03  # 0.03 栅格离散余量（对齐 nav.GridMap 栅格判定）
        for sx, sy in SimEnv._parking_positions(x, y):
            ok = True
            for ox, oy, hw, hh in OBS:
                if abs(sx - ox) < hw + park_r and abs(sy - oy) < hh + park_r:
                    ok = False
                    break
            if ok and all((sx - ux) ** 2 + (sy - uy) ** 2 > (park_r + 0.08) ** 2
                          for ux, uy in used):
                return True
        return False

    @staticmethod
    def _block_candidate_ok(x: float, y: float, others: list, place: np.ndarray) -> bool:
        """随机方块位置的共同约束；初次采样和不可达重采样使用同一规则。"""
        if np.hypot(x + 0.9, y + 0.8) < ROBOT_RADIUS + BLOCK_HALF + OBS_INFLATE + 0.02:
            return False
        for ox, oy, hw, hh in OBS:
            if abs(x - ox) < hw + 0.12 and abs(y - oy) < hh + 0.12:
                return False
        if np.hypot(x - place[0], y - place[1]) < PLACE_RADIUS + 0.15:
            return False
        if not all((x - ux) ** 2 + (y - uy) ** 2 > 0.18 ** 2 for ux, uy in others):
            return False
        return SimEnv._parking_ok(x, y, others)

    @staticmethod
    def _reachable_spots(gmap, target_xy, start_xy, limit=3):
        """按真实停车半径返回从给定车位可达的少量候选及路径长度。"""
        options = []
        for sx, sy in SimEnv._parking_positions(*target_xy):
            if not gmap.free(sx, sy):
                continue
            path = gmap.astar(start_xy, (sx, sy))
            if path is None:
                continue
            points = np.asarray(path, dtype=float)
            length = (0.0 if len(points) < 2 else
                      float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
            options.append((length, (float(sx), float(sy))))
        return sorted(options, key=lambda item: item[0])[:limit]

    @staticmethod
    def _layout_has_complete_route(layout: dict[str, tuple[float, float]]) -> bool:
        """验证至少一种三物块顺序具有完整“抓取→送达”几何路径链。

        已放置方块会移动到各自独立落点并继续作为实体障碍；每一阶段的
        起点使用上一阶段真实意义上的放置停车位，而非固定初始点。
        """
        from nav import GridMap

        colors = tuple(layout)
        drop_positions = {
            color: (float(PLACE_POS[0] + AUTO_DROP_OFFSETS[color][0]),
                    float(PLACE_POS[1] + AUTO_DROP_OFFSETS[color][1]))
            for color in colors
        }
        for sequence in itertools.permutations(colors):
            states = [(0.0, (-0.9, -0.8))]
            for index, color in enumerate(sequence):
                placed = set(sequence[:index])
                pick_map = GridMap()
                pick_map.add_obstacles([
                    (*(drop_positions[c] if c in placed else layout[c]), 0.05, c)
                    for c in colors
                ])
                delivery_map = GridMap()
                delivery_map.add_obstacles([
                    (*(drop_positions[c] if c in placed else layout[c]), 0.05, c)
                    for c in colors if c != color
                ])
                next_states = []
                for cost_so_far, start_xy in states:
                    for pick_cost, pick_spot in SimEnv._reachable_spots(
                            pick_map, layout[color], start_xy, limit=3):
                        for drop_cost, drop_spot in SimEnv._reachable_spots(
                                delivery_map, drop_positions[color], pick_spot,
                                limit=3):
                            next_states.append((cost_so_far + pick_cost + drop_cost,
                                                drop_spot))
                if not next_states:
                    states = []
                    break
                # 保留不同工位的低代价分支，防止组合数指数增长。
                unique = {}
                for cost, xy in sorted(next_states, key=lambda item: item[0]):
                    key = (round(xy[0], 2), round(xy[1], 2))
                    if key not in unique:
                        unique[key] = (cost, xy)
                    if len(unique) >= 8:
                        break
                states = list(unique.values())
            if states:
                return True
        return False

    def randomize_blocks(self, rng: np.random.Generator):
        """随机撒放三块积木，并保证至少一条完整三任务路径链可行。"""
        place = np.asarray(PLACE_POS, dtype=float)
        order = ("red", "blue", "yellow")
        layout = None
        for _layout_attempt in range(80):
            candidate = {}
            used = []
            for c in order:
                for _ in range(300):
                    x = float(rng.uniform(-0.9, 0.9))
                    y = float(rng.uniform(-0.9, 0.9))
                    if self._block_candidate_ok(x, y, used, place):
                        break
                else:
                    candidate = {}
                    break
                candidate[c] = (x, y)
                used.append((x, y))
            if candidate and self._layout_has_complete_route(candidate):
                layout = candidate
                break
        if layout is None:
            raise RuntimeError("无法生成具有完整三物块任务路径链的随机布局")

        for c in order:
            x, y = layout[c]
            addr = self.model.jnt_qposadr[int(np.atleast_1d(
                self.model.body(f"block_{c}").jntadr)[0])]
            self.data.qpos[addr:addr + 3] = [x, y, 0.05]
        mujoco.mj_forward(self.model, self.data)

    def drop_blocks(self, settle_steps: int = 500):
        """让积木自由落体落在地面并稳定。"""
        self.step(settle_steps)
