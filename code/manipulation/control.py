"""动作执行：动态基座解析 IK + 最小加加速度轨迹 + 抓取/放置动作序列。

v2 移动版：臂基座装在四轮物理底盘上随车移动，所有目标点都是世界坐标，
IK 每一步实时读取臂基座世界位姿，把目标转换到臂基座局部系后解平面解析 IK。
"""
import numpy as np

from config import (BLOCK_HALF, CARRY_FRONT, GRASP_CLEARANCE, GRIPPER_MAX_TRAVEL,
                    L1, L2, LIFT_Z,
                    PLACE_DISC_TOP, PLACE_RELEASE_CLEARANCE,
                    PLACE_SUCCESS_RADIUS, PLACE_TARGET_TOL,
                    TOOL_OFFSET)

# 关节限位（rad），与 scene.xml 的 range 一致
ARM_LIMITS = [(-np.radians(170), np.radians(170)),
              (-np.radians(100), np.radians(70)),
              (-np.radians(60), np.radians(150)),
              (-np.radians(150), np.radians(150))]

MOVE_TOL = 0.015    # 普通笛卡尔动作容差；抓放关键段使用更严的 8 mm
GRASP_MOVE_TOL = 0.012  # 60 mm方块的关键动作允许12 mm伺服误差，接触判据另行严格验证
PLACE_MOVE_TOL = 0.012  # 与18 mm释放净空配对，避免指垫/方块穿入盘面
MOVE_TIMEOUT = 8.0  # 单段移动超时（秒）
SETTLE_STEPS = 40   # 到位后稳定步数
MAX_TOOL_SPEED = 0.18       # 笛卡尔轨迹峰值速度上限（m/s）
MIN_MOVE_DURATION = 0.45    # 极短动作也保留平滑起停（仿真秒）
GRASP_RATIO = 1.0           # 执行器目标允许超行程，由接触力决定实际闭合位置
STABILIZE_STEPS = 150       # 机械臂动作前的场景稳定步数
PROBE_LIFT_M = 0.035        # 无 weld 试抬高度
PROBE_HOLD_S = 0.30         # 试抬后保持时间
PROBE_MIN_BLOCK_RISE_M = 0.018  # 已离地且双指持续接触时，18 mm足以证明承载
TOUCH_THRESHOLD_N = 0.02
APPROACH_HEIGHT = 0.34       # 新机械臂在名义停距处仍保留约 8 cm 可达裕量
BASE_AVOID_RADIUS = 0.24     # 水平轨迹不得切入立柱/肩部附近
BASE_BYPASS_RADIUS = 0.32    # 绕行半径，位于新臂长的稳定工作区中部


class Controller:
    def __init__(self, env):
        self.env = env

    # ---------- 逆运动学（平面解析解，基座动态） ----------
    @staticmethod
    def ik_for_base(target, base, base_rotation):
        """给定候选臂基座位姿求解析IK，供规划和实际控制共用。"""
        t = np.asarray(target, dtype=float)
        base = np.asarray(base, dtype=float)
        rotation = np.asarray(base_rotation, dtype=float).reshape(3, 3)
        local = rotation.T @ (t - base)
        yaw = (np.arctan2(local[1], local[0]) + np.pi) % (2.0 * np.pi) - np.pi
        r = np.hypot(local[0], local[1])
        z_rel = local[2] + TOOL_OFFSET
        d = np.hypot(r, z_rel)
        if d > L1 + L2 - 1e-6:
            return None
        cos2 = (d * d - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
        cos2 = float(np.clip(cos2, -1.0, 1.0))
        beta = -np.arccos(cos2)
        alpha1 = np.arctan2(z_rel, r) - np.arctan2(
            L2 * np.sin(beta), L1 + L2 * np.cos(beta))
        q1 = -alpha1
        q2 = -beta
        q3 = -q1 - q2
        q = np.array([yaw, q1, q2, q3])
        if any(q[i] < ARM_LIMITS[i][0] - 1e-9 or
               q[i] > ARM_LIMITS[i][1] + 1e-9 for i in range(4)):
            return None
        return q

    def ik(self, target):
        """给定工具点世界坐标 (x, y, z)，求 [q0, q1, q2, q3]（rad）。

        每步实时读取臂基座世界位姿；q0 指向世界目标方向（臂随车朝向），
        q1/q2 在臂平面内解析求解，q3 保证夹爪竖直向下。
        """
        base = self.env.arm_base_world()
        # 使用完整基座旋转把世界目标变换到臂基座系。水平地面时与“世界方位角
        # 减底盘yaw”等价；出现小幅横滚/俯仰时仍保持几何一致。
        return self.ik_for_base(target, base, self.env.arm_base_rotation())

    # ---------- 底层动作 ----------
    def _set_arm_ctrl(self, q):
        q = np.clip(q, [lo for lo, _ in ARM_LIMITS], [hi for _, hi in ARM_LIMITS])
        self.env.data.ctrl[self.env.ctrl_arm] = q

    def set_gripper(self, ratio: float, wait_steps: int = 60):
        """控制机械联动的平行夹爪。ratio=0 全开，ratio=1 全闭。"""
        ctrl = float(np.clip(ratio, 0.0, 1.0)) * GRIPPER_MAX_TRAVEL
        self.env.data.ctrl[self.env.ctrl_grip] = ctrl
        self.env.hold_chassis()
        try:
            self.env.step(wait_steps)
        finally:
            self.env.release_chassis()

    def move_tool(self, target, n_seg: int = 10, log=None, tol=MOVE_TOL):
        """用五次 minimum-jerk 曲线把工具点连续移动到世界目标点。

        每个物理步更新一次 IK 目标，轨迹起止点速度/加速度均为 0，中途不停车。
        """
        target = np.asarray(target, dtype=float)
        start = self.env.tool_pos()
        delta = target - start
        distance = float(np.linalg.norm(delta))

        duration = max(MIN_MOVE_DURATION, 1.875 * distance / MAX_TOOL_SPEED)
        timestep = float(self.env.model.opt.timestep)
        total_steps = max(n_seg * 8, int(np.ceil(duration / timestep)))

        if self.ik(target) is None:
            if log:
                log(f"[ik] 目标点 {target.round(3)} 不可达，放弃")
            return False

        self.env.hold_chassis()   # 默认物理制动保持；lock仅保留为基线消融
        try:
            for i in range(1, total_steps + 1):
                u = i / total_steps
                alpha = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                way = start + alpha * delta
                q = self.ik(way)
                if q is None:
                    if log:
                        log(f"[ik] 路径点 {way.round(3)} 不可达，放弃")
                    return False
                self._set_arm_ctrl(q)
                self.env.step()
            reached = self._wait_reach(target, tol=tol)
        finally:
            self.env.release_chassis()

        if not reached:
            if log:
                actual = self.env.tool_pos()
                err = float(np.linalg.norm(actual - target))
                q_target = self.ik(target)
                q_actual = self.env.qpos_arm()
                log(f"[ik] 目标点 {target.round(3)} 超时未收敛，"
                    f"实际 {actual.round(3)}，误差 {err:.3f}m")
                if q_target is not None:
                    log(f"[ik] 目标/实际关节角(deg) "
                        f"{np.degrees(q_target).round(1)} / {np.degrees(q_actual).round(1)}")
            return False
        return True

    def move_xy(self, x1, y1, x2, y2, z, log=None):
        """水平移动；侧向跨越底座附近时沿安全半径绕行。"""
        A = np.array([x1, y1], dtype=float)
        B = np.array([x2, y2], dtype=float)
        base = self.env.arm_base_world()[:2]
        d = B - A
        ll = float(d @ d)
        if ll > 1e-9:
            t = float(np.clip((base - A) @ d / ll, 0.0, 1.0))
            nearest = A + t * d
            if np.linalg.norm(nearest - base) < BASE_AVOID_RADIUS:
                start_angle = float(np.arctan2(A[1] - base[1], A[0] - base[0]))
                end_angle = float(np.arctan2(B[1] - base[1], B[0] - base[0]))
                sweep = float((end_angle - start_angle + np.pi) % (2 * np.pi) - np.pi)
                # 只有确实需要改变方位时才插入圆弧。同一射线上的径向伸缩
                # 不会扫过立柱，旧实现却会先伸到工作空间边缘而导致不可达。
                if abs(sweep) < np.radians(3.0):
                    return self.move_tool([x2, y2, z], n_seg=16, log=log)
                radius = max(BASE_BYPASS_RADIUS,
                             min(float(np.linalg.norm(A - base)),
                                 float(np.linalg.norm(B - base))))
                segments = max(1, int(np.ceil(abs(sweep) / np.radians(25.0))))
                if log:
                    log(f"[move] 绕臂基座转动 {np.degrees(sweep):.1f}°")
                for k in range(segments + 1):
                    angle = start_angle + sweep * k / segments
                    wp = base + radius * np.array([np.cos(angle), np.sin(angle)])
                    if not self.move_tool([wp[0], wp[1], z], n_seg=8, log=log):
                        return False
        return self.move_tool([x2, y2, z], n_seg=16, log=log)

    def can_place_here(self, place_xy, arm_limit_deg=85.0):
        """预检当前驻车位能否完成放置，避免已在臂工作区内仍让车绕行。

        同时检查盘面与安全高度的 IK、臂基座转角，以及车轮与落点的
        最小水平净距。车体必须静止；真正动作仍由 place 的闭环控制完成。
        """
        if self.env.carry_offset() is None:
            return False
        base = self.env.arm_base_world()
        dx, dy = float(place_xy[0] - base[0]), float(place_xy[1] - base[1])
        radius = float(np.hypot(dx, dy))
        # 0.33m 让 6cm 方块与四轮外缘、车体保持净距；太远则依赖完整 IK。
        if radius < 0.33:
            return False
        bearing = float(np.arctan2(dy, dx))
        relative = (bearing - self.env.chassis_yaw() + np.pi) % (2 * np.pi) - np.pi
        if abs(relative) > np.radians(arm_limit_deg):
            return False
        # grip_site 与物块中心重合；盘面上的目标高度就是盘面 + 半边长。
        place_z = PLACE_DISC_TOP + BLOCK_HALF + PLACE_RELEASE_CLEARANCE
        # place() 先在 LIFT_Z 平移、再下降；沿这两段抽样检查关节限位。
        cur = self.env.tool_pos()
        start_xy = cur[:2]
        finish_xy = np.asarray(place_xy[:2], dtype=float)
        for alpha in np.linspace(0.0, 1.0, 17):
            xy = start_xy + alpha * (finish_xy - start_xy)
            z = float(cur[2] + alpha * (LIFT_Z - cur[2]))
            if self.ik([xy[0], xy[1], z]) is None:
                return False
        for z in np.linspace(LIFT_Z, place_z, 9):
            if self.ik([finish_xy[0], finish_xy[1], z]) is None:
                return False
        return True

    def _wait_reach(self, target, timeout=MOVE_TIMEOUT, tol=MOVE_TOL):
        reached = 0
        max_steps = max(1, int(timeout / float(self.env.model.opt.timestep)))
        for _ in range(max_steps):
            self.env.step()
            err = float(np.linalg.norm(self.env.tool_pos() - target))
            if err < tol:
                reached += 1
                if reached >= SETTLE_STEPS:
                    return True
            else:
                reached = 0
        return False

    def recover_for_retry(self, target_color, block_top_z):
        """失败后的安全恢复：必要时把仍夹着的方块放回地面，再回安全高度。"""
        log_lines = []
        log = lambda msg: log_lines.append(msg)
        cur = self.env.tool_pos()
        block_z = float(self.env.block_pos(target_color)[2])

        if self.env.carry_offset() is not None or block_z > BLOCK_HALF + 0.015:
            release_z = BLOCK_HALF + GRASP_CLEARANCE
            log(f"[retry] 检测到方块仍离地（z={block_z:.3f}），先原地安全放下")
            self.move_tool([cur[0], cur[1], release_z], n_seg=6, log=log)
            self.env.carry_off()
            self.set_gripper(0.0, wait_steps=200)
        else:
            log("[retry] 确认夹爪释放")
            self.env.carry_off()
            self.set_gripper(0.0, wait_steps=100)
        self.env.holding = False

        cur = self.env.tool_pos()
        if cur[2] < LIFT_Z - 0.02:
            self.move_tool([cur[0], cur[1], LIFT_Z], n_seg=6, log=log)
        # 导航前必须把侧向伸出的机械臂收回车头上方，恢复轮载分配和
        # 车辆碰撞外廓；仅竖直抬高仍会让失败姿态污染下一次路径跟踪。
        base = self.env.arm_base_world()
        _, yaw = self.env.chassis_pose()
        front = np.asarray([np.cos(yaw), np.sin(yaw)])
        tuck_xy = base[:2] + 0.22 * front
        cur = self.env.tool_pos()
        self.move_xy(cur[0], cur[1], tuck_xy[0], tuck_xy[1],
                     LIFT_Z, log=log)
        self.env.step(100)
        return log_lines

    # ---------- 高层任务：抓取（车已停靠目标旁） ----------
    @staticmethod
    def _finger_contact_flags(state):
        """从目标物块接触集合中判断左右指垫是否都参与夹持。"""
        names = tuple(str(name).lower() for name in state["contacts"])
        left_geom = any("left" in name and ("finger" in name or "pad" in name)
                        for name in names)
        right_geom = any("right" in name and ("finger" in name or "pad" in name)
                         for name in names)
        touch = state["touch"]
        # 同时要求“目标物块确实碰到该侧指垫”和该侧传感器有非零载荷，
        # 避免把视觉相交或指垫碰地误判为稳定夹持。
        left = left_geom and touch["left"] > TOUCH_THRESHOLD_N
        right = right_geom and touch["right"] > TOUCH_THRESHOLD_N
        return left, right

    def pick(self, target_xy, target_color, block_top_z, lift_z=None):
        """以真实双指接触完成试抬，通过后才进入所选运输模式。"""
        if lift_z is None:
            lift_z = LIFT_Z
        log_lines = []
        log = lambda msg: log_lines.append(msg)
        tx, ty = target_xy[0], target_xy[1]

        # 导航刚停稳，先让场景稳定再伸臂。
        self.env.step(STABILIZE_STEPS)

        log("[gripper] 张开夹爪")
        self.set_gripper(0.0)

        # 从驻车位平滑移到目标正上方。高度按当前 0.52 m 臂展标定，
        # 对 0.36--0.48 m 停靠距离保留可达裕量。
        APPROACH_HIGH = APPROACH_HEIGHT
        cur = self.env.tool_pos()
        if cur[2] < APPROACH_HIGH - 0.02:
            if not self.move_tool([cur[0], cur[1], APPROACH_HIGH], n_seg=8, log=log):
                log("[result] 抬升不可达")
                return False, log_lines
        log(f"[move] 高位移至目标上方 ({tx:.3f}, {ty:.3f}, {APPROACH_HIGH:.3f})")
        cur0 = self.env.tool_pos()
        if not self.move_xy(cur0[0], cur0[1], tx, ty, APPROACH_HIGH, log=log):
            log("[result] 高位接近不可达")
            return False, log_lines
        log(f"[move] 下降至接近点 ({tx:.3f}, {ty:.3f}, {lift_z:.3f})")
        if not self.move_tool([tx, ty, lift_z], n_seg=8, log=log):
            log("[result] 接近点不可达")
            return False, log_lines

        # grip_site 定义在两指几何中心，目标高度直接对齐物块中心。
        grasp_z = block_top_z - BLOCK_HALF + GRASP_CLEARANCE
        log(f"[move] 下降至抓取高度 ({tx:.3f}, {ty:.3f}, {grasp_z:.3f})")
        descent_ok = self.move_tool([tx, ty, grasp_z], n_seg=6, log=log,
                                    tol=GRASP_MOVE_TOL)
        if not descent_ok:
            coarse_error = float(np.linalg.norm(
                self.env.tool_pos() - np.asarray([tx, ty, grasp_z], dtype=float)))
            if coarse_error > 0.04:
                log("[result] 抓取点不可达")
                return False, log_lines
            log(f"[vision-servo] 粗下降误差 {coarse_error * 100:.1f}cm，"
                "转入近距离重对准")

        # 开爪下降若轻触方块，或停车后目标发生小位移，先抬离再按近距离
        # 观测位置重对准。实体系统中这里对应腕部RGB/深度视觉伺服。
        for recenter_index in range(2):
            observed = self.env.block_pos(target_color)
            shift = float(np.hypot(observed[0] - tx, observed[1] - ty))
            if shift <= 0.008:
                break
            if shift > 0.15:
                log(f"[result] 近距离观测到目标移动 {shift:.3f}m，超出重对准范围")
                return False, log_lines
            log(f"[vision-servo] 方块偏移 {shift * 100:.1f}cm，抬起后第"
                f"{recenter_index + 1}次重对准")
            recenter_z = max(float(grasp_z + 0.09), 0.12)
            current = self.env.tool_pos()
            if not self.move_tool([current[0], current[1], recenter_z],
                                  n_seg=5, log=log):
                return False, log_lines
            tx, ty = float(observed[0]), float(observed[1])
            current = self.env.tool_pos()
            if not self.move_xy(current[0], current[1], tx, ty,
                                recenter_z, log=log):
                return False, log_lines
            if not self.move_tool([tx, ty, grasp_z], n_seg=6, log=log,
                                  tol=GRASP_MOVE_TOL):
                return False, log_lines
        final_observed = self.env.block_pos(target_color)
        final_shift = float(np.hypot(final_observed[0] - tx,
                                     final_observed[1] - ty))
        if final_shift > 0.012:
            log(f"[result] 近距离重对准后仍偏移 {final_shift:.3f}m")
            return False, log_lines
        log(f"[check] 抓取时底盘航向 {np.degrees(self.env.chassis_yaw()):.1f}°，"
            f"臂底座角 {np.degrees(self.env.qpos_arm()[0]):.1f}°")
        after_descent = self.env.block_pos(target_color)
        log(f"[check] 下降后方块 ({after_descent[0]:.3f}, {after_descent[1]:.3f})")

        log("[gripper] 闭合夹爪")
        self.set_gripper(GRASP_RATIO, wait_steps=150)
        after_close = self.env.block_pos(target_color)
        log(f"[check] 闭爪后方块 ({after_close[0]:.3f}, {after_close[1]:.3f})")
        log(f"[check] 夹爪开度 {self.env.data.qpos[self.env.gripper_qpos_idx].round(4)}")
        close_state = self.env.grasp_state(target_color)
        left_close, right_close = self._finger_contact_flags(close_state)
        close_rel = np.asarray(close_state["relative_pos"], dtype=float)
        log(f"[check] 方块接触 {sorted(close_state['contacts'])}")
        log(f"[check] 左/右触觉 {close_state['touch']['left']:.3f}/"
            f"{close_state['touch']['right']:.3f} N，"
            f"目标双指接触: {left_close and right_close}")
        log(f"[check] 物块相对 grip_site = {close_rel.round(4)} m")

        # 先完全不启用 weld/位姿写回，真实抬升 35 mm 并保持 0.3 s。
        probe_z = min(float(lift_z), float(grasp_z + PROBE_LIFT_M))
        pre_block_z = float(close_state["block_pos"][2])
        log(f"[probe] 无运输约束试抬至 z={probe_z:.3f} m")
        probe_motion_ok = self.move_tool([tx, ty, probe_z], n_seg=6, log=log,
                                         tol=GRASP_MOVE_TOL)
        bilateral_samples = 0
        sample_count = max(1, int(round(PROBE_HOLD_S /
                                        float(self.env.model.opt.timestep))))
        for _ in range(sample_count):
            self.env.step()
            state = self.env.grasp_state(target_color)
            left, right = self._finger_contact_flags(state)
            bilateral_samples += int(left and right)
        probe_state = self.env.grasp_state(target_color)
        probe_rel = np.asarray(probe_state["relative_pos"], dtype=float)
        rise = float(probe_state["block_pos"][2] - pre_block_z)
        rel_drift = float(np.linalg.norm(probe_rel - close_rel))
        bilateral_ratio = bilateral_samples / sample_count
        centered = (float(np.linalg.norm(probe_rel[:2])) < 0.015 and
                    abs(float(probe_rel[2])) < 0.015)
        tool_rise = float(probe_state["grip_pos"][2] - close_state["grip_pos"][2])
        # 末端伺服是否精确到达是运动跟踪指标；抓取成立由物块真实离地、
        # 双指持续接触和夹持相对位姿直接决定。二者不能相互替代。
        held = bool(tool_rise >= 0.020 and rise >= PROBE_MIN_BLOCK_RISE_M and
                    not probe_state["floor_contact"] and
                    rel_drift < 0.008 and centered and bilateral_ratio >= 0.50)
        log(f"[probe] 末端上升 {tool_rise:.3f} m，方块上升 {rise:.3f} m，"
            f"离地: {not probe_state['floor_contact']}，相对漂移 {rel_drift:.3f} m")
        log(f"[probe] 双指持续接触比例 {bilateral_ratio:.0%}，"
            f"夹持中心合格: {centered} → {'通过' if held else '失败'}")
        if not probe_motion_ok and held:
            log("[probe] 末端未进入严格位置容差，但物理夹持证据通过；记录跟踪偏差后继续")

        if not held:
            log("[result] 真实试抬未通过，不建立运输约束并复位")
            self.env.carry_off()
            self.set_gripper(0.0, wait_steps=180)
            cur = self.env.tool_pos()
            safe_z = max(float(cur[2]), min(float(lift_z), 0.24))
            self.move_tool([cur[0], cur[1], safe_z], n_seg=6, log=log)
            return False, log_lines

        # carry_on 仅在试抬已经证明真实抓住后调用。physical 只登记载荷，
        # assisted 建立长程软约束，virtual 作为位姿写回消融基线。
        self.env.carry_on(target_color, grasp_verified=True)
        if self.env.carry_mode == "assisted":
            log("[carry] 真实试抬通过；启用长程运输辅助约束")
        elif self.env.carry_mode == "physical":
            log("[carry] 真实试抬通过；全程仅靠指垫接触与摩擦夹持")
        else:
            log("[carry] 真实试抬通过；启用虚拟位姿写回消融基线")

        log(f"[move] 抬升至 ({tx:.3f}, {ty:.3f}, {lift_z:.3f})")
        if not self.move_tool([tx, ty, lift_z], n_seg=10, log=log):
            log("[result] 抬升失败")
            self.env.carry_off()
            self.env.holding = False
            return False, log_lines

        if self.env.carry_mode == "physical":
            final_state = self.env.grasp_state(target_color)
            final_rel = np.asarray(final_state["relative_pos"], dtype=float)
            left, right = self._finger_contact_flags(final_state)
            still_held = (not final_state["floor_contact"] and left and right and
                          float(np.linalg.norm(final_rel - probe_rel)) < 0.012)
            if not still_held:
                log("[result] 纯接触模式在完整抬升中失去稳定夹持")
                self.env.carry_off()
                self.set_gripper(0.0, wait_steps=120)
                return False, log_lines
        return held, log_lines

    # ---------- 高层任务：转运并放置 ----------
    def place(self, place_xy, target_color):
        """把夹着的方块转运到放置区并放下。返回 (成功与否, 日志)。"""
        log_lines = []
        log = lambda msg: log_lines.append(msg)
        px, py = place_xy[0], place_xy[1]
        if self.env.carry_offset() is None:
            log("[result] 未检测到携带的方块，无法放置")
            return False, log_lines

        # 转运/放置前先让场景稳定。
        self.env.step(STABILIZE_STEPS)

        cur = self.env.tool_pos()
        base_before_place = self.env.arm_base_world()
        log(f"[check] 放置前工具半径 {np.linalg.norm(cur[:2] - base_before_place[:2]):.3f}m，"
            f"底盘航向 {np.degrees(self.env.chassis_yaw()):.1f}°，"
            f"臂底座角 {np.degrees(self.env.qpos_arm()[0]):.1f}°")
        log(f"[move] 转运至放置区上方 ({px:.3f}, {py:.3f}, {LIFT_Z:.3f})")
        if not self.move_xy(cur[0], cur[1], px, py, LIFT_Z, log=log):
            log("[result] 转运不可达")
            return False, log_lines

        # grip_site 与物块中心重合，把中心降到盘面 + 半边长后再松爪。
        place_z = PLACE_DISC_TOP + BLOCK_HALF + PLACE_RELEASE_CLEARANCE
        log(f"[move] 下降至放置高度 ({px:.3f}, {py:.3f}, {place_z:.3f})")
        if not self.move_tool([px, py, place_z], n_seg=6, log=log,
                              tol=PLACE_MOVE_TOL):
            log("[result] 放置点不可达")
            return False, log_lines

        pre_release = self.env.block_pos(target_color)
        log(f"[check] 释放前方块 ({pre_release[0]:.3f}, {pre_release[1]:.3f}, {pre_release[2]:.3f})")
        self.env.carry_off()
        log("[carry] 在盘面上方解除携带")
        log("[gripper] 张开释放")
        self.set_gripper(0.0, wait_steps=300)
        after_release = self.env.block_pos(target_color)
        log(f"[check] 松爪后方块 ({after_release[0]:.3f}, {after_release[1]:.3f}, {after_release[2]:.3f})")

        # 先垂直离开方块，再水平回位；斜向回位会用手指把已放好的方块扫走。
        log("[move] 竖直抬起夹爪，离开放置区")
        if not self.move_tool([px, py, LIFT_Z], n_seg=6, log=log):
            log("[result] 释放后抬升失败")
            return False, log_lines

        # 回导航驻车位：夹爪先竖直离开方块，再收至车头前方0.22 m。
        # 该姿态落在四轮支承多边形上方，可恢复近似对称轮载；0.30 m
        # 的旧姿态会让近航点原地转向产生明显中心漂移。
        base = self.env.arm_base_world()
        _, yaw = self.env.chassis_pose()
        front = np.array([np.cos(yaw), np.sin(yaw)])
        safety = base[:2] + CARRY_FRONT * front
        log(f"[move] 回安全位")
        current = self.env.tool_pos()
        retracted = self.move_xy(current[0], current[1],
                                 safety[0], safety[1], 0.24, log=log)
        actual_radius = float(np.linalg.norm(
            self.env.tool_pos()[:2] - self.env.arm_base_world()[:2]))
        retract_ok = bool(retracted and actual_radius <= CARRY_FRONT + 0.035)
        if not retract_ok:
            log(f"[result] 放置完成但机械臂未可靠收回，工具半径 "
                f"{actual_radius:.3f}m")

        final = self.env.block_pos(target_color)
        dist = float(np.hypot(final[0] - px, final[1] - py))
        zone = self.env.place_pos()
        zone_dist = float(np.hypot(final[0] - zone[0], final[1] - zone[1]))
        on_zone = final[2] < PLACE_DISC_TOP + 0.08
        success = (dist < PLACE_TARGET_TOL and
                   zone_dist < PLACE_SUCCESS_RADIUS and on_zone and retract_ok)
        log(f"[result] 方块最终位置 ({final[0]:.3f}, {final[1]:.3f}, {final[2]:.3f})")
        log(f"[result] 距指定落点 {dist:.3f} m → {'成功' if success else '失败'}")
        return success, log_lines
