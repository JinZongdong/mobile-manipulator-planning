"""导航模块：障碍栅格、A* 路径规划与四轮物理底盘路径跟踪。"""
import heapq
import time
from dataclasses import replace

import numpy as np

from config import (GRIPPER_MAX_TRAVEL, MAP_RES, MAP_XYMAX, MAP_XYMIN,
                    LOADED_FORWARD_TURN_LIMIT_RPS,
                    LOADED_FULL_EXTENSION_TURN_LIMIT_RPS,
                    OBS, OBS_INFLATE, ROBOT_RADIUS, TASK_TURN_LIMIT_RPS)

# 导航运动参数
ARRIVE_TOL = 0.04        # 连续/旧跟踪器的中间航点容差
GOAL_TOL = 0.020         # 单点闭环精调目标，用于独立控制精度验收
STOPGO_PATH_TOL = 0.050  # 0.42m滑移转向底盘执行离散路径的停车带
TURN_BIAS = 0.15         # 偏差超过约8.6度时停车原地对准；小偏差行进中修正
NAV_TIMEOUT = 60.0       # 单段导航超时（秒）
TURN_EQUIV_M = 0.12      # 规划代价：每转 1 rad 折算的行驶距离；三档实跑后保留
LATTICE_RES = 0.04       # 状态格点位置分辨率；比碰撞栅格粗，控制搜索规模
LATTICE_HEADINGS = 32    # 11.25°/档，兼顾转向连续性与计算量
LATTICE_STEP = 0.10      # 前进运动原语长度（m）


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class GridMap:
    """工作区栅格地图：障碍膨胀后做 A*。"""

    def __init__(self, mechanics=None):
        xmin, ymin = MAP_XYMIN
        xmax, ymax = MAP_XYMAX
        self.res = MAP_RES
        self.xmin, self.ymin = xmin, ymin
        self.xmax, self.ymax = xmax, ymax
        self.nx = int(round((xmax - xmin) / self.res)) + 1
        self.ny = int(round((ymax - ymin) / self.res)) + 1
        self.grid = np.zeros((self.nx, self.ny), dtype=bool)
        self.dynamic_obstacles = []
        self.mechanics = mechanics
        self._plan_cache = {}
        self.last_plan_info = {}
        self._build()

    def set_mechanics(self, mechanics):
        """更新规划用整车力学快照，并使旧路径缓存失效。"""
        old = None if self.mechanics is None else self.mechanics.signature
        new = None if mechanics is None else mechanics.signature
        self.mechanics = mechanics
        if old != new:
            self._plan_cache.clear()

    def _resample_path(self, path, spacing=0.25):
        """从原始路径选可直达的稀疏航点，始终保留终点。"""
        if len(path) <= 2:
            return path

        def clear_segment(a, b):
            dist = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            n = max(1, int(np.ceil(dist / (self.res / 2))))
            # 稀疏航点会让跟踪误差在拐角处切入紧贴障碍的栅格。
            # 只有线段及周围一圈栅格都空闲时才允许跳过原始 A* 航点。
            for k in range(n + 1):
                x = a[0] + (b[0] - a[0]) * k / n
                y = a[1] + (b[1] - a[1]) * k / n
                # 栅格本身已含40 mm安全膨胀；再检查半格(10 mm)跟踪走廊，
                # 既保留误差余量，也避免A*的2 cm锯齿被保留成几十个航点。
                corridor = 0.5 * self.res
                if any(not self.free(x + dx, y + dy)
                       for dx in (-corridor, 0.0, corridor)
                       for dy in (-corridor, 0.0, corridor)):
                    return False
            return True

        chosen = [path[0]]
        anchor = 0
        while anchor < len(path) - 1:
            farthest = anchor + 1
            straight = True
            previous_step = None
            for j in range(anchor + 1, len(path)):
                if np.hypot(path[j][0] - path[anchor][0],
                            path[j][1] - path[anchor][1]) > spacing:
                    break
                step = (round((path[j][0] - path[j - 1][0]) / self.res),
                        round((path[j][1] - path[j - 1][1]) / self.res))
                if previous_step is not None and step != previous_step:
                    straight = False
                previous_step = step
                # A* 上连续同方向的格点本来就是可通行直线；靠障碍时也应
                # 合并，否则 2 cm 航点小于到达容差，会被控制器直接跳过。
                if straight or clear_segment(path[anchor], path[j]):
                    farthest = j
            chosen.append(path[farthest])
            anchor = farthest
        return chosen

    def _build(self):
        """障碍按「车半径 + 安全距」膨胀：矩形本体，保守且不过度。"""
        r = ROBOT_RADIUS + OBS_INFLATE
        for ox, oy, hw, hh in OBS:
            i0 = max(0, int((ox - hw - r - self.xmin) / self.res))
            i1 = min(self.nx - 1, int((ox + hw + r - self.xmin) / self.res))
            j0 = max(0, int((oy - hh - r - self.ymin) / self.res))
            j1 = min(self.ny - 1, int((oy + hh + r - self.ymin) / self.res))
            cx = (ox - self.xmin) / self.res
            cy = (oy - self.ymin) / self.res
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    # 矩形膨胀（车中心不能进入障碍+车半径的范围）
                    if abs(i - cx) <= hw / self.res + r / self.res and \
                       abs(j - cy) <= hh / self.res + r / self.res:
                        self.grid[i, j] = True

    def clear_dynamic(self):
        """清除动态障碍（方块等），仅保留固定障碍。导航前重建用。"""
        self.grid[:] = False
        self.dynamic_obstacles.clear()
        self._plan_cache.clear()
        self._build()

    def add_obstacles(self, obstacles):
        """把动态障碍加入栅格：每个 (x, y, radius)，按圆形 + 车半径膨胀。

        obstacles: 可迭代的 (ox, oy, radius) 或 (ox, oy, radius, name)，包括尚未拾取的目标方块。
        """
        self._plan_cache.clear()
        r = ROBOT_RADIUS + OBS_INFLATE
        for ox, oy, radius, *_ in obstacles:
            self.dynamic_obstacles.append((float(ox), float(oy), float(radius)))
            rr = float(radius) + r
            i0 = max(0, int((ox - rr - self.xmin) / self.res))
            i1 = min(self.nx - 1, int((ox + rr - self.xmin) / self.res))
            j0 = max(0, int((oy - rr - self.ymin) / self.res))
            j1 = min(self.ny - 1, int((oy + rr - self.ymin) / self.res))
            cx = (ox - self.xmin) / self.res
            cy = (oy - self.ymin) / self.res
            r_cell = rr / self.res
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    if (i - cx) ** 2 + (j - cy) ** 2 <= r_cell * r_cell:
                        self.grid[i, j] = True

    def to_xy(self, i: int, j: int):
        return self.xmin + i * self.res, self.ymin + j * self.res

    def to_idx(self, x: float, y: float):
        i = int(round((x - self.xmin) / self.res))
        j = int(round((y - self.ymin) / self.res))
        return max(0, min(self.nx - 1, i)), max(0, min(self.ny - 1, j))

    def free(self, x: float, y: float) -> bool:
        if not (self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax):
            return False
        i, j = self.to_idx(x, y)
        return not self.grid[i, j]

    def physical_clearance(self, x: float, y: float) -> float:
        """车中心到障碍实体的剩余净空；仅用于从保守膨胀区向外脱离。"""
        clearance = float("inf")
        for ox, oy, hw, hh in OBS:
            dx = max(abs(x - ox) - hw, 0.0)
            dy = max(abs(y - oy) - hh, 0.0)
            clearance = min(clearance, float(np.hypot(dx, dy)) - ROBOT_RADIUS)
        for ox, oy, radius in self.dynamic_obstacles:
            # 0.10 m 是已放方块的规划保护圈；其实际实体半径约 0.05 m。
            clearance = min(clearance, float(np.hypot(x - ox, y - oy)) -
                            min(radius, 0.05) - ROBOT_RADIUS)
        return clearance

    def _escape_blocked_start(self, start_xy, goal_xy):
        """起点只落在安全膨胀带时，找一条实体仍有净空的短出口。"""
        sx, sy = map(float, start_xy)
        start_clearance = self.physical_clearance(sx, sy)
        # 栅格安全带可以被已放物体动态覆盖；只要车辆没有实际几何穿透，
        # 允许它沿净空增大的方向退出。负5 mm容差吸收圆形车体近似误差。
        if start_clearance < -0.005:
            return None
        # 保守膨胀圈不是实体障碍。朝八个方向寻找最短的安全出口，再比较
        # "出圈 + 到终点"的整条路线。只选最近出口会把车引到障碍物另一侧，
        # 造成工位旁的红块放好后绕整个场地找蓝块。
        options = []
        for angle in np.arange(8) * (np.pi / 4.0):
            direction = np.array([np.cos(angle), np.sin(angle)])
            previous_clearance = start_clearance
            for dist in np.arange(0.01, 0.401, 0.01):
                xy = (float(sx + dist * direction[0]),
                      float(sy + dist * direction[1]))
                clearance = self.physical_clearance(*xy)
                if (clearance < -0.005 or
                        clearance < previous_clearance - 0.002):
                    break
                previous_clearance = max(previous_clearance, clearance)
                if not self.free(*xy):
                    continue
                rest = self.astar(xy, goal_xy)
                if rest is not None:
                    points = np.asarray(rest, dtype=float)
                    length = (dist + float(np.linalg.norm(
                        np.diff(points, axis=0), axis=1).sum()))
                    options.append((length, [(sx, sy)] + rest))
                break
        return min(options, key=lambda item: item[0])[1] if options else None

    def astar(self, start_xy, goal_xy):
        """A*：8 邻域、欧氏代价与启发式。返回世界坐标航点列表或 None。"""
        if not (self.xmin <= start_xy[0] <= self.xmax and
                self.ymin <= start_xy[1] <= self.ymax and
                self.xmin <= goal_xy[0] <= self.xmax and
                self.ymin <= goal_xy[1] <= self.ymax):
            return None
        si, sj = self.to_idx(*start_xy)
        gi, gj = self.to_idx(*goal_xy)
        if self.grid[gi, gj]:
            return None
        if self.grid[si, sj]:
            return self._escape_blocked_start(start_xy, goal_xy)

        start, goal = (si, sj), (gi, gj)
        open_heap = [(0.0, start)]
        g_cost = {start: 0.0}
        came_from = {}

        def h(i, j):
            return float(np.hypot(i - gi, j - gj)) * self.res

        def clearance_cost(i, j):
            """软性远离障碍边界，给真实轮地跟踪误差留下可执行余量。

            占用栅格已包含车体半径和4 cm硬安全距；这里不再封死窄路，
            只对距离占用格1--2格的节点加代价。A*仍可在没有替代路线时
            经过窄通道，但有空间时会自动多留约2--4 cm控制余量。
            """
            for radius, penalty in ((1, 0.080), (2, 0.020)):
                i0, i1 = max(0, i - radius), min(self.nx, i + radius + 1)
                j0, j1 = max(0, j - radius), min(self.ny, j + radius + 1)
                if bool(np.any(self.grid[i0:i1, j0:j1])):
                    return penalty
            return 0.0

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == goal:
                # 回溯路径
                path = []
                node = goal
                while node in came_from:
                    path.append(node)
                    node = came_from[node]
                path.append(start)
                path.reverse()
                return [self.to_xy(i, j) for i, j in path]
            ci, cj = cur
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1),
                           (1, 1), (1, -1), (-1, 1), (-1, -1)):
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < self.nx and 0 <= nj < self.ny):
                    continue
                if self.grid[ni, nj]:
                    continue
                # 对角移动不允许擦障碍角：两个正交邻格必须都自由
                if di != 0 and dj != 0:
                    if self.grid[ci + di, cj] or self.grid[ci, cj + dj]:
                        continue
                step = self.res if di == 0 or dj == 0 else self.res * np.sqrt(2.0)
                cand = g_cost[cur] + step + clearance_cost(ni, nj)
                if cand < g_cost.get((ni, nj), np.inf):
                    g_cost[(ni, nj)] = cand
                    came_from[(ni, nj)] = cur
                    f = cand + h(ni, nj)
                    heapq.heappush(open_heap, (f, (ni, nj)))
        return None

    def astar_stable(self, start_xy, goal_xy, start_yaw: float,
                     max_expansions: int = 250000):
        """八航向A*：把转向动作和低阶力学约束直接放入栅格搜索。"""
        if self.mechanics is None:
            raise ValueError("astar_stable需要MechanicsProfile")
        if not (self.xmin <= start_xy[0] <= self.xmax and
                self.ymin <= start_xy[1] <= self.ymax and
                self.xmin <= goal_xy[0] <= self.xmax and
                self.ymin <= goal_xy[1] <= self.ymax):
            return None
        si, sj = self.to_idx(*start_xy)
        gi, gj = self.to_idx(*goal_xy)
        if self.grid[gi, gj]:
            return None
        if self.grid[si, sj]:
            escaped = self._escape_blocked_start(start_xy, goal_xy)
            if escaped is None:
                return None
            assessment = self.mechanics.assess_route(escaped, start_yaw)
            self.last_plan_info = {
                "planner": "stable_escape", "expanded": None,
                "cost": None if not assessment["feasible"] else
                self.route_cost(escaped, start_yaw),
                "mechanics_rejections": 0,
                "route_mechanics": assessment,
            }
            return escaped if assessment["feasible"] else None

        moves = ((1, 0), (1, 1), (0, 1), (-1, 1),
                 (-1, 0), (-1, -1), (0, -1), (1, -1))
        angles = np.arange(8, dtype=float) * (np.pi / 4.0)
        start_heading = int(round((_wrap_angle(start_yaw) % (2 * np.pi)) /
                                  (np.pi / 4.0))) % 8
        start = (si, sj, start_heading)
        open_heap = [(0.0, 0.0, start)]
        g_cost = {start: 0.0}
        parent = {}
        reached = None
        expansions = 0
        mechanics_rejections = 0
        primitive_cache = {}

        def assess(distance, delta_yaw, pivot):
            key = (round(float(distance), 6), round(float(delta_yaw), 6), bool(pivot))
            if key not in primitive_cache:
                primitive_cache[key] = self.mechanics.assess_primitive(
                    distance, delta_yaw, pivot=pivot)
            return primitive_cache[key]

        while open_heap and expansions < max_expansions:
            _, queued, current = heapq.heappop(open_heap)
            current_cost = g_cost.get(current)
            if current_cost is None or queued > current_cost + 1e-12:
                continue
            ci, cj, heading_index = current
            if (ci, cj) == (gi, gj):
                reached = current
                break
            expansions += 1
            for next_heading, (di, dj) in enumerate(moves):
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < self.nx and 0 <= nj < self.ny):
                    continue
                if self.grid[ni, nj]:
                    continue
                if di and dj and (self.grid[ci + di, cj] or self.grid[ci, cj + dj]):
                    continue
                distance = self.res if di == 0 or dj == 0 else self.res * np.sqrt(2.0)
                delta_yaw = _wrap_angle(angles[next_heading] - angles[heading_index])
                pivot = None if abs(delta_yaw) < 1e-9 else assess(
                    0.0, delta_yaw, True)
                drive = assess(distance, 0.0, False)
                if (pivot is not None and not pivot.feasible) or not drive.feasible:
                    mechanics_rejections += 1
                    continue
                step_cost = (distance + TURN_EQUIV_M * abs(delta_yaw) +
                             (0.0 if pivot is None else pivot.risk_cost) +
                             drive.risk_cost)
                next_state = (ni, nj, next_heading)
                candidate = current_cost + step_cost
                if candidate + 1e-12 >= g_cost.get(next_state, float("inf")):
                    continue
                g_cost[next_state] = candidate
                parent[next_state] = current
                heuristic = float(np.hypot(ni - gi, nj - gj)) * self.res
                heapq.heappush(open_heap, (candidate + heuristic,
                                          candidate, next_state))

        if reached is None:
            self.last_plan_info = {"planner": "stable", "expanded": expansions,
                                   "cost": None,
                                   "mechanics_rejections": mechanics_rejections}
            return None
        states = [reached]
        while states[-1] != start:
            states.append(parent[states[-1]])
        states.reverse()
        path = [start_xy]
        path.extend(self.to_xy(state[0], state[1]) for state in states[1:])
        if np.hypot(path[-1][0] - goal_xy[0], path[-1][1] - goal_xy[1]) > 1e-6:
            path.append(tuple(float(v) for v in goal_xy))
        route_mechanics = self.mechanics.assess_route(
            self._resample_path(path, spacing=0.18), start_yaw)
        self.last_plan_info = {
            "planner": "stable", "expanded": expansions,
            "cost": float(g_cost[reached]), "states": len(states),
            "mechanics_rejections": mechanics_rejections,
            "route_mechanics": route_mechanics,
        }
        return path

    def astar_uncertainty(self, start_xy, goal_xy, start_yaw: float,
                          constraint_mode: str = "full",
                          max_expansions: int = 80000):
        """U-B4快速搜索：4 cm多分辨率走廊 + 单侧不确定性约束。

        ``constraint_mode='full'``同时约束轮载、摩擦、滑移和悬架；
        ``'load_only'``实现基于支撑轮载/ZMP思想的强力学基线。几何A*只
        提供搜索走廊，不决定最终路线；走廊无解时自动退回全图搜索。
        启发式权重1.08，用有界次优换取在线计算速度。
        """
        if self.mechanics is None:
            raise ValueError("不确定性力学规划器需要MechanicsProfile")
        if constraint_mode not in ("full", "load_only"):
            raise ValueError(f"未知约束模式: {constraint_mode}")
        start_xy = tuple(float(v) for v in start_xy)
        goal_xy = tuple(float(v) for v in goal_xy)
        if not (self.xmin <= goal_xy[0] <= self.xmax and
                self.ymin <= goal_xy[1] <= self.ymax and self.free(*goal_xy)):
            return None
        if not self.free(*start_xy):
            escaped = self._escape_blocked_start(start_xy, goal_xy)
            if escaped is None:
                return None
            recommended_speed_scale = 1.0
            route = self.mechanics.assess_route(escaped, start_yaw)
            if constraint_mode == "full" and not route["feasible"]:
                for scale in (.85, .70, .55, .40):
                    scaled = replace(
                        self.mechanics,
                        nominal_speed_mps=self.mechanics.nominal_speed_mps * scale,
                        nominal_turn_rate_rps=self.mechanics.nominal_turn_rate_rps * scale)
                    candidate = scaled.assess_route(escaped, start_yaw)
                    if candidate["feasible"]:
                        route = candidate
                        recommended_speed_scale = scale
                        break
            accepted = (route["feasible"] if constraint_mode == "full" else
                        route["max_utilization_components"]["wheel_load"] <= 1.0)
            self.last_plan_info = {
                "planner": "ustable_escape" if constraint_mode == "full" else "zmp_escape",
                "expanded": None, "cost": None,
                "mechanics_rejections": 0, "route_mechanics": route,
                "accepted": bool(accepted), "heuristic_weight": 1.08,
                "recommended_speed_scale": float(recommended_speed_scale),
            }
            return escaped if accepted else None

        coarse_res = 0.04
        heading_step = np.pi / 4.0
        moves = ((1, 0), (1, 1), (0, 1), (-1, 1),
                 (-1, 0), (-1, -1), (0, -1), (1, -1))
        angles = np.arange(8, dtype=float) * heading_step
        max_ix = int(round((self.xmax - self.xmin) / coarse_res))
        max_iy = int(round((self.ymax - self.ymin) / coarse_res))

        def state_xy(state):
            return (self.xmin + state[0] * coarse_res,
                    self.ymin + state[1] * coarse_res)

        def state_from(xy, heading):
            return (int(round((xy[0] - self.xmin) / coarse_res)),
                    int(round((xy[1] - self.ymin) / coarse_res)), heading % 8)

        def clear_segment(a, b):
            distance = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            samples = max(2, int(np.ceil(distance / (self.res / 2.0))))
            return all(self.free(a[0] + (b[0] - a[0]) * k / samples,
                                 a[1] + (b[1] - a[1]) * k / samples)
                       for k in range(1, samples + 1))

        start_heading = int(round((_wrap_angle(start_yaw) % (2 * np.pi)) /
                                  heading_step)) % 8
        start = state_from(start_xy, start_heading)
        goal_cell = state_from(goal_xy, 0)[:2]
        reference = self.astar(start_xy, goal_xy)
        corridor = None
        if reference:
            corridor = set()
            radius_cells = int(np.ceil(0.20 / coarse_res))
            for point in reference:
                ci, cj = state_from(point, 0)[:2]
                for di in range(-radius_cells, radius_cells + 1):
                    for dj in range(-radius_cells, radius_cells + 1):
                        if di * di + dj * dj <= radius_cells * radius_cells:
                            corridor.add((ci + di, cj + dj))
            corridor.add(start[:2])
            corridor.add(goal_cell)

        primitive_cache = {}
        adaptive_cache = {}

        def assess(distance, delta_yaw, pivot):
            key = (round(float(distance), 6), round(float(delta_yaw), 6), bool(pivot))
            if key not in primitive_cache:
                primitive_cache[key] = self.mechanics.assess_primitive(
                    distance, delta_yaw, pivot=pivot)
            return primitive_cache[key]

        def assess_adaptive(distance, delta_yaw, pivot):
            key = (round(float(distance), 6), round(float(delta_yaw), 6), bool(pivot))
            if key not in adaptive_cache:
                adaptive_cache[key] = self.mechanics.fastest_feasible_primitive(
                    distance, delta_yaw, pivot=pivot)
            return adaptive_cache[key]

        expanded_total = 0
        rejected_total = 0
        solved = None
        used_corridor = False
        for allowed in ((corridor, None) if corridor is not None else (None,)):
            open_heap = [(0.0, 0.0, start)]
            g_cost = {start: 0.0}
            parent = {}
            edge_speed_scale = {}
            reached = None
            expansions = 0
            rejections = 0
            while open_heap and expansions < max_expansions:
                _, queued, current = heapq.heappop(open_heap)
                current_cost = g_cost.get(current)
                if current_cost is None or queued > current_cost + 1e-12:
                    continue
                ci, cj, heading = current
                if (ci, cj) == goal_cell:
                    reached = current
                    break
                expansions += 1
                current_xy = state_xy(current)
                for next_heading, (di, dj) in enumerate(moves):
                    ni, nj = ci + di, cj + dj
                    if not (0 <= ni <= max_ix and 0 <= nj <= max_iy):
                        continue
                    if allowed is not None and (ni, nj) not in allowed:
                        continue
                    next_xy = (self.xmin + ni * coarse_res,
                               self.ymin + nj * coarse_res)
                    if not clear_segment(current_xy, next_xy):
                        continue
                    distance = coarse_res if di == 0 or dj == 0 else coarse_res * np.sqrt(2.0)
                    delta_yaw = _wrap_angle(angles[next_heading] - angles[heading])
                    if constraint_mode == "full":
                        pivot_result = (None if abs(delta_yaw) < 1e-9 else
                                        assess_adaptive(0.0, delta_yaw, True))
                        drive_result = assess_adaptive(distance, 0.0, False)
                        adaptive_results = ([drive_result] if pivot_result is None else
                                            [pivot_result, drive_result])
                        primitive_results = [item for _, item in adaptive_results]
                        step_speed_scale = min(scale for scale, _ in adaptive_results)
                        accepted = all(item.feasible for item in primitive_results)
                        mechanics_cost = sum(item.risk_cost + .01 * item.duration_s
                                             for item in primitive_results)
                    else:
                        pivot_assessment = (None if abs(delta_yaw) < 1e-9 else
                                            assess(0.0, delta_yaw, True))
                        drive_assessment = assess(distance, 0.0, False)
                        primitive_results = ([drive_assessment]
                                             if pivot_assessment is None else
                                             [pivot_assessment, drive_assessment])
                        step_speed_scale = 1.0
                        accepted = all(item.static.feasible and
                                       item.utilization_components["wheel_load"] <= 1.0 + 1e-12
                                       for item in primitive_results)
                        mechanics_cost = sum(
                            self.mechanics.nominal_speed_mps * item.duration_s *
                            item.utilization_components["wheel_load"] ** 2 +
                            0.002 * item.mechanical_work_proxy_j
                            for item in primitive_results)
                    if not accepted:
                        rejections += 1
                        continue
                    step_cost = (distance + TURN_EQUIV_M * abs(delta_yaw) +
                                 mechanics_cost)
                    nxt = (ni, nj, next_heading)
                    candidate = current_cost + step_cost
                    if candidate + 1e-12 >= g_cost.get(nxt, float("inf")):
                        continue
                    g_cost[nxt] = candidate
                    parent[nxt] = current
                    edge_speed_scale[nxt] = step_speed_scale
                    heuristic = 1.08 * float(np.hypot(ni - goal_cell[0],
                                                      nj - goal_cell[1])) * coarse_res
                    heapq.heappush(open_heap, (candidate + heuristic, candidate, nxt))
            expanded_total += expansions
            rejected_total += rejections
            if reached is not None:
                solved = (reached, parent, g_cost, edge_speed_scale,
                          allowed is not None)
                used_corridor = allowed is not None
                break

        planner_name = "ustable" if constraint_mode == "full" else "zmp"
        if solved is None:
            self.last_plan_info = {
                "planner": planner_name, "expanded": expanded_total, "cost": None,
                "mechanics_rejections": rejected_total, "heuristic_weight": 1.08,
                "coarse_resolution_m": coarse_res,
            }
            return None
        reached, parent, g_cost, edge_speed_scale, _ = solved
        states = [reached]
        while states[-1] != start:
            states.append(parent[states[-1]])
        states.reverse()
        recommended_speed_scale = min(
            (edge_speed_scale[state] for state in states[1:]), default=1.0)
        path = [start_xy]
        path.extend(state_xy(state) for state in states[1:])
        if np.hypot(path[-1][0] - goal_xy[0], path[-1][1] - goal_xy[1]) > 1e-6:
            if not clear_segment(path[-1], goal_xy):
                self.last_plan_info = {
                    "planner": planner_name, "expanded": expanded_total,
                    "cost": None, "mechanics_rejections": rejected_total,
                    "heuristic_weight": 1.08, "coarse_resolution_m": coarse_res,
                    "failure_reason": "final_segment_blocked",
                }
                return None
            path.append(goal_xy)
        route_profile = (replace(
            self.mechanics,
            nominal_speed_mps=self.mechanics.nominal_speed_mps * recommended_speed_scale,
            nominal_turn_rate_rps=(self.mechanics.nominal_turn_rate_rps *
                                   recommended_speed_scale))
                         if constraint_mode == "full" else self.mechanics)
        route = route_profile.assess_route(path, start_yaw)
        accepted = (route["feasible"] if constraint_mode == "full" else
                    route["max_utilization_components"]["wheel_load"] <= 1.0 + 1e-12)
        self.last_plan_info = {
            "planner": planner_name, "expanded": expanded_total,
            "cost": float(g_cost[reached]), "states": len(states),
            "mechanics_rejections": rejected_total, "route_mechanics": route,
            "uncertainty_enabled": bool(self.mechanics.uncertainty_enabled),
            "uncertainty_confidence": float(self.mechanics.uncertainty_confidence),
            "heuristic_weight": 1.08, "coarse_resolution_m": coarse_res,
            "corridor_used": bool(used_corridor), "accepted": bool(accepted),
            "recommended_speed_scale": float(recommended_speed_scale),
        }
        return path if accepted else None

    def astar_se2(self, start_xy, goal_xy, start_yaw: float,
                  goal_yaw=None, max_expansions: int = 180000,
                  enforce_mechanics: bool = False, planner_label: str = "lattice"):
        """适用于滑移转向底盘的SE(2)状态格点搜索。

        状态包含位置和车头方向；运动原语由直行、小/中曲率圆弧和原地转向
        构成。输出仍是世界坐标路径，供现有物理轮速跟踪器执行。
        """
        start_xy = tuple(float(v) for v in start_xy)
        goal_xy = tuple(float(v) for v in goal_xy)
        if not (self.xmin <= goal_xy[0] <= self.xmax and
                self.ymin <= goal_xy[1] <= self.ymax and self.free(*goal_xy)):
            return None
        if not self.free(*start_xy):
            # 工位膨胀圈内的起点先沿既有安全出口脱离；下一轮会从自由区
            # 重新进行带航向规划。
            return self._escape_blocked_start(start_xy, goal_xy)

        heading_step = 2.0 * np.pi / LATTICE_HEADINGS

        def heading_index(yaw):
            return int(round((_wrap_angle(yaw) % (2.0 * np.pi)) / heading_step)) % LATTICE_HEADINGS

        def state_xy(state):
            ix, iy, _ = state
            return self.xmin + ix * LATTICE_RES, self.ymin + iy * LATTICE_RES

        def state_from(x, y, hk):
            ix = int(round((x - self.xmin) / LATTICE_RES))
            iy = int(round((y - self.ymin) / LATTICE_RES))
            return ix, iy, hk % LATTICE_HEADINGS

        max_ix = int(round((self.xmax - self.xmin) / LATTICE_RES))
        max_iy = int(round((self.ymax - self.ymin) / LATTICE_RES))
        start = state_from(start_xy[0], start_xy[1], heading_index(start_yaw))
        target_h = None if goal_yaw is None else heading_index(goal_yaw)
        # Heap stores the g value that produced each entry.  Without it, an old
        # high-cost entry for an already improved state is expanded again and
        # makes repeated parking searches several times slower.
        open_heap = [(0.0, 0.0, start)]
        g_cost = {start: 0.0}
        parent = {}
        expansions = 0
        mechanics_rejections = 0
        min_predicted_load = 1.0
        max_friction_utilization = 0.0
        reached = None

        while open_heap and expansions < max_expansions:
            _, queued_cost, cur = heapq.heappop(open_heap)
            cur_cost = g_cost.get(cur)
            if cur_cost is None or queued_cost > cur_cost + 1e-12:
                continue
            x, y = state_xy(cur)
            hk = cur[2]
            yaw = hk * heading_step
            goal_dist = float(np.hypot(goal_xy[0] - x, goal_xy[1] - y))
            heading_ok = (target_h is None or
                          min((hk - target_h) % LATTICE_HEADINGS,
                              (target_h - hk) % LATTICE_HEADINGS) <= 1)
            if goal_dist <= 0.075 and heading_ok:
                reached = cur
                break
            expansions += 1

            transitions = []
            # 前进圆弧：dk对应该原语内的航向变化，平均航向积分位置。
            for dk in (-2, -1, 0, 1, 2):
                dtheta = dk * heading_step
                mid = yaw + 0.5 * dtheta
                nx = x + LATTICE_STEP * np.cos(mid)
                ny = y + LATTICE_STEP * np.sin(mid)
                transitions.append((nx, ny, hk + dk, LATTICE_STEP,
                                    dtheta, False))
            # 原地旋转保留作脱困，但代价高于连续圆弧。
            for dk in (-1, 1):
                transitions.append((x, y, hk + dk, 0.0,
                                    dk * heading_step, True))

            for nx, ny, nh, distance, dtheta, pivot in transitions:
                if not (self.xmin <= nx <= self.xmax and
                        self.ymin <= ny <= self.ymax):
                    continue
                samples = max(2, int(np.ceil(max(distance, 0.02) / (self.res / 2))))
                collision = False
                for s in range(1, samples + 1):
                    u = s / samples
                    if pivot:
                        sx, sy = x, y
                    else:
                        syaw = yaw + 0.5 * dtheta * u
                        sx = x + distance * u * np.cos(syaw)
                        sy = y + distance * u * np.sin(syaw)
                    if not self.free(float(sx), float(sy)):
                        collision = True
                        break
                if collision:
                    continue
                nxt = state_from(nx, ny, nh)
                if not (0 <= nxt[0] <= max_ix and 0 <= nxt[1] <= max_iy):
                    continue
                turn_cost = TURN_EQUIV_M * abs(dtheta)
                curvature_cost = 0.025 * (abs(dtheta) / max(distance, 0.05)) ** 2 * max(distance, 0.05)
                step_cost = distance + turn_cost + curvature_cost
                if pivot:
                    step_cost += 0.12
                if enforce_mechanics and self.mechanics is not None:
                    assessment = self.mechanics.assess_primitive(
                        distance, dtheta, pivot=pivot)
                    if not assessment.feasible:
                        mechanics_rejections += 1
                        continue
                    min_predicted_load = min(min_predicted_load,
                                             assessment.min_load_fraction)
                    max_friction_utilization = max(
                        max_friction_utilization,
                        assessment.friction_utilization)
                    step_cost += assessment.risk_cost
                candidate = cur_cost + step_cost
                if candidate + 1e-12 >= g_cost.get(nxt, float("inf")):
                    continue
                g_cost[nxt] = candidate
                parent[nxt] = cur
                hx, hy = state_xy(nxt)
                heuristic = float(np.hypot(goal_xy[0] - hx, goal_xy[1] - hy))
                if target_h is not None:
                    bins = min((nxt[2] - target_h) % LATTICE_HEADINGS,
                               (target_h - nxt[2]) % LATTICE_HEADINGS)
                    heuristic += TURN_EQUIV_M * bins * heading_step
                heapq.heappush(open_heap, (candidate + heuristic, candidate, nxt))

        if reached is None:
            self.last_plan_info = {
                "planner": "stable" if enforce_mechanics else planner_label,
                "expanded": expansions, "cost": None,
                "mechanics_rejections": mechanics_rejections,
            }
            return None
        states = [reached]
        while states[-1] != start:
            states.append(parent[states[-1]])
        states.reverse()
        path = [start_xy]
        path.extend(state_xy(state) for state in states[1:])
        if np.hypot(path[-1][0] - goal_xy[0], path[-1][1] - goal_xy[1]) > 1e-6:
            path.append(goal_xy)
        self.last_plan_info = {
            "planner": "stable" if enforce_mechanics else planner_label,
            "expanded": expansions, "cost": float(g_cost[reached]),
            "states": len(states),
            "mechanics_rejections": mechanics_rejections,
            "predicted_min_load_fraction": float(min_predicted_load),
            "predicted_max_friction_utilization": float(max_friction_utilization),
        }
        return path

    def plan(self, start_xy, goal_xy, start_yaw=0.0, planner="astar", goal_yaw=None):
        key = (planner,
               round(float(start_xy[0]), 4), round(float(start_xy[1]), 4),
               round(float(goal_xy[0]), 4), round(float(goal_xy[1]), 4),
               round(float(start_yaw), 4),
               None if goal_yaw is None else round(float(goal_yaw), 4),
               None if self.mechanics is None else self.mechanics.signature)
        cached = self._plan_cache.get(key)
        if cached is not None:
            path, info = cached
            self.last_plan_info = dict(info)
            return list(path) if path is not None else None
        if planner == "stable":
            if self.mechanics is None:
                raise ValueError("stable规划器需要MechanicsProfile")
            path = self.astar_stable(start_xy, goal_xy, start_yaw)
        elif planner in ("ustable", "zmp"):
            if self.mechanics is None:
                raise ValueError(f"{planner}规划器需要MechanicsProfile")
            path = self.astar_uncertainty(
                start_xy, goal_xy, start_yaw,
                constraint_mode="full" if planner == "ustable" else "load_only")
        elif planner in ("lattice", "hybrid"):
            path = self.astar_se2(start_xy, goal_xy, start_yaw, goal_yaw=goal_yaw,
                                  planner_label=planner)
            if path is None:
                # Finite heading/position bins can miss a narrow but valid route.
                # Preserve geometric completeness with a documented fallback;
                # ordinary routes continue to use the SE(2) lattice.
                path = self.astar(start_xy, goal_xy)
                self.last_plan_info = {
                    "planner": f"{planner}_fallback_astar", "expanded": None,
                    "cost": None if path is None else self.route_cost(path, start_yaw),
                }
        else:
            path = self.astar(start_xy, goal_xy)
            self.last_plan_info = {"planner": "astar", "expanded": None,
                                   "cost": None if path is None else self.route_cost(path, start_yaw)}
        self._plan_cache[key] = (None if path is None else tuple(path), dict(self.last_plan_info))
        return path

    def route_cost(self, path, start_yaw: float) -> float:
        """计算行程、转向及可选力学风险代价，用于比较可达停车点。"""
        if not path:
            return float("inf")
        points = np.asarray(path, dtype=float)
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        length = float(steps.sum())
        if length < 1e-9:
            return 0.0
        # 在约 18cm 的空间尺度上评估航向；2cm A* 栅格的锯齿不是
        # 底盘要执行的独立转弯，逐格计罚会严重高估窄通道路线。
        distances = np.concatenate(([0.0], np.cumsum(steps)))
        samples = np.linspace(0.0, length, max(2, int(np.ceil(length / 0.18)) + 1))
        coarse = np.column_stack([
            np.interp(samples, distances, points[:, dim]) for dim in (0, 1)
        ])
        cost = length
        heading = float(start_yaw)
        for a, b in zip(coarse, coarse[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if np.hypot(dx, dy) < 1e-9:
                continue
            next_heading = float(np.arctan2(dy, dx))
            cost += TURN_EQUIV_M * abs(_wrap_angle(next_heading - heading))
            heading = next_heading
        if self.mechanics is not None:
            assessment = self.mechanics.assess_route(coarse, start_yaw)
            if not assessment["feasible"]:
                return float("inf")
            cost += float(assessment["risk_cost"])
        return cost


class KinematicDriver:
    """物理差速底盘路径跟踪器：轮速反馈控制，导航时不直写车体位姿。

    四个接地轮没有转向节；左右轮速差通过接触与侧向滑移转动车身。
    实际转向中心会漂移，控制器持续读取车身姿态并修正航向。
    """

    def __init__(self, env, gmap: GridMap, tracking_mode: str = "stopgo",
                 planner_mode: str = "astar"):
        self.env = env
        self.gmap = gmap
        if tracking_mode not in ("legacy", "lookahead", "stopgo"):
            raise ValueError(f"未知路线跟踪器: {tracking_mode}")
        self.tracking_mode = tracking_mode
        if planner_mode not in ("astar", "lattice", "hybrid", "stable", "ustable", "zmp"):
            raise ValueError(f"未知规划器: {planner_mode}")
        self.planner_mode = planner_mode
        # 物理差速闭环参数；底盘转向有滑移，用姿态反馈抵消误差。
        self.K_LIN = 0.85          # 线速度增益：降低近目标过冲
        self.K_ANG = 1.8           # 原地转向比例增益（新轮地模型实测效率接近1）
        self.K_ANG_D = 0.38        # 航向角速度阻尼，抑制越过目标后的反复转圈
        self.MAX_LIN = 0.18        # 名义线速度上限（m/s）
        self.MAX_ANG = 0.75        # 名义角速度上限（rad/s）
        self.CTRL_EVERY = 10       # 每 10 物理步（20ms）更新一次轮速
        self.transport_speed_scale = 1.0  # 完整方法可按运输姿态降低速度
        self.planning_speed_scale = 1.0   # U-B4按不确定性约束选择的全路线速度档
        self.stable_linear_scale = 0.18 / self.MAX_LIN
        self.stable_turn_scale = 0.65 / self.MAX_ANG
        self.plan_records = []
        self.debug_motion = False
        self.last_motion_limit_state = None
        self.minimum_executed_turn_limit_rps = float("inf")

    def _arm_extension_ratio(self):
        """以当前工具水平伸距估算机械臂前伸程度（0=收拢，1=完全前伸）。"""
        reach = float(np.linalg.norm(
            (self.env.tool_pos() - self.env.arm_base_world())[:2]))
        return float(np.clip((reach - 0.21) / max(0.52 - 0.21, 1e-9), 0.0, 1.0))

    def _motion_limit_state(self, holding=None):
        if holding is None:
            holding = bool(getattr(self.env, "holding", False))
        payload_reader = getattr(self.env, "payload_mass", None)
        payload_mass = (float(payload_reader()) if callable(payload_reader) else
                        (0.05 if holding else 0.0))
        if holding:
            # 运输姿态选择和U-B4风险速度档是两个独立因子，均应真实作用
            # 到执行器上；旧版min合并会让0.85档在0.50上限附近失效。
            transport_scale = float(np.clip(self.transport_speed_scale, 0.0, 1.0))
            risk_scale = float(np.clip(self.planning_speed_scale, 0.0, 1.0))
            scale = transport_scale * risk_scale
            extension = self._arm_extension_ratio()
            if payload_mass > 1e-6:
                if extension <= 0.50:
                    posture_turn_limit = (TASK_TURN_LIMIT_RPS -
                                          (TASK_TURN_LIMIT_RPS -
                                           LOADED_FORWARD_TURN_LIMIT_RPS) *
                                          extension / 0.50)
                else:
                    posture_turn_limit = (LOADED_FORWARD_TURN_LIMIT_RPS -
                                          (LOADED_FORWARD_TURN_LIMIT_RPS -
                                           LOADED_FULL_EXTENSION_TURN_LIMIT_RPS) *
                                          (extension - 0.50) / 0.50)
            else:
                # 空载即使机械臂伸出也保留原任务上限；是否进一步降速由
                # 规划器的风险档决定，而不是把“holding”当作载荷代理。
                posture_turn_limit = TASK_TURN_LIMIT_RPS
            state = {
                "holding": True,
                "payload_mass_kg": payload_mass,
                "arm_extension_ratio": extension,
                "posture_turn_limit_rps": float(posture_turn_limit),
                "transport_speed_scale": transport_scale,
                "ub4_speed_scale": risk_scale,
                "linear_limit_mps": float(0.10 * scale),
                "turn_limit_rps": float(posture_turn_limit * scale),
            }
        elif self.planner_mode in ("stable", "ustable", "zmp"):
            state = {
                "holding": False,
                "payload_mass_kg": payload_mass,
                "arm_extension_ratio": self._arm_extension_ratio(),
                "posture_turn_limit_rps": TASK_TURN_LIMIT_RPS,
                "transport_speed_scale": 1.0,
                "ub4_speed_scale": float(self.planning_speed_scale),
                "linear_limit_mps": float(
                    self.MAX_LIN * self.stable_linear_scale *
                    self.planning_speed_scale),
                "turn_limit_rps": float(
                    self.MAX_ANG * self.stable_turn_scale *
                    self.planning_speed_scale),
            }
        else:
            state = {
                "holding": False,
                "payload_mass_kg": payload_mass,
                "arm_extension_ratio": self._arm_extension_ratio(),
                "posture_turn_limit_rps": self.MAX_ANG,
                "transport_speed_scale": 1.0,
                "ub4_speed_scale": 1.0,
                "linear_limit_mps": self.MAX_LIN,
                "turn_limit_rps": self.MAX_ANG,
            }
        self.last_motion_limit_state = state
        self.minimum_executed_turn_limit_rps = min(
            self.minimum_executed_turn_limit_rps, state["turn_limit_rps"])
        return state

    def nominal_motion_limits(self, holding=None):
        state = self._motion_limit_state(holding)
        return state["linear_limit_mps"], state["turn_limit_rps"]

    def planning_summary(self):
        mechanics = [record.get("route_mechanics") for record in self.plan_records
                     if record.get("route_mechanics")]
        components = ("wheel_load", "friction", "slip", "suspension_travel")
        return {
            "calls": len(self.plan_records),
            "failures": sum(record.get("path_found") is False
                            for record in self.plan_records),
            "wall_time_s": float(sum(record.get("wall_time_s", 0.0)
                                     for record in self.plan_records)),
            "max_call_wall_time_s": float(max(
                (record.get("wall_time_s", 0.0) for record in self.plan_records),
                default=0.0)),
            "min_recommended_speed_scale": float(min(
                (record.get("recommended_speed_scale", 1.0)
                 for record in self.plan_records), default=1.0)),
            "mean_recommended_speed_scale": float(np.mean([
                record.get("recommended_speed_scale", 1.0)
                for record in self.plan_records])) if self.plan_records else 1.0,
            "last_motion_limit_state": self.last_motion_limit_state,
            "minimum_executed_turn_limit_rps": (
                None if not np.isfinite(self.minimum_executed_turn_limit_rps)
                else float(self.minimum_executed_turn_limit_rps)),
            "max_safety_utilization": (None if not mechanics else float(max(
                item.get("max_safety_utilization", 0.0) for item in mechanics))),
            "min_safety_headroom": (None if not mechanics else float(min(
                item.get("min_safety_headroom", 1.0) for item in mechanics))),
            "safety_exposure_s": float(sum(
                item.get("safety_exposure_s", 0.0) for item in mechanics)),
            "max_utilization_components": {
                component: (None if not mechanics else float(max(
                    item.get("max_utilization_components", {}).get(component, 0.0)
                    for item in mechanics))) for component in components
            },
            "records": self.plan_records,
        }

    def back_up(self, distance: float = 0.45, timeout: float = 8.0) -> bool:
        """不转向，沿当前车尾方向直线倒车（脱困用，避免原地大转向的滑移侧移）。"""
        start = self.env.chassis_xy().copy()
        dt = float(self.env.model.opt.timestep)
        n = 0
        while n < int(timeout / dt):
            pos, _ = self.env.chassis_pose()
            if float(np.linalg.norm(pos[:2] - start)) >= distance:
                break
            self.env.set_wheel_vel(-self.MAX_LIN * 0.8, 0.0)
            self.env.step(self.CTRL_EVERY)
            n += self.CTRL_EVERY
        self.env.stop_wheels()
        self.env.step(20)
        pos, _ = self.env.chassis_pose()
        return float(np.linalg.norm(pos[:2] - start)) >= min(0.10, distance * 0.6)

    def back_away_from(self, target_xy, distance: float = 0.40) -> bool:
        """放置后优先沿车尾直线退出，必要时再转向驶离。"""
        pos, yaw = self.env.chassis_pose()
        direction = np.asarray(pos[:2], dtype=float) - np.asarray(target_xy, dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            return False
        direction /= norm
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        # 车头面向目标时，倒车就能离开；避免在刚放好的方块旁原地滑移转向。
        if float(np.dot(-forward, direction)) > 0.75:
            for candidate in (distance, 0.30, 0.20, 0.12):
                n = max(1, int(np.ceil(candidate / 0.01)))
                if all(self.gmap.free(*(pos[:2] - forward * candidate * k / n))
                       for k in range(1, n + 1)):
                    if self.back_up(candidate):
                        progress = float(np.dot(self.env.chassis_xy() - pos[:2], direction))
                        if progress >= min(0.10, candidate * 0.6):
                            return True
                    break
            pos, _ = self.env.chassis_pose()
            direction = np.asarray(pos[:2], dtype=float) - np.asarray(target_xy, dtype=float)
            direction /= max(float(np.linalg.norm(direction)), 1e-9)
        for candidate in (distance, 0.30, 0.20, 0.12):
            n = max(1, int(np.ceil(candidate / 0.01)))
            if all(self.gmap.free(*(pos[:2] + direction * candidate * k / n))
                   for k in range(1, n + 1)):
                distance = candidate
                break
        else:
            return False
        goal = pos[:2] + direction * distance
        if not self.turn_to(float(np.arctan2(direction[1], direction[0]))):
            return False
        if not self.drive_to(goal):
            return False
        progress = float(np.dot(self.env.chassis_xy() - pos[:2], direction))
        return progress >= min(0.10, distance * 0.75)

    def move_to_clear_view(self, zone_xy) -> bool:
        """直线后退受阻时，去地图边缘的可达观察位并把车头转离目标区。"""
        start = tuple(float(v) for v in self.env.chassis_xy())
        candidates = ((-0.95, 0.95), (0.95, 0.95),
                      (-0.95, -0.95), (0.95, -0.95))
        feasible = []
        for xy in candidates:
            if not self.gmap.free(*xy):
                continue
            path = self.gmap.astar(start, xy)
            if path is None:
                continue
            pts = np.asarray(path, dtype=float)
            length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            feasible.append((length, xy))
        if not feasible:
            return False
        for _, xy in sorted(feasible):
            yaw = float(np.arctan2(xy[1] - zone_xy[1], xy[0] - zone_xy[0]))
            ok, _ = self.plan_and_drive(start, xy, goal_yaw=yaw)
            if ok:
                return True
            start = tuple(float(v) for v in self.env.chassis_xy())
        return False

    def turn_to(self, target_yaw: float, tol: float = 0.06, timeout: float = 25.0):
        """物理差速原地转：左轮反向右轮同向，按实测角速度闭环收敛。"""
        _, yaw = self.env.chassis_pose()
        err = _wrap_angle(target_yaw - yaw)
        if abs(err) < tol:
            return True
        dt = float(self.env.model.opt.timestep)
        steps = int(timeout / dt)
        n = 0
        settled = 0
        # 使用小滞回吸收轮地静摩擦死区；退出阈值必须小于 drive_to 的
        # 重新对准进入阈值，否则会出现“要求对准但 turn_to 立即返回”的
        # 空操作区，并在携物近航点形成固定半径极限环。
        settle_tol = tol + 0.025
        while n < steps:
            _, yaw = self.env.chassis_pose()
            err = _wrap_angle(target_yaw - yaw)
            yaw_rate = self.env.chassis_yaw_rate()
            if abs(err) < settle_tol:
                # 进入可接受死区后先清零轮速，让真实轮胎/悬架耗散角速度；
                # 若继续给最小转速，控制器会不断越过目标并耗完整个超时。
                self.env.stop_wheels()
                self.env.step(self.CTRL_EVERY)
                n += self.CTRL_EVERY
                _, yaw_after = self.env.chassis_pose()
                err_after = _wrap_angle(target_yaw - yaw_after)
                if (abs(err_after) < settle_tol and
                        abs(self.env.chassis_yaw_rate()) < 0.12):
                    settled += 1
                else:
                    settled = 0
                if settled >= 3:
                    break
                continue
            settled = 0
            holding = bool(getattr(self.env, "holding", False))
            _, max_ang = self.nominal_motion_limits(holding)
            v_ang = float(np.clip(
                self.K_ANG * err - self.K_ANG_D * yaw_rate,
                -max_ang, max_ang))
            if abs(err) > tol and abs(v_ang) < min(0.06, max_ang):
                v_ang = float(np.sign(err) * min(0.06, max_ang))
            self.env.set_wheel_vel(0.0, v_ang)
            self.env.step(self.CTRL_EVERY)
            n += self.CTRL_EVERY
        self.env.stop_wheels()
        # 无论是否在超时前连续满足条件，都先让轮速伺服制动并重新测量；
        # 避免误差已很小却因角速度尚未衰减而被判失败。
        self.env.step(40)
        _, yaw = self.env.chassis_pose()
        final_error = abs(_wrap_angle(target_yaw - yaw))
        return bool(final_error < settle_tol + 0.01 and
                    abs(self.env.chassis_yaw_rate()) < 0.15)

    def _advance(self, goal_xy, tol: float, holding: bool):
        """单控制周期：航向偏差大则原地转，对准后只给直行轮速。"""
        pos, yaw = self.env.chassis_pose()
        dx, dy = goal_xy[0] - pos[0], goal_xy[1] - pos[1]
        dist = float(np.hypot(dx, dy))
        if dist < tol:
            self.env.stop_wheels()
            return True
        heading = float(np.arctan2(dy, dx))
        err = _wrap_angle(heading - yaw)
        max_lin, max_ang = self.nominal_motion_limits(holding)
        if abs(err) > TURN_BIAS:
            # 先用带角速度阻尼的原地差速对准，避免固定最小转速在目标角
            # 两侧反复越过，造成“原地转圈”。
            yaw_rate = self.env.chassis_yaw_rate()
            v_ang = float(np.clip(
                self.K_ANG * err - self.K_ANG_D * yaw_rate,
                -max_ang, max_ang))
            if abs(v_ang) < min(0.06, max_ang):
                v_ang = float(np.sign(err) * min(0.06, max_ang))
            self.env.set_wheel_vel(0.0, v_ang)
        else:
            # 主体已经朝向航点后前进，并只允许小幅差速修正。车身不会横移；
            # 航向误差再次变大时回到上面的原地转向分支。
            v_lin = float(np.clip(self.K_LIN * dist, 0.008, max_lin))
            if dist < 0.12:
                v_lin = min(v_lin, 0.065)
            yaw_rate = self.env.chassis_yaw_rate()
            correction_limit = min(0.25, max_ang)
            v_ang = float(np.clip(1.25 * err - 0.20 * yaw_rate,
                                  -correction_limit, correction_limit))
            self.env.set_wheel_vel(v_lin, v_ang)
        self.env.step(self.CTRL_EVERY if not holding else 5)
        return False

    def drive_to(self, goal_xy, goal_yaw=None, tol: float = GOAL_TOL,
                 timeout: float = NAV_TIMEOUT):
        """分段物理闭环驶向目标：先转车身，再直行，偏航后停车重对准。

        整个过程只给四个轮子的速度执行器发指令，不写回底盘位姿。小幅
        航向误差可在行进中差速修正；误差超过阈值时立即停车，重新完成
        原地滑移转向后才继续前进。这与真实四轮滑移转向底盘的动作一致，
        也避免纯追踪在低速终端区来回越过目标后转圈。
        """
        if self.env.ensure_chassis_released():
            print("[nav] 导航前已解除残留驻车制动")
        holding = bool(getattr(self.env, "holding", False))
        # 机械臂伸出并携物时，整车质心和四轮法向载荷不再对称。对这种
        # 滑移转向平台，厘米级停车带比反复掉头追逐数学点更符合实车；
        # navigate_to 会用实际停车姿态重新验收IK、奇异性和实体净空。
        # 携物时质心偏置更大，使用6.7 cm停车带；无载时严格服从调用者容差。
        # 离散路径所需的5 cm停车带由 _follow_path_stopgo 显式传入，单点
        # drive_to 仍可用于2 cm闭环精度验收。
        arrival_tol = max(float(tol), 0.067 if holding else float(tol))
        goal = np.asarray(goal_xy, dtype=float)
        started_at = float(self.env.data.time)
        start_xy = self.env.chassis_xy().copy()
        best_dist = float(np.linalg.norm(goal - start_xy))
        best_time = started_at

        # 规划器允许车辆从保守膨胀带内沿实体净空单调增大的方向退出；
        # 一旦到达自由栅格，之后不得再次进入膨胀带。
        escaped_inflated_band = self.gmap.free(*start_xy)
        escape_clearance = self.gmap.physical_clearance(*start_xy)
        blocked_by_guard = False
        reached = best_dist <= arrival_tol
        near_motion_sign = None

        for _alignment_round in range(12):
            elapsed = float(self.env.data.time) - started_at
            if reached or elapsed >= timeout:
                break

            pos, yaw = self.env.chassis_pose()
            delta = goal - pos[:2]
            dist = float(np.linalg.norm(delta))
            if dist <= arrival_tol:
                reached = True
                break

            bearing = float(np.arctan2(delta[1], delta[0]))
            forward_error = _wrap_angle(bearing - yaw)
            # 终点附近若目标已经落到车尾方向，直接低速倒车微调。这样无需
            # 为几厘米误差原地掉头180°，也更符合真实底盘的停车操作。
            motion_sign = 1.0
            desired_yaw = bearing
            # 进入14 cm近场后锁存前进/倒车选择，直至本段结束。车体滑移
            # 造成的毫米级位移会让近目标方位角剧烈变化，逐轮重选档位会
            # 产生“短走—刹停—掉头”的极限环。
            if dist < 0.14:
                if near_motion_sign is None:
                    near_motion_sign = (-1.0 if
                                        abs(forward_error) > 3.0 * np.pi / 4.0
                                        else 1.0)
                motion_sign = near_motion_sign
            else:
                near_motion_sign = None
            if motion_sign < 0.0:
                desired_yaw = _wrap_angle(bearing + np.pi)
            if self.debug_motion:
                print(f"[nav-debug] round={_alignment_round + 1} dist={dist:.4f} "
                      f"yaw={np.degrees(yaw):.1f} bearing={np.degrees(bearing):.1f} "
                      f"err={np.degrees(_wrap_angle(desired_yaw-yaw)):.1f} "
                      f"sign={motion_sign:+.0f}")
            remaining = max(2.0, timeout - elapsed)
            if abs(_wrap_angle(desired_yaw - yaw)) > 0.150:
                self.env.stop_wheels()
                self.env.step(20)
                if not self.turn_to(desired_yaw, tol=0.080,
                                    timeout=min(18.0, remaining)):
                    print(f"[nav] 原地对准未收敛，航向误差 "
                          f"{np.degrees(_wrap_angle(desired_yaw - self.env.chassis_yaw())):.1f}°")
                    break

            # 原地转向也会因轮地擦滑产生毫米级中心漂移，转完重新检查。
            pos_now = self.env.chassis_xy()
            free_now = self.gmap.free(*pos_now)
            clearance_now = self.gmap.physical_clearance(*pos_now)
            if not free_now:
                unsafe_entry = (
                    clearance_now < 0.012 or
                    (not escaped_inflated_band and
                     clearance_now < escape_clearance - 0.003))
                if unsafe_entry:
                    blocked_by_guard = True
                    print(f"[nav] 原地转向进入障碍安全带，实体净空 "
                          f"{clearance_now * 100:.1f}cm，停止并重规划")
                    break
                escape_clearance = max(escape_clearance, clearance_now)
            else:
                escaped_inflated_band = True

            if self.debug_motion:
                _, yaw_after = self.env.chassis_pose()
                debug_delta = goal - self.env.chassis_xy()
                debug_bearing = float(np.arctan2(debug_delta[1], debug_delta[0]))
                debug_target = (debug_bearing if motion_sign > 0 else
                                _wrap_angle(debug_bearing + np.pi))
                print(f"[nav-debug] post-turn dist={np.linalg.norm(debug_delta):.4f} "
                      f"yaw={np.degrees(yaw_after):.1f} "
                      f"err={np.degrees(_wrap_angle(debug_target-yaw_after)):.1f}")

            # 原地对准可能持续数秒，但这不属于“直行无进展”。从轮子真正
            # 开始推进的时刻重新启动看门狗，避免尚未发出前进指令就超时。
            best_dist = float(np.linalg.norm(goal - pos_now))
            best_time = float(self.env.data.time)

            # 直行阶段。航向偏差大于约10°就制动，外层循环重新对准。
            while float(self.env.data.time) - started_at < timeout:
                pos, yaw = self.env.chassis_pose()
                xy = pos[:2]
                delta = goal - xy
                dist = float(np.linalg.norm(delta))
                if dist <= arrival_tol:
                    reached = True
                    break

                free_now = self.gmap.free(*xy)
                clearance_now = self.gmap.physical_clearance(*xy)
                if not free_now:
                    unsafe_entry = (
                        clearance_now < 0.012 or
                        (not escaped_inflated_band and
                         clearance_now < escape_clearance - 0.003))
                    if unsafe_entry:
                        blocked_by_guard = True
                        print(f"[nav] 直行进入障碍安全带，实体净空 "
                              f"{clearance_now * 100:.1f}cm，停止并重规划")
                        break
                    escape_clearance = max(escape_clearance, clearance_now)
                else:
                    escaped_inflated_band = True

                bearing = float(np.arctan2(delta[1], delta[0]))
                desired_yaw = (bearing if motion_sign > 0 else
                               _wrap_angle(bearing + np.pi))
                heading_error = _wrap_angle(desired_yaw - yaw)
                if abs(heading_error) > 0.18:
                    break

                now = float(self.env.data.time)
                if dist + 0.0015 < best_dist:
                    best_dist = dist
                    best_time = now
                elif now - best_time > 8.0:
                    print(f"[nav] 直行 8s 无有效进展，剩余 {dist:.2f}m")
                    break

                max_lin, max_ang = self.nominal_motion_limits(holding)
                v_lin = float(np.clip(0.82 * dist, 0.012, max_lin))
                # 逐级降速给轮速伺服、轮胎和悬架留出真实制动距离。
                if dist < 0.18:
                    v_lin = min(v_lin, 0.070)
                if dist < 0.12:
                    v_lin = min(v_lin, 0.035)
                if dist < 0.10:
                    v_lin = min(v_lin, 0.020)
                if dist < 0.075:
                    v_lin = min(v_lin, 0.012)
                yaw_rate = self.env.chassis_yaw_rate()
                correction_limit = min(0.20, max_ang)
                v_ang = float(np.clip(
                    1.10 * heading_error - 0.18 * yaw_rate,
                    -correction_limit, correction_limit))
                self.env.set_wheel_vel(motion_sign * v_lin, v_ang)
                self.env.step(5 if holding else self.CTRL_EVERY)

            self.env.stop_wheels()
            self.env.step(35)
            if blocked_by_guard:
                break
            final_dist = float(np.linalg.norm(goal - self.env.chassis_xy()))
            if final_dist <= arrival_tol:
                reached = True
                break

        self.env.stop_wheels()
        self.env.step(25)
        if holding:
            self.env.data.ctrl[self.env.ctrl_grip] = GRIPPER_MAX_TRAVEL
            self.env.step(20)

        final_dist = float(np.linalg.norm(goal - self.env.chassis_xy()))
        reached = bool(not blocked_by_guard and
                       (reached or final_dist <= arrival_tol))
        if not reached:
            print(f"[nav] 单段停车未收敛：终距 {final_dist * 100:.1f}cm，"
                  f"最佳 {best_dist * 100:.1f}cm，"
                  f"仿真耗时 {float(self.env.data.time) - started_at:.1f}s")
        if goal_yaw is not None and reached:
            return self.turn_to(goal_yaw)
        return reached

    def follow_path(self, waypoints, goal_yaw=None):
        """默认沿前方路径目标连续跟踪；legacy 保留逐航点停转作对照。"""
        if self.tracking_mode == "stopgo":
            return self._follow_path_stopgo(waypoints, goal_yaw)
        if self.tracking_mode == "lookahead":
            return self._follow_path_lookahead(waypoints, goal_yaw)
        for i, wp in enumerate(waypoints):
            last = i == len(waypoints) - 1
            pos, _ = self.env.chassis_pose()
            dx, dy = wp[0] - pos[0], wp[1] - pos[1]
            if np.hypot(dx, dy) > ARRIVE_TOL:
                if not self.turn_to(float(np.arctan2(dy, dx))):
                    print(f"[nav] 航点 {i + 1}/{len(waypoints)} 转向未到位，"
                          f"车位 {self.env.chassis_xy().round(3)}，航点 {np.round(wp, 3)}")
                    return False
            ok = self.drive_to(wp, goal_yaw if last else None,
                               tol=ARRIVE_TOL if not last else GOAL_TOL)
            if not ok:
                print(f"[nav] 航点 {i + 1}/{len(waypoints)} 行驶未到位，"
                      f"车位 {self.env.chassis_xy().round(3)}，航点 {np.round(wp, 3)}")
                return False
        return True

    def _follow_path_stopgo(self, waypoints, goal_yaw=None):
        """逐段执行“停车—对准—直行”，用于真实滑移转向底盘。"""
        points = np.asarray(waypoints, dtype=float)
        if len(points) == 0:
            return False
        if len(points) == 1:
            tolerance = (0.067 if bool(getattr(self.env, "holding", False))
                         else STOPGO_PATH_TOL)
            return self.drive_to(points[0], goal_yaw=goal_yaw, tol=tolerance)
        for index, waypoint in enumerate(points[1:], start=1):
            last = index == len(points) - 1
            distance = float(np.linalg.norm(waypoint - self.env.chassis_xy()))
            # 路径航点只负责把车送入机械臂可执行的停车带。实际底盘姿态随后
            # 还会重新验收IK、关节余量、奇异性和实体净空；5 cm可避免轮胎
            # 顺应接触在低速末端追逐毫米级数学点时形成极限环。
            tolerance = STOPGO_PATH_TOL
            if distance <= tolerance:
                continue
            # 高摩擦滑移转向完成一次接近180°的“停—转—走”约需21 s；
            # 再叠加制动与一次重对准，短航段也应保留45 s仿真时间。
            segment_timeout = max(45.0, distance / 0.050 + 25.0)
            if not self.drive_to(
                    waypoint, goal_yaw=goal_yaw if last else None,
                    tol=tolerance, timeout=segment_timeout):
                print(f"[nav] 停转直行段 {index}/{len(points) - 1} 未到位，"
                      f"车位 {self.env.chassis_xy().round(3)}，"
                      f"航点 {np.round(waypoint, 3)}")
                return False
        return True

    def _follow_path_lookahead(self, waypoints, goal_yaw=None):
        """沿路径前方目标连续修正航向；大角度偏差时仍先原地转车身。"""
        points = np.asarray(waypoints, dtype=float)
        if len(points) < 2:
            return self.drive_to(points[-1], goal_yaw=goal_yaw) if len(points) else False
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        total = float(cumulative[-1])
        if total < 1e-6:
            return self.drive_to(points[-1], goal_yaw=goal_yaw)

        progress = 0.0
        last_progress = 0.0
        start_time = float(self.env.data.time)
        progress_time = start_time
        started_free = self.gmap.free(*self.env.chassis_xy())
        escaped_inflated_band = started_free
        escape_clearance = self.gmap.physical_clearance(*self.env.chassis_xy())
        timeout = max(NAV_TIMEOUT, total / 0.08 + 25.0)
        n = 0
        while float(self.env.data.time) - start_time < timeout:
            pos, yaw = self.env.chassis_pose()
            xy = pos[:2]
            free_now = self.gmap.free(*xy)
            clearance_now = self.gmap.physical_clearance(*xy)
            if not free_now:
                unsafe_entry = (
                    clearance_now < 0.012 or
                    (not escaped_inflated_band and
                     clearance_now < escape_clearance - 0.003))
                if unsafe_entry:
                    self.env.stop_wheels()
                    print(f"[nav] 路线跟踪进入障碍安全带，实体净空 "
                          f"{clearance_now * 100:.1f}cm，停止并重规划")
                    return False
                escape_clearance = max(escape_clearance, clearance_now)
            else:
                escaped_inflated_band = True
            goal_dist = float(np.linalg.norm(points[-1] - xy))
            # 纯追踪在终点附近会因前视点缩到路径末端而左右摆动。进入14 cm
            # 终端区后切换为“先对准、再低速直行”的停车控制，既符合真实
            # 差速小车动作，也避免60 s超时后再规划同一小段路径。
            if goal_dist < 0.14:
                self.env.stop_wheels()
                self.env.step(20)
                return self.drive_to(points[-1], goal_yaw=goal_yaw,
                                     tol=GOAL_TOL, timeout=20.0)
            nearest_s, nearest_dist = progress, float("inf")
            for i, (a, vec, length) in enumerate(zip(points[:-1], segments, lengths)):
                if length < 1e-9 or cumulative[i + 1] < progress - 0.08:
                    continue
                if cumulative[i] > progress + 0.45:
                    break
                fraction = float(np.clip(np.dot(xy - a, vec) / (length * length), 0.0, 1.0))
                projected = a + fraction * vec
                distance = float(np.linalg.norm(xy - projected))
                if distance < nearest_dist:
                    nearest_dist = distance
                    nearest_s = float(cumulative[i] + fraction * length)
            progress = max(progress, nearest_s)
            if progress - last_progress > 0.03:
                last_progress = progress
                progress_time = float(self.env.data.time)
            # 允许一次接近180°的原地对准（通常<6 s）；若8 s内沿路径仍未
            # 前进3 cm，则当前前视分支已陷入局部摆动，立即局部重规划。
            if (float(self.env.data.time) - progress_time > 8.0 and
                    goal_dist > 0.10):
                print(f"[nav] 前瞻跟踪无进展，距终点 {goal_dist:.2f}m，偏离路线 {nearest_dist:.2f}m")
                self.env.stop_wheels()
                return False

            lookahead = float(np.clip(0.12 + 0.35 * goal_dist, 0.12, 0.22))
            target_s = min(total, progress + lookahead)
            seg_idx = min(len(lengths) - 1, int(np.searchsorted(cumulative, target_s,
                                                                  side="right") - 1))
            fraction = (target_s - cumulative[seg_idx]) / max(lengths[seg_idx], 1e-9)
            target = points[seg_idx] + fraction * segments[seg_idx]
            bearing = float(np.arctan2(target[1] - xy[1], target[0] - xy[0]))
            err = _wrap_angle(bearing - yaw)

            yaw_rate = self.env.chassis_yaw_rate()
            if abs(err) > TURN_BIAS:
                v_lin = 0.0
                _, turn_limit = self.nominal_motion_limits()
                v_ang = float(np.clip(
                    self.K_ANG * err - self.K_ANG_D * yaw_rate,
                    -turn_limit, turn_limit))
                if abs(v_ang) < min(0.06, turn_limit):
                    v_ang = float(np.sign(err) * min(0.06, turn_limit))
            else:
                max_lin, max_curve_ang = self.nominal_motion_limits()
                v_lin = float(np.clip(self.K_LIN * goal_dist, 0.015, max_lin))
                if goal_dist < 0.16:
                    v_lin = min(v_lin, 0.065)
                v_lin *= max(0.50, 1.0 - abs(err))
                carrot_dist = max(float(np.linalg.norm(target - xy)), 0.08)
                curvature = 2.0 * np.sin(err) / carrot_dist
                v_lin /= 1.0 + 0.7 * abs(curvature)
                v_ang = float(np.clip(1.25 * v_lin * curvature - 0.12 * yaw_rate,
                                      -max_curve_ang, max_curve_ang))
            self.env.set_wheel_vel(v_lin, v_ang)
            self.env.step(self.CTRL_EVERY)
            n += self.CTRL_EVERY

        self.env.stop_wheels()
        print(f"[nav] 前瞻跟踪超时，经过 {n * self.env.model.opt.timestep:.1f}s")
        return False

    def plan_and_drive(self, start_xy, goal_xy, goal_yaw=None):
        """A* 规划 + 沿路径行驶。单段失败时从当前位置重新规划（最多 3 轮）。

        A* 路径压缩为经过自由栅格验证的稀疏航点。
        """
        for _round in range(3):
            _, start_yaw = self.env.chassis_pose()
            planner_mode = self.planner_mode
            planning_started = time.perf_counter()
            path = self.gmap.plan(start_xy, goal_xy, start_yaw,
                                  planner=planner_mode, goal_yaw=goal_yaw)
            plan_info = dict(getattr(self.gmap, "last_plan_info", {}))
            plan_info.update({
                "wall_time_s": float(time.perf_counter() - planning_started),
                "path_found": path is not None,
                "start_xy": [float(v) for v in start_xy],
                "goal_xy": [float(v) for v in goal_xy],
                "round": _round + 1,
            })
            self.plan_records.append(plan_info)
            if path is None:
                print(f"[nav] 第 {_round + 1} 次规划失败：起点 {np.round(start_xy, 3)} "
                      f"可通行={self.gmap.free(*start_xy)}，终点 {np.round(goal_xy, 3)}")
                return False, None
            self.planning_speed_scale = float(
                plan_info.get("recommended_speed_scale", 1.0))
            if planner_mode in ("lattice", "hybrid", "stable", "ustable", "zmp"):
                spacing = 0.18
            else:
                # stop-go 每个航点都会停车并重新对准，直线路段采用较稀疏
                # 航点，避免把2 cm栅格锯齿变成无意义的频繁启停。
                spacing = 0.38 if self.tracking_mode == "stopgo" else 0.25
            waypoints = self.gmap._resample_path(path, spacing=spacing)
            ok = self.follow_path(waypoints, goal_yaw=None)   # 先不转朝向
            if ok:
                # stop-go 的5 cm（携物6.7 cm）停车带已经由实际姿态IK、
                # 奇异性和净空复验兜底；不再强迫顺应轮胎追逐2 cm数学点。
                # 其他跟踪器仍保留2 cm末端精调，便于作为控制基线比较。
                pos_now, _ = self.env.chassis_pose()
                if self.tracking_mode == "stopgo":
                    final_tol = (0.067 if bool(getattr(self.env, "holding", False))
                                 else STOPGO_PATH_TOL)
                else:
                    final_tol = GOAL_TOL
                if float(np.linalg.norm(np.asarray(goal_xy) - pos_now[:2])) > final_tol:
                    ok = self.drive_to(goal_xy, tol=final_tol, timeout=20.0)
            pos, _ = self.env.chassis_pose()
            start = tuple(float(v) for v in pos[:2])
            # 停车点可能落在规划用的额外膨胀带内；只要未碰实体且仍有
            # 1 cm净空，就可作为抓放工位，避免在目标旁反复重规划。
            physically_clear = self.gmap.physical_clearance(*pos[:2]) >= 0.01
            if ok and (self.gmap.free(*pos[:2]) or physically_clear):
                if goal_yaw is not None:
                    if not self.turn_to(goal_yaw):
                        return False, None
                return True, path
            print(f"[nav] 第 {_round + 1} 次跟踪未完成，当前车位 {pos[:2].round(3)} "
                  f"可通行={self.gmap.free(*pos[:2])}，重新规划")
            start_xy = start
        return False, None
