"""Exact, query-local occupancy memoization; the frozen planner is inherited.

No A* loop, candidate ordering, expansion ceiling, heuristic or mechanics
criterion is replaced. All answers still come from the released GridMap.free.
"""
from __future__ import annotations

from contextlib import contextmanager
import heapq

import numpy as np

from nav_ub4_9_release import ReleaseAliasSafeGridMap
from task_search_ub4_9_r2 import SnapshotChanged, exact_key


class R3GridMap(ReleaseAliasSafeGridMap):
    """Cache repeated identical occupancy samples only inside one query."""

    def __init__(self, *args, **kwargs):
        self._r3_free_cache = None
        self._r3_geometry_depth = 0
        self.r3_geometry_metrics = {"free_hits": 0, "free_misses": 0,
                                    "queries": 0, "invalidated_queries": 0,
                                    "clearance_hits": 0, "clearance_misses": 0}
        super().__init__(*args, **kwargs)

    def _geometry_signature(self):
        import nav
        return exact_key((self.grid, self.dynamic_obstacles, self.res, self.nx, self.ny,
                          self.xmin, self.ymin, self.xmax, self.ymax,
                          nav.OBS, nav.ROBOT_RADIUS, nav.OBS_INFLATE))

    @contextmanager
    def _geometry_query(self):
        outer = self._r3_geometry_depth == 0
        if outer:
            original = self._geometry_signature()
            self._r3_free_cache = {}
            self.r3_geometry_metrics["queries"] += 1
        self._r3_geometry_depth += 1
        try:
            yield
            if outer and self._geometry_signature() != original:
                self.r3_geometry_metrics["invalidated_queries"] += 1
                raise SnapshotChanged("Occupancy inputs changed during one R3 query")
        finally:
            self._r3_geometry_depth -= 1
            if outer:
                self._r3_free_cache = None

    def free(self, x, y):
        cache = self._r3_free_cache
        # Exact Python float values; no coordinate rounding or inflated cells.
        if cache is None:
            return super().free(x, y)
        key = (float(x), float(y))
        if key in cache:
            self.r3_geometry_metrics["free_hits"] += 1
            return cache[key]
        self.r3_geometry_metrics["free_misses"] += 1
        result = super().free(x, y)
        cache[key] = result
        return result

    def plan(self, start_xy, goal_xy, start_yaw=0.0, planner="astar", goal_yaw=None):
        with self._geometry_query():
            return super().plan(start_xy, goal_xy, start_yaw,
                                planner=planner, goal_yaw=goal_yaw)

    def astar(self, start_xy, goal_xy):
        with self._geometry_query():
            return self._astar_clearance_cached(start_xy, goal_xy)

    def _cache_clearance_cost(self, compute):
        # The decorated closure is freshly created for every astar call. Its
        # captured occupancy grid is immutable for that guarded query.
        cache = {}
        def cached(i, j):
            key = (i, j)
            if key in cache:
                self.r3_geometry_metrics["clearance_hits"] += 1
                return cache[key]
            self.r3_geometry_metrics["clearance_misses"] += 1
            value = compute(i, j)
            cache[key] = value
            return value
        return cached

    def _astar_clearance_cached(self, start_xy, goal_xy):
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

        @self._cache_clearance_cost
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

    def astar_uncertainty(self, start_xy, goal_xy, start_yaw: float,
                          constraint_mode: str = "full", max_expansions: int = 80000):
        with self._geometry_query():
            return super().astar_uncertainty(
                start_xy, goal_xy, start_yaw,
                constraint_mode=constraint_mode, max_expansions=max_expansions)

    def add_obstacles(self, *args, **kwargs):
        if self._r3_free_cache is not None:
            self._r3_free_cache.clear()
        return super().add_obstacles(*args, **kwargs)

    def clear_dynamic(self, *args, **kwargs):
        if self._r3_free_cache is not None:
            self._r3_free_cache.clear()
        return super().clear_dynamic(*args, **kwargs)
