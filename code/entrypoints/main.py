"""移动机械臂「导航 + 抓取」主入口（v2）。

流程：感知目标方块与放置区 → A* 绕障导航到方块旁停靠 → IK 抓取 →
导航到放置区旁停靠 → 放置 → 视觉验证落点。

用法：
  .\run.ps1 --viewer --auto                        # 每次生成新的随机布局
  .\run.ps1 --viewer --auto --seed 42              # 复现指定随机布局
  .\run.ps1 --viewer --auto --fixed-layout         # 使用 scene.xml 固定布局
  .\run.ps1 --calib-check                          # 相机标定自检
  .\run.ps1 --tracking legacy --auto               # 旧路线跟踪器对照
"""
import argparse
import datetime as dt
import itertools
import json
import pathlib
import secrets
import time
from dataclasses import replace

import cv2
import numpy as np

from config import (MAP_XYMIN, MAP_XYMAX, AUTO_DROP_OFFSETS,
                    BLOCK_HALF, BLOCK_TOP, CARRY_FRONT,
                    ARM_OFFSET, CHASSIS_HALF_D, CHASSIS_HALF_W, CHASSIS_TOP_Z,
                    COLOR_WORDS, GRASP_CLEARANCE, PLACE_DISC_TOP, PLACE_POS, PLACE_RADIUS,
                    PLACE_RELEASE_CLEARANCE, PLACE_SUCCESS_RADIUS, PLACE_TARGET_TOL,
                    PARKING_STANDOFFS, ZONE_WORDS,
                    LIFT_Z, L1, L2, OBS)
from control import ARM_LIMITS, Controller
from nav import GridMap, KinematicDriver, TURN_EQUIV_M
from perception import Perception
from sim import SimEnv

OUT_DIR = pathlib.Path(__file__).resolve().parent / "output"
TRANSPORT_PROFILES = {
    # 方块中心与grip_site重合，因此规划载荷重心高度应与tool_z一致。
    # 0.20 m前伸的实跑扫参在两段困难航点均收敛，并给肘关节保留14.5°
    # 限位余量；更大的0.27--0.30 m前伸会显著放大原地转向中心漂移。
    # 三个名称暂时冻结为同一条已验证包线，保留键名只为兼容既有报告。
    # 等z=0.22/0.28分别完成故障航点验收后再恢复为独立候选。
    "compact": {"front_m": 0.20, "tool_z_m": 0.24,
                "payload_z_m": 0.24, "speed_scale": 0.646},
    "balanced": {"front_m": 0.20, "tool_z_m": 0.24,
                 "payload_z_m": 0.24, "speed_scale": 0.646},
    "high_clearance": {"front_m": 0.20, "tool_z_m": 0.24,
                       "payload_z_m": 0.24, "speed_scale": 0.646},
}
FULL_PLAN_BUDGET_S = 75.0
GEOMETRIC_PLAN_BUDGET_S = 20.0


def parse_instruction(text: str):
    """从中英文指令提取 (目标颜色, 放置区颜色)，含糊时安全拒绝。"""
    normalized = text.lower().strip()
    targets = {color for word, color in COLOR_WORDS.items()
               if word.lower() in normalized}
    zones = {color for word, color in ZONE_WORDS.items()
             if word.lower() in normalized}
    if len(targets) != 1:
        detail = "未识别到目标颜色" if not targets else f"目标颜色不唯一: {sorted(targets)}"
        raise ValueError(f"指令无法安全执行：{detail}（支持红/蓝/黄）")
    if len(zones) != 1:
        detail = "未识别到放置区" if not zones else f"放置区不唯一: {sorted(zones)}"
        raise ValueError(f"指令无法安全执行：{detail}（当前支持绿色区域）")
    return targets.pop(), zones.pop()


def _failure_reason(log_lines):
    for line in reversed(log_lines):
        if line.startswith("[result]"):
            return line.removeprefix("[result]").strip()
    return "控制器未满足目标"


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def write_report(args, target_color, zone_color, records, elapsed_s, dynamics=None,
                 planning=None):
    successes = sum(int(r["success"]) for r in records)
    attempts = [a for r in records for a in r.get("attempts", [])]
    summary = {
        "successes": successes,
        "trials": len(records),
        "success_rate": successes / len(records) if records else 0.0,
        "mean_attempts": _mean([r.get("attempt_count") for r in records]),
        "mean_target_localization_error_m": _mean(
            [a.get("target_localization_error_m") for a in attempts]),
        "mean_nav_pick_error_m": _mean(
            [a.get("nav_pick_error_m") for a in attempts]),
        "mean_nav_place_error_m": _mean(
            [a.get("nav_place_error_m") for a in attempts]),
        "mean_final_offset_m": _mean(
            [r.get("final_scene_zone_offset_m", r.get("final_offset_m"))
             for r in records if r.get("success")]),
        "elapsed_s": float(elapsed_s),
        "simulated_task_s": float(sum(r.get("simulated_task_s", 0.0) for r in records)),
        "chassis_path_m": float(sum(r.get("chassis_path_m", 0.0) for r in records)),
        "chassis_abs_turn_rad": float(sum(r.get("chassis_abs_turn_rad", 0.0)
                                           for r in records)),
    }
    if dynamics:
        summary.update({
            "min_normalized_wheel_load": dynamics.get("min_normalized_wheel_load"),
            "total_wheel_contact_loss_s": dynamics.get("total_contact_loss_s"),
            "total_raw_zero_contact_s": float(sum(
                (dynamics.get("raw_zero_contact_s") or {}).values())),
            "raw_contact_open_count": int(sum(
                (dynamics.get("raw_contact_open_count") or {}).values())),
            "raw_contact_close_count": int(sum(
                (dynamics.get("raw_contact_close_count") or {}).values())),
            "raw_contact_transition_count": int(sum(
                (dynamics.get("raw_contact_transition_count") or {}).values())),
            "persistent_contact_loss_event_count": int(sum(
                (dynamics.get("persistent_contact_loss_events") or {}).values())),
            "max_persistent_contact_loss_s": max(
                (dynamics.get("max_persistent_contact_loss_s") or
                 {"none": 0.0}).values()),
            "max_wheel_ground_gap_m": max(
                (dynamics.get("max_wheel_ground_gap_m") or
                 {"none": 0.0}).values()),
            "max_wheel_clearance_m": max(
                (dynamics.get("max_wheel_ground_gap_m") or
                 dynamics.get("max_wheel_clearance_m") or
                 {"none": 0.0}).values()),
            "wheel_load_p01_n": dynamics.get("wheel_load_p01_n"),
            "wheel_load_p05_n": dynamics.get("wheel_load_p05_n"),
            "minimum_wheel_load_p01_n": min(
                (value for value in (dynamics.get("wheel_load_p01_n") or {}).values()
                 if value is not None), default=None),
            "minimum_wheel_load_p05_n": min(
                (value for value in (dynamics.get("wheel_load_p05_n") or {}).values()
                 if value is not None), default=None),
            "max_abs_roll_deg": dynamics.get("max_abs_roll_deg"),
            "max_abs_pitch_deg": dynamics.get("max_abs_pitch_deg"),
            "max_abs_lateral_slip_proxy_mps": dynamics.get(
                "max_abs_lateral_slip_proxy_mps"),
        })
    task_planning_wall = float(sum(
        record.get("task_planning_wall_s", 0.0) for record in records))
    if planning:
        motion_planning_wall = float(planning.get("wall_time_s") or 0.0)
        summary.update({
            "motion_planning_wall_time_s": motion_planning_wall,
            "task_planning_wall_time_s": task_planning_wall,
            "planning_wall_time_s": motion_planning_wall + task_planning_wall,
            "planning_failures": planning.get("failures"),
            "max_predicted_safety_utilization": planning.get(
                "max_safety_utilization"),
            "predicted_safety_exposure_s": planning.get("safety_exposure_s"),
        })
    report = {
        "report_schema_version": 5,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "instruction": ("自主识别并搬运红蓝黄方块到绿色区域"
                        if args.auto else args.instruction),
        "task_mode": "auto" if args.auto else "instruction",
        "target_color": target_color or "auto",
        "zone_color": zone_color,
        "perception_mode": "ground_truth" if args.no_render else "rgb_closed_loop",
        "camera_intrinsics_source": "renderer_geometry" if not args.no_render else None,
        "destination_calibrated_from_sim_truth": bool(args.no_render),
        "base_motion": f"physical_four_wheel_skid_steer_with_{args.operation_hold}",
        "tracking_mode": args.tracking,
        "planner_mode": args.planner,
        "task_planner": args.task_planner,
        "transport": {
            "assisted": "probe_lift_verified_then_assisted_constraint",
            "weld": "probe_lift_verified_then_assisted_constraint",
            "physical": "contact_friction_only_after_probe_lift",
            "virtual": "probe_lift_verified_then_virtual_pose_writeback",
        }[args.carry_mode],
        "dynamics": dynamics,
        "planning": planning,
        "seed": args.seed,
        "random_layout": bool(args.random),
        "max_retries": args.retries,
        "summary": summary,
        "trials": records,
    }
    path = pathlib.Path(args.report)
    if not path.is_absolute():
        path = pathlib.Path(__file__).resolve().parent / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_frame(env, name: str, overview: bool = True):
    """保存关键帧；论文/汇报截图临时使用更宽视野，不改变控制相机。"""
    OUT_DIR.mkdir(exist_ok=True)
    old_distance = float(env.viewer_cam.distance)
    if overview:
        env.viewer_cam.distance = max(old_distance, 3.05)
    try:
        rgb = env.render()
    finally:
        env.viewer_cam.distance = old_distance
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    path = OUT_DIR / f"{name}.png"
    if ok:
        buf.tofile(str(path))
    return path


def run_calib_check(env):
    per = Perception(env)
    rgb = env.render()
    print("=" * 60)
    print("RGB 视觉定位自检（与仿真真值比较）")
    print("=" * 60)
    max_err = 0.0
    detections = {}
    for color in ("red", "blue", "yellow"):
        true = env.block_pos(color)
        loc = per.locate(rgb, color)
        if loc is None:
            print(f"[{color:6s}] 未检测到！")
            detections[color] = {
                "detected": False,
                "truth_xy_m": [float(true[0]), float(true[1])],
            }
            continue
        x, y, area = loc
        err = np.hypot(x - true[0], y - true[1])
        max_err = max(max_err, err)
        detections[color] = {
            "detected": True,
            "pixel_area": float(area),
            "estimated_xy_m": [float(x), float(y)],
            "truth_xy_m": [float(true[0]), float(true[1])],
            "error_m": float(err),
        }
        print(f"[{color:6s}] 检测到 像素面积={area:5.0f}px  "
              f"投影=({x:+.3f},{y:+.3f}) 真值=({true[0]:+.3f},{true[1]:+.3f})  "
              f"误差={err * 100:.1f}cm")
    zone_truth = env.place_pos()[:2]
    zone = per.locate_zone(rgb, "green", PLACE_DISC_TOP)
    if zone is None:
        print("[green ] 未检测到放置区！")
        detections["green"] = {
            "detected": False,
            "truth_xy_m": [float(zone_truth[0]), float(zone_truth[1])],
        }
    else:
        x, y, area = zone
        err = float(np.hypot(x - zone_truth[0], y - zone_truth[1]))
        max_err = max(max_err, err)
        detections["green"] = {
            "detected": True,
            "pixel_area": float(area),
            "estimated_xy_m": [float(x), float(y)],
            "truth_xy_m": [float(zone_truth[0]), float(zone_truth[1])],
            "error_m": float(err),
        }
        print(f"[green ] RGB 投影=({x:+.3f},{y:+.3f}) "
              f"真值=({zone_truth[0]:+.3f},{zone_truth[1]:+.3f})  "
              f"误差={err * 100:.1f}cm")
    all_detected = all(item.get("detected", False)
                       for item in detections.values())
    passed = bool(all_detected and max_err < 0.03)
    print(f"最大定位误差: {max_err * 100:.1f}cm（平面目标区 < 3cm 为良好）")
    report = {
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "fixed_overhead_rgb_calibration",
        "threshold_m": 0.03,
        "max_error_m": float(max_err),
        "all_targets_detected": bool(all_detected),
        "passed": passed,
        "detections": detections,
    }
    report_path = pathlib.Path(__file__).resolve().parent / "output" / "rgb_calibration_audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"[report] RGB 标定报告 → {report_path}")
    return max_err


# ---------- 导航辅助 ----------
def _in_map(x: float, y: float, margin: float = 0.06) -> bool:
    """停车点必须真实落在栅格地图范围内（超界会被 to_idx 裁剪，
    A* 终点错位 → 车半路停车 → 距目标太近 IK 不可达）。"""
    return (MAP_XYMIN[0] + margin <= x <= MAP_XYMAX[0] - margin and
            MAP_XYMIN[1] + margin <= y <= MAP_XYMAX[1] - margin)


def _arm_chain(base, chassis_yaw, q):
    """按scene.xml的两段串联臂几何返回肩、肘、腕世界坐标。"""
    base = np.asarray(base, dtype=float)
    q = np.asarray(q, dtype=float)
    azimuth = float(chassis_yaw + q[0])
    direction = np.asarray([np.cos(azimuth), np.sin(azimuth)], dtype=float)
    elbow = base + np.asarray([L1 * np.cos(q[1]) * direction[0],
                              L1 * np.cos(q[1]) * direction[1],
                              -L1 * np.sin(q[1])])
    angle2 = float(q[1] + q[2])
    wrist = elbow + np.asarray([L2 * np.cos(angle2) * direction[0],
                               L2 * np.cos(angle2) * direction[1],
                               -L2 * np.sin(angle2)])
    return base, elbow, wrist


def _arm_configuration_clear(base, chassis_xy, chassis_yaw, q, gmap, target_xy,
                             clearance_m=0.012):
    """保守胶囊抽样：检查两段臂对车身、固定障碍和其他物块的碰撞。"""
    chain = _arm_chain(base, chassis_yaw, q)
    fixed_heights = (0.16, 0.14, 0.18)
    obstacles = [("box", ox, oy, hw, hh, zmax)
                 for (ox, oy, hw, hh), zmax in zip(OBS, fixed_heights)]
    for ox, oy, radius in gmap.dynamic_obstacles:
        if np.hypot(ox - target_xy[0], oy - target_xy[1]) < 0.08:
            continue
        obstacles.append(("circle", ox, oy, radius, radius, 0.08))

    for segment_index, (a, b, radius) in enumerate(
            ((chain[0], chain[1], 0.035), (chain[1], chain[2], 0.030))):
        length = float(np.linalg.norm(b - a))
        for sample_index, u in enumerate(np.linspace(0.0, 1.0,
                                                       max(8, int(np.ceil(length / 0.025))))):
            p = a + float(u) * (b - a)
            margin = radius + clearance_m
            # 第一段紧邻肩部的部分本来位于底座上方，从20%之后才检查车体。
            if not (segment_index == 0 and sample_index < 2):
                if (p[2] - margin < CHASSIS_TOP_Z and
                        abs(p[0] - chassis_xy[0]) < CHASSIS_HALF_W + margin and
                        abs(p[1] - chassis_xy[1]) < CHASSIS_HALF_D + margin):
                    return False
            if p[2] - margin < 0.0:
                return False
            for kind, ox, oy, sx, sy, zmax in obstacles:
                if p[2] - margin > zmax:
                    continue
                if kind == "box":
                    hit = (abs(p[0] - ox) <= sx + margin and
                           abs(p[1] - oy) <= sy + margin)
                else:
                    hit = np.hypot(p[0] - ox, p[1] - oy) <= sx + margin
                if hit:
                    return False
    return True


def _arm_sweep_clear(base, chassis_xy, chassis_yaw, solutions, gmap, target_xy):
    """对关键IK姿态及其关节插值做连续碰撞预检。"""
    samples = []
    for index, q in enumerate(solutions):
        if index:
            previous = np.asarray(solutions[index - 1], dtype=float)
            delta = np.asarray(q, dtype=float) - previous
            count = max(2, int(np.ceil(np.max(np.abs(delta)) / np.radians(8.0))))
            samples.extend(previous + alpha * delta
                           for alpha in np.linspace(0.0, 1.0, count, endpoint=False))
        samples.append(np.asarray(q, dtype=float))
    return all(_arm_configuration_clear(base, chassis_xy, chassis_yaw, q,
                                        gmap, target_xy) for q in samples)


def _move_away_if_close(env, driver, target_xy, threshold=0.50, max_dist=0.40):
    """目标距车过近时，沿车头或车尾直线离开目标后再允许原地转向。

    四轮滑移转向会横向扫过近旁方块。先按目标相对车头的位置选真正
    远离目标的方向，并只行驶到安全距离；不再盲目倒车到最大距离。
    """
    pos, _ = env.chassis_pose()
    dist = float(np.hypot(target_xy[0] - pos[0], target_xy[1] - pos[1]))
    if dist >= threshold:
        return False
    yaw = env.chassis_yaw()
    front = np.array([np.cos(yaw), np.sin(yaw)])
    toward = np.asarray(target_xy, dtype=float) - pos[:2]
    forward = float(np.dot(front, toward)) <= 0.0
    direction = front if forward else -front
    safe_dist = 0.0
    desired_dist = None
    for k in range(1, int(max_dist / 0.05 + 1e-9) + 1):
        candidate_dist = 0.05 * k
        cand = pos[:2] + direction * candidate_dist
        if not (-1.04 <= cand[0] <= 1.04 and -1.04 <= cand[1] <= 1.04):
            break
        if not driver.gmap.free(*cand):
            break
        safe_dist = candidate_dist
        if (candidate_dist >= 0.10 and
                np.linalg.norm(np.asarray(target_xy) - cand) >= threshold + 0.02):
            desired_dist = candidate_dist
            break
    if desired_dist is None and safe_dist >= 0.10:
        endpoint = pos[:2] + direction * safe_dist
        if np.linalg.norm(np.asarray(target_xy) - endpoint) > dist + 0.02:
            desired_dist = safe_dist
    if desired_dist is not None:
        if forward:
            goal = pos[:2] + direction * desired_dist
            ok = driver.drive_to(goal, tol=0.025)
        else:
            ok = driver.back_up(desired_dist)
        new_pos, _ = env.chassis_pose()
        new_dist = float(np.linalg.norm(np.asarray(target_xy) - new_pos[:2]))
        print(f"[nav] 目标距车过近({dist * 100:.0f}cm)，沿车"
              f"{'头前进' if forward else '尾后退'} {desired_dist * 100:.0f}cm，"
              f"现距目标 {new_dist * 100:.0f}cm (ok={ok})")
        return bool(ok)
    return False


def _parking_candidates(env, gmap, target_xy, start_xy=None, start_yaw=None,
                        arm_limit_deg=55.0, planner_mode="astar",
                        full_collision_check=False, fast_search=False):
    """比较目标周围的可达停车点，按 A* 行程和转向代价排序。"""
    if start_xy is None:
        pos, yaw = env.chassis_pose()
        cxy = pos[:2]
    else:
        cxy = np.asarray(start_xy, dtype=float)
        yaw = env.chassis_yaw() if env is not None else 0.0
    if start_yaw is not None:
        yaw = float(start_yaw)
    d = np.asarray(target_xy, dtype=float) - cxy
    n = float(np.linalg.norm(d))

    def _score_path(path, xy, stop):
        score = gmap.route_cost(path, yaw)
        # 路程很短但机械臂伸到工作空间边缘并不稳健。以名义停距为中心
        # 惩罚过远/过近候选，给定位误差和载荷变化保留IK余量。
        score += 2.0 * abs(float(stop) - float(PARKING_STANDOFFS[0]))
        smoothed = gmap._resample_path(path, spacing=0.25)
        if len(smoothed) > 1:
            end_heading = float(np.arctan2(smoothed[-1][1] - smoothed[-2][1],
                                           smoothed[-1][0] - smoothed[-2][0]))
        else:
            end_heading = yaw
        bearing = float(np.arctan2(target_xy[1] - xy[1], target_xy[0] - xy[0]))
        arm_turn = abs((bearing - end_heading + np.pi) % (2.0 * np.pi) - np.pi)
        c, s = np.cos(end_heading), np.sin(end_heading)
        rotation = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        chassis_z = float(env.chassis_pose()[0][2]) if env is not None else 0.0
        arm_base = (np.asarray([xy[0], xy[1], chassis_z], dtype=float) +
                    rotation @ np.asarray(ARM_OFFSET, dtype=float))
        pick_z = BLOCK_TOP - BLOCK_HALF + GRASP_CLEARANCE
        place_z = PLACE_DISC_TOP + BLOCK_HALF + PLACE_RELEASE_CLEARANCE
        ik_solutions = [Controller.ik_for_base(
            [target_xy[0], target_xy[1], z], arm_base, rotation)
            for z in (LIFT_Z, pick_z, place_z)]
        if any(q is None for q in ik_solutions):
            return None
        # 解析上“勉强可达”并不等于可执行。肘关节接近伸直时雅可比退化，
        # 数厘米停车误差就会放大为很大的肩/肘力矩和末端误差。
        if min(abs(float(np.sin(q[2]))) for q in ik_solutions) < 0.55:
            return None
        joint_margin = min(
            min(float(q[i] - ARM_LIMITS[i][0]),
                float(ARM_LIMITS[i][1] - q[i]))
            for q in ik_solutions for i in range(4))
        if joint_margin < np.radians(5.0):
            return None
        if full_collision_check and not _arm_sweep_clear(
                arm_base, np.asarray(xy, dtype=float), end_heading,
                ik_solutions, gmap, target_xy):
            return None
        score += TURN_EQUIV_M * max(0.0, arm_turn - np.radians(arm_limit_deg))
        score += 0.005 / max(joint_margin, np.radians(2.0))
        return score, xy

    def _try_one(dr, stop):
        spot = np.asarray(target_xy) + stop * dr
        xy = tuple(float(v) for v in spot)
        if not _in_map(*xy) or not gmap.free(*xy):
            return None
        path = gmap.plan(tuple(float(v) for v in cxy), xy, yaw,
                         planner=planner_mode)
        if path is None:
            return None
        return _score_path(path, xy, stop)

    if planner_mode in ("lattice", "hybrid", "stable", "ustable", "zmp"):
        # A full SE(2) search for all ~27 parking samples is unnecessarily
        # expensive.  A* cheaply removes poor geometric candidates; the best
        # three are then ranked again with the heading-aware lattice.
        rough = _parking_candidates(env, gmap, target_xy, cxy, yaw,
                                    arm_limit_deg, planner_mode="astar",
                                    full_collision_check=full_collision_check,
                                    fast_search=fast_search)
        refined = []
        for _, xy in rough[:3]:
            path = gmap.plan(tuple(float(v) for v in cxy), xy, yaw,
                             planner=planner_mode)
            if path is None:
                continue
            stop = float(np.linalg.norm(np.asarray(xy) - np.asarray(target_xy)))
            scored = _score_path(path, xy, stop)
            if scored is not None:
                refined.append(scored)
        return sorted(refined, key=lambda item: item[0])

    directions = []
    if n > 1e-6:
        directions.append(-d / n)
    directions.extend(np.array([np.cos(a), np.sin(a)])
                      for a in np.arange(8) * (np.pi / 4.0))
    seen, result = set(), []
    raw_candidates = []
    for dr in directions:
        for stop in PARKING_STANDOFFS:
            spot = np.asarray(target_xy) + stop * np.asarray(dr)
            xy = tuple(float(v) for v in spot)
            key = tuple(round(v, 2) for v in xy)
            if key in seen:
                continue
            seen.add(key)
            if not _in_map(*xy) or not gmap.free(*xy):
                continue
            lower_bound = float(np.linalg.norm(np.asarray(xy) - cxy) +
                                2.0 * abs(float(stop) - float(PARKING_STANDOFFS[0])))
            raw_candidates.append((lower_bound, np.asarray(dr), stop))
    raw_candidates = sorted(raw_candidates, key=lambda item: item[0])
    for _, dr, stop in raw_candidates:
        cand = _try_one(dr, stop)
        if cand is None:
            continue
        score, xy = cand
        result.append((score, xy))
        # 快速模式限制“找到的有效候选”数量，而不是预先截掉尚未验证的
        # 最近候选。后者会在障碍物封住近路时误报无停车位。
        if fast_search and len(result) >= 2:
            break
    return sorted(result, key=lambda item: item[0])


def parking_spot(env, gmap, target_xy, start_xy=None, start_yaw=None,
                 arm_limit_deg=55.0, planner_mode="astar",
                 full_collision_check=False):
    """返回行程与转向综合代价最低的可达停车点。"""
    candidates = _parking_candidates(env, gmap, target_xy, start_xy,
                                     start_yaw, arm_limit_deg, planner_mode,
                                     full_collision_check)
    return candidates[0][1] if candidates else None


def navigate_to(env, driver, target_xy, arm_limit_deg=55.0, move_away=True,
                full_collision_check=False):
    """A* 导航到目标旁；机械臂 j0 负责停车后的目标方向调整。

    停车点按路径长度与转向代价排序；到位后机械臂底座允许独立左右旋转。
    某个候选物理行驶失败时尝试下一个候选。
    目标距车过近时先沿远离目标的车身方向直线驶离。
    """
    planner_mode = driver.planner_mode
    if planner_mode in ("stable", "ustable", "zmp"):
        driver.planning_speed_scale = 1.0
        nominal_linear, nominal_turn = driver.nominal_motion_limits()
        driver.gmap.set_mechanics(env.mechanics_profile(
            nominal_speed_mps=nominal_linear,
            nominal_turn_rate_rps=nominal_turn,
            uncertainty_enabled=planner_mode in ("ustable", "zmp")))
    else:
        driver.gmap.set_mechanics(None)
    if move_away:
        _move_away_if_close(env, driver, target_xy)
    candidates = _parking_candidates(env, driver.gmap, target_xy,
                                     arm_limit_deg=arm_limit_deg,
                                     planner_mode=planner_mode,
                                     full_collision_check=full_collision_check)
    if not candidates:
        pos, _ = env.chassis_pose()
        print(f"[nav] 无可达停车点；车位 {pos[:2].round(3)} "
              f"可通行={driver.gmap.free(*pos[:2])}，目标 {np.round(target_xy, 3)}")
        return None, False
    for rank, (score, spot) in enumerate(candidates, start=1):
        print(f"[nav] {'首选' if rank == 1 else '备选'}停靠点 "
              f"({spot[0]:.3f},{spot[1]:.3f})，路线代价 {score:.2f}")
        pos, _ = env.chassis_pose()
        start = tuple(float(v) for v in pos[:2])
        turns_before = env.chassis_abs_turn_rad
        ok, _ = driver.plan_and_drive(start, spot)
        route_turns = env.chassis_abs_turn_rad - turns_before
        if route_turns > 2.5:
            print(f"[nav] 此段路径累计转向 {route_turns:.1f}rad，"
                  f"起点 {np.round(start, 3)}，终点 {np.round(spot, 3)}")
        if not ok:
            pos, _ = env.chassis_pose()
            print(f"[nav] 停车点执行失败，车位 {pos[:2].round(3)}，尝试下一个")
            continue  # 该候选物理行驶失败，回退到下一个候选
        # 携物导航的6.7 cm停止带可能让车停在候选点外侧，使低位放置姿态
        # 接近机械臂完全伸直。沿目标径向把闭环参考点收至0.38 m工位，
        # 最终通常落在0.38--0.45 m；全过程仍由轮速驱动和实体净空守卫完成。
        if bool(getattr(env, "holding", False)):
            radial = np.asarray(spot, dtype=float) - np.asarray(target_xy, dtype=float)
            radial_norm = float(np.linalg.norm(radial))
            if radial_norm > 1e-6:
                work_goal = (np.asarray(target_xy, dtype=float) +
                             radial / radial_norm * PARKING_STANDOFFS[0])
                if not driver.drive_to(work_goal, tol=0.067, timeout=20.0):
                    print("[nav] 携物工位径向精调失败，尝试下一个候选")
                    continue
        # 路径跟踪结束时保留车身实际航向，由 j0 回转台对准目标。这样既让
        # 车轮在行驶前先把车身转向路径，又避免到达工位后再次滑移转向，
        # 把已验证的停距横向扫偏。随后直接用实际底盘姿态验收三段 IK。
        pos, yaw = env.chassis_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        arm_base = env.arm_base_world()
        check_z = (LIFT_Z,
                   BLOCK_TOP - BLOCK_HALF + GRASP_CLEARANCE,
                   PLACE_DISC_TOP + BLOCK_HALF + PLACE_RELEASE_CLEARANCE)
        solutions = [Controller.ik_for_base(
            [target_xy[0], target_xy[1], z], arm_base, rotation) for z in check_z]
        physical_clear = driver.gmap.physical_clearance(*pos[:2]) >= 0.005
        if any(q is None for q in solutions) or not physical_clear:
            print(f"[nav] 实际停车位机械臂裕量不足，尝试下一个候选")
            continue
        if min(abs(float(np.sin(q[2]))) for q in solutions) < 0.55:
            print("[nav] 实际停车位过于接近机械臂伸直奇异区，尝试下一个候选")
            continue
        joint_margin = min(
            min(float(q[i] - ARM_LIMITS[i][0]),
                float(ARM_LIMITS[i][1] - q[i]))
            for q in solutions for i in range(4))
        if joint_margin < np.radians(5.0):
            print(f"[nav] 实际停车位关节余量不足，尝试下一个候选")
            continue
        # 返回规划停车点，调用方据此记录实际停车误差；此前返回实际位置会
        # 让报告中的误差恒为0，掩盖轮地滑移。
        return (float(spot[0]), float(spot[1])), True
    return None, False


def _block_obstacle_radius(block_xy, zone_xy):
    """返回方块的保守平面半径。

    三个目标使用互不重叠的指定落点，不能把每个已放置方块再扩成 0.10 m
    的虚拟圆盘，否则车辆在第一个放置工位会被规划器误判为困在障碍中。
    0.05 m 已覆盖 60 mm 方块的半对角线（42.4 mm）并保留约 8 mm 余量；
    栅格层还会再叠加车体半径和 40 mm 导航安全距。
    """
    del block_xy, zone_xy
    return BLOCK_HALF + 0.02


def sense_block_obstacles(env, per, no_render: bool, skip_colors=()):
    """感知未跳过的方块作为导航动态障碍，抓取前包含目标。

    返回 [(x, y, radius, color), ...]；方块按圆形膨胀（半边长 + 余量）。
    **关键：目标方块也必须作为障碍**——停车点位于目标旁 0.52m，
    若目标不作障碍，A* 路径会直接穿过目标方块，车行驶时把它撞飞
    （实测 seed123 trials3：blue 被压飞 0.69m → 随后抓空）。
    返回 (障碍, 未检测到的颜色)。no_render 时用真值。
    """
    obstacles = []
    missing = []
    zone_xy = (env.place_pos()[:2] if no_render or per.fixed_zone_xy is None
               else per.fixed_zone_xy)
    rgb = None if no_render else env.render()
    for color in ("red", "blue", "yellow"):
        if color in skip_colors:
            continue
        if no_render:
            p = env.block_pos(color)
            block_xy = (float(p[0]), float(p[1]))
        else:
            loc = per.locate(rgb, color)
            if loc is None:
                missing.append(color)
                continue
            block_xy = (float(loc[0]), float(loc[1]))
        obstacles.append((*block_xy, _block_obstacle_radius(block_xy, zone_xy), color))
    return obstacles, missing


def _path_end_yaw(path, fallback):
    points = np.asarray(path, dtype=float)
    if len(points) < 2:
        return float(fallback)
    delta = points[-1] - points[-2]
    return (float(np.arctan2(delta[1], delta[0]))
            if np.linalg.norm(delta) > 1e-9 else float(fallback))


def _path_length(path):
    points = np.asarray(path, dtype=float)
    return (0.0 if len(points) < 2 else
            float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))


def _full_task_transition(env, args, positions, zone, start_xy, start_yaw,
                          color, deadline):
    """联合搜索一次抓取—运输—放置的停车点与当前验证运输包线。"""
    if time.perf_counter() >= deadline:
        return None
    target = positions[color]
    pick_map = GridMap(mechanics=env.mechanics_profile(
        nominal_speed_mps=0.18, nominal_turn_rate_rps=0.65,
        uncertainty_enabled=args.planner == "ustable"))
    pick_map.add_obstacles([
        (*xy, _block_obstacle_radius(xy, zone), name)
        for name, xy in positions.items()
    ])
    pick_candidates = _parking_candidates(
        env, pick_map, target, start_xy=start_xy, start_yaw=start_yaw,
        # 任务层先用几何A*生成候选，再由同一MechanicsProfile逐路线验收；
        # 执行层仍运行完整力学A*。这样避免对每个组合重复状态格点搜索。
        planner_mode="astar", full_collision_check=True, fast_search=True)[:2]
    best = None
    for pick_rank, (_, pick_spot) in enumerate(pick_candidates, start=1):
        if time.perf_counter() >= deadline:
            break
        pick_path = pick_map.plan(start_xy, pick_spot, start_yaw, planner="astar")
        if pick_path is None:
            continue
        pick_yaw = _path_end_yaw(pick_path, start_yaw)
        pick_route = pick_map._resample_path(pick_path, spacing=0.18)
        pick_speed_scale = 0.40
        pick_mechanics = None
        # 当前模型在急转时可能要求降速。按从快到慢的离散档选择第一个
        # 满足同一安全阈值的档位，不通过放宽rho<=1来换取可行性。
        for scale in (1.0, .85, .70, .55, .40):
            candidate_profile = replace(
                pick_map.mechanics,
                nominal_speed_mps=pick_map.mechanics.nominal_speed_mps * scale,
                nominal_turn_rate_rps=pick_map.mechanics.nominal_turn_rate_rps * scale)
            candidate_assessment = candidate_profile.assess_route(
                pick_route, start_yaw)
            pick_speed_scale = scale
            pick_mechanics = candidate_assessment
            if candidate_assessment["feasible"]:
                break
        # 放置停车点和几何路径与运输姿态无关，只生成一次；三种姿态随后
        # 共享同一路线做力学验收，避免把同一个A*重复运行三次。
        delivery_map = GridMap(mechanics=None)
        delivery_map.add_obstacles([
            (*xy, _block_obstacle_radius(xy, zone), name)
            for name, xy in positions.items() if name != color
        ])
        offset = AUTO_DROP_OFFSETS[color]
        drop_xy = (float(zone[0] + offset[0]), float(zone[1] + offset[1]))
        drop_candidates = _parking_candidates(
            env, delivery_map, drop_xy, start_xy=pick_spot,
            start_yaw=pick_yaw, arm_limit_deg=60.0,
            planner_mode="astar", full_collision_check=True,
            fast_search=True)[:2]
        delivery_options = []
        for drop_rank, (_, drop_spot) in enumerate(drop_candidates, start=1):
            delivery_path = delivery_map.plan(
                pick_spot, drop_spot, pick_yaw, planner="astar")
            if delivery_path is not None:
                delivery_options.append((drop_rank, drop_spot, delivery_path))
        for profile_name, profile_spec in TRANSPORT_PROFILES.items():
            if time.perf_counter() >= deadline:
                break
            speed = 0.16 * profile_spec["speed_scale"]
            turn_rate = 0.65 * profile_spec["speed_scale"]
            payload_profile = env.mechanics_profile(
                payload_color=color,
                payload_offset=(profile_spec["front_m"], 0.0,
                                profile_spec["payload_z_m"]),
                nominal_speed_mps=speed,
                nominal_turn_rate_rps=turn_rate,
                uncertainty_enabled=args.planner == "ustable")
            chassis_z = float(env.chassis_pose()[0][2])
            c, s = np.cos(pick_yaw), np.sin(pick_yaw)
            rotation = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            arm_base = (np.asarray([pick_spot[0], pick_spot[1], chassis_z], dtype=float) +
                        rotation @ np.asarray(ARM_OFFSET, dtype=float))
            carry_xy = arm_base[:2] + profile_spec["front_m"] * np.asarray([c, s])
            carry_solutions = [Controller.ik_for_base(
                [carry_xy[0], carry_xy[1], height], arm_base, rotation)
                for height in (0.40, profile_spec["tool_z_m"])]
            if any(q is None for q in carry_solutions):
                continue
            for drop_rank, drop_spot, delivery_path in delivery_options:
                delivery_yaw = _path_end_yaw(delivery_path, pick_yaw)
                delivery_route = delivery_map._resample_path(
                    delivery_path, spacing=0.18)
                delivery_speed_scale = 0.40
                delivery_mechanics = None
                for scale in (1.0, .85, .70, .55, .40):
                    candidate_profile = replace(
                        payload_profile,
                        nominal_speed_mps=payload_profile.nominal_speed_mps * scale,
                        nominal_turn_rate_rps=payload_profile.nominal_turn_rate_rps * scale)
                    candidate_assessment = candidate_profile.assess_route(
                        delivery_route, pick_yaw)
                    delivery_speed_scale = scale
                    delivery_mechanics = candidate_assessment
                    if candidate_assessment["feasible"]:
                        break
                if not pick_mechanics["feasible"] or not delivery_mechanics["feasible"]:
                    continue
                # 路线代价已包含路程、转角、机械功与安全暴露；固定抓放时间
                # 对所有颜色相同，不影响排序，因此不额外写经验权重。
                geometric_delivery_cost = delivery_map.route_cost(
                    delivery_path, pick_yaw)
                # pick_map保存的是名义速度模型；当前动作可能已由速度分档
                # 降速到可行档。几何代价在无力学地图上计算，再显式加入
                # 已通过验收的力学风险，避免名义档拒绝造成总成本为inf。
                cost = (delivery_map.route_cost(pick_path, start_yaw) +
                        geometric_delivery_cost + delivery_mechanics["risk_cost"])
                action = {
                    "color": color,
                    "pick_spot": [float(v) for v in pick_spot],
                    "drop_spot": [float(v) for v in drop_spot],
                    "drop_xy": [float(v) for v in drop_xy],
                    "transport_profile": profile_name,
                    "transport": {
                        **dict(profile_spec),
                        "speed_scale": float(
                            profile_spec["speed_scale"] * delivery_speed_scale),
                    },
                    "pick_speed_scale": float(pick_speed_scale),
                    "pick_candidate_rank": pick_rank,
                    "drop_candidate_rank": drop_rank,
                    "pick_path_m": _path_length(pick_path),
                    "delivery_path_m": _path_length(delivery_path),
                    "cost": float(cost),
                    "max_safety_utilization": float(max(
                        pick_mechanics["max_safety_utilization"],
                        delivery_mechanics["max_safety_utilization"])),
                    "active_constraint": (pick_mechanics["active_constraint"]
                                          if pick_mechanics["max_safety_utilization"] >=
                                          delivery_mechanics["max_safety_utilization"]
                                          else delivery_mechanics["active_constraint"]),
                    "safety_exposure_s": float(
                        pick_mechanics["safety_exposure_s"] +
                        delivery_mechanics["safety_exposure_s"]),
                    "end_xy": [float(v) for v in drop_spot],
                    "end_yaw": float(delivery_yaw),
                }
                if best is None or action["cost"] < best["cost"]:
                    best = action
    return best


def _plan_full_remaining_mission(env, args, positions, zone, candidates,
                                 start_xy, start_yaw):
    """小规模有限状态搜索；每次执行首项后再依据真实状态滚动重算。"""
    started = time.perf_counter()
    deadline = started + FULL_PLAN_BUDGET_S
    states = [{"remaining": tuple(sorted(candidates)), "positions": dict(positions),
               "xy": tuple(start_xy), "yaw": float(start_yaw),
               "cost": 0.0, "actions": []}]
    expanded = 0
    timed_out = False
    while states and states[0]["remaining"]:
        next_states = []
        for state in states:
            for color in state["remaining"]:
                if time.perf_counter() >= deadline:
                    timed_out = True
                    break
                action = _full_task_transition(
                    env, args, state["positions"], zone, state["xy"],
                    state["yaw"], color, deadline)
                expanded += 1
                if action is None:
                    continue
                new_positions = dict(state["positions"])
                new_positions[color] = tuple(action["drop_xy"])
                next_states.append({
                    "remaining": tuple(c for c in state["remaining"] if c != color),
                    "positions": new_positions,
                    "xy": tuple(action["end_xy"]), "yaw": action["end_yaw"],
                    "cost": float(state["cost"] + action["cost"]),
                    "actions": state["actions"] + [action],
                })
            if timed_out:
                break
        if timed_out or not next_states:
            break
        # 每个(已完成集合,末目标)保留两种末端状态，避免单一局部最优锁死后续。
        grouped = {}
        for state in sorted(next_states, key=lambda item: item["cost"]):
            key = (state["remaining"], state["actions"][-1]["color"])
            grouped.setdefault(key, [])
            if len(grouped[key]) < 2:
                grouped[key].append(state)
        states = [item for group in grouped.values() for item in group][:12]
    complete = [state for state in states if not state["remaining"]]
    if not complete:
        return None, {
            "complete": False, "timed_out": timed_out,
            "expanded_transitions": expanded,
            "planning_wall_s": float(time.perf_counter() - started),
            "budget_s": FULL_PLAN_BUDGET_S,
        }
    best = min(complete, key=lambda item: item["cost"])
    return best, {
        "complete": True, "timed_out": timed_out,
        "expanded_transitions": expanded,
        "planning_wall_s": float(time.perf_counter() - started),
        "budget_s": FULL_PLAN_BUDGET_S,
        "predicted_total_cost": float(best["cost"]),
        "predicted_sequence": [a["color"] for a in best["actions"]],
    }


def _plan_geometric_remaining_mission(env, positions, zone, candidates,
                                      start_xy, start_yaw, branch=2,
                                      first_allowed=None):
    """快速搜索完整几何可行序列，并保留多种末端停车位。

    顺序层只需回答“后续是否仍有停车链”，因此直接枚举与随机布局验收
    相同的16个名义停车点并运行栅格A*。当前动作仍由停车IK和实际控制器
    二次验收。搜索在预算内完成时可排除 blue-last 死局；超时时会明确记录
    回退，不能据此声称所有随机布局都有完整顺序保证。
    """
    started = time.perf_counter()
    deadline = started + GEOMETRIC_PLAN_BUDGET_S

    def quick_spots(gmap, target_xy, origin_xy):
        # 先按直线下界排序，只对最接近的可通行候选运行A*；相比对16个
        # 候选全部搜索，三物块完整序列的规划时间可降低一个数量级。
        raw = []
        for sx, sy in SimEnv._parking_positions(*target_xy):
            if gmap.free(sx, sy):
                raw.append((float(np.hypot(sx - origin_xy[0],
                                          sy - origin_xy[1])),
                            (float(sx), float(sy))))
        found = []
        for _, spot in sorted(raw, key=lambda item: item[0]):
            if time.perf_counter() >= deadline:
                break
            path = gmap.astar(origin_xy, spot)
            if path is None:
                continue
            found.append((_path_length(path), spot))
            if len(found) >= branch:
                break
        return found
    states = [{"remaining": tuple(sorted(candidates)),
               "positions": dict(positions), "xy": tuple(start_xy),
               "yaw": float(start_yaw), "cost": 0.0, "actions": []}]
    expanded = 0
    timed_out = False
    while states and states[0]["remaining"]:
        next_states = []
        for state in states:
            for color in state["remaining"]:
                if (not state["actions"] and first_allowed is not None and
                        color not in first_allowed):
                    continue
                if time.perf_counter() >= deadline:
                    timed_out = True
                    break
                expanded += 1
                pick_map = GridMap()
                pick_map.add_obstacles([
                    (*xy, _block_obstacle_radius(xy, zone), name)
                    for name, xy in state["positions"].items()
                ])
                delivery_map = GridMap()
                delivery_map.add_obstacles([
                    (*xy, _block_obstacle_radius(xy, zone), name)
                    for name, xy in state["positions"].items() if name != color
                ])
                target = state["positions"][color]
                offset = AUTO_DROP_OFFSETS[color]
                drop_xy = (float(zone[0] + offset[0]),
                           float(zone[1] + offset[1]))
                pick_options = quick_spots(pick_map, target, state["xy"])
                for pick_cost, pick_spot in pick_options:
                    drop_options = quick_spots(delivery_map, drop_xy, pick_spot)
                    for drop_cost, drop_spot in drop_options:
                        action = {
                            "color": color,
                            "pick_spot": [float(v) for v in pick_spot],
                            "drop_spot": [float(v) for v in drop_spot],
                            "drop_xy": [float(v) for v in drop_xy],
                            "cost": float(pick_cost + drop_cost),
                            "end_xy": [float(v) for v in drop_spot],
                            "end_yaw": float(state["yaw"]),
                            "planning_level": "complete_geometric",
                        }
                        new_positions = dict(state["positions"])
                        new_positions[color] = drop_xy
                        next_states.append({
                            "remaining": tuple(
                                c for c in state["remaining"] if c != color),
                            "positions": new_positions,
                            "xy": tuple(drop_spot),
                            "yaw": float(state["yaw"]),
                            "cost": float(state["cost"] + action["cost"]),
                            "actions": state["actions"] + [action],
                        })
            if timed_out:
                break
        if timed_out or not next_states:
            states = next_states
            break
        grouped = {}
        for state in sorted(next_states, key=lambda item: item["cost"]):
            last = state["actions"][-1]["color"]
            key = (state["remaining"], last)
            bucket = grouped.setdefault(key, [])
            # 同一已完成集合保留不同停车位分支，避免局部最短路线封死后续。
            if len(bucket) < branch:
                bucket.append(state)
        states = [item for bucket in grouped.values() for item in bucket][:24]
    complete = [state for state in states if not state["remaining"]]
    best = min(complete, key=lambda item: item["cost"]) if complete else None
    return best, {
        "complete": best is not None,
        "timed_out": timed_out,
        "expanded_transitions": expanded,
        "planning_wall_s": float(time.perf_counter() - started),
        "budget_s": GEOMETRIC_PLAN_BUDGET_S,
        "predicted_sequence": ([] if best is None else
                               [a["color"] for a in best["actions"]]),
        "predicted_total_cost": (None if best is None else float(best["cost"])),
    }


def main():
    ap = argparse.ArgumentParser(description="移动机械臂：导航 + 抓取")
    ap.add_argument("--instruction", default="把红色方块放到绿色区域")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--retries", type=int, default=1,
                    help="单次任务失败后的最大重新观察/执行次数（默认 1）")
    layout_group = ap.add_mutually_exclusive_group()
    layout_group.add_argument(
        "--random", dest="random", action="store_true", default=True,
        help="随机生成红、黄、蓝方块位置（默认启用；保留此参数以兼容旧命令）")
    layout_group.add_argument(
        "--fixed-layout", dest="random", action="store_false",
        help="使用 scene.xml 中的固定方块位置，供建模检查和对照实验使用")
    ap.add_argument("--seed", type=int, default=None,
                    help="随机布局种子；省略时每次生成新布局")
    ap.add_argument("--calib-check", action="store_true", help="只做相机标定自检")
    ap.add_argument("--no-render", action="store_true", help="禁用渲染，感知用真值")
    ap.add_argument("--save-frames", action="store_true", help="保存关键帧截图")
    ap.add_argument("--viewer", action="store_true", help="弹出 MuJoCo 实时 3D 视窗")
    ap.add_argument("--viewer-delay", type=float, default=0.0,
                    help="动作开始前保持弹窗的秒数（录屏准备使用）")
    ap.add_argument("--viewer-hold", type=float, default=0.0,
                    help="动作结束后保持最终画面的秒数（录屏收尾使用）")
    ap.add_argument("--video", type=str, default="",
                    help="录制运行过程到 mp4 文件（如 output/demo.mp4）")
    ap.add_argument("--dur", type=float, default=5.0,
                    help="录制视频目标时长（秒），建议 3-6")
    ap.add_argument("--report", default="output/evaluation_report.json",
                    help="JSON 评测报告路径")
    ap.add_argument("--auto", action="store_true",
                    help="自主模式：自行感知场上方块、A* 规划路径并连续放置所有方块（无需指定目标颜色）")
    ap.add_argument("--tracking", choices=("legacy", "lookahead", "stopgo"), default="stopgo",
                    help=("路线跟踪器；stopgo先原地对准再直行，偏航超限会停车重对准；"
                          "lookahead与legacy保留为对照"))
    ap.add_argument("--planner", choices=("astar", "lattice", "hybrid", "stable",
                                           "ustable", "zmp"), default="astar",
                    help=("全局规划器；hybrid为32航向强运动学基线，stable为旧B4，"
                          "ustable为不确定性约束快速B4，zmp为保守轮载强基线"))
    ap.add_argument("--task-planner", choices=("greedy", "rolling", "full"), default="full",
                    help=("多物块目标选择；full（默认）联合搜索顺序和抓放停车点，"
                          "使用当前验证运输包线；rolling与greedy保留为消融基线"))
    ap.add_argument("--carry-mode",
                    choices=("assisted", "physical", "virtual", "weld"),
                    default="assisted",
                    help=("运输方式；assisted在真实试抬后启用辅助约束，physical全程"
                          "仅靠接触摩擦，virtual为位姿写回消融，weld是assisted旧别名"))
    ap.add_argument("--operation-hold", choices=("brake", "lock"), default="brake",
                    help="机械臂操作时底盘保持；brake为物理阻尼制动，lock为旧位置写回")
    args = ap.parse_args()

    if args.trials < 1:
        ap.error("--trials 必须至少为 1")
    if args.retries < 0:
        ap.error("--retries 不能为负数")
    if args.auto and args.trials != 1:
        ap.error("--auto 目前每次运行一个场景，请将 --trials 设为 1")
    if args.no_render and (args.calib_check or args.save_frames or args.video):
        ap.error("--calib-check、--save-frames 和 --video 需要启用渲染")
    if args.dur <= 0:
        ap.error("--dur 必须大于 0")

    target_color = zone = None
    if not args.calib_check:
        if args.auto:
            zone = "green"   # 自主模式固定使用绿色放置区，目标由系统自行选择
        else:
            try:
                target_color, zone = parse_instruction(args.instruction)
            except ValueError as exc:
                ap.error(str(exc))

    print("加载移动机械臂场景 ...")
    env = SimEnv(render=not args.no_render, viewer=args.viewer,
                 carry_mode=args.carry_mode, operation_hold=args.operation_hold)
    per = Perception(env)
    ctrl = Controller(env)
    gmap = GridMap(mechanics=env.mechanics_profile(
        uncertainty_enabled=args.planner in ("ustable", "zmp"))
                   if args.planner in ("stable", "ustable", "zmp") else None)
    driver = KinematicDriver(env, gmap, tracking_mode=args.tracking,
                             planner_mode=args.planner)
    if args.random and args.seed is None:
        args.seed = secrets.randbits(32)
    rng = np.random.default_rng(args.seed)
    if args.random:
        print(f"[random] 本次布局种子: {args.seed}")
    else:
        print("[layout] 使用 scene.xml 固定方块位置")

    if args.calib_check:
        try:
            run_calib_check(env)
        finally:
            env.close_visual()
        return

    if not args.no_render:
        initial_zone = per.locate_zone(env.render(), zone, PLACE_DISC_TOP)
        if initial_zone is None:
            raise RuntimeError("启动时未检测到固定绿色目标区，无法安全执行")
        per.fixed_zone_xy = tuple(float(v) for v in initial_zone[:2])
        print(f"[perception] 绿色目标区 RGB 定位: "
              f"({per.fixed_zone_xy[0]:.3f}, {per.fixed_zone_xy[1]:.3f})")

    if args.auto:
        print(f"自主模式: 放置区=【{zone}】，目标由系统依据场上方块自行选择\n")
    else:
        print(f"指令解析: 目标=【{target_color}】 放置区=【{zone}】\n")

    records = []
    run_started = time.perf_counter()
    if args.video:
        out_path = pathlib.Path(args.video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        env.attach_video(out_path, dur=args.dur)
        print(f"[video] 正在录制（目标时长 {args.dur:.1f}s） → {out_path}")
    try:
        if args.viewer and args.viewer_delay > 0:
            print(f"[viewer] {args.viewer_delay:.1f}s 后开始动作 ...")
            time.sleep(args.viewer_delay)
        if args.auto:
            records = _run_auto(env, per, ctrl, driver, rng, args, zone)
        else:
            records = _run_trials(env, per, ctrl, driver, rng, args, target_color, zone)
    finally:
        if args.viewer and args.viewer_hold > 0:
            print(f"[viewer] 保持最终画面 {args.viewer_hold:.1f}s ...")
            time.sleep(args.viewer_hold)
        env.close_visual()
        if args.video:
            print(f"[video] 录制完成 → {pathlib.Path(args.video).resolve()}")

    report_path = write_report(
        args, target_color, zone, records, time.perf_counter() - run_started,
        dynamics=env.dynamics_summary(), planning=driver.planning_summary())
    print(f"[report] 评测报告 → {report_path}")
    if any(not record["success"] for record in records):
        raise SystemExit(1)


def _run_single(env, per, ctrl, driver, args, target_color, zone, seq,
                mission_plan=None):
    """执行一次单目标闭环（放置区感知 + attempt 循环 + 落点验证）。

    返回 (success, trial_record)。调用方负责 env.reset() 与场上状态管理：
    auto 模式连续调用时不 reset，保持场上方块/放置区状态延续。
    """
    print(f"\n================ 任务 {seq}: 目标=【{target_color}】 ================")
    trial_started = time.perf_counter()
    sim_started = float(env.data.time)
    path_started = env.chassis_distance_m
    turn_started = env.chassis_abs_turn_rad
    trial_record = {
        "trial": seq,
        "success": False,
        "target_color": target_color or "auto",
        "attempts": [],
        "mission_plan": mission_plan,
    }

    # ---- 放置区：固定工位（视觉检测，v1 同口径） ----
    physical_zone_xy = env.place_pos()[:2]
    if args.no_render:
        place_xy = tuple(float(v) for v in physical_zone_xy)
    else:
        rgb = env.render()
        if args.save_frames:
            save_frame(env, f"task{seq}_scene")
        if args.auto and per.fixed_zone_xy is not None:
            zone_loc = (*per.fixed_zone_xy, 0.0)
        else:
            zone_loc = per.locate_zone(rgb, zone, PLACE_DISC_TOP)
        if zone_loc is None:
            reason = f"未检测到 {zone} 放置区"
            print(f"[perception] {reason}，安全终止本任务")
            trial_record.update({
                "failure_reason": reason,
                "attempt_count": 0,
                "final_position_xyz": [float(v) for v in env.block_pos(target_color)],
                "final_offset_m": None,
                "elapsed_s": float(time.perf_counter() - trial_started),
                "simulated_task_s": float(env.data.time - sim_started),
                "chassis_path_m": float(env.chassis_distance_m - path_started),
                "chassis_abs_turn_rad": float(env.chassis_abs_turn_rad - turn_started),
            })
            return False, trial_record
        zx, zy, zone_area = zone_loc
        place_xy = (zx, zy)
        print(f"[perception] 检测到 {zone} 放置区（面积 {zone_area:.0f}px）"
              f" → ({zx:.3f}, {zy:.3f})")

    if args.auto:
        dx, dy = AUTO_DROP_OFFSETS[target_color]
        place_xy = (place_xy[0] + dx, place_xy[1] + dy)
        print(f"[place] {target_color} 独立落点 ({place_xy[0]:.3f}, {place_xy[1]:.3f})")

    success = False
    for attempt in range(1, args.retries + 2):
        recovery_log = []
        if attempt > 1:
            print(f"\n[retry] 开始第 {attempt} 次尝试前的安全恢复")
            recovery_log = ctrl.recover_for_retry(target_color, BLOCK_TOP)
            for line in recovery_log:
                print(line)

        # ---- 感知目标方块 ----
        true_before = env.block_pos(target_color)
        if args.no_render:
            tx, ty = float(true_before[0]), float(true_before[1])
            target_error = None
            print(f"[perception](降级) 目标真值 ({tx:.3f}, {ty:.3f})")
        else:
            rgb = env.render()
            target_loc = per.locate(rgb, target_color)
            if target_loc is None:
                reason = f"第 {attempt} 次尝试未检测到 {target_color} 方块"
                print(f"[perception] {reason}，安全终止本任务")
                trial_record["attempts"].append({
                    "attempt": attempt, "success": False,
                    "failure_reason": reason, "recovery_log": recovery_log})
                break
            tx, ty, target_area = target_loc
            target_error = float(np.hypot(tx - true_before[0], ty - true_before[1]))
            print(f"[perception] 检测到 {target_color} 方块（面积 {target_area:.0f}px）"
                  f" 视觉坐标 ({tx:.3f}, {ty:.3f})，定位误差 {target_error * 100:.1f}cm")

        # ---- 感知全部尚未拾取的方块作为导航障碍（包括目标） ----
        block_obstacles, missing_blocks = sense_block_obstacles(
            env, per, args.no_render)
        for ox, oy, orr, ocolor in block_obstacles:
            print(f"[nav] 避障: {ocolor}方块 @({ox:.3f},{oy:.3f}) 半径{orr:.2f}m")
        driver.gmap.clear_dynamic()
        driver.gmap.add_obstacles(block_obstacles)

        action_started = time.perf_counter()
        attempt_log = []
        controller_success = False
        visual_success = False
        final_visual_xy = None
        visual_offset = None
        nav_pick_error = None
        nav_place_error = None

        # ---- 1) 导航到方块旁 ----
        if missing_blocks:
            spot1, nav1_ok = None, False
            attempt_log.append(f"[nav] 未检测到障碍方块: {', '.join(missing_blocks)}")
        else:
            driver.transport_speed_scale = 1.0
            spot1, nav1_ok = navigate_to(
                env, driver, (tx, ty),
                full_collision_check=(args.task_planner == "full"))
        if not nav1_ok:
            attempt_log.append("[nav] 无法规划到方块停靠点")
            print("[nav] 导航到方块失败")
        else:
            pos, _ = env.chassis_pose()
            nav_pick_error = float(np.hypot(pos[0] - spot1[0], pos[1] - spot1[1]))
            print(f"[nav] 已停靠方块旁 ({pos[0]:.3f},{pos[1]:.3f})，"
                  f"停靠误差 {nav_pick_error * 100:.1f}cm")

            # ---- 2) 抓取 ----
            target_moved = False
            if not args.no_render:
                updated = per.locate(env.render(), target_color)
                if updated is not None:
                    shift = float(np.hypot(updated[0] - tx, updated[1] - ty))
                    if shift > 0.08:
                        target_moved = True
                        print(f"[perception] 目标移动 {shift * 100:.1f}cm，重新观察并规划")
                    else:
                        tx, ty = float(updated[0]), float(updated[1])
                        print(f"[perception] 停车后再次定位目标 ({tx:.3f}, {ty:.3f})")
            else:
                # 无渲染回归使用仿真真值模拟同一停车后视觉刷新，不能继续使用
                # 导航前的旧坐标，否则轮胎或气流造成的轻微移动会被误算为抓取失败。
                updated = env.block_pos(target_color)
                shift = float(np.hypot(updated[0] - tx, updated[1] - ty))
                if shift > 0.15:
                    target_moved = True
                    print(f"[perception](降级) 目标移动 {shift * 100:.1f}cm，需重新导航")
                elif shift > 0.005:
                    tx, ty = float(updated[0]), float(updated[1])
                    print(f"[perception](降级) 停车后刷新目标 ({tx:.3f}, {ty:.3f})")
            if target_moved:
                held, pick_log = False, ["[result] 目标位置变化过大，需重新导航"]
            else:
                held, pick_log = ctrl.pick((tx, ty), target_color, BLOCK_TOP)
            attempt_log += pick_log
            for line in pick_log:
                print(line)
            env.holding = bool(held)  # 导航途中 drive_to 据此重新夹紧（防掉块）
            if not held:
                print("[result] 抓取失败，进入恢复重试")
            else:
                # 转运姿态：把方块收到臂基座近前方、抬到安全高度（避障行驶）
                transport_name = ((mission_plan or {}).get("transport_profile")
                                  if mission_plan else None)
                transport = ((mission_plan or {}).get("transport")
                             if mission_plan else None)
                if transport is None:
                    transport = (TRANSPORT_PROFILES.get(transport_name)
                                 if transport_name else None)
                if transport is None:
                    transport_name = "legacy_fixed"
                    transport = {"front_m": CARRY_FRONT, "tool_z_m": LIFT_Z,
                                 "payload_z_m": LIFT_Z, "speed_scale": 1.0}
                driver.transport_speed_scale = float(transport["speed_scale"])
                base = env.arm_base_world()
                pos, yaw = env.chassis_pose()
                front = np.array([np.cos(yaw), np.sin(yaw)])
                carry = base[:2] + float(transport["front_m"]) * front
                log_carry = []
                log_carry.append(
                    f"[full] 运输姿态={transport_name}，速度比例="
                    f"{transport['speed_scale']:.2f}")
                cur_tool = env.tool_pos()
                carry_ready = ctrl.move_xy(
                    float(cur_tool[0]), float(cur_tool[1]),
                    float(carry[0]), float(carry[1]), 0.40,
                    log=lambda m: log_carry.append(m))
                if carry_ready:
                    carry_ready = ctrl.move_tool(
                        [float(carry[0]), float(carry[1]),
                         float(transport["tool_z_m"])],
                        n_seg=6, log=lambda m: log_carry.append(m))
                attempt_log += log_carry

                # ---- 3) 导航到放置区旁 ----
                if carry_ready:
                    # 抓取后重新观察放置区与其余方块；遮挡时只沿用本轮先前的 RGB 定位。
                    if not args.no_render:
                        refreshed_zone = per.locate_zone(env.render(), zone, PLACE_DISC_TOP)
                        if refreshed_zone is not None and np.hypot(
                                refreshed_zone[0] - per.fixed_zone_xy[0],
                                refreshed_zone[1] - per.fixed_zone_xy[1]) < 0.03:
                            per.fixed_zone_xy = (float(refreshed_zone[0]),
                                                 float(refreshed_zone[1]))
                            dx, dy = AUTO_DROP_OFFSETS[target_color] if args.auto else (0.0, 0.0)
                            place_xy = (per.fixed_zone_xy[0] + dx,
                                        per.fixed_zone_xy[1] + dy)
                            print(f"[perception] 抓取后更新绿色区域 ({place_xy[0]:.3f}, {place_xy[1]:.3f})")
                    delivery_obstacles, missing_delivery = sense_block_obstacles(
                        env, per, args.no_render, skip_colors=(target_color,))
                    previous_obstacles = {obstacle[3]: obstacle for obstacle in block_obstacles}
                    for color in missing_delivery:
                        if color in previous_obstacles:
                            delivery_obstacles.append(previous_obstacles[color])
                            print(f"[perception] {color} 暂被遮挡，沿用本轮先前的 RGB 位置")
                    block_obstacles = delivery_obstacles
                    driver.gmap.clear_dynamic()
                    driver.gmap.add_obstacles(delivery_obstacles)
                    # 刚抓起的方块有时已经位于绿色工位旁。先直线退出
                    # 车轮碰撞区，再检查臂能否原位放下；只有够不到才驶往
                    # 新停车点，避免第二、三块在工位附近反复转圈。
                    moved_away = _move_away_if_close(
                        env, driver, place_xy, threshold=0.33, max_dist=0.15)
                    if ctrl.can_place_here(place_xy, arm_limit_deg=60.0):
                        pos2, _ = env.chassis_pose()
                        spot2 = (float(pos2[0]), float(pos2[1]))
                        nav2_ok = True
                        print(f"[nav] 放置点已在机械臂工作区，原位放置；车位 "
                              f"({spot2[0]:.3f},{spot2[1]:.3f})")
                    else:
                        spot2, nav2_ok = navigate_to(
                            env, driver, place_xy, arm_limit_deg=60.0,
                            move_away=not moved_away,
                            full_collision_check=(args.task_planner == "full"))
                else:
                    spot2, nav2_ok = None, False
                    attempt_log.append("[result] 转运姿态不可达")
                if not nav2_ok:
                    attempt_log.append("[result] 无法规划到放置区停靠点")
                    print("[nav] 导航到放置区失败")
                else:
                    pos2, _ = env.chassis_pose()
                    nav_place_error = float(np.hypot(
                        pos2[0] - spot2[0], pos2[1] - spot2[1]))
                    print(f"[nav] 已停靠放置区旁 ({pos2[0]:.3f},{pos2[1]:.3f})，"
                          f"停靠误差 {nav_place_error * 100:.1f}cm")

                    # ---- 4) 转运放置 ----
                    placed, place_log = ctrl.place(place_xy, target_color)
                    env.holding = env._carry is not None
                    attempt_log += place_log
                    for line in place_log:
                        print(line)
                    controller_success = placed

                    # 先尝试原位视觉验证。若目标已经清楚可见，避免无谓的
                    # 底盘转向/退车把刚放好的轻质方块推离落点。
                    if env._carry is None:
                        needs_clear_view = not args.no_render
                        if not args.no_render:
                            visible = per.locate(
                                env.render(), target_color,
                                plane_z=PLACE_DISC_TOP + 2 * BLOCK_HALF)
                            if visible is not None and np.hypot(
                                    visible[0] - place_xy[0],
                                    visible[1] - place_xy[1]) < PLACE_TARGET_TOL:
                                needs_clear_view = False
                                print("[verify] 原位已看清落点，跳过退车")
                        if needs_clear_view:
                            before_retreat = env.chassis_xy().copy()
                            driver.gmap.clear_dynamic()
                            driver.gmap.add_obstacles([
                                obstacle for obstacle in block_obstacles
                                if obstacle[3] != target_color] + [
                                (place_xy[0], place_xy[1],
                                 _block_obstacle_radius(place_xy, place_xy))])
                            retreat_ok = driver.back_away_from(place_xy)
                            after_retreat = env.chassis_xy().copy()
                            print(f"[nav] 放置后车位 {before_retreat.round(3)} -> {after_retreat.round(3)}")
                            if retreat_ok:
                                print("[nav] 放置后退开，重新观察目标区")
                            elif driver.move_to_clear_view(place_xy):
                                print("[nav] 后退受阻，转至观察位重新观察目标区")

                    # ---- 5) 视觉验证落点 ----
                    final_state = env.block_pos(target_color)
                    if args.no_render:
                        final_visual_xy = [float(final_state[0]), float(final_state[1])]
                        visual_offset = float(np.hypot(
                            final_state[0] - physical_zone_xy[0],
                            final_state[1] - physical_zone_xy[1]))
                        visual_success = placed
                    else:
                        final_rgb = env.render()
                        final_loc = per.locate(
                            final_rgb, target_color,
                            plane_z=PLACE_DISC_TOP + 2 * BLOCK_HALF)
                        if final_loc is None:
                            visual_success = False
                            final_visual_xy = None
                            visual_offset = None
                        else:
                            fx, fy, _ = final_loc
                            final_visual_xy = [float(fx), float(fy)]
                            visual_offset = float(np.hypot(
                                fx - place_xy[0], fy - place_xy[1]))
                            visual_success = visual_offset < PLACE_TARGET_TOL
        action_elapsed = time.perf_counter() - action_started
        print(f"[第 {attempt} 次执行耗时] {action_elapsed:.1f}s")

        success = bool(controller_success and visual_success)
        if success:
            failure_reason = None
        elif not controller_success:
            failure_reason = _failure_reason(attempt_log)
        elif final_visual_xy is None:
            failure_reason = "执行后视觉未检测到目标方块"
        else:
            failure_reason = f"视觉后置条件未满足：距目标区 {visual_offset:.3f}m"

        attempt_record = {
            "attempt": attempt,
            "success": success,
            "target_estimate_xy": [float(tx), float(ty)],
            "target_truth_xy": [float(true_before[0]), float(true_before[1])],
            "target_localization_error_m": target_error,
            "nav_pick_error_m": nav_pick_error,
            "nav_place_error_m": nav_place_error,
            "controller_success": bool(controller_success),
            "visual_verification_success": bool(visual_success),
            "final_visual_estimate_xy": final_visual_xy,
            "visual_offset_m": visual_offset,
            "final_state_xyz": [float(v) for v in env.block_pos(target_color)],
            "elapsed_s": float(action_elapsed),
            "failure_reason": failure_reason,
            "recovery_log": recovery_log,
            "control_log": attempt_log,
        }
        trial_record["attempts"].append(attempt_record)

        if args.save_frames:
            save_frame(env, f"task{seq}_attempt{attempt}_final")

        verification = "通过" if visual_success else "未通过"
        offset_text = "未检测到" if visual_offset is None else f"{visual_offset:.3f}m"
        print(f"[verify] 视觉后置条件: {verification}，落点误差 {offset_text}")
        if success:
            break
        if attempt <= args.retries:
            print(f"[retry] 本次失败：{failure_reason}；重新观察后再试")

    # 最后一轮失败也必须解除携带状态，防止失败物块被带入下一个颜色任务。
    if not success and env.carry_offset() is not None:
        cleanup_log = ctrl.recover_for_retry(target_color, BLOCK_TOP)
        env.holding = False
        if trial_record["attempts"]:
            trial_record["attempts"][-1].setdefault("recovery_log", []).extend(cleanup_log)
        for line in cleanup_log:
            print(line)

    final = env.block_pos(target_color)
    physical_zone_offset = float(np.hypot(
        final[0] - physical_zone_xy[0], final[1] - physical_zone_xy[1]))
    last_attempt = trial_record["attempts"][-1] if trial_record["attempts"] else {}
    trial_record.update({
        "success": success,
        "attempt_count": len(trial_record["attempts"]),
        "failure_reason": None if success else last_attempt.get("failure_reason"),
        "final_position_xyz": [float(v) for v in final],
        "final_offset_m": physical_zone_offset,
        "elapsed_s": float(time.perf_counter() - trial_started),
        "simulated_task_s": float(env.data.time - sim_started),
        "chassis_path_m": float(env.chassis_distance_m - path_started),
        "chassis_abs_turn_rad": float(env.chassis_abs_turn_rad - turn_started),
    })
    driver.transport_speed_scale = 1.0
    return success, trial_record


def _run_trials(env, per, ctrl, driver, rng, args, target_color, zone):
    """批量模式：每回合 reset 场景，执行指定目标，统计成功率。"""
    records = []
    ok_count = 0
    for trial in range(1, args.trials + 1):
        print(f"\n================ 第 {trial}/{args.trials} 次试验 ================")
        env.reset()
        if args.random:
            env.randomize_blocks(rng)
            env.drop_blocks(400)
        env.reset_dynamics_summary()
        success, record = _run_single(env, per, ctrl, driver, args,
                                      target_color, zone, trial)
        records.append(record)
        ok_count += int(success)
        print(f"---- 本回合结果: {'成功' if success else '失败'} ----")
    print(f"\n============ 汇总: {ok_count}/{args.trials} 成功 ============")
    return records


def choose_target(env, per, args, done, failed):
    """自主决策：比较候选的抓取与送达 A* 路线及预计转向代价。

    仅选择两段均可达且综合代价最低的候选。
    """
    colors = ("red", "blue", "yellow")
    candidates = [c for c in colors if c not in done and c not in failed]
    if not candidates:
        return None, {}
    # 感知候选位置
    pos = {}
    rgb = None if args.no_render else env.render()
    for c in colors:
        if args.no_render:
            p = env.block_pos(c)
            pos[c] = (float(p[0]), float(p[1]))
        else:
            loc = per.locate(rgb, c)
            if loc is not None:
                pos[c] = (float(loc[0]), float(loc[1]))
    if not any(c in pos for c in candidates):
        print("[auto] 场上未感知到任何候选方块")
        return None, {}
    cp, _ = env.chassis_pose()
    start = (float(cp[0]), float(cp[1]))
    zone = (env.place_pos()[:2] if args.no_render else
            np.asarray(per.fixed_zone_xy, dtype=float))
    print(f"[auto] 当前底盘位置 ({start[0]:.3f}, {start[1]:.3f})")
    info = {}
    best = None
    full_diagnostics = None
    if args.task_planner == "full":
        available = [c for c in candidates if c in pos]
        mission, full_diagnostics = _plan_full_remaining_mission(
            env, args, pos, zone, available, start, env.chassis_yaw())
        print(f"[full] 搜索诊断: complete={full_diagnostics['complete']}，"
              f"expanded={full_diagnostics['expanded_transitions']}，"
              f"wall={full_diagnostics['planning_wall_s']:.2f}s，"
              f"timeout={full_diagnostics['timed_out']}")
        if mission is not None and mission.get("actions"):
            selected = mission["actions"][0]
            selected["full_search"] = full_diagnostics
            info["_selected_plan"] = selected
            sequence = tuple(action["color"] for action in mission["actions"])
            print("[auto] 场上候选: " + ", ".join(
                f"{c}@({pos[c][0]:.2f},{pos[c][1]:.2f})" for c in available))
            print(f"[auto] 完整方法顺序 = {' -> '.join(sequence)}，"
                  f"任务估计代价 {mission['cost']:.2f}")
            print(f"[auto] 仅执行下一目标 = 【{selected['color']}】，"
                  "放置后按实际状态重新规划")
            return selected["color"], info
        info["_full_search"] = full_diagnostics
        print("[full] 力学完整搜索未得到全任务解，转入快速回退搜索")
    # 完整方法随后会用同一力学模型联合验收整个任务；此处仅为日志和
    # 超时回退生成几何可达候选，避免提前重复运行昂贵的U-B4格点搜索。
    preliminary_planner = "astar" if args.task_planner == "full" else args.planner
    for c in candidates:
        if c not in pos:
            info[c] = None
            continue
        bx, by = pos[c]
        g = GridMap(mechanics=env.mechanics_profile(
            uncertainty_enabled=args.planner in ("ustable", "zmp"))
                    if preliminary_planner in ("stable", "ustable", "zmp") else None)
        obs = [(ox, oy, _block_obstacle_radius((ox, oy), zone), c2)
               for c2, (ox, oy) in pos.items()]
        g.add_obstacles(obs)
        if args.task_planner == "full":
            quick_pick = _parking_candidates(
                env, g, (bx, by), start_xy=start,
                planner_mode=preliminary_planner,
                full_collision_check=True, fast_search=True)
            pick_spot = quick_pick[0][1] if quick_pick else None
        else:
            pick_spot = parking_spot(
                env, g, (bx, by), start_xy=start,
                planner_mode=preliminary_planner,
                full_collision_check=False)
        if pick_spot is None:
            info[c] = None
            continue
        pick_path = g.plan(start, pick_spot, env.chassis_yaw(),
                           planner=preliminary_planner)
        if pick_path is None:
            info[c] = None
            continue
        pick_waypoints = g._resample_path(pick_path, spacing=0.25)
        pick_yaw = (float(np.arctan2(pick_waypoints[-1][1] - pick_waypoints[-2][1],
                                      pick_waypoints[-1][0] - pick_waypoints[-2][0]))
                    if len(pick_waypoints) > 1 else env.chassis_yaw())
        delivery_map = GridMap(mechanics=env.mechanics_profile(
            payload_color=c,
            uncertainty_enabled=args.planner in ("ustable", "zmp"))
                               if preliminary_planner in ("stable", "ustable", "zmp") else None)
        delivery_map.add_obstacles([
            (ox, oy, _block_obstacle_radius((ox, oy), zone))
            for other, (ox, oy) in pos.items() if other != c])
        drop_offset = AUTO_DROP_OFFSETS[c]
        drop_xy = (float(zone[0] + drop_offset[0]),
                   float(zone[1] + drop_offset[1]))
        if args.task_planner == "full":
            quick_drop = _parking_candidates(
                env, delivery_map, drop_xy,
                start_xy=pick_spot, start_yaw=pick_yaw,
                planner_mode=preliminary_planner,
                full_collision_check=True, fast_search=True)
            drop_spot = quick_drop[0][1] if quick_drop else None
        else:
            drop_spot = parking_spot(
                env, delivery_map, drop_xy,
                start_xy=pick_spot, start_yaw=pick_yaw,
                planner_mode=preliminary_planner,
                full_collision_check=False)
        if drop_spot is None:
            info[c] = None
            continue
        delivery_path = delivery_map.plan(pick_spot, drop_spot, pick_yaw,
                                          planner=preliminary_planner)
        if delivery_path is None:
            info[c] = None
            continue
        pick_pts = np.asarray(pick_path)
        delivery_pts = np.asarray(delivery_path)
        pick_length = float(np.linalg.norm(
            np.diff(pick_pts, axis=0), axis=1).sum())
        delivery_length = float(np.linalg.norm(
            np.diff(delivery_pts, axis=0), axis=1).sum())
        total_cost = (g.route_cost(pick_path, env.chassis_yaw()) +
                      delivery_map.route_cost(delivery_path, pick_yaw))
        info[c] = (pick_spot, total_cost, pick_length, delivery_length)
        if best is None or total_cost < best[1]:
            best = (c, total_cost)
    predicted_sequence = None
    if args.task_planner == "full" and full_diagnostics is None:
        # 当前不可执行的颜色在其他物块移走后可能变为可达，不能先从完整
        # 序列搜索中删除（seed42/2026的蓝块正是这种情况）。
        available = [c for c in candidates if c in pos]
        mission, full_diagnostics = _plan_full_remaining_mission(
            env, args, pos, zone, available, start, env.chassis_yaw())
        print(f"[full] 搜索诊断: complete={full_diagnostics['complete']}，"
              f"expanded={full_diagnostics['expanded_transitions']}，"
              f"wall={full_diagnostics['planning_wall_s']:.2f}s，"
              f"timeout={full_diagnostics['timed_out']}")
        if mission is not None and mission.get("actions"):
            selected = mission["actions"][0]
            best = (selected["color"], mission["cost"])
            predicted_sequence = tuple(
                action["color"] for action in mission["actions"])
            selected["full_search"] = full_diagnostics
            info["_selected_plan"] = selected
        else:
            print("[full] 力学完整搜索未得到全任务解，转入完整几何可行性搜索")
            info["_full_search"] = full_diagnostics
    if args.task_planner == "rolling" or (
            args.task_planner == "full" and "_selected_plan" not in info):
        available = [c for c in candidates if c in pos]
        first_allowed = {c for c in available if info.get(c) is not None}
        geometric, geometric_diag = _plan_geometric_remaining_mission(
            env, pos, zone, available, start, env.chassis_yaw(),
            first_allowed=first_allowed)
        info["_geometric_search"] = geometric_diag
        print(f"[geometry] 搜索诊断: complete={geometric_diag['complete']}，"
              f"expanded={geometric_diag['expanded_transitions']}，"
              f"wall={geometric_diag['planning_wall_s']:.2f}s，"
              f"timeout={geometric_diag['timed_out']}")
        if geometric is not None and geometric.get("actions"):
            selected = geometric["actions"][0]
            selected["geometric_search"] = geometric_diag
            if full_diagnostics is not None:
                selected["full_search"] = full_diagnostics
            info["_selected_plan"] = selected
            best = (selected["color"], float(geometric["cost"]))
            predicted_sequence = tuple(
                action["color"] for action in geometric["actions"])
        elif available:
            # 搜索超时才允许执行当前最低代价动作；若已证明无完整几何解，
            # 安全停止，避免把蓝色留到必然无停车位的末局。
            if not geometric_diag["timed_out"]:
                best = None
                print("[geometry] 剩余物块不存在完整抓放停车链，停止执行")
    print(f"[auto] 场上候选: " + ", ".join(
        f"{c}@({pos[c][0]:.2f},{pos[c][1]:.2f})" if c in pos else f"{c}: 未识别"
        for c in candidates))
    for c in candidates:
        if info.get(c) is None:
            print(f"[auto]   {c}: 不可达")
        else:
            print(f"[auto]   {c}: 抓取 {info[c][2]:.2f}m + 送达 "
                  f"{info[c][3]:.2f}m，含转向代价 {info[c][1]:.2f}")
    if best is None:
        print("[auto] 无可达目标")
        return None, info
    if predicted_sequence is not None:
        planner_label = ("完整方法" if args.task_planner == "full"
                         else "滚动完整几何预测")
        print(f"[auto] {planner_label}顺序 = {' -> '.join(predicted_sequence)}，"
              f"任务估计代价 {best[1]:.2f}")
        print(f"[auto] 仅执行下一目标 = 【{best[0]}】，放置后按实际状态重新规划")
    else:
        print(f"[auto] 自主选择目标 = 【{best[0]}】（当前抓取与送达代价最低）")
    return best[0], info


def _run_auto(env, per, ctrl, driver, rng, args, zone):
    """自主模式：自行感知场上方块、规划路径、选择目标并连续放置，直到全部处理完。"""
    records = []
    ok_count = 0
    seq = 0
    done = set()
    failed = set()
    terminal_task_planning_wall = 0.0
    env.reset()
    if args.random:
        env.randomize_blocks(rng)
        env.drop_blocks(400)
    env.reset_dynamics_summary()
    print(f"\n============ 自主模式启动：自行规划并放置场上全部方块 ============")
    while True:
        task_planning_started = time.perf_counter()
        target, planning_info = choose_target(env, per, args, done, failed)
        task_planning_wall = float(time.perf_counter() - task_planning_started)
        if target is None:
            terminal_task_planning_wall += task_planning_wall
            break
        if seq >= 6:  # 安全上限（每块至多重试覆盖）
            print("[auto] 达到任务轮次上限，停止")
            break
        seq += 1
        mission_plan = planning_info.get("_selected_plan")
        if (mission_plan is None and args.task_planner == "full" and
                planning_info.get("_full_search") is not None):
            mission_plan = {
                "fallback": "rolling",
                "full_search": planning_info["_full_search"],
            }
        success, record = _run_single(env, per, ctrl, driver, args,
                                      target, zone, seq, mission_plan=mission_plan)
        record["task_planning_wall_s"] = task_planning_wall
        records.append(record)
        if success:
            ok_count += 1
            done.add(target)
            print(f"---- 【{target}】已放入绿色区域，完成 {len(done)}/3 ----")
        else:
            failed.add(target)
            print(f"---- 【{target}】处理失败（已含重试），跳过 ----")
        if len(done) + len(failed) >= 3:
            break
    for color in ("red", "blue", "yellow"):
        if color in done or color in failed:
            continue
        seq += 1
        records.append({
            "trial": seq,
            "target_color": color,
            "success": False,
            "attempt_count": 0,
            "attempts": [],
            "failure_reason": "目标未识别或没有可达停车点",
        })
        print(f"[auto] {color} 未完成：目标未识别或没有可达停车点")
    if records and terminal_task_planning_wall > 0.0:
        records[-1]["task_planning_wall_s"] = float(
            records[-1].get("task_planning_wall_s", 0.0) +
            terminal_task_planning_wall)
    zone_xy = env.place_pos()[:2]
    final_rgb = None if args.no_render else env.render()
    for record in records:
        final = env.block_pos(record["target_color"])
        offset = float(np.hypot(final[0] - zone_xy[0], final[1] - zone_xy[1]))
        stable_on_zone = (offset < PLACE_SUCCESS_RADIUS and
                          final[2] < PLACE_DISC_TOP + 0.08)
        record["final_scene_position_xyz"] = [float(v) for v in final]
        record["final_scene_zone_offset_m"] = offset
        record["final_scene_on_zone"] = bool(stable_on_zone)
        if final_rgb is not None:
            loc = per.locate(final_rgb, record["target_color"],
                             plane_z=PLACE_DISC_TOP + 2 * BLOCK_HALF)
            visual_offset = None if loc is None else float(np.hypot(
                loc[0] - zone_xy[0], loc[1] - zone_xy[1]))
            visual_on_zone = (visual_offset is not None and
                              visual_offset < PLACE_SUCCESS_RADIUS)
            record["final_scene_visual_zone_offset_m"] = visual_offset
            record["final_scene_visual_on_zone"] = bool(visual_on_zone)
        else:
            visual_on_zone = True
        if record["success"] and (not stable_on_zone or not visual_on_zone):
            record["success"] = False
            record["failure_reason"] = "最终场景中方块离开区域或视觉无法确认"
            ok_count -= 1
            print(f"[verify] {record['target_color']} 最终场景未通过验证")
    print(f"\n============ 自主模式汇总: {ok_count}/{len(records)} 个方块成功放入 ============")
    return records


if __name__ == "__main__":
    main()
